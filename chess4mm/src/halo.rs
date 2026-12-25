//! HALO 1 (Hermitian Attraction Law Operator): a judge without any net. Every piece on every square is a vector of 8 complex numbers (16 lanes: real parts, imaginary parts).
//!   1. field        who reaches whom: every piece adds up the vectors of the enemies / friends that reach it, and of those it reaches itself
//!   2. micro step   psi' = psi + B relu(C psi + laws x sums + c): the piece changes with its neighbours
//!   3. macro step   the whole board (sum of all pieces, the four kings) and one vector g for the plan
//!   4. energy       psi'* Q psi' + l psi' + attraction P* M P + psi'* D field + three bodies + g* Q g
//! Trained in work/halo (psi.cpp); written for the engine by to_halo8.py. Everything is calculated anew for every board.
use crate::board::*;
use crate::thr::{all_pieces, next_two, pawn_to, steps, WALLS};

pub const W: usize = 16;
#[repr(align(64))]
#[derive(Clone, Copy)]
pub struct P16(pub [f32; W]);
pub const ZERO: P16 = P16([0.0; W]);
pub type Mat = [P16; W];
#[derive(Clone)]
pub struct Halo8 {
    pub p0: Vec<P16>, pub base: Vec<P16>, pub tab: Vec<f32>, pub idx: Vec<u16>,
    pub law: [Mat; 4], pub b: Mat, pub wm: Mat, pub kg: [Mat; 4], pub bg: Mat, pub qp: Mat,
    pub hg0: P16, pub g0: P16, pub q0: P16, pub q1: P16, pub lg: P16, pub lp: P16, pub l: [P16; 24], pub wr: [P16; 2], pub wi: [P16; 2], pub w3: [P16; 3], pub o: f32,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
pub mod v {
    use super::*;
    use std::arch::x86_64::*;
    pub type V = __m512;
    #[inline(always)] pub fn ld(p: &P16) -> V { unsafe { _mm512_load_ps(p.0.as_ptr()) } }
    #[inline(always)] pub fn lda(p: &[f32; 16]) -> V { unsafe { _mm512_loadu_ps(p.as_ptr()) } }
    #[inline(always)] pub fn st(p: &mut P16, v: V) { unsafe { _mm512_store_ps(p.0.as_mut_ptr(), v) } }
    #[inline(always)] pub fn zero() -> V { unsafe { _mm512_setzero_ps() } }
    #[inline(always)] pub fn add(a: V, b: V) -> V { unsafe { _mm512_add_ps(a, b) } }
    #[inline(always)] pub fn sub(a: V, b: V) -> V { unsafe { _mm512_sub_ps(a, b) } }
    #[inline(always)] pub fn mul(a: V, b: V) -> V { unsafe { _mm512_mul_ps(a, b) } }
    #[inline(always)] pub fn fma(a: V, b: V, c: V) -> V { unsafe { _mm512_fmadd_ps(a, b, c) } }
    #[inline(always)] pub fn all(x: f32) -> V { unsafe { _mm512_set1_ps(x) } }
    #[inline(always)] pub fn relu(a: V) -> V { unsafe { _mm512_max_ps(a, _mm512_setzero_ps()) } }
    #[inline(always)] pub fn swap(a: V) -> V { unsafe { _mm512_shuffle_f32x4::<0x4E>(a, a) } }
    #[inline(always)] pub fn sum(a: V) -> f32 { unsafe { _mm512_reduce_add_ps(a) } }
    /// 2^n for whole n
    #[inline(always)] pub fn split(a: V) -> (V, V) { unsafe { let n = _mm512_roundscale_ps::<8>(a); (_mm512_sub_ps(a, n), _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127))))) } }
    #[inline(always)] pub fn low(a: V, b: V) -> V { unsafe { _mm512_min_ps(a, b) } }
    #[inline(always)] pub fn high(a: V, b: V) -> V { unsafe { _mm512_max_ps(a, b) } }
    /// four sums at once
    #[inline(always)] pub fn sum4(a: V, b: V, c: V, d: V) -> [f32; 4] { unsafe {
        let (x, y) = (_mm512_add_ps(_mm512_unpacklo_ps(a, b), _mm512_unpackhi_ps(a, b)), _mm512_add_ps(_mm512_unpacklo_ps(c, d), _mm512_unpackhi_ps(c, d)));
        let z = _mm512_add_ps(_mm512_shuffle_ps::<0x44>(x, y), _mm512_shuffle_ps::<0xEE>(x, y));
        let h = _mm256_add_ps(_mm512_castps512_ps256(z), _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(z))));
        std::mem::transmute::<__m128, [f32; 4]>(_mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps::<1>(h)))
    } }
}
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f")))]
pub mod v {
    // the same on two registers of 8 numbers
    use super::*;
    use std::arch::x86_64::*;
    #[derive(Clone, Copy)] pub struct V(__m256, __m256);
    macro_rules! two { ($f:ident, $a:expr, $b:expr) => { unsafe { V($f($a.0, $b.0), $f($a.1, $b.1)) } } }
    #[inline(always)] pub fn ld(p: &P16) -> V { lda(&p.0) }
    #[inline(always)] pub fn lda(p: &[f32; 16]) -> V { unsafe { V(_mm256_loadu_ps(p.as_ptr()), _mm256_loadu_ps(p.as_ptr().add(8))) } }
    #[inline(always)] pub fn st(p: &mut P16, v: V) { unsafe { _mm256_storeu_ps(p.0.as_mut_ptr(), v.0); _mm256_storeu_ps(p.0.as_mut_ptr().add(8), v.1); } }
    #[inline(always)] pub fn zero() -> V { unsafe { V(_mm256_setzero_ps(), _mm256_setzero_ps()) } }
    #[inline(always)] pub fn add(a: V, b: V) -> V { two!(_mm256_add_ps, a, b) }
    #[inline(always)] pub fn sub(a: V, b: V) -> V { two!(_mm256_sub_ps, a, b) }
    #[inline(always)] pub fn mul(a: V, b: V) -> V { two!(_mm256_mul_ps, a, b) }
    #[inline(always)] pub fn fma(a: V, b: V, c: V) -> V { unsafe { V(_mm256_fmadd_ps(a.0, b.0, c.0), _mm256_fmadd_ps(a.1, b.1, c.1)) } }
    #[inline(always)] pub fn all(x: f32) -> V { unsafe { let a = _mm256_set1_ps(x); V(a, a) } }
    #[inline(always)] pub fn relu(a: V) -> V { two!(_mm256_max_ps, a, zero()) }
    #[inline(always)] pub fn swap(a: V) -> V { V(a.1, a.0) }
    #[inline(always)] fn sp8(a: __m256) -> (__m256, __m256) { unsafe { let n = _mm256_round_ps::<8>(a); (_mm256_sub_ps(a, n), _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127))))) } }
    #[inline(always)] pub fn split(a: V) -> (V, V) { let (x, y) = (sp8(a.0), sp8(a.1)); (V(x.0, y.0), V(x.1, y.1)) }
    #[inline(always)] pub fn low(a: V, b: V) -> V { two!(_mm256_min_ps, a, b) }
    #[inline(always)] pub fn high(a: V, b: V) -> V { two!(_mm256_max_ps, a, b) }
    #[inline(always)] pub fn sum4(a: V, b: V, c: V, d: V) -> [f32; 4] { unsafe {
        let h = |x: V| _mm256_add_ps(x.0, x.1);
        let z = _mm256_hadd_ps(_mm256_hadd_ps(h(a), h(b)), _mm256_hadd_ps(h(c), h(d)));
        std::mem::transmute::<__m128, [f32; 4]>(_mm_add_ps(_mm256_castps256_ps128(z), _mm256_extractf128_ps::<1>(z)))
    } }
    #[inline(always)] pub fn sum(a: V) -> f32 { let r = sum4(a, zero(), zero(), zero()); r[0] }
}
#[cfg(all(target_arch = "aarch64", not(feature = "plain")))]
pub mod v {
    // the same on four registers of 4 numbers (Apple M chips and other ARM computers)
    use super::*;
    use std::arch::aarch64::*;
    #[derive(Clone, Copy)] pub struct V([float32x4_t; 4]);
    macro_rules! four { ($k:ident, $e:expr) => { unsafe { V([{ let $k = 0; $e }, { let $k = 1; $e }, { let $k = 2; $e }, { let $k = 3; $e }]) } } }
    #[inline(always)] pub fn ld(p: &P16) -> V { lda(&p.0) }
    #[inline(always)] pub fn lda(p: &[f32; 16]) -> V { four!(k, vld1q_f32(p.as_ptr().add(4 * k))) }
    #[inline(always)] pub fn st(p: &mut P16, v: V) { unsafe { for k in 0..4 { vst1q_f32(p.0.as_mut_ptr().add(4 * k), v.0[k]); } } }
    #[inline(always)] pub fn zero() -> V { all(0.0) }
    #[inline(always)] pub fn add(a: V, b: V) -> V { four!(k, vaddq_f32(a.0[k], b.0[k])) }
    #[inline(always)] pub fn sub(a: V, b: V) -> V { four!(k, vsubq_f32(a.0[k], b.0[k])) }
    #[inline(always)] pub fn mul(a: V, b: V) -> V { four!(k, vmulq_f32(a.0[k], b.0[k])) }
    #[inline(always)] pub fn fma(a: V, b: V, c: V) -> V { four!(k, vfmaq_f32(c.0[k], a.0[k], b.0[k])) }
    #[inline(always)] pub fn all(x: f32) -> V { unsafe { V([vdupq_n_f32(x); 4]) } }
    #[inline(always)] pub fn relu(a: V) -> V { four!(k, vmaxq_f32(a.0[k], vdupq_n_f32(0.0))) }
    #[inline(always)] pub fn swap(a: V) -> V { V([a.0[2], a.0[3], a.0[0], a.0[1]]) }
    #[inline(always)] pub fn split(a: V) -> (V, V) { let n = four!(k, vrndnq_f32(a.0[k])); (sub(a, n), four!(k, vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(n.0[k]), vdupq_n_s32(127)))))) }
    #[inline(always)] pub fn low(a: V, b: V) -> V { four!(k, vminq_f32(a.0[k], b.0[k])) }
    #[inline(always)] pub fn high(a: V, b: V) -> V { four!(k, vmaxq_f32(a.0[k], b.0[k])) }
    #[inline(always)] pub fn sum(a: V) -> f32 { unsafe { vaddvq_f32(vaddq_f32(vaddq_f32(a.0[0], a.0[1]), vaddq_f32(a.0[2], a.0[3]))) } }
    #[inline(always)] pub fn sum4(a: V, b: V, c: V, d: V) -> [f32; 4] { unsafe {
        let h = |x: V| vaddq_f32(vaddq_f32(x.0[0], x.0[1]), vaddq_f32(x.0[2], x.0[3]));
        std::mem::transmute::<float32x4_t, [f32; 4]>(vpaddq_f32(vpaddq_f32(h(a), h(b)), vpaddq_f32(h(c), h(d))))
    } }
}
#[cfg(not(any(all(target_arch = "aarch64", not(feature = "plain")), all(target_arch = "x86_64", target_feature = "avx512f"), all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))))]
pub mod v {
    use super::*;
    pub type V = [f32; W];
    #[inline(always)] pub fn ld(p: &P16) -> V { p.0 }
    #[inline(always)] pub fn lda(p: &[f32; 16]) -> V { *p }
    #[inline(always)] pub fn st(p: &mut P16, v: V) { p.0 = v }
    #[inline(always)] pub fn zero() -> V { [0.0; W] }
    #[inline(always)] pub fn add(a: V, b: V) -> V { let mut o = a; for z in 0..W { o[z] += b[z]; } o }
    #[inline(always)] pub fn sub(a: V, b: V) -> V { let mut o = a; for z in 0..W { o[z] -= b[z]; } o }
    #[inline(always)] pub fn mul(a: V, b: V) -> V { let mut o = a; for z in 0..W { o[z] *= b[z]; } o }
    #[inline(always)] pub fn fma(a: V, b: V, c: V) -> V { let mut o = c; for z in 0..W { o[z] += a[z] * b[z]; } o }
    #[inline(always)] pub fn all(x: f32) -> V { [x; W] }
    #[inline(always)] pub fn relu(a: V) -> V { let mut o = a; for z in 0..W { o[z] = o[z].max(0.0); } o }
    #[inline(always)] pub fn swap(a: V) -> V { let mut o = a; for z in 0..W { o[z] = a[z ^ 8]; } o }
    #[inline(always)] pub fn split(a: V) -> (V, V) { let (mut f, mut p) = (a, a); for z in 0..W { let n = a[z].round_ties_even(); f[z] = a[z] - n; p[z] = f32::from_bits(((n as i32 + 127) << 23) as u32); } (f, p) }
    #[inline(always)] pub fn low(a: V, b: V) -> V { let mut o = a; for z in 0..W { o[z] = o[z].min(b[z]); } o }
    #[inline(always)] pub fn high(a: V, b: V) -> V { let mut o = a; for z in 0..W { o[z] = o[z].max(b[z]); } o }
    #[inline(always)] pub fn sum(a: V) -> f32 { a.iter().sum() }
    #[inline(always)] pub fn sum4(a: V, b: V, c: V, d: V) -> [f32; 4] { [sum(a), sum(b), sum(c), sum(d)] }
}
use v::*;
/// 16 whole numbers, those below 0 as 0, as decimals
#[inline(always)]
pub fn half(x: &[i16; 16]) -> V {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe { use std::arch::x86_64::*; return _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_max_epi16(_mm256_loadu_si256(x.as_ptr() as *const __m256i), _mm256_setzero_si256()))); }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    { let mut y = ZERO; for k in 0..16 { y.0[k] = x[k].max(0) as f32; } ld(&y) }
}
/// e^x for 16 numbers at once
#[inline(always)]
pub fn exp16(x: V) -> V {
    let (f, p) = split(high(low(mul(x, all(1.442_695_1)), all(60.0)), all(-60.0)));
    mul(p, fma(f, fma(f, fma(f, fma(f, fma(f, all(0.001_333_36), all(0.009_618_13)), all(0.055_504_11)), all(0.240_226_5)), all(0.693_147_2)), all(1.0)))
}

/// out[list[r]] += x[list[r]] A, four rows at a time
#[inline(always)]
fn rows(list: &[u8], x: &[P16; 72], a: &Mat, out: &mut [P16; 72]) {
    let mut r = 0;
    while r + 4 <= list.len() {
        let j = [list[r] as usize & 63, list[r + 1] as usize & 63, list[r + 2] as usize & 63, list[r + 3] as usize & 63];
        let (x0, x1, x2, x3) = (&x[j[0]].0, &x[j[1]].0, &x[j[2]].0, &x[j[3]].0);
        let (mut o0, mut o1, mut o2, mut o3) = (ld(&out[j[0]]), ld(&out[j[1]]), ld(&out[j[2]]), ld(&out[j[3]]));
        for k in 0..W { let m = ld(&a[k]); o0 = fma(all(x0[k]), m, o0); o1 = fma(all(x1[k]), m, o1); o2 = fma(all(x2[k]), m, o2); o3 = fma(all(x3[k]), m, o3); }
        st(&mut out[j[0]], o0); st(&mut out[j[1]], o1); st(&mut out[j[2]], o2); st(&mut out[j[3]], o3);
        r += 4;
    }
    while r < list.len() { let j = list[r] as usize & 63; let o = one(&x[j], a, ld(&out[j])); st(&mut out[j], o); r += 1; }
}
/// o + x A for one row
#[inline(always)]
pub fn one(x: &P16, a: &Mat, o: V) -> V {
    let (mut s, mut t) = (o, zero());
    for k in 0..W / 2 { s = fma(all(x.0[2 * k]), ld(&a[2 * k]), s); t = fma(all(x.0[2 * k + 1]), ld(&a[2 * k + 1]), t); }
    add(s, t)
}

impl Halo8 {
    /// hundredths of a pawn, the mover's view
    #[inline(never)]
    pub fn eval(&self, b: &Board, turn: i8) -> f32 {
        let (tg, pt, t4) = (steps(), pawn_to(), turn as usize & 3);
        const NONE: u8 = 64;
        let (mut slot, mut list, mut l) = ([NONE; 256], [(0u8, 0u8, 0u8); 80], WALLS);
        let n = all_pieces(b, t4, &mut slot, &mut list, &mut l).min(64);
        let mut p = [ZERO; 72];
        let mut h = [ZERO; 72];
        let mut z = [[ZERO; 72]; 4];
        let mut kind = [0u8; 72];
        let (mut e, mut king) = (self.o, [NONE as usize; 4]);
        for i in 0..n {
            let (s, ty, k) = (list[i].0 as usize, list[i].1 as usize, list[i].2 as usize & 3);
            let t = self.idx[((t4 * 6 + ty) * 4 + ((t4 + k) & 3)) * NUM_SQUARES + s] as usize;
            p[i] = self.p0[t]; h[i] = self.base[t]; e += self.tab[t]; kind[i] = (k * 6 + ty) as u8;
            if ty == 5 { king[k] = i; }
        }
        // who reaches whom: a list without gaps (no guessing for the processor: what hits nothing is written over)
        let mut edge = [(0u8, 0u8); 640];
        let mut m = 0usize;
        for i in 0..n {
            let (s, ty, k) = (list[i].0 as usize, list[i].1, list[i].2 as usize & 3);
            macro_rules! put { ($q:expr) => {{ let j = slot[$q & 255]; edge[m] = (i as u8, j); m += (j != NONE) as usize; }} }
            let (r, c) = (s / 14, s % 14);
            macro_rules! at { ($x:expr, $q:expr) => {{ let q = if $x >= 0 { $q as usize } else { 0 }; put!(q); }} }
            match ty {
                0 => { let q = pt[((t4 + k) & 3) * NUM_SQUARES + s]; put!(q[0] as usize); put!(q[1] as usize); }
                1 | 5 => { let q = &tg[(ty == 5) as usize][s]; for a in 0..8usize { put!(q[a] as usize); } }
                _ => {
                    if ty != 2 { let (x, y) = next_two(l.row[r], c); at!(x, r as i32 * 14 + x); at!(y, r as i32 * 14 + y); let (x, y) = next_two(l.col[c], r); at!(x, x * 14 + c as i32); at!(y, y * 14 + c as i32); }
                    if ty != 3 { let d = r as i32 - c as i32; let (x, y) = next_two(l.up[r + 13 - c], c); at!(x, (d + x) * 14 + x); at!(y, (d + y) * 14 + y); let d = (r + c) as i32; let (x, y) = next_two(l.dn[r + c], c); at!(x, (d - x) * 14 + x); at!(y, (d - y) * 14 + y); }
                }
            }
            m = m.min(600);
        }
        let mut met = [0u8; 72];
        for x in &edge[..m] {
            let (i, j) = (x.0 as usize & 63, x.1 as usize & 63);
            let f = ((list[i].2 ^ list[j].2) & 1) as usize ^ 1;
            let (a, c) = (add(ld(&z[f][j]), ld(&p[i])), add(ld(&z[2 + f][i]), ld(&p[j])));
            st(&mut z[f][j], a); st(&mut z[2 + f][i], c);
            met[j] |= 1 << f; met[i] |= 4 << f;
        }
        // the micro step
        let mut who = [[0u8; 72]; 4];
        let mut cnt = [0usize; 4];
        for j in 0..n { for k in 0..4 { who[k][cnt[k]] = j as u8; cnt[k] += (met[j] >> k & 1) as usize; } }
        for k in 0..4 { rows(&who[k][..cnt[k]], &z[k], &self.law[k], &mut h); }
        let every: [u8; 72] = std::array::from_fn(|i| i as u8);
        for j in 0..n { let x = relu(ld(&h[j])); st(&mut h[j], x); }
        rows(&every[..n], &h, &self.b, &mut p);
        // the energy of every piece
        let (q0, wr, wi, w3) = (ld(&self.q0), [ld(&self.wr[0]), ld(&self.wr[1])], [ld(&self.wi[0]), ld(&self.wi[1])], [ld(&self.w3[0]), ld(&self.w3[1]), ld(&self.w3[2])]);
        let (mut acc, mut sum_p) = (zero(), zero());
        for j in 0..n {
            let (x, a, c) = (ld(&p[j]), ld(&z[0][j]), ld(&z[1][j]));
            sum_p = add(sum_p, x);
            let d = fma(wr[0], a, fma(wi[0], swap(a), fma(wr[1], c, mul(wi[1], swap(c)))));
            acc = fma(x, add(d, fma(q0, x, ld(&self.l[(kind[j] as usize).min(23)]))), acc);
            acc = fma(a, fma(w3[0], a, mul(w3[2], c)), acc);
            acc = fma(mul(w3[1], c), c, acc);
        }
        // the whole board: attraction, and the plan
        let mut u = ZERO;
        st(&mut u, mul(sum_p, all(0.125)));
        acc = fma(ld(&u), one(&u, &self.qp, ld(&self.lp)), acc);
        let mut g = one(&u, &self.wm, ld(&self.hg0));
        for k in 0..4 { if king[k] < 64 { g = one(&p[king[k]], &self.kg[k], g); } }
        let mut hg = ZERO;
        st(&mut hg, relu(g));
        let g = one(&hg, &self.bg, ld(&self.g0));
        acc = fma(g, fma(g, ld(&self.q1), ld(&self.lg)), acc);
        (e + sum(acc)) * 100.0
    }
}
