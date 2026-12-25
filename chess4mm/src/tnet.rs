//! 16: the big net. It is the NNUE of the engine Tetrarch (IchNukeDichWeg/Tetrarch, MIT licence, Copyright (c) 2026 IchNukeDichWeg), read from its
//! .nnue file: 3840 piece-square inputs seen by the player to move -> 256 -> 32 -> 32 -> 1, whole numbers only. The code here is our own.
use crate::board::*;

pub const H: usize = 256;
const L: usize = 32;
#[repr(align(32))]
#[derive(Clone, Copy)]
pub struct Acc(pub [i16; H]);
#[repr(align(32))]
#[derive(Clone, Copy)]
struct Block([i8; 128]);             // 32 rows x 4 inputs

pub struct TetNet { w1: Vec<Acc>, b1: Acc, w2: Vec<Block>, b2: [i32; L], w3: Vec<Block>, b3: [i32; L], w4: [i8; L], b4: i32, idx: Vec<u16>, cx: Option<Box<CxNet>> }

/// One change of the board: a piece appears on a square or leaves it.
#[derive(Clone, Copy, Default)]
pub struct Change { pub sq: u8, pub t: i8, pub o: i8, pub add: bool }

impl TetNet {
    /// From the bytes of a .nnue file (format: tetrarch/nnue.py).
    pub fn read(raw: &[u8]) -> Result<TetNet, String> {
        let int = |i: usize| -> i32 { i32::from_le_bytes([raw[i], raw[i + 1], raw[i + 2], raw[i + 3]]) };
        if raw.len() < 44 || &raw[..4] != b"TTNN" { return Err("not a Tetrarch net".into()); }
        let h: Vec<i32> = (0..10).map(|k| int(4 + 4 * k)).collect();
        if h[1..9] != [3840, 256, 7, 32, 32, 6, 6, 6] || !(1..=2).contains(&h[0]) { return Err(format!("a net of another shape: {h:?}")); }
        let need = 44 + 3840 * 256 * 2 + 256 * 4 + 32 * 263 + 32 * 4 + 32 * 32 + 32 * 4 + 32 + 4;
        if raw.len() != need { return Err(format!("{} bytes instead of {}", raw.len(), need)); }
        let mut at = 44usize;
        // (the sums need 17 bits; a quarter of every weight is exact enough and fits in 16)
        let q = |x: i32| -> i16 { ((x + 2) >> 2) as i16 };
        let mut w1 = vec![Acc([0; H]); 3840];
        for f in 0..3840 { for j in 0..H { w1[f].0[j] = q(i16::from_le_bytes([raw[at], raw[at + 1]]) as i32); at += 2; } }
        let mut b1 = Acc([0; H]);
        for j in 0..H { b1.0[j] = q(int(at)); at += 4; }
        let b8 = |i: usize| raw[i] as i8;
        let mut w2 = vec![Block([0; 128]); H / 4];
        let mut b2 = [0i32; L];
        let alive = if h[0] == 2 { 127 } else { 1 };
        for k in 0..L {
            for j in 0..H { w2[j / 4].0[k * 4 + j % 4] = b8(at + k * 263 + j); }
            for j in 0..4 { b2[k] += alive * b8(at + k * 263 + H + j) as i32; }           // (Teams: all four players are alive, no points)
        }
        at += 32 * 263;
        for k in 0..L { b2[k] += int(at); at += 4; }
        let mut w3 = vec![Block([0; 128]); L / 4];
        for k in 0..L { for j in 0..L { w3[j / 4].0[k * 4 + j % 4] = b8(at + k * L + j); } }
        at += 32 * 32;
        let mut b3 = [0i32; L];
        for k in 0..L { b3[k] = int(at); at += 4; }
        let mut w4 = [0i8; L];
        for k in 0..L { w4[k] = b8(at + k); }
        at += 32;
        Ok(TetNet { w1, b1, w2, b2, w3, b3, w4, b4: int(at), idx: inputs(), cx: None })
    }
    /// The complex judge (18) in the same place: psi = sum of 16 complex numbers per piece, all products psi x psi*, a small net over them.
    pub fn complex(v: Vec<Vec<f32>>) -> Result<TetNet, String> {
        let cx = CxNet::new(v)?;
        Ok(TetNet { w1: Vec::new(), b1: Acc([0; H]), w2: Vec::new(), b2: [0; L], w3: Vec::new(), b3: [0; L], w4: [0; L], b4: 0, idx: inputs(), cx: Some(Box::new(cx)) })
    }
    #[inline(always)]
    pub fn input(&self, view: usize, t: i8, o: i8, sq: usize) -> usize { self.idx[((view * 6 + (t as usize).clamp(1, 6) - 1) * 4 + (o as usize & 3)) * NUM_SQUARES + sq] as usize }
    pub fn fresh(&self, b: &Board, view: usize, out: &mut Acc) {
        if let Some(c) = &self.cx {
            out.0[..CW].copy_from_slice(&c.o.0);
            for o in 0..4usize { for w in 0..4usize { let mut x = b.occ[o][w]; while x != 0 { let i = w * 64 + x.trailing_zeros() as usize; x &= x - 1; let r = &c.z[self.input(view, b.sq[i * 2], o as i8, i)].0; for j in 0..CW { out.0[j] = out.0[j].wrapping_add(r[j]); } } } }
            return;
        }
        *out = self.b1;
        for o in 0..4usize { for w in 0..4usize { let mut x = b.occ[o][w]; while x != 0 { let i = w * 64 + x.trailing_zeros() as usize; x &= x - 1; let r = &self.w1[self.input(view, b.sq[i * 2], o as i8, i)].0; for j in 0..H { out.0[j] = out.0[j].wrapping_add(r[j]); } } } }
    }
    /// The sums after some changes. Changes that cancel each other are left out.
    pub fn after(&self, view: usize, from: &Acc, ch: &[Change], out: &mut Acc) {
        let (mut plus, mut minus) = ([0usize; 40], [0usize; 40]);
        let (mut np, mut nm) = (0usize, 0usize);
        for c in ch {
            let f = self.input(view, c.t, c.o, c.sq as usize);
            let (a, na, z, nz) = if c.add { (&mut plus, &mut np, &mut minus, &mut nm) } else { (&mut minus, &mut nm, &mut plus, &mut np) };
            if let Some(k) = z[..*nz].iter().position(|x| *x == f) { *nz -= 1; z[k] = z[*nz]; } else { a[*na] = f; *na += 1; }
        }
        if let Some(c) = &self.cx {
            let mut v = [0i16; CW];
            v.copy_from_slice(&from.0[..CW]);
            for f in &plus[..np] { let r = &c.z[*f].0; for j in 0..CW { v[j] = v[j].wrapping_add(r[j]); } }
            for f in &minus[..nm] { let r = &c.z[*f].0; for j in 0..CW { v[j] = v[j].wrapping_sub(r[j]); } }
            out.0[..CW].copy_from_slice(&v);
            return;
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            use std::arch::x86_64::*;
            // (128 numbers at a time: they stay in the registers while all the changes go by)
            for j in [0usize, 128] {
                let at = |a: &Acc, r: usize| (a.0.as_ptr().add(j + r * 16)) as *const __m256i;
                let mut v = [_mm256_setzero_si256(); 8];
                for r in 0..8 { v[r] = _mm256_load_si256(at(from, r)); }
                for f in &plus[..np] { let w = self.w1.get_unchecked(*f); for r in 0..8 { v[r] = _mm256_add_epi16(v[r], _mm256_load_si256(at(w, r))); } }
                for f in &minus[..nm] { let w = self.w1.get_unchecked(*f); for r in 0..8 { v[r] = _mm256_sub_epi16(v[r], _mm256_load_si256(at(w, r))); } }
                for r in 0..8 { _mm256_store_si256(out.0.as_mut_ptr().add(j + r * 16) as *mut __m256i, v[r]); }
            }
            return;
        }
        #[allow(unreachable_code)]
        {
            *out = *from;
            for f in &plus[..np] { let r = &self.w1[*f].0; for j in 0..H { out.0[j] = out.0[j].wrapping_add(r[j]); } }
            for f in &minus[..nm] { let r = &self.w1[*f].0; for j in 0..H { out.0[j] = out.0[j].wrapping_sub(r[j]); } }
        }
    }
    /// The score in hundredths of a pawn, seen by the player the sums belong to.
    pub fn score(&self, a: &Acc) -> i32 {
        if let Some(c) = &self.cx { return c.score(a); }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            use std::arch::x86_64::*;
            #[repr(align(32))]
            struct X([u8; H]);
            let mut x = X([0; H]);
            for j in (0..H).step_by(32) {
                let p = _mm256_srai_epi16::<4>(_mm256_load_si256(a.0.as_ptr().add(j) as *const __m256i));
                let q = _mm256_srai_epi16::<4>(_mm256_load_si256(a.0.as_ptr().add(j + 16) as *const __m256i));
                let r = _mm256_max_epi8(_mm256_packs_epi16(p, q), _mm256_setzero_si256());
                _mm256_store_si256(x.0.as_mut_ptr().add(j) as *mut __m256i, _mm256_permute4x64_epi64::<0b11011000>(r));
            }
            #[inline(always)]
            unsafe fn layer(x: *const u8, w: &[Block], b: &[i32; 32], out: *mut u8) {
                let one = _mm256_set1_epi16(1);
                let mut s = [_mm256_setzero_si256(); 4];
                for r in 0..4 { s[r] = _mm256_loadu_si256(b.as_ptr().add(r * 8) as *const __m256i); }
                for (c, k) in w.iter().enumerate() {
                    let v = (x.add(c * 4) as *const i32).read_unaligned();
                    if v == 0 { continue; }
                    let v = _mm256_set1_epi32(v);
                    for r in 0..4 { s[r] = _mm256_add_epi32(s[r], _mm256_madd_epi16(_mm256_maddubs_epi16(v, _mm256_load_si256(k.0.as_ptr().add(r * 32) as *const __m256i)), one)); }
                }
                let p = _mm256_packs_epi32(_mm256_srai_epi32::<6>(s[0]), _mm256_srai_epi32::<6>(s[1]));
                let q = _mm256_packs_epi32(_mm256_srai_epi32::<6>(s[2]), _mm256_srai_epi32::<6>(s[3]));
                let z = _mm256_max_epi8(_mm256_packs_epi16(p, q), _mm256_setzero_si256());
                _mm256_storeu_si256(out as *mut __m256i, _mm256_permutevar8x32_epi32(z, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
            }
            let (mut h1, mut h2) = ([0u8; L], [0u8; L]);
            layer(x.0.as_ptr(), &self.w2, &self.b2, h1.as_mut_ptr());
            layer(h1.as_ptr(), &self.w3, &self.b3, h2.as_mut_ptr());
            let mut o = self.b4;
            for k in 0..L { o += h2[k] as i32 * self.w4[k] as i32; }
            return o >> 6;
        }
        #[allow(unreachable_code)]
        {
            let mut x = [0u8; H];
            for j in 0..H { x[j] = (a.0[j] >> 4).clamp(0, 127) as u8; }
            fn layer(x: &[u8], w: &[Block], b: &[i32; 32]) -> [u8; 32] {
                let mut s = *b;
                for (c, k) in w.iter().enumerate() {
                    let v = [x[c * 4] as i16, x[c * 4 + 1] as i16, x[c * 4 + 2] as i16, x[c * 4 + 3] as i16];
                    if v == [0; 4] { continue; }
                    // (inputs are at most 127, so the sum of two products fits in 16 bits)
                    for (z, q) in s.iter_mut().zip(k.0.chunks_exact(4)) { *z += (v[0] * q[0] as i16 + v[1] * q[1] as i16) as i32 + (v[2] * q[2] as i16 + v[3] * q[3] as i16) as i32; }
                }
                s.map(|v| (v >> 6).clamp(0, 127) as u8)
            }
            let h2 = layer(&layer(&x, &self.w2, &self.b2), &self.w3, &self.b3);
            let mut o = self.b4;
            for k in 0..L { o += h2[k] as i32 * self.w4[k] as i32; }
            o >> 6
        }
    }
}
/// A quarter turn of the board as Tetrarch does it (ROT90): (file, rank) -> (rank, 13 - file).
const TURN: (i32, i32, i32, i32) = (0, 1, -1, 0);

/// which input a piece switches on: [viewer][type - 1][owner][square]
pub fn inputs() -> Vec<u16> {
    let ok = |f: i32, r: i32| (0..14).contains(&f) && (0..14).contains(&r) && !((f < 3 || f > 10) && (r < 3 || r > 10));
    let mut no = [0u16; 196];                    // [rank * 14 + file] -> number among the 160 squares
    let mut n = 0u16;
    for r in 0..14i32 { for f in 0..14i32 { if ok(f, r) { no[(r * 14 + f) as usize] = n; n += 1; } } }
    let mut idx = vec![0u16; 4 * 6 * 4 * NUM_SQUARES];
    for p in 0..4usize { for i in 0..NUM_SQUARES {
        let (mut f, mut r) = ((i % 14) as i32, 13 - (i / 14) as i32);
        if !ok(f, r) { continue; }
        for _ in 0..(4 - p) & 3 { let (a, b) = (f, r); f = TURN.0 * a + TURN.1 * b + if TURN.0 + TURN.1 < 0 { 13 } else { 0 }; r = TURN.2 * a + TURN.3 * b + if TURN.2 + TURN.3 < 0 { 13 } else { 0 }; }
        for t in 0..6usize { for o in 0..4usize { idx[((p * 6 + t) * 4 + o) * NUM_SQUARES + i] = ((((o + 4 - p) & 3) * 6 + t) * 160) as u16 + no[(r * 14 + f) as usize]; } }
    } }
    idx
}

// ---- the complex judge ----
/// numbers per piece: 32 for psi (16 real parts, 16 imaginary parts), one for the plain table, the rest empty
pub const CW: usize = 48;
const CK: usize = 16;
const CI: usize = CK * CK + 2 * CK;              // what the small net reads: 256 products and psi itself
const SZ: f32 = 2048.0;
const ST: f32 = 256.0;
#[repr(align(32))]
#[derive(Clone, Copy)]
struct CRow([i16; CW]);
#[repr(align(32))]
#[derive(Clone, Copy)]
struct CPair([i16; 64]);                         // for two inputs: their weights to the 32 units, side by side
pub struct CxNet { /// the pure formula: psi' M psi, no net at all (else None)
    m: Option<Box<[[f32; 32]; 32]>>, z: Vec<CRow>, o: CRow, w: Vec<CPair>, b: [f32; 32], lin: [f32; CK * CK], linb: f32, w2: Vec<[f32; 32]>, b2: [f32; 32], w3: [f32; 32], b3: f32 }
impl CxNet {
    /// v = [z 3840 x 32, o 32, table 3840, lin 256, lin bias 1, a1 32 x 288, b1 32, a2 32 x 32, b2 32, a3 32, b3 1] (one.py; the biases with their + 0.5)
    fn new(v: Vec<Vec<f32>>) -> Result<CxNet, String> {
        let r = |x: f32, s: f32| -> i16 { (x * s).round().clamp(-32767.0, 32767.0) as i16 };
        if v.len() == 5 {                                       // [z, o, table, bias, M 32 x 32]: the pure formula
            if v[0].len() != 3840 * 32 || v[1].len() != 32 || v[2].len() != 3840 || v[3].len() != 1 || v[4].len() != 1024 { return Err("complex formula: wrong shape".into()); }
            let mut z = vec![CRow([0; CW]); 3841];
            for f in 0..3840 { for j in 0..32 { z[f].0[j] = r(v[0][f * 32 + j], SZ); } z[f].0[32] = r(v[2][f], ST); }
            let mut o = CRow([0; CW]);
            for j in 0..32 { o.0[j] = r(v[1][j], SZ); }
            let mut m = Box::new([[0f32; 32]; 32]);
            for i in 0..32 { for j in 0..32 { m[i][j] = v[4][i * 32 + j]; } }
            return Ok(CxNet { m: Some(m), z, o, w: Vec::new(), b: [0.0; 32], lin: [0.0; CK * CK], linb: v[3][0], w2: Vec::new(), b2: [0.0; 32], w3: [0.0; 32], b3: 0.0 });
        }
        let need = [3840 * 32, 32, 3840, 256, 1, 32 * CI, 32, 1024, 32, 32, 1];
        if v.len() != need.len() || v.iter().zip(need).any(|(a, n)| a.len() != n) { return Err("complex judge: wrong shape".into()); }
        let mut z = vec![CRow([0; CW]); 3841];
        for f in 0..3840 { for j in 0..32 { z[f].0[j] = r(v[0][f * 32 + j], SZ); } z[f].0[32] = r(v[2][f], ST); }
        let mut o = CRow([0; CW]);
        for j in 0..32 { o.0[j] = r(v[1][j], SZ); }
        // the products come in another order here: |z_j|^2, then for every distance s the pairs (j, j + s)
        let up = |j: usize, k: usize| -> usize { j * (2 * CK - j - 1) / 2 + (k - j - 1) };          // place of the pair j < k in the lists of one.py
        let half = CK * (CK - 1) / 2;
        let mut from = vec![(0usize, 1.0f32); CI];
        for j in 0..CK { from[j] = (j, 1.0); }
        let mut n = CK;
        for im in [false, true] { for s in 1..=CK / 2 { for j in 0..(if s == CK / 2 { CK / 2 } else { CK }) {
            let k = (j + s) % CK;
            let (a, b, sg) = if j < k { (j, k, 1.0) } else { (k, j, -1.0) };
            from[n] = if im { (CK + half + up(a, b), sg) } else { (CK + up(a, b), 1.0) };
            n += 1;
        } } }
        for j in 0..2 * CK { from[n + j] = (CK * CK + j, 1.0); }
        let mut w = vec![CPair([0; 64]); CI / 2];
        for i in 0..CI { for u in 0..32 { w[i / 2].0[u * 2 + (i & 1)] = r(v[5][u * CI + from[i].0] * from[i].1, 2048.0); } }
        let mut lin = [0f32; CK * CK];
        for i in 0..CK * CK { lin[i] = v[3][from[i].0] * from[i].1; }
        let mut w2 = vec![[0f32; 32]; 32];
        for i in 0..32 { for u in 0..32 { w2[i][u] = v[7][u * 32 + i]; } }
        let a = |k: usize| -> [f32; 32] { let mut x = [0f32; 32]; x.copy_from_slice(&v[k]); x };
        Ok(CxNet { m: None, z, o, w, b: a(6), lin, linb: v[4][0], w2, b2: a(8), w3: a(9), b3: v[10][0] })
    }
    fn score(&self, a: &Acc) -> i32 {
        if let Some(m) = &self.m {
            let mut p = [0f32; 32];
            for j in 0..32 { p[j] = a.0[j] as f32 * (1.0 / SZ); }
            let mut y = [0f32; 32];
            for i in 0..32 { let (x, row) = (p[i], &m[i]); for j in 0..32 { y[j] += x * row[j]; } }
            let mut s = [0f32; 8];
            for k in 0..4 { for j in 0..8 { s[j] += y[k * 8 + j] * p[k * 8 + j]; } }
            let v = s.iter().sum::<f32>() + a.0[32] as f32 * (1.0 / ST) + self.linb;
            return (v * 100.0).round() as i32;
        }
        const D: usize = 2 * CK;
        let (mut r, mut i) = ([0f32; D], [0f32; D]);
        for j in 0..CK { r[j] = a.0[j] as f32 * (1.0 / SZ); i[j] = a.0[j + CK] as f32 * (1.0 / SZ); }
        for j in 0..CK { r[j + CK] = r[j]; i[j + CK] = i[j]; }
        let mut f = [0f32; CI + 16];
        for j in 0..CK { f[j] = r[j] * r[j] + i[j] * i[j]; }
        let half = CK * (CK - 1) / 2;
        for s in 1..=CK / 2 {
            let at = CK + (s - 1) * CK;
            let (mut x, mut y) = ([0f32; CK], [0f32; CK]);
            for j in 0..CK { x[j] = r[j] * r[j + s] + i[j] * i[j + s]; y[j] = i[j] * r[j + s] - r[j] * i[j + s]; }
            let n = if s == CK / 2 { CK / 2 } else { CK };
            f[at..at + n].copy_from_slice(&x[..n]);
            f[at + half..at + half + n].copy_from_slice(&y[..n]);
        }
        f[CK * CK..CK * CK + CK].copy_from_slice(&r[..CK]);
        f[CK * CK + CK..CI].copy_from_slice(&i[..CK]);
        let mut v = a.0[32] as f32 * (1.0 / ST) + self.linb;
        for j in 0..CK * CK { v += self.lin[j] * f[j]; }
        let mut q = [0i16; CI];
        for j in 0..CI { q[j] = (f[j] * 512.0) as i32 as i16; }
        let mut h = [0i32; 32];
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            use std::arch::x86_64::*;
            let mut t = [_mm256_setzero_si256(); 4];
            for (k, w) in self.w.iter().enumerate() {
                let x = _mm256_set1_epi32((q.as_ptr().add(k * 2) as *const i32).read_unaligned());
                for u in 0..4 { t[u] = _mm256_add_epi32(t[u], _mm256_madd_epi16(x, _mm256_load_si256(w.0.as_ptr().add(u * 16) as *const __m256i))); }
            }
            for u in 0..4 { _mm256_storeu_si256(h.as_mut_ptr().add(u * 8) as *mut __m256i, t[u]); }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        for (k, w) in self.w.iter().enumerate() { for u in 0..32 { h[u] += q[k * 2] as i32 * w.0[u * 2] as i32 + q[k * 2 + 1] as i32 * w.0[u * 2 + 1] as i32; } }
        let mut o = self.b2;
        for u in 0..32 {
            let x = (h[u] as f32 * (1.0 / 1_048_576.0) + self.b[u]).clamp(0.0, 1.0);
            if x == 0.0 { continue; }
            let w = &self.w2[u];
            for k in 0..32 { o[k] += x * w[k]; }
        }
        let mut z = self.b3;
        for k in 0..32 { z += o[k].clamp(0.0, 1.0) * self.w3[k]; }
        ((v + z * 4.0) * 100.0).round() as i32
    }
}
