//! HALO, the lean law: a piece asks its neighbours once (micro step), its energy no longer asks them again. All kinds of pieces are read in the same way, so the energy needs only two sums
//! for each player: of the vectors and of their squares. Nobody has to look at a piece four times, and nothing is taken back: every ply has its own page.
//!  Ply    who stands where, which lines are open, the sums, and for each piece which copy of its state counts at this ply
//!  hp, yp the states (what the neighbours add: 16 whole numbers, 2048 = 1; after the micro step: 16 numbers), 64 places for each ply
//! The numbers come from the same files as for halo2.rs, which also does the checks and the odd boards (more than 16 pieces for one player).
use crate::board::*;
use crate::halo::{half, v::*, Mat, P16, ZERO};
use crate::halo2::{total, Halo2};
use crate::thr::{next_two, pawn_to, steps, Lines, WALLS};

const N: usize = 64;                      // nobody
const NO: u16 = u16::MAX;                 // not on the board
const PLIES: usize = 160;
const POOL: usize = 16384;
const S: f32 = 2048.0;

/// sixteen whole numbers in one line of the memory (a sum that lies across two lines costs many times as much)
#[repr(align(64))]
#[derive(Clone, Copy)]
struct I32([i32; 16]);
const I0: I32 = I32([0; 16]);
#[repr(align(32))]
#[derive(Clone, Copy)]
pub struct H(pub [i16; 16]);
const H0: H = H([0; 16]);
static NIL: H = H0;
#[inline(always)]
fn plus(a: &mut H, b: &H) { for k in 0..16 { a.0[k] = a.0[k].wrapping_add(b.0[k]); } }
#[inline(always)]
fn less(a: &mut H, b: &H) { for k in 0..16 { a.0[k] = a.0[k].wrapping_sub(b.0[k]); } }
/// o + relu(b) - relu(a). (Written out by hand: the compiler makes sixteen guesses out of the plain loop, which costs more than everything else here)
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw"))]
#[inline(always)]
fn trade(o: &mut I32, a: &H, b: &H) { unsafe {
    use std::arch::x86_64::*;
    let z = _mm256_setzero_si256();
    let d = _mm256_sub_epi16(_mm256_max_epi16(_mm256_load_si256(b.0.as_ptr() as *const __m256i), z), _mm256_max_epi16(_mm256_load_si256(a.0.as_ptr() as *const __m256i), z));
    _mm512_store_si512(o.0.as_mut_ptr() as *mut __m512i, _mm512_add_epi32(_mm512_load_si512(o.0.as_ptr() as *const __m512i), _mm512_cvtepi16_epi32(d)));
} }
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(all(target_feature = "avx512f", target_feature = "avx512bw"))))]
#[inline(always)]
fn trade(o: &mut I32, a: &H, b: &H) { unsafe {
    use std::arch::x86_64::*;
    let z = _mm256_setzero_si256();
    let d = _mm256_sub_epi16(_mm256_max_epi16(_mm256_load_si256(b.0.as_ptr() as *const __m256i), z), _mm256_max_epi16(_mm256_load_si256(a.0.as_ptr() as *const __m256i), z));
    let p = o.0.as_mut_ptr() as *mut __m256i;
    _mm256_store_si256(p, _mm256_add_epi32(_mm256_load_si256(p), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(d))));
    _mm256_store_si256(p.add(1), _mm256_add_epi32(_mm256_load_si256(p.add(1)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(d))));
} }
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline(always)]
fn trade(o: &mut I32, a: &H, b: &H) {
    let mut d = [0i16; 16];
    for k in 0..16 { d[k] = i16::max(b.0[k], 0) - i16::max(a.0[k], 0); }
    for k in 0..16 { o.0[k] += d[k] as i32; }
}
/// x if c, otherwise nothing (no guessing for the processor)
#[inline(always)]
fn when(c: bool, x: &H) -> &H { if c { x } else { &NIL } }
/// what a piece adds to those it reaches (out) and to those who reach it (inn): for the owner of the giver counted from the owner of the receiver
#[repr(align(64))]
#[derive(Clone, Copy)]
struct Laws { out: [H; 4], inn: [H; 4] }
/// how the energy is read, for one phase; the four chairs counted from the observer
struct Rd { l: [P16; 4], q: [P16; 4], qg: P16, lg: P16, lp: P16, o: f32, r0: [P16; 4], r1: [P16; 4], g1: [P16; 4], g2: [P16; 4], b: [f32; 4] }
pub struct Lean { laws: Vec<Laws>, base: Vec<H>, psi: Vec<P16>, tb: Vec<P16>, b: Mat, tn: [[[P16; 2]; 4]; 3], ku: Mat, w: Mat, kg: Mat, bg: Mat, qp: Mat, cg: P16, g0: P16, rd: [Rd; 3], own: Vec<u8>,
    /// short: no sum of squares in the energy, so the state of a single piece is never needed (only of the kings); inn: a piece also knows whom it reaches itself
    pub short: bool, pub inn: bool }
impl Lean {
    /// None: this law is not lean
    pub fn from(h: &Halo2) -> Option<Lean> {
        let nil = |p: &P16| p.0.iter().all(|x| *x == 0.0);
        let tn = h.tn.as_ref()?;
        if !h.ci.is_empty() || !(h.rd.len() == 1 || h.rd.len() == 3) { return None; }
        for r in &h.rd {
            let two = r.two.as_ref()?;
            for k in 0..4 {
                if r.read[k][1..].iter().any(|p| !nil(p)) || two.r[k][2..].iter().any(|p| !nil(p)) { return None; }
                for t in 1..6 { if (0..16).any(|c| (r.l[k * 6 + t].0[c] - r.l[k * 6].0[c]).abs() > 1e-5) { return None; } }
            }
        }
        // the sums are kept in 16 bits: the bigger the numbers of a law, the coarser the steps. (24 Dec: with 2048 steps for everybody the sums of HALO 5.4 went over the edge on 1 % of the boards, up to 15 pawns wrong)
        let most = h.ten.iter().flat_map(|t| t.0[1..].iter().flat_map(|p| p.0.iter())).fold(0.0f32, |a, x| a.max(x.abs()));
        let steps = S / 2f32.powi((most / 4.0).log2().ceil().max(0.0) as i32);
        let whole = |p: &P16| -> H { H(std::array::from_fn(|c| (p.0[c] * steps).round().clamp(-30000.0, 30000.0) as i16)) };
        let mut b = h.b;
        for r in b.iter_mut() { for x in r.0.iter_mut() { *x /= steps; } }
        let short = h.rd.iter().all(|r| (0..4).all(|k| nil(&r.read[k][0])));
        let inn = h.ten.iter().any(|t| (0..4).any(|r| !nil(&t.0[6 + r])));
        let env = |k: &str| std::env::var(k).is_ok();       // (for comparisons: the long way for a short law)
        let (short, inn) = (short && !env("HALO_LONG"), inn || env("HALO_INN"));
        let rd = |i: usize| -> Rd { let r = &h.rd[i % h.rd.len()]; let t = r.two.as_ref().unwrap(); Rd { l: std::array::from_fn(|k| r.l[k * 6]), q: std::array::from_fn(|k| r.read[k][0]), qg: r.qg, lg: r.lg, lp: r.lp, o: r.o, r0: std::array::from_fn(|k| t.r[k][0]), r1: std::array::from_fn(|k| t.r[k][1]), g1: t.g1, g2: t.g2, b: t.b } };
        Some(Lean {
            laws: h.ten.iter().map(|t| Laws { out: std::array::from_fn(|r| whole(&t.0[2 + r])), inn: std::array::from_fn(|r| whole(&t.0[6 + r])) }).collect(),
            base: h.ten.iter().map(|t| whole(&t.0[1])).collect(), psi: h.ten.iter().map(|t| t.0[0]).collect(),
            tb: (0..3840).map(|i| P16(std::array::from_fn(|c| if c < 12 { h.rd[(c / 4) % h.rd.len()].tb4[i][c % 4] } else { 0.0 }))).collect(),
            b, tn: **tn, ku: h.ku8[0], w: h.w8[0], kg: h.kg[0], bg: h.bg, qp: h.qp, cg: h.cg, g0: h.g0, rd: [rd(0), rd(1), rd(2)], own: h.own.clone(), short, inn,
        })
    }
}

type Set = [u64; 4];
/// from every square: where a knight or a king can go; where a pawn of each owner hits, and from where he would hit this square
#[repr(align(64))]
struct Sets { kn: Set, ki: Set, pf: [Set; 4], pa: [Set; 4] }
fn sets() -> &'static [Sets; NUM_SQUARES] {
    static T: std::sync::OnceLock<Box<[Sets; NUM_SQUARES]>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let (tg, pt) = (steps(), pawn_to());
        let set = |q: &[u8]| -> Set { let mut m = [0u64; 4]; for &x in q { if x != 255 { m[x as usize >> 6] |= 1 << (x & 63); } } m };
        let v: Vec<Sets> = (0..NUM_SQUARES).map(|s| Sets { kn: set(&tg[0][s]), ki: set(&tg[1][s]), pa: std::array::from_fn(|o| set(&pt[o * NUM_SQUARES + s])), pf: std::array::from_fn(|o| { let mut m = [0u64; 4]; for f in 0..NUM_SQUARES { if pt[o * NUM_SQUARES + f].contains(&(s as u8)) { m[f >> 6] |= 1 << (f & 63); } } m }) }).collect();
        v.into_boxed_slice().try_into().ok().unwrap()
    })
}

/// one page. Piece i belongs to player i / 16
#[repr(align(64))]
#[derive(Clone)]
struct Ply { s1: [P16; 4], s2: [P16; 4], tt: P16, ver: [u16; N + 32], code: [u16; N + 32], slot: [u8; 256], l: Lines, kn: Set, kg: Set, pw: [Set; 4], al: Set, king: [u8; 4], of: u8,
    /// (short law) the sums before the micro step: of psi, and of relu(h) in whole numbers; the states of the four kings
    ps: [P16; 4], hs: [I32; 4], ky: [P16; 4] }
#[derive(Clone, Copy, Default)]
struct Rec { hash: u64, serial: u64, parent: u64, link: bool, ready: bool, pass: bool, base: bool, f: u8, t: u8, nt: u8, ep: u8, rf: u8, rt: u8, at: u8, known: bool, e: f32, s: f32, l: f32 }
/// his doubt: ln(expected miss of the glance / the usual miss) = c[phase] + sum over the four players (S . a + S^2 . b + king . k) + d min(|score|, 10 pawns)
pub struct Doubt { pub a: [P16; 4], pub b: [P16; 4], pub k: [P16; 4], pub c: [f32; 3], pub d: f32 }
#[inline(always)]
fn unsure(d: &Doubt, p: &Ply, yp: &[P16; POOL], v: usize, e: f32) -> f32 {
    let mut q = zero();
    for k in 0..4 { let o = (v + k) & 3; let i = p.king[o] as usize; q = fma(ld(&p.s1[o]), ld(&d.a[k]), fma(ld(&p.s2[o]), ld(&d.b[k]), q)); if i < N { q = fma(ld(&yp[p.ver[i] as usize & (POOL - 1)]), ld(&d.k[k]), q); } }
    d.c[if p.of >= 24 { 0 } else if p.of >= 14 { 1 } else { 2usize }] + sum(q) + d.d * (e.abs() * 0.01).min(10.0)
}
/// The memory of feelings (HALO 7): a small net on top of the law. In: 192 numbers that he has anyway (the sums S and S^2 of the four players, counted from the mover, the states of the four kings) + the law's score, its size, two for the phase. H typical feelings: how much does this board feel like it? Out: up to 4 numbers. Number 0: what usually comes out differently from the law's score there, in pawns
pub struct Memo { pub h: usize, pub w: Vec<P16>, pub b: Vec<P16>, pub u: Vec<P16>, pub a: Vec<P16>, pub c: Vec<f32>,
    /// doors: the second half of the feelings opens and closes the first half (one number for each pair, only for output 0; empty: no doors)
    pub g: Vec<P16> }
pub const FEEL: usize = 13;                 // blocks of 16 inputs
#[inline(always)]
fn feelings(p: &Ply, yp: &[P16; POOL], v: usize, e: f32) -> [P16; FEEL] {
    let mut x = [ZERO; FEEL];
    for k in 0..4 { let o = (v + k) & 3; let i = p.king[o] as usize; x[k] = p.s1[o]; x[4 + k] = p.s2[o]; if i < N { x[8 + k] = yp[p.ver[i] as usize & (POOL - 1)]; } }
    let q = &mut x[12].0; q[0] = (e * 0.01).clamp(-15.0, 15.0); q[1] = q[0].abs(); q[2] = (p.of < 24 && p.of >= 14) as u8 as f32; q[3] = (p.of < 14) as u8 as f32;
    x
}
#[inline(always)]
fn recall<const B: usize>(m: &Memo, x: &[P16; FEEL]) -> [f32; 4] {
    let (mut s, mut t) = ([zero(); B], [zero(); B]);
    for k in 0..B { s[k] = ld(&m.b[k]); }
    debug_assert!(m.w.len() == FEEL * 16 * B);
    let w = m.w.as_ptr();
    for i in 0..(FEEL - 1) * 8 + 2 { let (j, q) = (2 * i, unsafe { *(x.as_ptr() as *const f32).add(2 * i) }); let r = unsafe { *(x.as_ptr() as *const f32).add(2 * i + 1) }; let (q, r) = (all(q), all(r)); for k in 0..B { unsafe { s[k] = fma(q, ld(&*w.add(j * B + k)), s[k]); t[k] = fma(r, ld(&*w.add((j + 1) * B + k)), t[k]); } } }
    for k in 0..B { s[k] = relu(add(s[k], t[k])); }
    let mut door = 0.0f32;
    if !m.g.is_empty() { let mut q = zero(); for k in 0..B / 2 { q = fma(mul(s[k], low(s[k + B / 2], all(2.0))), ld(&m.g[k]), q); } door = sum(q); }
    let mut out = [0.0f32; 4];
    for (o, r) in out.iter_mut().enumerate().take(m.c.len()) { let mut q = zero(); for k in 0..B { q = fma(s[k], ld(&m.u[o * B + k]), q); } for k in 0..FEEL { q = fma(ld(&x[k]), ld(&m.a[o * FEEL + k]), q); } *r = m.c[o] + sum(q); }
    out[0] += door;
    out
}
#[inline(never)]
fn remember(m: &Memo, x: &[P16; FEEL]) -> [f32; 4] { match m.h { 16 => recall::<1>(m, x), 32 => recall::<2>(m, x), 64 => recall::<4>(m, x), 128 => recall::<8>(m, x), _ => [0.0; 4] } }
/// The feeling net (HALO 7, Alexis: "let it make its own rules, start from the law, every connection adds a layer"): the second layer of the law.
/// Every piece of player o on a square brings a row of 64 whole numbers (FS = 1). The first 52 add up to z, the state of the whole board; the energy is the sum of la z^2: a square of a sum is a sum over all pairs,
/// so every piece feels every other piece, wherever it stands. The four sides look the same when the board is turned, so one z is enough for all four observers: seen by the enemies the energy only changes its sign.
/// The last 12 are single numbers for the piece (phase * 4 + observer). score = al law + be + single numbers + energy
/// f2, la2: HALO 8, 64 more squares of the same energy (HALO 7 played with the 52 strongest only); empty: off
pub struct Feel { pub al: [f32; 3], pub be: [f32; 3], pub f: Vec<Row>, pub la: [P16; 4], pub f2: Vec<Row>, pub la2: [P16; 4] }
pub const FS: f32 = 512.0;
pub const SQUARES: usize = 52;
#[repr(align(64))]
#[derive(Clone, Copy)]
pub struct Row(pub [i16; 64]);
const ROW0: Row = Row([0; 64]);
/// a piece of player o changes: code a goes, code b comes (960: nobody)
#[inline(always)]
fn feel_change(z: &mut Row, w: &Feel, o: usize, a: usize, b: usize) { let r = (o & 3) * 961; let (x, y) = (&w.f[r + a.min(960)].0, &w.f[r + b.min(960)].0); for k in 0..64 { z.0[k] = z.0[k].wrapping_add(y[k]).wrapping_sub(x[k]); } }
#[inline(always)]
fn feel_change2(z: &mut Row, w: &Feel, o: usize, a: usize, b: usize) { let r = (o & 3) * 961; let (x, y) = (&w.f2[r + a.min(960)].0, &w.f2[r + b.min(960)].0); for k in 0..64 { z.0[k] = z.0[k].wrapping_add(y[k]).wrapping_sub(x[k]); } }
/// the energy of the 64 more squares, pawns, the view of observer v
#[inline(always)]
fn more(w: &Feel, z: &Row, v: usize) -> f32 {
    let mut x = [ZERO; 4]; for r in 0..4 { for k in 0..16 { x[r].0[k] = z.0[r * 16 + k] as f32; } }
    let mut u = zero(); for r in 0..4 { let q = ld(&x[r]); u = fma(mul(q, q), ld(&w.la2[r]), u); }
    let u = sum(u) * (1.0 / (FS * FS)); if v & 1 == 0 { u } else { -u }
}
/// score (pawns) of both layers for observer v: e the law's score
#[inline(always)]
fn second(w: &Feel, p: &Ply, z: &Row, v: usize, e: f32) -> f32 {
    let ph = if p.of >= 24 { 0 } else if p.of >= 14 { 1 } else { 2usize };
    let mut x = [ZERO; 4]; for r in 0..4 { for k in 0..16 { x[r].0[k] = z.0[r * 16 + k] as f32; } }
    let mut u = zero(); for r in 0..4 { let q = ld(&x[r]); u = fma(mul(q, q), ld(&w.la[r]), u); }
    let u = sum(u) * (1.0 / (FS * FS));
    w.al[ph] * e + w.be[ph] + z.0[SQUARES + ph * 4 + v] as f32 * (1.0 / FS) + if v & 1 == 0 { u } else { -u }
}
pub struct LeanInc {
    /// the second layer, if he has one
    pub fe: Option<std::sync::Arc<Feel>>, zs: Vec<Row>, z2: Vec<Row>,
    /// the memory of feelings, if he has one
    pub me: Option<std::sync::Arc<Memo>>,
    /// the doubt, if he has learned to say it
    pub dt: Option<Box<Doubt>>,
     rec: Vec<Rec>, ply: Vec<Ply>, hp: Box<[H; POOL]>, yp: Box<[P16; POOL]>, next: u64, pub check: bool, pub stat: [u64; 6], pub miss: f32,
    /// for lessons: about one of `every` boards he is asked about is written down (squares as in Board::sq, then who is to move)
    pub every: u32, left: u32, seed: u32, pub book: Vec<u8> }

/// entry i of a list for the pieces 0..=64 (64: nobody)
#[inline(always)]
fn get(a: &[u16; N + 32], i: usize) -> u16 { debug_assert!(i <= N); unsafe { *a.get_unchecked(i) } }
#[inline(always)]
fn kind(c: u16) -> u8 { ((c as u32 * 52429) >> 23) as u8 }
#[inline(always)]
fn flip(l: &mut Lines, s: usize) { let (r, c) = (s / 14, s % 14); l.row[r] ^= 1 << c; l.col[c] ^= 1 << r; l.up[r + 13 - c] ^= 1 << c; l.dn[r + c] ^= 1 << c; }
#[inline(always)]
fn rel(i: usize, j: usize) -> usize { (i >> 4).wrapping_sub(j >> 4) & 3 }
impl Ply {
    fn empty() -> Ply { Ply { s1: [ZERO; 4], s2: [ZERO; 4], tt: ZERO, ver: [POOL as u16 - 1; N + 32], code: [0; N + 32], slot: [N as u8; 256], l: WALLS, kn: [0; 4], kg: [0; 4], pw: [[0; 4]; 4], al: [0; 4], king: [N as u8; 4], of: 0, ps: [ZERO; 4], hs: [I0; 4], ky: [ZERO; 4] } }
    /// a piece of kind t comes to (or leaves) square s
    #[inline(always)]
    fn mark(&mut self, i: usize, t: u8, s: usize) { let (w, b) = (s >> 6 & 3, 1u64 << (s & 63)); self.al[w] ^= b; match t { 0 => self.pw[i >> 4 & 3][w] ^= b, 1 => self.kn[w] ^= b, 5 => self.kg[w] ^= b, _ => {} } }
    /// from the board; false: more than 16 pieces for one player
    fn read(&mut self, own: &[u8], b: &Board) -> bool {
        *self = Ply::empty();
        for c in self.code.iter_mut().take(N) { *c = NO; }
        for o in 0..4usize {
            let mut n = o * 16;
            for w in 0..4usize { let mut x = b.occ[o][w]; while x != 0 {
                let s = w * 64 + x.trailing_zeros() as usize; x &= x - 1;
                if n >= o * 16 + 16 { return false; }
                let t = b.sq[s * 2] as u8 - 1;
                self.code[n] = t as u16 * 160 + own[o * NUM_SQUARES + s] as u16; self.slot[s] = n as u8;
                if t == 5 { self.king[o] = n as u8; }
                self.of += (t.wrapping_sub(1) < 4) as u8;
                self.mark(n, t, s); flip(&mut self.l, s);
                n += 1;
            } }
        }
        true
    }
}
/// the page that is being written: the copies of this ply start at `top`
struct Cx<'a> { w: &'a Lean, p: &'a mut Ply, hp: &'a mut [H; POOL], top: usize, dirty: u64 }
/// the next pieces on line K through square s (r, c), on both sides
#[inline(always)]
fn pair<const K: usize>(p: &Ply, r: usize, c: usize) -> (usize, usize) {
    let (ri, ci) = (r as i32, c as i32);
    let ((x, y), a, b) = match K { 0 => (next_two(p.l.row[r], c), ri * 14, 1), 1 => (next_two(p.l.col[c], r), ci, 14), 2 => (next_two(p.l.up[r + 13 - c], c), (ri - ci) * 14, 15), _ => (next_two(p.l.dn[r + c], c), (ri + ci) * 14, -13) };
    let at = |x: i32| p.slot[(if x < 0 { 255 } else { a + b * x }) as usize & 255] as usize;
    (at(x), at(y))
}
/// on which lines does a piece of kind t slide (bits 0, 1: row and column, 2, 3: diagonals)
#[inline(always)]
fn slides(t: u8) -> u32 { 0x000F_3C00u32 >> (t as u32 & 7) * 4 & 15 }
/// piece j changes (if `any`): the first time its state is copied to this ply (no guessing for the processor)
macro_rules! change { ($x:ident, $j:expr, $any:expr, $v:ident, $body:block) => {{
    let (j, any) = ($j, $any);
    let n = get(&$x.p.ver, j) as usize;
    let on = $x.dirty >> (j & 63) & 1 != 0;
    let t = if on { n } else { $x.top };
    let mut $v = $x.hp[n & (POOL - 1)];
    $body
    $x.hp[t & (POOL - 1)] = $v;
    debug_assert!(j <= N);
    unsafe { *$x.p.ver.get_unchecked_mut(j) = if any { t } else { n } as u16; }
    $x.top += (any & !on) as usize;
    $x.dirty |= (any as u64) << (j & 63);
}} }
/// where a piece of kind t (no slider) of player o reaches from s
#[inline(always)]
fn hop(g: &Sets, t: u8, o: usize) -> Set { match t { 0 => g.pa[o & 3], 1 => g.kn, 5 => g.ki, _ => [0; 4] } }
/// square s: everything that changes when `o` leaves it (OLD) and `n` comes (NEW), then the change of the board itself. What changes for o and n themselves: nothing is done for o (his state starts anew or he is gone), for n it is added up in acc
#[inline(always)]
fn visit<const OLD: bool, const NEW: bool, const INN: bool>(x: &mut Cx, s: usize, o: usize, n: usize, co: usize, cn: usize, acc: &mut H) {
    let (r, c) = (s / 14, s % 14);
    let w = x.w;
    let (to, tn) = (kind(co as u16), kind(cn as u16));
    let (lo, ln) = (&w.laws[co.min(959)], &w.laws[cn.min(959)]);
    let (oo, on) = (o >> 4, n >> 4);
    let ends = [pair::<0>(x.p, r, c), pair::<1>(x.p, r, c), pair::<2>(x.p, r, c), pair::<3>(x.p, r, c)];
    let (mut sa, mut sz) = (0u32, 0u32);
    for k in 0..4 { sa |= slides(kind(get(&x.p.code, ends[k].0))) & 1 << k; sz |= slides(kind(get(&x.p.code, ends[k].1))) & 1 << k; }
    let (so, sn) = (if OLD { slides(to) } else { 0 }, if NEW { slides(tn) } else { 0 });
    // (when the square was empty or becomes empty, the two on a line look through it at each other)
    let far = OLD != NEW;
    let mut act = sa | sz | so | sn;
    while act != 0 {
        let k = act.trailing_zeros() as usize & 3;
        act &= act - 1;
        let (a, z) = ends[k];
        let (ea, ez) = (a < N, z < N);
        let on_ = |m: u32| m >> k & 1 != 0;
        let (sa, sz, so, sn) = (on_(sa), on_(sz), OLD && on_(so), NEW && on_(sn));
        let (la, lz) = (&w.laws[(get(&x.p.code, a) as usize).min(959)], &w.laws[(get(&x.p.code, z) as usize).min(959)]);
        let (oa, oz) = (a >> 4, z >> 4);
        let rl = |i: usize, j: usize| i.wrapping_sub(j) & 3;
        macro_rules! side { ($a:ident, $ea:ident, $sa:ident, $la:ident, $oa:ident, $ez:ident, $sz:ident, $lz:ident, $oz:ident) => {
            change!(x, $a, $ea & ((INN & $sa) | (far & $sz) | so | sn), v, {
                if OLD { let q = rl(oo, $oa); if INN { less(&mut v, when($sa, &lo.inn[q])); } less(&mut v, when(so, &lo.out[q])); }
                if NEW { let q = rl(on, $oa); if INN { plus(&mut v, when($sa, &ln.inn[q])); } plus(&mut v, when(sn, &ln.out[q])); }
                if far { let q = rl($oz, $oa); let (p, q) = (when(INN & $sa & $ez, &$lz.inn[q]), when($sz, &$lz.out[q])); if OLD { if INN { plus(&mut v, p); } plus(&mut v, q); } else { if INN { less(&mut v, p); } less(&mut v, q); } }
            });
            if NEW { let q = rl($oa, on); plus(acc, when($sa, &$la.out[q])); if INN { plus(acc, when(sn & $ea, &$la.inn[q])); } }
        } }
        side!(a, ea, sa, la, oa, ez, sz, lz, oz);
        side!(z, ez, sz, lz, oz, ea, sa, la, oa);
    }
    // knights, kings and pawns that reach s
    let g = &sets()[s];
    if NEW || INN {
    let q: Set = std::array::from_fn(|w| (g.kn[w] & x.p.kn[w]) | (g.ki[w] & x.p.kg[w]) | (g.pf[0][w] & x.p.pw[0][w]) | (g.pf[1][w] & x.p.pw[1][w]) | (g.pf[2][w] & x.p.pw[2][w]) | (g.pf[3][w] & x.p.pw[3][w]));
    for w_ in 0..4usize {
        let mut m = q[w_];
        while m != 0 {
            let k = x.p.slot[w_ * 64 + m.trailing_zeros() as usize & 255] as usize & 63; m &= m - 1;
            if INN { change!(x, k, true, v, { if OLD { less(&mut v, &lo.inn[rel(o, k)]); } if NEW { plus(&mut v, &ln.inn[rel(n, k)]); } }); }
            if NEW { plus(acc, &w.laws[(get(&x.p.code, k) as usize).min(959)].out[rel(k, n)]); }
        }
    } }
    if OLD && so == 0 { let h = hop(g, to, oo); for w_ in 0..4usize { let mut m = h[w_] & x.p.al[w_]; while m != 0 { let k = x.p.slot[w_ * 64 + m.trailing_zeros() as usize & 255] as usize & 63; m &= m - 1; change!(x, k, true, v, { less(&mut v, &lo.out[rel(o, k)]); }); } } }
    if NEW && sn == 0 { let h = hop(g, tn, on); for w_ in 0..4usize { let mut m = h[w_] & x.p.al[w_]; while m != 0 { let k = x.p.slot[w_ * 64 + m.trailing_zeros() as usize & 255] as usize & 63; m &= m - 1; change!(x, k, true, v, { plus(&mut v, &ln.out[rel(n, k)]); }); if INN { plus(acc, &w.laws[(get(&x.p.code, k) as usize).min(959)].inn[rel(k, n)]); } } } }
    if OLD { x.p.mark(o, to, s); }
    if NEW { x.p.mark(n, tn, s); }
    if OLD != NEW { flip(&mut x.p.l, s); }
    x.p.slot[s] = if NEW { n as u8 } else { N as u8 };
}
/// the same for the rare cases (castling, en passant): kept apart, so that the usual way stays short
#[inline(never)]
fn seldom<const OLD: bool, const NEW: bool, const INN: bool>(x: &mut Cx, s: usize, o: usize, n: usize, co: usize, cn: usize, acc: &mut H) { visit::<OLD, NEW, INN>(x, s, o, n, co, cn, acc) }
/// the micro step for the pieces in `who`: psi + B relu(h)
#[inline(always)]
fn micro(w: &Lean, p: &Ply, hp: &[H; POOL], yp: &mut [P16; POOL], who: &[u8]) {
    for g in who.chunks(8) {
        let n = g.len();
        let mut x = [ZERO; 8];
        let mut y = [zero(); 8];
        for a in 0..n { let j = g[a] as usize & 63; st(&mut x[a], half(&hp[p.ver[j] as usize & (POOL - 1)].0)); y[a] = ld(&w.psi[(p.code[j] as usize).min(959)]); }
        if n > 4 { let [mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7] = y; for k in 0..16 { let m = ld(&w.b[k]); a0 = fma(all(x[0].0[k]), m, a0); a1 = fma(all(x[1].0[k]), m, a1); a2 = fma(all(x[2].0[k]), m, a2); a3 = fma(all(x[3].0[k]), m, a3); a4 = fma(all(x[4].0[k]), m, a4); a5 = fma(all(x[5].0[k]), m, a5); a6 = fma(all(x[6].0[k]), m, a6); a7 = fma(all(x[7].0[k]), m, a7); } y = [a0, a1, a2, a3, a4, a5, a6, a7]; }
        else { let [mut a0, mut a1, mut a2, mut a3, ..] = y; let (mut b0, mut b1, mut b2, mut b3) = (zero(), zero(), zero(), zero()); for k in 0..8 { let (m, q) = (ld(&w.b[2 * k]), ld(&w.b[2 * k + 1])); a0 = fma(all(x[0].0[2 * k]), m, a0); b0 = fma(all(x[0].0[2 * k + 1]), q, b0); a1 = fma(all(x[1].0[2 * k]), m, a1); b1 = fma(all(x[1].0[2 * k + 1]), q, b1); a2 = fma(all(x[2].0[2 * k]), m, a2); b2 = fma(all(x[2].0[2 * k + 1]), q, b2); a3 = fma(all(x[3].0[2 * k]), m, a3); b3 = fma(all(x[3].0[2 * k + 1]), q, b3); } y[0] = add(a0, b0); y[1] = add(a1, b1); y[2] = add(a2, b2); y[3] = add(a3, b3); }
        for a in 0..n { st(&mut yp[p.ver[g[a] as usize & 63] as usize & (POOL - 1)], y[a]); }
    }
}
/// (short law) from the sums to the states: the four players and the four kings at once
#[inline(always)]
fn settle(w: &Lean, p: &mut Ply, hp: &[H; POOL]) {
    let mut x = [ZERO; 8];
    let mut y = [zero(); 8];
    for o in 0..4 {
        for k in 0..16 { x[o].0[k] = p.hs[o].0[k] as f32; }
        y[o] = ld(&p.ps[o]);
        let i = p.king[o] as usize;
        if i < N { let h = half(&hp[p.ver[i] as usize & (POOL - 1)].0); st(&mut x[4 + o], h); y[4 + o] = ld(&w.psi[(p.code[i] as usize).min(959)]); }
    }
    let [mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7] = y;
    for k in 0..16 { let m = ld(&w.b[k]); a0 = fma(all(x[0].0[k]), m, a0); a1 = fma(all(x[1].0[k]), m, a1); a2 = fma(all(x[2].0[k]), m, a2); a3 = fma(all(x[3].0[k]), m, a3); a4 = fma(all(x[4].0[k]), m, a4); a5 = fma(all(x[5].0[k]), m, a5); a6 = fma(all(x[6].0[k]), m, a6); a7 = fma(all(x[7].0[k]), m, a7); }
    let y = [a0, a1, a2, a3, a4, a5, a6, a7];
    for o in 0..4 { st(&mut p.s1[o], y[o]); st(&mut p.ky[o], y[4 + o]); }
}
/// both equations together (halo2::total), all four kings at once and without divisions: (L_enemies + s) / (L_own + 1 - s)
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[inline(always)]
fn both(v: f32, e: [f32; 4]) -> f32 { unsafe {
    use std::arch::x86_64::*;
    let r = _mm_loadu_ps(e.as_ptr());
    if _mm_movemask_ps(_mm_cmpgt_ps(r, _mm_set1_ps(9.0))) != 0 { return total(v, e); }
    let f = |x: f32| _mm256_set1_ps(x);
    let x = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(r), _mm_set_ss(-0.3 * v));
    let x = _mm256_max_ps(_mm256_min_ps(_mm256_mul_ps(x, f(1.442_695_1)), f(60.0)), f(-60.0));
    let n = _mm256_round_ps::<8>(x); let t = _mm256_sub_ps(x, n); let q = _mm256_mul_ps(t, t);
    let (a, b, c) = (_mm256_fmadd_ps(t, f(0.693_147_2), f(1.0)), _mm256_fmadd_ps(t, f(0.055_504_11), f(0.240_226_5)), _mm256_fmadd_ps(t, f(0.001_333_36), f(0.009_618_13)));
    let y = _mm256_fmadd_ps(q, _mm256_fmadd_ps(q, c, b), a);
    let y = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(y), _mm256_slli_epi32::<23>(_mm256_cvtps_epi32(n))));
    // [La, Lb, Lc, Ld] and q: above and below, times 1 + q
    let l = _mm256_castps256_ps128(y); let q = _mm256_extractf128_ps::<1>(y);
    let s = _mm_add_ps(l, _mm_movehl_ps(l, l));                                                              // [own, enemies, ..]
    let u = _mm_unpacklo_ps(q, _mm_set_ss(1.0));                                                             // [q, 1, ..]
    let g = _mm_fmadd_ps(s, _mm_add_ps(_mm_moveldup_ps(q), _mm_set1_ps(1.0)), u);                              // [below, above, ..]
    // their logarithms: x = 2^e (1 + z), z between -0.3 and 0.42
    let i = _mm_sub_epi32(_mm_castps_si128(g), _mm_set1_epi32(0x3f35_04f3)); let k = _mm_srai_epi32::<23>(i);
    let z = _mm_sub_ps(_mm_castsi128_ps(_mm_sub_epi32(_mm_castps_si128(g), _mm_slli_epi32::<23>(k))), _mm_set1_ps(1.0));
    let h = |x: f32| _mm_set1_ps(x);
    let z2 = _mm_mul_ps(z, z); let z4 = _mm_mul_ps(z2, z2);
    let (a, b, c, d) = (_mm_fmadd_ps(z, h(LN[1]), h(LN[0])), _mm_fmadd_ps(z, h(LN[3]), h(LN[2])), _mm_fmadd_ps(z, h(LN[5]), h(LN[4])), _mm_fmadd_ps(z, h(LN[7]), h(LN[6])));
    let p = _mm_fmadd_ps(z4, _mm_fmadd_ps(z2, d, c), _mm_fmadd_ps(z2, b, a));
    let y = _mm_fmadd_ps(z, p, _mm_mul_ps(_mm_cvtepi32_ps(k), h(0.693_147_2)));
    _mm_cvtss_f32(_mm_sub_ss(_mm_movehdup_ps(y), y)) * (1.0 / 0.3)
} }
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
#[inline(always)]
fn both(v: f32, e: [f32; 4]) -> f32 { total(v, e) }
/// ln(1 + z) / z between -0.293 and 0.4143 (smallest largest error)
#[allow(dead_code)]
const LN: [f32; 8] = [0.999999942, -0.500003638, 0.333351192, -0.249700332, 0.198983746, -0.172473392, 0.162359972, -0.101353099];
/// what observer v reads (pawns)
#[inline(always)]
fn read<const SHORT: bool>(w: &Lean, p: &Ply, yp: &[P16; POOL], v: usize) -> f32 {
    let ph = if p.of >= 24 { 0 } else if p.of >= 14 { 1 } else { 2usize };
    let rs = &w.rd[ph];
    let v = v & 3;
    let (mut a, mut b, mut c, mut e) = (zero(), zero(), zero(), zero());
    let mut x = [ZERO; 3];
    let mut ek = [zero(); 4];
    for k in 0..4 {
        let o = (v + k) & 3;
        let i = p.king[o] as usize;
        let (s, y) = (ld(&p.s1[o]), if SHORT { ld(&p.ky[o]) } else if i < N { ld(&yp[p.ver[i] as usize & (POOL - 1)]) } else { zero() });
        let (q, j) = (swap(s), swap(y));
        a = fma(s, ld(&w.tn[0][k][0]), fma(q, ld(&w.tn[0][k][1]), a)); b = fma(s, ld(&w.tn[1][k][0]), fma(q, ld(&w.tn[1][k][1]), b)); c = fma(y, ld(&w.tn[2][k][0]), fma(j, ld(&w.tn[2][k][1]), c));
        e = if SHORT { fma(s, ld(&rs.l[k]), e) } else { fma(s, ld(&rs.l[k]), fma(ld(&p.s2[o]), ld(&rs.q[k]), e)) };
        ek[k] = mul(y, fma(y, ld(&rs.r1[k]), ld(&rs.r0[k])));
    }
    st(&mut x[0], a); st(&mut x[1], b); st(&mut x[2], c);
    let (mut u0, mut u1, mut g0, mut g1, mut h0, mut h1) = (zero(), zero(), ld(&w.cg), zero(), zero(), zero());
    for c in 0..8 {
        u0 = fma(all(x[0].0[2 * c]), ld(&w.ku[2 * c]), u0); u1 = fma(all(x[0].0[2 * c + 1]), ld(&w.ku[2 * c + 1]), u1);
        g0 = fma(all(x[1].0[2 * c]), ld(&w.w[2 * c]), g0); g1 = fma(all(x[1].0[2 * c + 1]), ld(&w.w[2 * c + 1]), g1);
        h0 = fma(all(x[2].0[2 * c]), ld(&w.kg[2 * c]), h0); h1 = fma(all(x[2].0[2 * c + 1]), ld(&w.kg[2 * c + 1]), h1);
    }
    let (u, g) = (add(u0, u1), add(add(g0, g1), add(h0, h1)));
    let (mut z, mut hg) = (ZERO, ZERO);
    st(&mut z, u); st(&mut hg, relu(g));
    let (mut a0, mut a1, mut a2, mut a3, mut b0, mut b1, mut b2, mut b3) = (ld(&w.g0), zero(), zero(), zero(), ld(&rs.lp), zero(), zero(), zero());
    for c in 0..4 {
        a0 = fma(all(hg.0[4 * c]), ld(&w.bg[4 * c]), a0); a1 = fma(all(hg.0[4 * c + 1]), ld(&w.bg[4 * c + 1]), a1); a2 = fma(all(hg.0[4 * c + 2]), ld(&w.bg[4 * c + 2]), a2); a3 = fma(all(hg.0[4 * c + 3]), ld(&w.bg[4 * c + 3]), a3);
        b0 = fma(all(z.0[4 * c]), ld(&w.qp[4 * c]), b0); b1 = fma(all(z.0[4 * c + 1]), ld(&w.qp[4 * c + 1]), b1); b2 = fma(all(z.0[4 * c + 2]), ld(&w.qp[4 * c + 2]), b2); b3 = fma(all(z.0[4 * c + 3]), ld(&w.qp[4 * c + 3]), b3);
    }
    let (g, q) = (add(add(a0, a1), add(a2, a3)), add(add(b0, b1), add(b2, b3)));
    let e = rs.o + p.tt.0[ph * 4 + v] + sum(add(e, fma(u, q, mul(g, fma(g, ld(&rs.qg), ld(&rs.lg))))));
    let f = |k: usize| fma(g, fma(g, ld(&rs.g2[k]), ld(&rs.g1[k])), ek[k]);
    let r = sum4(f(0), f(1), f(2), f(3));
    let mut r: [f32; 4] = std::array::from_fn(|k| r[k] + rs.b[k]);
    if p.king.iter().any(|i| *i as usize >= N) { for k in 0..4 { if p.king[(v + k) & 3] as usize >= N { r[k] = -30.0; } } }
    both(e, r)
}

impl LeanInc {
    pub fn new() -> LeanInc { LeanInc { fe: None, zs: vec![ROW0; PLIES], z2: vec![ROW0; PLIES], me: None, dt: None, rec: vec![Rec::default(); PLIES], ply: vec![Ply::empty(); PLIES], hp: vec![H0; POOL].into_boxed_slice().try_into().ok().unwrap(), yp: vec![ZERO; POOL].into_boxed_slice().try_into().ok().unwrap(), next: 1, check: false, stat: [0; 6], miss: 0.0, every: 0, left: 1, seed: 0x2545_F491, book: Vec::new() } }
    /// for lessons: what he felt at his last glance at this ply (the inputs of the memory; number 192 is the law's own score)
    pub fn felt_all(&self, ply: usize, hash: u64, turn: i8) -> Option<[P16; FEEL]> { if ply >= PLIES { return None; } let r = &self.rec[ply]; if !r.known || r.hash != hash { return None; } Some(feelings(&self.ply[r.at as usize], &self.yp, turn as usize & 3, r.l)) }
    /// how unsure he was at his last glance at this ply (0: as usual)
    #[inline(always)] pub fn felt(&self, ply: usize) -> f32 { if self.dt.is_some() && ply < PLIES { self.rec[ply].s } else { 0.0 } }
    pub fn root(&mut self, w: &Lean, b: &Board) { self.base(w, b, 0); }
    #[inline(always)]
    pub fn push(&mut self, ply: usize, w: Option<&Lean>, b: &Board, u: &Undo) {
        let c = ply + 1;
        if c >= PLIES { return; }
        let (fi, ti, _, _, parent) = Board::undo_parts(u);
        if let (Some(f), Some(w)) = (&self.fe, w) { let (t, o) = (b.sq[ti * 2] as usize, b.sq[ti * 2 + 1] as usize & 3); let k = (t.max(1) - 1).min(5) * 160 + o * 961; for s in [fi, ti] { let r = &f.f[k + w.own[o * NUM_SQUARES + s] as usize]; crate::search::fetch_early(r); crate::search::fetch_early(&r.0[32]); if !f.f2.is_empty() { let r = &f.f2[k + w.own[o * NUM_SQUARES + s] as usize]; crate::search::fetch_early(r); crate::search::fetch_early(&r.0[32]); } } }
        self.next += 1;
        let up = &self.rec[ply]; let (hash, serial) = (up.hash, up.serial);
        let (rf, rt) = match Board::undo_castle(u) { Some((a, z)) => (a as u8, z as u8), None => (255, 255) };
        self.rec[c] = Rec { hash: b.hash, serial: self.next, parent: serial, link: hash == parent, ready: false, pass: false, base: false, f: fi as u8, t: ti as u8, nt: b.sq[ti * 2] as u8 - 1, ep: match Board::undo_ep(u) { Some((q, _)) => q as u8, None => 255 }, rf, rt, at: c as u8, known: false, e: 0.0, s: 0.0, l: 0.0 };
    }
    #[inline(always)]
    pub fn pass(&mut self, ply: usize, b: &Board) {
        let c = ply + 1;
        if c >= PLIES { return; }
        self.next += 1;
        let up = &self.rec[ply]; let (hash, serial) = (up.hash, up.serial);
        self.rec[c] = Rec { hash: b.hash, serial: self.next, parent: serial, link: hash == b.hash, pass: true, at: c as u8, ..Default::default() };
    }
    /// page q from the page before. false: this cannot be told as a change
    #[inline(always)]
    fn step<const SHORT: bool, const INN: bool>(&mut self, w: &Lean, q: usize) -> bool {
        let r = self.rec[q];
        let from = self.rec[q - 1].at as usize;
        if r.pass { self.rec[q].at = from as u8; self.rec[q].ready = true; return true; }
        let (mut ch, mut nch) = ([(0u8, 960u16, 960u16); 6], 0usize);          // (for the second layer: owner, old code, new code)
        let (lo, hi) = self.ply.split_at_mut(q);
        let (was, p) = (&lo[from], &mut hi[0]);
        p.ver = was.ver; p.code = was.code; p.slot = was.slot; p.l = was.l.clone(); p.kn = was.kn; p.kg = was.kg; p.pw = was.pw; p.al = was.al; p.king = was.king; p.of = was.of;
        let (mut hs, mut ps) = if SHORT { (was.hs, was.ps) } else { ([I0; 4], [ZERO; 4]) };
        let psi = |c: usize| ld(&w.psi[c.min(959)]);
        let (f, t) = (r.f as usize, r.t as usize);
        let i = p.slot[f] as usize;
        if i >= N { return false; }
        let mut x = Cx { w, p, hp: &mut self.hp, top: q * 64, dirty: 0 };
        let mut acc = H0;
        let mut tt = ld(&was.tt);
        let tb = |j: usize, c: usize| ld(&w.tb[((j >> 4) * 960 + c).min(3839)]);
        let mut gone = 0u64;
        macro_rules! dead { ($c:expr, $cc:expr) => {{ let (c, cc) = ($c, $cc); ch[nch % 6] = ((c >> 4 & 3) as u8, cc as u16, 960); nch += 1; let k = kind(cc as u16); if k == 5 { x.p.king[c >> 4 & 3] = N as u8; } x.p.of -= (k.wrapping_sub(1) < 4) as u8; x.p.code[c & 63] = NO; tt = sub(tt, tb(c, cc)); gone |= 1 << (c & 63); if SHORT { let q = &mut ps[c >> 4 & 3]; let v = sub(ld(q), psi(cc)); st(q, v); } }} }
        if r.ep != 255 { let c = x.p.slot[r.ep as usize] as usize; if c < N { let cc = x.p.code[c] as usize; seldom::<true, false, INN>(&mut x, r.ep as usize, c, N, cc, 0, &mut acc); dead!(c, cc); } }
        let co = x.p.code[i] as usize;
        let cn = r.nt as usize * 160 + w.own[(i >> 4) * NUM_SQUARES + t] as usize;
        visit::<true, false, INN>(&mut x, f, i, N, co, 0, &mut acc);
        x.p.of = x.p.of + (r.nt.wrapping_sub(1) < 4) as u8 - (kind(co as u16).wrapping_sub(1) < 4) as u8;
        x.p.code[i] = cn as u16;
        ch[nch % 6] = ((i >> 4 & 3) as u8, co as u16, cn as u16); nch += 1;
        tt = add(sub(tt, tb(i, co)), tb(i, cn));
        if SHORT { let q = &mut ps[i >> 4 & 3]; let v = add(sub(ld(q), psi(co)), psi(cn)); st(q, v); }
        acc = w.base[cn.min(959)];
        let c = x.p.slot[t] as usize;
        if c < N { let cc = x.p.code[c] as usize; visit::<true, true, INN>(&mut x, t, c, i, cc, cn, &mut acc); dead!(c, cc); } else { visit::<false, true, INN>(&mut x, t, N, i, 0, cn, &mut acc); }
        { let x = &mut x; change!(x, i, true, v, { v = acc; }); }
        if r.rf != 255 {
            let k = x.p.slot[r.rf as usize] as usize;
            if k < N {
                let (co, cn) = (x.p.code[k] as usize, 480 + w.own[(k >> 4) * NUM_SQUARES + r.rt as usize] as usize);
                seldom::<true, false, INN>(&mut x, r.rf as usize, k, N, co, 0, &mut acc);
                x.p.code[k] = cn as u16;
                ch[nch % 6] = ((k >> 4 & 3) as u8, co as u16, cn as u16); nch += 1;
                tt = add(sub(tt, tb(k, co)), tb(k, cn));
                if SHORT { let q = &mut ps[k >> 4 & 3]; let v = add(sub(ld(q), psi(co)), psi(cn)); st(q, v); }
                acc = w.base[cn.min(959)];
                seldom::<false, true, INN>(&mut x, r.rt as usize, N, k, 0, cn, &mut acc);
                { let x = &mut x; change!(x, k, true, v, { v = acc; }); }
            }
        }
        let mut d = x.dirty & !gone;
        if let Some(f) = &self.fe { let (lo, hi) = self.zs.split_at_mut(q); let z = &mut hi[0]; *z = lo[from]; for c in &ch[..nch.min(6)] { feel_change(z, f, c.0 as usize, c.1 as usize, c.2 as usize); }
            if !f.f2.is_empty() { let (lo, hi) = self.z2.split_at_mut(q); let z = &mut hi[0]; *z = lo[from]; for c in &ch[..nch.min(6)] { feel_change2(z, f, c.0 as usize, c.1 as usize, c.2 as usize); } } }
        if SHORT {
            // nobody's state is needed but the kings': the sums of relu(h) in whole numbers, then one micro step for the four players and the four kings together
            while gone != 0 { let j = gone.trailing_zeros() as usize & 63; gone &= gone - 1; trade(&mut hs[j >> 4], &self.hp[was.ver[j] as usize & (POOL - 1)], &NIL); }
            while d != 0 {
                let j = d.trailing_zeros() as usize & 63; d &= d - 1;
                trade(&mut hs[j >> 4], &self.hp[was.ver[j] as usize & (POOL - 1)], &self.hp[p.ver[j] as usize & (POOL - 1)]);
            }
            p.hs = hs; p.ps = ps; st(&mut p.tt, tt);
            settle(w, p, &self.hp);
            self.rec[q].ready = true;
            return true;
        }
        let (mut who, mut n) = ([0u8; 64], 0usize);
        while d != 0 { who[n & 63] = d.trailing_zeros() as u8; n += 1; d &= d - 1; }
        let who = &who[..n.min(64)];
        micro(w, p, &self.hp, &mut self.yp, who);
        st(&mut p.tt, tt);
        // the two sums for every player
        let (mut s1, mut s2): ([V; 4], [V; 4]) = (std::array::from_fn(|o| ld(&was.s1[o])), std::array::from_fn(|o| ld(&was.s2[o])));
        while gone != 0 { let j = gone.trailing_zeros() as usize & 63; gone &= gone - 1; let y = ld(&self.yp[was.ver[j] as usize & (POOL - 1)]); s1[j >> 4] = sub(s1[j >> 4], y); s2[j >> 4] = sub(s2[j >> 4], mul(y, y)); }
        for &j in who {
            let j = j as usize & 63;
            let (y, z) = (ld(&self.yp[p.ver[j] as usize & (POOL - 1)]), ld(&self.yp[was.ver[j] as usize & (POOL - 1)]));
            let e = sub(y, z);
            s1[j >> 4] = add(s1[j >> 4], e); s2[j >> 4] = fma(e, add(y, z), s2[j >> 4]);
        }
        for o in 0..4 { st(&mut p.s1[o], s1[o]); st(&mut p.s2[o], s2[o]); }
        self.rec[q].ready = true;
        true
    }
    #[cold]
    #[inline(never)]
    fn note(&mut self, b: &Board, turn: i8) {
        self.seed ^= self.seed << 13; self.seed ^= self.seed >> 17; self.seed ^= self.seed << 5;
        self.left = 1 + self.seed % (2 * self.every);
        self.book.extend(b.sq.iter().map(|x| *x as u8)); self.book.push(turn as u8 & 3);
    }
    /// a page from the board, nothing remembered
    fn base(&mut self, w: &Lean, b: &Board, q: usize) -> bool {
        self.next += 1;
        self.stat[1] += 1;
        let p = &mut self.ply[q];
        let ok = p.read(&w.own, b);
        self.rec[q] = Rec { hash: b.hash, serial: self.next, base: true, ready: ok, at: q as u8, ..Default::default() };
        if !ok { return false; }
        let (mut who, mut n) = ([0u8; 64], 0usize);
        let mut tt = zero();
        let hp = &mut self.hp;
        for j in 0..N { if p.code[j] != NO { p.ver[j] = (q * 64 + n) as u16; who[n] = j as u8; n += 1; let c = p.code[j] as usize; hp[q * 64 + n - 1] = w.base[c.min(959)]; tt = add(tt, ld(&w.tb[((j >> 4) * 960 + c).min(3839)])); } }
        st(&mut p.tt, tt);
        if let Some(f) = &self.fe { let mut z = ROW0; for &j in &who[..n] { feel_change(&mut z, f, j as usize >> 4, 960, p.code[j as usize] as usize); } self.zs[q] = z;
            if !f.f2.is_empty() { let mut z = ROW0; for &j in &who[..n] { feel_change2(&mut z, f, j as usize >> 4, 960, p.code[j as usize] as usize); } self.z2[q] = z; } }
        let (tg, pt) = (steps(), pawn_to());
        for s in 0..NUM_SQUARES {
            let i = p.slot[s] as usize;
            if i >= N { continue; }
            let li = &w.laws[p.code[i] as usize];
            let ty = kind(p.code[i]);
            let (r, c) = (s / 14, s % 14);
            let mut hit = |j: usize| { if j < N { plus(&mut hp[p.ver[j] as usize], &li.out[rel(i, j)]); plus(&mut hp[p.ver[i] as usize], &w.laws[p.code[j] as usize].inn[rel(j, i)]); } };
            match ty {
                0 => for &q in &pt[(i >> 4) * NUM_SQUARES + s] { hit(p.slot[q as usize] as usize); },
                1 | 5 => for &q in &tg[(ty == 5) as usize][s] { hit(p.slot[q as usize] as usize); },
                _ => {
                    if ty != 2 { let (a, z) = pair::<0>(p, r, c); hit(a); hit(z); let (a, z) = pair::<1>(p, r, c); hit(a); hit(z); }
                    if ty != 3 { let (a, z) = pair::<2>(p, r, c); hit(a); hit(z); let (a, z) = pair::<3>(p, r, c); hit(a); hit(z); }
                }
            }
        }
        if w.short {
            p.hs = [I0; 4]; p.ps = [ZERO; 4];
            for &j in &who[..n] { let o = j as usize >> 4; trade(&mut p.hs[o], &NIL, &self.hp[p.ver[j as usize] as usize & (POOL - 1)]); let v = add(ld(&p.ps[o]), ld(&w.psi[p.code[j as usize] as usize])); st(&mut p.ps[o], v); }
            settle(w, p, &self.hp);
            return true;
        }
        micro(w, p, &self.hp, &mut self.yp, &who[..n]);
        p.s1 = [ZERO; 4]; p.s2 = [ZERO; 4];
        for &j in &who[..n] { let (o, y) = (j as usize >> 4, ld(&self.yp[p.ver[j as usize] as usize])); let (a, b) = (add(ld(&p.s1[o]), y), fma(y, y, ld(&p.s2[o]))); st(&mut p.s1[o], a); st(&mut p.s2[o], b); }
        true
    }
    /// hundredths of a pawn, the mover's view; None: not possible here
    #[inline(never)]
    pub fn eval(&mut self, w: &Lean, h: &Halo2, b: &Board, turn: i8, ply: usize) -> Option<f32> {
        match (w.short, w.inn) { (true, false) => self.run::<true, false>(w, h, b, turn, ply), (true, true) => self.run::<true, true>(w, h, b, turn, ply), (false, false) => self.run::<false, false>(w, h, b, turn, ply), _ => self.run::<false, true>(w, h, b, turn, ply) }
    }
    #[inline(always)]
    fn run<const SHORT: bool, const INN: bool>(&mut self, w: &Lean, h: &Halo2, b: &Board, turn: i8, ply: usize) -> Option<f32> {
        if ply >= PLIES { return None; }
        let r = &self.rec[ply];
        if r.hash != b.hash || !(r.ready || r.link) { if !self.base(w, b, ply) { return None; } }
        if self.rec[ply].known { self.stat[2] += 1; return Some(self.rec[ply].e); }
        if !self.rec[ply].ready {
            // back to the last page that is written, then forward
            let mut k = ply;
            while !self.rec[k].ready && k > 0 && self.rec[k].link && self.rec[k - 1].serial == self.rec[k].parent { k -= 1; }
            let mut ok = self.rec[k].ready;
            if ok { for q in k + 1..=ply { self.stat[4] += 1; if !self.step::<SHORT, INN>(w, q) { ok = false; break; } } }
            if !ok && !self.base(w, b, ply) { return None; }
        }
        self.stat[0] += 1;
        let e = read::<SHORT>(w, &self.ply[self.rec[ply].at as usize], &self.yp, turn as usize & 3) * 100.0;
        if self.check { let f = crate::halo2::slow(h, b, turn); let d = (e - f).abs(); if d > self.miss { self.miss = d; } if d > 0.5 { self.stat[5] += 1; } }
        self.rec[ply].l = e;
        let e = if let Some(f) = &self.fe { let at = self.rec[ply].at as usize; 100.0 * (second(f, &self.ply[at], &self.zs[at], turn as usize & 3, e * 0.01) + if f.f2.is_empty() { 0.0 } else { more(f, &self.z2[at], turn as usize & 3) }) } else { e };
        let e = if let Some(m) = &self.me { let x = feelings(&self.ply[self.rec[ply].at as usize], &self.yp, turn as usize & 3, e); e + 100.0 * remember(m, &x)[0] } else { e };
        self.rec[ply].known = true; self.rec[ply].e = e;
        if let Some(d) = &self.dt { self.rec[ply].s = unsure(d, &self.ply[self.rec[ply].at as usize], &self.yp, turn as usize & 3, e); }
        if self.every > 0 { self.left -= 1; if self.left == 0 { self.note(b, turn); } }
        Some(e)
    }
}
