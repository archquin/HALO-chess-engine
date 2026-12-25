//! HALO 2: one world, four observers. The pieces and what they do to each other exist only once; who is to move only matters when the energy is read.
//! Every kind of piece has one vector for each square as its OWNER sees it (960 vectors for all four players). Energy by changes, as in halo_inc.rs:
//!  Pos    who stands where, which lines are open (one for every ply)
//!  Step   connections that a move removes or adds, pieces that change their vector
//!  World  sums, micro step and energy of every piece; the energies for all four observers side by side; a log to take changes back
//! Trained with work/halo/psi2.cpp; numbers from to_halo2.py.
use crate::board::*;
use crate::halo::{exp16, v::*, Mat, P16, ZERO};
use crate::thr::{next_two, pawn_to, steps, Lines, WALLS};

const N: usize = 64;                      // nobody
const NO: u16 = u16::MAX;                 // not on the board
pub const PLIES: usize = 160;
const ME: usize = 256;

/// for one kind of piece on one square (as its owner sees it), side by side: psi, c + C psi, psi x law for whom he reaches (4 relations), psi x law for who reaches him (4)
#[repr(align(64))]
#[derive(Clone, Copy)]
pub struct Ten(pub [P16; 10]);
/// how observer k places before the owner reads a piece: q, wr0, wi0, wr1, wi1, w3 (3)
#[derive(Clone)]
pub struct Halo2 { pub ten: Vec<Ten>, pub b: Mat, pub ku: [Mat; 4], pub w: [Mat; 4], pub kg: [Mat; 4], pub bg: Mat, pub qp: Mat, pub cg: P16, pub g0: P16, pub own: Vec<u8>,
    /// how the energy is read: one set for every phase (all officers: ice, water, gas), or only one
    pub rd: Vec<Reading>, pub ku8: [Mat; 4], pub w8: [Mat; 4],
    /// the field around the kings (empty: without): what a piece that aims at a square next to a king adds to him (4 relations), and how it is read
    pub ci: Vec<Mat>,
    /// one law for the four chairs, only turned (None: four laws): for attraction, plan and kings, chair 0..3: the real and the imaginary part of the turn
    pub tn: Option<Box<[[[P16; 2]; 4]; 3]>> }
#[derive(Clone)]
pub struct Reading { pub qg: P16, pub lg: P16, pub lp: P16, pub l: [P16; 24], pub read: [[P16; 8]; 4], pub tab: Vec<[f32; 960]>, pub o: f32, pub tb4: Vec<[f32; 4]>, pub rc: [[P16; 4]; 4], pub c3: [[P16; 3]; 4],
    /// the second equation, the singularity (None: without)
    pub two: Option<Box<Two>> }
/// how fast does a king fall (logarithm), read by observer k places before him: 16 rows (himself, neighbours, field), the plan, a constant
#[derive(Clone)]
pub struct Two { pub r: [[P16; 16]; 4], pub g1: [P16; 4], pub g2: [P16; 4], pub b: [f32; 4] }
#[inline(always)]
fn ln(x: f32) -> f32 { let b = x.to_bits() as i32 - 0x3f35_04f3; let e = b >> 23; let m = f32::from_bits((b - (e << 23) + 0x3f35_04f3) as u32); let t = (m - 1.0) / (m + 1.0); let q = t * t; e as f32 * 0.693_147_2 + 2.0 * t * (1.0 + q * (0.333_333_33 + q * (0.2 + q * (0.142_857_15 + q * 0.111_111_11)))) }
/// both equations together, in pawns: whoever's king falls first loses, if nobody falls the energy decides
#[inline(always)]
pub fn total(v: f32, e: [f32; 4]) -> f32 {
    let mut x = ZERO;
    for k in 0..4 { x.0[k] = if e[k] > 9.0 { 9.0 + ((e[k] - 9.0) / 3.0).tanh() * 3.0 } else { e[k] }; }
    x.0[4] = -0.3 * v;
    let y = exp16(ld(&x)); st(&mut x, y);
    // (L_enemies + s) / (L_own + 1 - s) with s = 1 / (1 + q), above and below times 1 + q
    let [a, b, c, d, q, ..] = x.0;
    ln(((b + d) * (1.0 + q) + 1.0) / ((a + c) * (1.0 + q) + q)) * (1.0 / 0.3)
}
impl Halo2 {
    /// the same numbers once more, arranged for the search: tables for the four observers side by side, the 1/8 of the sums already inside the laws
    pub fn arrange(&mut self) {
        for r in self.rd.iter_mut() { r.tb4 = (0..3840).map(|i| { let (o, t) = (i / 960, i % 960); [r.tab[o][t], r.tab[(o + 3) & 3][t], r.tab[(o + 2) & 3][t], r.tab[(o + 1) & 3][t]] }).collect(); }
        for k in 0..4 { for r in 0..16 { for c in 0..16 { self.ku8[k][r].0[c] = self.ku[k][r].0[c] * 0.125; self.w8[k][r].0[c] = self.w[k][r].0[c] * 0.125; } } }
    }
}

#[derive(Clone, Copy, Default)]
struct Edge { i: u8, j: u8, r: u8, plus: bool, ci: u16, cj: u16 }          // i reaches j; r: owner of i, counted from the owner of j; ci, cj: which vectors
#[derive(Clone)]
struct Step { n: usize, e: [Edge; ME], m: usize, v: [(u8, u16, u16); 4], cn: usize, c: [Aim; MA] }
/// piece i aims at n squares next to the king in place j (owner o); r: owner of i, counted from o; ci: which vector
#[derive(Clone, Copy, Default)]
struct Aim { i: u8, j: u8, o: u8, r: u8, n: i8, ci: u16 }
const MA: usize = 200;
#[derive(Clone)]
struct Pos { slot: [u8; 256], inx: [u16; N], sq: [u8; N], ty: [u8; N], ow: [u8; N], king: [u8; 4], of: u8, l: Lines,
    /// where knights, kings and the pawns of every owner stand, and everybody
    kn: Set, kg: Set, pw: [Set; 4], al: Set }
type Set = [u64; 4];
/// from every square: where a knight or a king can go; where a pawn of each owner hits, and from where he would hit this square
#[repr(align(64))]
struct Sets { kn: Set, ki: Set, pf: [Set; 4], pa: [Set; 4] }
fn sets() -> &'static Vec<Sets> {
    static T: std::sync::OnceLock<Vec<Sets>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let (tg, pt) = (steps(), pawn_to());
        let set = |q: &[u8]| -> Set { let mut m = [0u64; 4]; for &x in q { if x != 255 { m[x as usize >> 6] |= 1 << (x & 63); } } m };
        (0..NUM_SQUARES).map(|s| Sets { kn: set(&tg[0][s]), ki: set(&tg[1][s]), pa: std::array::from_fn(|o| set(&pt[o * NUM_SQUARES + s])), pf: std::array::from_fn(|o| { let mut m = [0u64; 4]; for f in 0..NUM_SQUARES { if pt[o * NUM_SQUARES + f].contains(&(s as u8)) { m[f >> 6] |= 1 << (f & 63); } } m }) }).collect()
    })
}
#[derive(Clone, Copy, Default)]
struct Rec { hash: u64, serial: u64, parent: u64, link: bool, ready: bool, pass: bool, base: bool, f: u8, t: u8, nt: u8, ep: u8, rf: u8, rt: u8,
    /// what the move took (0 nothing, 1-5 pawn..queen, 6 a pass) and what that is worth for Red and Yellow (score units); the energy here once it is known (hundredths of a pawn, the mover's view)
    cap: u8, gain: f32, known: bool, e: f32 }
#[derive(Clone, Copy)]
struct Stop { ply: usize, serial: u64, log: usize, sp: [P16; 4], se: [f32; 4], klog: usize, ph: u8, old: [u64; 4] }
#[repr(align(64))]
#[derive(Clone, Copy)]
struct Row { a: [P16; 4], e: [f32; 4], k: [f32; 4], j: u8 }
/// a king as he was: who aims at his field (sums of the four relations), what that adds to him, how many squares enemies aim at
#[repr(align(64))]
#[derive(Clone, Copy)]
struct KRow { z: [P16; 4], x: P16, att: i32, o: u8 }
struct World { z: [[P16; N]; 2], h: [P16; N], p: [P16; N], ev: [[f32; 4]; N], ek: [[f32; 4]; N], sp: [P16; 4], se: [f32; 4], zr: [[P16; 4]; 4], kx: [P16; 4], att: [i32; 4], ph: u8,
    /// pieces whose energy observer v has not read again since they changed (it is not in se[v])
    old: [u64; 4], path: Vec<Stop>, log: Vec<Row>, klog: Vec<KRow> }

pub struct Halo2Inc { rec: Vec<Rec>, pos: Vec<Pos>, step: Vec<Step>, wd: World, next: u64, pub check: bool, pub stat: [u64; 6], pub miss: f32 }

#[inline(always)]
fn officer(t: u8) -> u8 { (t.wrapping_sub(1) < 4) as u8 }
/// ice, water or gas (which set of reading numbers)
#[inline(always)]
fn phase(w: &Halo2, p: &Pos) -> u8 { if w.rd.len() < 3 { 0 } else if p.of >= 24 { 0 } else if p.of >= 14 { 1 } else { 2 } }
impl Pos {
    fn empty() -> Pos { Pos { slot: [N as u8; 256], inx: [0; N], sq: [255; N], ty: [0; N], ow: [0; N], king: [N as u8; 4], of: 0, l: WALLS, kn: [0; 4], kg: [0; 4], pw: [[0; 4]; 4], al: [0; 4] } }
    /// piece i comes to (or leaves) square s
    #[inline(always)]
    fn mark(&mut self, i: usize, s: usize) { let (w, b) = (s >> 6 & 3, 1u64 << (s & 63)); self.al[w] ^= b; match self.ty[i & 63] { 0 => self.pw[self.ow[i & 63] as usize & 3][w] ^= b, 1 => self.kn[w] ^= b, 5 => self.kg[w] ^= b, _ => {} } }
    #[inline(always)]
    fn code(&self, i: usize) -> u16 { self.inx[i & 63] }
    #[inline(always)]
    fn stand(&mut self, own: &[u8], i: usize, sq: usize, ty: u8) { let i = i & 63; self.sq[i] = sq as u8; self.ty[i] = ty; self.inx[i] = ty as u16 * 160 + own[(self.ow[i] as usize & 3) * NUM_SQUARES + sq] as u16; }
    /// from the board; false: too many pieces
    fn read(&mut self, own: &[u8], b: &Board) -> bool {
        *self = Pos::empty();
        let mut n = 0usize;
        for o in 0..4usize { for w in 0..4usize { let mut x = b.occ[o][w]; while x != 0 {
            let s = w * 64 + x.trailing_zeros() as usize; x &= x - 1;
            if n >= N { return false; }
            let t = b.sq[s * 2] as u8 - 1;
            self.ow[n] = o as u8; self.stand(own, n, s, t); self.slot[s] = n as u8;
            if t == 5 { self.king[o] = n as u8; }
            self.of += officer(t);
            self.mark(n, s);
            flip(&mut self.l, s, true);
            n += 1;
        } } }
        true
    }
}
#[inline(always)]
fn flip(l: &mut Lines, s: usize, on: bool) {
    let (r, c) = (s / 14, s % 14);
    if on { l.row[r] |= 1 << c; l.col[c] |= 1 << r; l.up[r + 13 - c] |= 1 << c; l.dn[r + c] |= 1 << c; }
    else { l.row[r] &= !(1 << c); l.col[c] &= !(1 << r); l.up[r + 13 - c] &= !(1 << c); l.dn[r + c] &= !(1 << c); }
}
/// for a king on ks and any square s. m: the squares next to the king that lie on the four lines through s (16 bits for each line: row, column, two diagonals); k: at how many of them a knight (bits 0-3), a king (4-7) or a pawn of owner 0..3 (8-15) on s aims
struct Near { m: Vec<[u64; NUM_SQUARES]>, k: Vec<[u16; NUM_SQUARES]> }
fn near() -> &'static Near {
    static T: std::sync::OnceLock<Near> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let (tg, pt) = (steps(), pawn_to());
        let mut t = Near { m: vec![[0; NUM_SQUARES]; NUM_SQUARES], k: vec![[0; NUM_SQUARES]; NUM_SQUARES] };
        for ks in 0..NUM_SQUARES {
            let ring: Vec<usize> = tg[1][ks].iter().filter(|q| **q != 255).map(|q| *q as usize).collect();
            for s in 0..NUM_SQUARES {
                let (r, c) = (s / 14, s % 14);
                let mut m = 0u64;
                for &q in &ring { let (a, b) = (q / 14, q % 14); if a == r { m |= 1 << b; } if b == c { m |= 1 << (16 + a); } if a + 13 - b == r + 13 - c { m |= 1 << (32 + b); } if a + b == r + c { m |= 1 << (48 + b); } }
                t.m[ks][s] = m;
                let n = |x: &[u8]| x.iter().filter(|q| **q != 255 && ring.contains(&(**q as usize))).count() as u16;
                let mut k = n(&tg[0][s]) | n(&tg[1][s]) << 4;
                for o in 0..4 { k |= n(&pt[o * NUM_SQUARES + s]) << (8 + 2 * o); }
                t.k[ks][s] = k;
            }
        }
        t
    })
}
#[inline(always)]
fn hops(k: u16, ty: u8, o: usize) -> i32 { (match ty { 0 => k >> (8 + 2 * (o & 3)) & 3, 1 => k & 15, 5 => k >> 4 & 15, _ => 0 }) as i32 }
/// a line with the next pieces x and y on both sides of place i: the squares seen downwards and upwards (the pieces' own squares count)
#[inline(always)]
fn seen((x, y): (i32, i32), i: usize) -> (u64, u64) { let (lo, hi) = (x.max(0) as u32, if y < 0 { 15 } else { y as u32 }); (((1u32 << i) - (1u32 << lo)) as u64, ((2u32 << hi) - (2u32 << i)) as u64) }
/// at how many squares next to a king on ks does piece i aim?
#[inline(always)]
fn aims(p: &Pos, g: &Near, i: usize, ks: usize) -> i32 {
    let (s, ty) = (p.sq[i & 63] as usize % NUM_SQUARES, p.ty[i & 63]);
    if ty < 2 || ty == 5 { return hops(g.k[ks][s], ty, p.ow[i & 63] as usize); }
    let m = g.m[ks][s] & if ty == 2 { !0 << 32 } else if ty == 3 { !0 >> 32 } else { !0 };
    if m == 0 { return 0; }
    let (r, c) = (s / 14, s % 14);
    let mut n = 0;
    if m & 0xFFFF != 0 { let (a, b) = seen(next_two(p.l.row[r], c), c); n += (m & (a | b)).count_ones(); }
    if m >> 16 & 0xFFFF != 0 { let (a, b) = seen(next_two(p.l.col[c], r), r); n += (m >> 16 & (a | b)).count_ones(); }
    if m >> 32 & 0xFFFF != 0 { let (a, b) = seen(next_two(p.l.up[r + 13 - c], c), c); n += (m >> 32 & (a | b)).count_ones(); }
    if m >> 48 != 0 { let (a, b) = seen(next_two(p.l.dn[r + c], c), c); n += (m >> 48 & (a | b)).count_ones(); }
    n as i32
}
#[inline(always)]
fn note(p: &Pos, st: &mut Step, i: usize, o: usize, n: i32) {
    if n == 0 { return; }
    if st.cn < MA { st.c[st.cn] = Aim { i: i as u8, j: p.king[o & 3], o: o as u8, r: p.ow[i & 63].wrapping_sub(o as u8) & 3, n: n as i8, ci: p.code(i) }; }
    st.cn += 1;
}
/// everybody who aims at the field of king o, once more
fn whole(p: &Pos, st: &mut Step, o: usize, sign: i32) {
    let g = near();
    let j = p.king[o] as usize;
    if j >= N { return; }
    let ks = p.sq[j] as usize;
    for i in 0..N { if p.sq[i] != 255 && i != j { let n = aims(p, g, i, ks); note(p, st, i, o, sign * n); } }
}
/// the same change as visit(), for the fields around the kings (kings in `skip` are done apart). Must run before visit() changes the board
#[inline(always)]
fn visit_kings(p: &Pos, st: &mut Step, s: usize, old: usize, new: usize, skip: u8) {
    let g = near();
    let (r, c) = (s / 14, s % 14);
    let ln = [next_two(p.l.row[r], c), next_two(p.l.col[c], r), next_two(p.l.up[r + 13 - c], c), next_two(p.l.dn[r + c], c)];
    let (a, b, d, e) = (seen(ln[0], c), seen(ln[1], r), seen(ln[2], c), seen(ln[3], c));
    let (dn, up) = (a.0 | b.0 << 16 | d.0 << 32 | e.0 << 48, a.1 | b.1 << 16 | d.1 << 32 | e.1 << 48);
    let ty = |i: usize| if i < N { p.ty[i] } else { 9 };
    let (to, tn) = (ty(old), ty(new));
    let turn = (old < N) != (new < N);
    let sign = if new < N { -1 } else { 1 };
    for o in 0..4usize {
        let j = p.king[o] as usize;
        if j >= N || skip >> o & 1 != 0 { continue; }
        let ks = p.sq[j] as usize % NUM_SQUARES;
        let m = g.m[ks][s] & (dn | up);
        if m != 0 {
            for d in 0..4usize {
                let q = m >> (16 * d) & 0xFFFF;
                if q == 0 { continue; }
                let (nd, nu) = ((q & dn >> (16 * d)).count_ones() as i32, (q & up >> (16 * d)).count_ones() as i32);
                let slide = if d < 2 { 3u8 } else { 2 };
                let sl = |t: u8| t == slide || t == 4;
                if sl(to) { note(p, st, old, o, -(nd + nu)); }
                if sl(tn) { note(p, st, new, o, nd + nu); }
                if turn {
                    let at = |x: i32| -> usize { if x < 0 { return N; } let (ri, ci) = (r as i32, c as i32); let q = match d { 0 => ri * 14 + x, 1 => x * 14 + ci, 2 => (ri - ci + x) * 14 + x, _ => (ri + ci - x) * 14 + x }; p.slot[q as usize & 255] as usize };
                    if nu > 0 { let a = at(ln[d].0); if sl(ty(a)) { note(p, st, a, o, sign * nu); } }
                    if nd > 0 { let z = at(ln[d].1); if sl(ty(z)) { note(p, st, z, o, sign * nd); } }
                }
            }
        }
        let k = g.k[ks][s];
        if k != 0 {
            if old < N && old != j { note(p, st, old, o, -hops(k, to, p.ow[old & 63] as usize)); }
            if new < N && new != j { note(p, st, new, o, hops(k, tn, p.ow[new & 63] as usize)); }
        }
    }
}
/// square s: `old` stood there, `new` stands there now (N: nobody). Writes down every connection that changes, then the change itself.
/// (while this runs, old and new carry the square and the kind that belong to s)
#[inline(always)]
fn visit(p: &mut Pos, st: &mut Step, s: usize, old: usize, new: usize) {
    let (r, c) = (s / 14, s % 14);
    macro_rules! edge { ($i:expr, $j:expr, $plus:expr) => {{ let (i, j) = ($i, $j); if st.n < ME { st.e[st.n] = Edge { i: i as u8, j: j as u8, r: p.ow[i & 63].wrapping_sub(p.ow[j & 63]) & 3, plus: $plus, ci: p.code(i), cj: p.code(j) }; } st.n += 1; }} }
    let ty = |p: &Pos, i: usize| if i < N { p.ty[i] } else { 9 };
    let (to, tn) = (ty(p, old), ty(p, new));
    let (ri, ci) = (r as i32, c as i32);
    for k in 0..4usize {
        let ((x, y), slide) = match k { 0 => (next_two(p.l.row[r], c), 3u8), 1 => (next_two(p.l.col[c], r), 3), 2 => (next_two(p.l.up[r + 13 - c], c), 2), _ => (next_two(p.l.dn[r + c], c), 2) };
        let at = |x: i32| -> usize { if x < 0 { return N; } let q = match k { 0 => ri * 14 + x, 1 => x * 14 + ci, 2 => (ri - ci + x) * 14 + x, _ => (ri + ci - x) * 14 + x }; p.slot[q as usize & 255] as usize };
        let (a, z) = (at(x), at(y));
        let sl = |t: u8| t == slide || t == 4;
        let (sa, sz, so, sn) = (sl(ty(p, a)), sl(ty(p, z)), sl(to), sl(tn));
        // a looks along the line at s: he saw old (or z behind an empty square), now he sees new (or z)
        if sa { let (was, is) = (if old < N { old } else { z }, if new < N { new } else { z }); if was != is { if was < N { edge!(a, was, false); } if is < N { edge!(a, is, true); } } }
        if sz { let (was, is) = (if old < N { old } else { a }, if new < N { new } else { a }); if was != is { if was < N { edge!(z, was, false); } if is < N { edge!(z, is, true); } } }
        if so { if a < N { edge!(old, a, false); } if z < N { edge!(old, z, false); } }
        if sn { if a < N { edge!(new, a, true); } if z < N { edge!(new, z, true); } }
    }
    let g = &sets()[s];
    for w in 0..4usize {
        // knights, kings and pawns that reach s
        let mut x = (g.kn[w] & p.kn[w]) | (g.ki[w] & p.kg[w]) | (g.pf[0][w] & p.pw[0][w]) | (g.pf[1][w] & p.pw[1][w]) | (g.pf[2][w] & p.pw[2][w]) | (g.pf[3][w] & p.pw[3][w]);
        while x != 0 { let k = p.slot[w * 64 + x.trailing_zeros() as usize & 255] as usize; x &= x - 1; if old < N { edge!(k, old, false); } if new < N { edge!(k, new, true); } }
    }
    for (i, t, plus) in [(old, to, false), (new, tn, true)] {
        let m = match t { 0 => &g.pa[p.ow[i & 63] as usize & 3], 1 => &g.kn, 5 => &g.ki, _ => continue };
        for w in 0..4usize { let mut x = m[w] & p.al[w]; while x != 0 { let k = p.slot[w * 64 + x.trailing_zeros() as usize & 255] as usize; x &= x - 1; edge!(i, k, plus); } }
    }
    if old < N { p.mark(old, s); }
    if new < N { p.mark(new, s); }
    if (old < N) != (new < N) { flip(&mut p.l, s, new < N); }
    p.slot[s] = new as u8;
}


#[inline(always)]
fn st2(p: &mut P16, x: V, plus: bool) { let y = if plus { add(ld(p), x) } else { sub(ld(p), x) }; st(p, y); }
/// one connection: i reaches j
#[inline(always)]
fn tie(w: &Halo2, z: &mut [[P16; N]; 2], h: &mut [P16; N], i: usize, j: usize, r: usize, ci: usize, cj: usize, plus: bool) {
    let (a, b) = (&w.ten[ci].0, &w.ten[cj].0);
    st2(&mut z[r & 1][j], ld(&a[0]), plus);
    st2(&mut h[j], ld(&a[2 + r]), plus);
    st2(&mut h[i], ld(&b[6 + ((4 - r) & 3)]), plus);
}
impl World {
    fn new() -> World { World { z: [[ZERO; N]; 2], h: [ZERO; N], p: [ZERO; N], ev: [[0.0; 4]; N], ek: [[0.0; 4]; N], sp: [ZERO; 4], se: [0.0; 4], zr: [[ZERO; 4]; 4], kx: [ZERO; 4], att: [0; 4], ph: 0, old: [0; 4], klog: Vec::with_capacity(PLIES * 2), path: Vec::with_capacity(PLIES), log: Vec::with_capacity(PLIES * 24) } }
    #[inline(always)]
    fn touch(&mut self, j: usize, dirty: &mut u64) {
        if *dirty >> j & 1 == 0 {
            *dirty |= 1 << j;
            let n = self.log.len();
            if n == self.log.capacity() { self.log.reserve(1024); }
            unsafe { let r = &mut *self.log.as_mut_ptr().add(n); st(&mut r.a[0], ld(&self.z[0][j])); st(&mut r.a[1], ld(&self.z[1][j])); st(&mut r.a[2], ld(&self.h[j])); st(&mut r.a[3], ld(&self.p[j])); r.e = self.ev[j]; r.k = self.ek[j]; r.j = j as u8; self.log.set_len(n + 1); }
        }
    }
    /// somebody aims at n more squares next to king o
    #[inline(always)]
    fn aim(&mut self, w: &Halo2, o: usize, r: usize, ci: usize, n: i32) {
        let q = &mut self.zr[o][r]; let y = fma(all(n as f32), ld(&w.ten[ci].0[0]), ld(q)); st(q, y);
        if r & 1 != 0 { self.att[o] += n; }
    }
    /// what their fields add to these kings
    #[inline(always)]
    fn fields(&mut self, w: &Halo2, kings: u8) {
        for o in 0..4usize {
            if kings >> o & 1 == 0 { continue; }
            let z = &self.zr[o];
            let (mut a, mut b, mut c, mut d) = (zero(), zero(), zero(), zero());
            for k in 0..16 { a = fma(all(z[0].0[k]), ld(&w.ci[0][k]), a); b = fma(all(z[1].0[k]), ld(&w.ci[1][k]), b); c = fma(all(z[2].0[k]), ld(&w.ci[2][k]), c); d = fma(all(z[3].0[k]), ld(&w.ci[3][k]), d); }
            st(&mut self.kx[o], add(add(a, b), add(c, d)));
        }
    }
    #[inline(always)]
    fn back(&mut self) {
        let s = self.path.pop().unwrap();
        let World { z, h, p, ev, ek, log, .. } = self;
        let [z0, z1] = z;
        for r in log[s.log..].iter() { let j = r.j as usize & 63; st(&mut z0[j], ld(&r.a[0])); st(&mut z1[j], ld(&r.a[1])); st(&mut h[j], ld(&r.a[2])); st(&mut p[j], ld(&r.a[3])); ev[j] = r.e; ek[j] = r.k; }
        log.truncate(s.log);
        self.sp = s.sp; self.se = s.se; self.ph = s.ph; self.old = s.old;
        while self.klog.len() > s.klog { let k = self.klog.pop().unwrap(); let o = k.o as usize & 3; self.zr[o] = k.z; self.kx[o] = k.x; self.att[o] = k.att; }
    }
    /// the pieces in `dirty` once more: micro step, and the energy as each of the four observers reads it. Eight pieces side by side (the processor never waits for the sum before)
    #[inline(always)]
    fn again(&mut self, w: &Halo2, p: &Pos, mut dirty: u64) {
        while dirty != 0 {
            let (mut who, mut n) = ([0usize; 8], 0usize);
            while dirty != 0 && n < 8 {
                let j = dirty.trailing_zeros() as usize & 63; dirty &= dirty - 1;
                if p.sq[j] != 255 { who[n] = j; n += 1; continue; }
                let o = p.ow[j] as usize & 3;
                let sp = sub(ld(&self.sp[o]), ld(&self.p[j])); st(&mut self.sp[o], sp);
                for v in 0..4 { if self.old[v] >> j & 1 == 0 { self.se[v] -= self.ev[j][v]; } self.old[v] &= !(1 << j); }
                self.z[0][j] = ZERO; self.z[1][j] = ZERO; self.h[j] = ZERO; self.p[j] = ZERO; self.ev[j] = [0.0; 4];
            }
            if n == 0 { continue; }
            let mut x = [ZERO; 8];
            let mut y = [zero(); 8];
            for a in 0..n { let j = who[a]; let mut h = ld(&self.h[j]); if p.ty[j] == 5 { h = add(h, ld(&self.kx[p.ow[j] as usize & 3])); } st(&mut x[a], relu(h)); y[a] = ld(&w.ten[p.inx[j] as usize].0[0]); }
            if n > 4 { let [mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7] = y; for k in 0..16 { let m = ld(&w.b[k]); a0 = fma(all(x[0].0[k]), m, a0); a1 = fma(all(x[1].0[k]), m, a1); a2 = fma(all(x[2].0[k]), m, a2); a3 = fma(all(x[3].0[k]), m, a3); a4 = fma(all(x[4].0[k]), m, a4); a5 = fma(all(x[5].0[k]), m, a5); a6 = fma(all(x[6].0[k]), m, a6); a7 = fma(all(x[7].0[k]), m, a7); } y = [a0, a1, a2, a3, a4, a5, a6, a7]; }
            else { let [mut a0, mut a1, mut a2, mut a3, ..] = y; let (mut b0, mut b1, mut b2, mut b3) = (zero(), zero(), zero(), zero()); for k in 0..8 { let (m, q) = (ld(&w.b[2 * k]), ld(&w.b[2 * k + 1])); a0 = fma(all(x[0].0[2 * k]), m, a0); b0 = fma(all(x[0].0[2 * k + 1]), q, b0); a1 = fma(all(x[1].0[2 * k]), m, a1); b1 = fma(all(x[1].0[2 * k + 1]), q, b1); a2 = fma(all(x[2].0[2 * k]), m, a2); b2 = fma(all(x[2].0[2 * k + 1]), q, b2); a3 = fma(all(x[3].0[2 * k]), m, a3); b3 = fma(all(x[3].0[2 * k + 1]), q, b3); } y[0] = add(a0, b0); y[1] = add(a1, b1); y[2] = add(a2, b2); y[3] = add(a3, b3); }
            for c in 0..n {
                let (j, y) = (who[c], y[c]);
                let o = p.ow[j] as usize & 3;
                let was = self.ev[j];
                // (which observers had read him: one multiplication for all four)
                const ON: [[f32; 4]; 16] = { let mut t = [[0.0; 4]; 16]; let mut m = 0; while m < 16 { let mut v = 0; while v < 4 { if m >> v & 1 == 0 { t[m][v] = 1.0; } v += 1; } m += 1; } t };
                let m = (self.old[0] >> j & 1 | (self.old[1] >> j & 1) << 1 | (self.old[2] >> j & 1) << 2 | (self.old[3] >> j & 1) << 3) as usize;
                for v in 0..4 { self.se[v] -= was[v] * ON[m & 15][v]; }
                for v in 0..4 { self.old[v] |= 1 << j; }
                let sp = add(sub(ld(&self.sp[o]), ld(&self.p[j])), y);
                st(&mut self.p[j], y); st(&mut self.sp[o], sp);
            }
        }
    }
    /// observer v reads the pieces that have changed since he last looked, four side by side
    #[inline(always)]
    fn settle(&mut self, w: &Halo2, p: &Pos, v: usize) {
        let v = v & 3;
        let mut x = self.old[v];
        if x == 0 { return; }
        self.old[v] = 0;
        let rs = &w.rd[self.ph as usize];
        let mut se = self.se[v];
        while x != 0 {
            let (mut who, mut n) = ([0usize; 4], 0usize);
            let mut q = [zero(); 4];
            let mut base = [0f32; 4];
            while x != 0 && n < 4 {
                let j = x.trailing_zeros() as usize & 63; x &= x - 1;
                let (o, t, ty) = (p.ow[j] as usize & 3, p.inx[j] as usize, p.ty[j] as usize);
                let k = (o + 4 - v) & 3;
                let (y, a, b) = (ld(&self.p[j]), ld(&self.z[1][j]), ld(&self.z[0][j]));                  // himself, enemies, friends
                let r = &rs.read[k];
                let e = fma(y, fma(ld(&r[0]), y, fma(ld(&r[1]), a, fma(ld(&r[2]), swap(a), ld(&rs.l[(k * 6 + ty).min(23)])))), mul(mul(ld(&r[5]), a), a));
                let f = fma(y, fma(ld(&r[3]), b, mul(ld(&r[4]), swap(b))), mul(b, fma(ld(&r[6]), b, mul(ld(&r[7]), a))));
                q[n] = add(e, f); base[n] = rs.tb4[(o * 960 + t).min(3839)][v]; who[n] = j; n += 1;
                if ty == 5 { base[n - 1] += self.king(w, rs, j, o, v, y, a, b); }
            }
            let e = sum4(q[0], q[1], q[2], q[3]);
            for c in 0..n { let e = e[c] + base[c]; self.ev[who[c]][v] = e; se += e; }
        }
        self.se[v] = se;
    }
    /// what a king has on top (his field), and how fast he falls
    #[inline(always)]
    fn king(&mut self, w: &Halo2, rs: &Reading, j: usize, o: usize, v: usize, y: V, a: V, b: V) -> f32 {
        let k = (o + 4 - v) & 3;
        let mut e = 0.0;
        let (mut c, mut d) = (zero(), zero());
        if !w.ci.is_empty() {
            let z = &self.zr[o]; c = add(ld(&z[1]), ld(&z[3])); d = add(ld(&z[0]), ld(&z[2]));
            let (r, g) = (&rs.rc[k], &rs.c3[k]);
            e = sum(add(mul(y, fma(ld(&r[0]), c, fma(ld(&r[1]), swap(c), fma(ld(&r[2]), d, mul(ld(&r[3]), swap(d)))))), fma(mul(ld(&g[0]), c), c, mul(d, fma(ld(&g[1]), d, mul(ld(&g[2]), c))))));
        }
        if let Some(t) = &rs.two {
            let r = &t.r[k];
            let mut m = fma(ld(&r[1]), y, fma(ld(&r[2]), a, fma(ld(&r[3]), swap(a), fma(ld(&r[4]), b, fma(ld(&r[5]), swap(b), ld(&r[0]))))));
            let mut s = add(mul(a, fma(ld(&r[10]), a, mul(ld(&r[12]), b))), mul(mul(ld(&r[11]), b), b));
            if !w.ci.is_empty() { m = fma(ld(&r[6]), c, fma(ld(&r[7]), swap(c), fma(ld(&r[8]), d, fma(ld(&r[9]), swap(d), m)))); s = add(s, add(mul(c, fma(ld(&r[13]), c, mul(ld(&r[15]), d))), mul(mul(ld(&r[14]), d), d))); }
            self.ek[j][v] = sum(fma(m, y, s));
        }
        e
    }
    fn fresh(&mut self, w: &Halo2, p: &Pos, ply: usize, serial: u64) {
        self.path.clear(); self.log.clear();
        self.z = [[ZERO; N]; 2]; self.h = [ZERO; N]; self.p = [ZERO; N]; self.ev = [[0.0; 4]; N]; self.ek = [[0.0; 4]; N]; self.sp = [ZERO; 4]; self.se = [0.0; 4]; self.zr = [[ZERO; 4]; 4]; self.kx = [ZERO; 4]; self.att = [0; 4]; self.klog.clear(); self.ph = phase(w, p); self.old = [0; 4];
        let mut all = 0u64;
        for i in 0..N { if p.sq[i] != 255 { self.h[i] = w.ten[p.inx[i] as usize].0[1]; all |= 1 << i; } }
        let (tg, pt) = (steps(), pawn_to());
        for i in 0..N {
            if p.sq[i] == 255 { continue; }
            let (s, ty) = (p.sq[i] as usize, p.ty[i]);
            let (r, c) = (s / 14, s % 14);
            let (ri, ci) = (r as i32, c as i32);
            let (z, h) = (&mut self.z, &mut self.h);
            let mut hit = |q: usize| { let j = p.slot[q & 255] as usize; if j < N { tie(w, z, h, i, j, (p.ow[i].wrapping_sub(p.ow[j]) & 3) as usize, p.inx[i] as usize, p.inx[j] as usize, true); } };
            match ty {
                0 => for &q in &pt[(p.ow[i] as usize & 3) * NUM_SQUARES + s] { hit(q as usize); },
                1 | 5 => for &q in &tg[(ty == 5) as usize][s] { hit(q as usize); },
                _ => {
                    if ty != 2 { let (x, y) = next_two(p.l.row[r], c); if x >= 0 { hit((ri * 14 + x) as usize); } if y >= 0 { hit((ri * 14 + y) as usize); } let (x, y) = next_two(p.l.col[c], r); if x >= 0 { hit((x * 14 + ci) as usize); } if y >= 0 { hit((y * 14 + ci) as usize); } }
                    if ty != 3 { let d = ri - ci; let (x, y) = next_two(p.l.up[r + 13 - c], c); if x >= 0 { hit(((d + x) * 14 + x) as usize); } if y >= 0 { hit(((d + y) * 14 + y) as usize); } let d = ri + ci; let (x, y) = next_two(p.l.dn[r + c], c); if x >= 0 { hit(((d - x) * 14 + x) as usize); } if y >= 0 { hit(((d - y) * 14 + y) as usize); } }
                }
            }
        }
        if !w.ci.is_empty() { let g = near(); for o in 0..4usize { let j = p.king[o] as usize; if j < N { let ks = p.sq[j] as usize; for i in 0..N { if p.sq[i] != 255 && i != j { let n = aims(p, g, i, ks); if n != 0 { self.aim(w, o, (p.ow[i].wrapping_sub(o as u8) & 3) as usize, p.inx[i] as usize, n); } } } } } self.fields(w, 15); }
        self.again(w, p, all);
        self.path.push(Stop { ply, serial, log: 0, sp: [ZERO; 4], se: [0.0; 4], klog: 0, ph: self.ph, old: self.old });
    }
    /// what observer v reads (pawns)
    #[inline(always)]
    fn read(&mut self, w: &Halo2, p: &Pos, v: usize) -> f32 {
        self.settle(w, p, v);
        let rs = &w.rd[self.ph as usize];
        const NONE: P16 = ZERO;
        let (s0, s1, s2, s3) = (&self.sp[v & 3].0, &self.sp[(v + 1) & 3].0, &self.sp[(v + 2) & 3].0, &self.sp[(v + 3) & 3].0);
        let king = |k: usize| -> &[f32; 16] { let i = p.king[(v + k) & 3] as usize; if i < N { &self.p[i].0 } else { &NONE.0 } };
        let (k0, k1, k2, k3) = (king(0), king(1), king(2), king(3));
        let (u, g);
        if let Some(tn) = &w.tn {
            // every chair's sum is turned (a complex number for each lane), then one law for all
            let mut x = [ZERO; 3];
            let (mut a, mut b, mut c) = (zero(), zero(), zero());
            for (k, (s, i)) in [(s0, k0), (s1, k1), (s2, k2), (s3, k3)].into_iter().enumerate() {
                let (s, i) = (lda(s), lda(i)); let (q, j) = (swap(s), swap(i));
                a = fma(s, ld(&tn[0][k][0]), fma(q, ld(&tn[0][k][1]), a)); b = fma(s, ld(&tn[1][k][0]), fma(q, ld(&tn[1][k][1]), b)); c = fma(i, ld(&tn[2][k][0]), fma(j, ld(&tn[2][k][1]), c));
            }
            st(&mut x[0], a); st(&mut x[1], b); st(&mut x[2], c);
            let (mut u0, mut u1, mut g0, mut g1, mut h0, mut h1) = (zero(), zero(), ld(&w.cg), zero(), zero(), zero());
            for c in 0..8 {
                u0 = fma(all(x[0].0[2 * c]), ld(&w.ku8[0][2 * c]), u0); u1 = fma(all(x[0].0[2 * c + 1]), ld(&w.ku8[0][2 * c + 1]), u1);
                g0 = fma(all(x[1].0[2 * c]), ld(&w.w8[0][2 * c]), g0); g1 = fma(all(x[1].0[2 * c + 1]), ld(&w.w8[0][2 * c + 1]), g1);
                h0 = fma(all(x[2].0[2 * c]), ld(&w.kg[0][2 * c]), h0); h1 = fma(all(x[2].0[2 * c + 1]), ld(&w.kg[0][2 * c + 1]), h1);
            }
            u = add(u0, u1); g = add(add(g0, g1), add(h0, h1));
        } else {
        let (mut u0, mut u1, mut u2, mut u3, mut g0, mut g1, mut g2, mut g3) = (zero(), zero(), zero(), zero(), ld(&w.cg), zero(), zero(), zero());
        let (mut h0, mut h1, mut h2, mut h3) = (zero(), zero(), zero(), zero());
        for c in 0..16 {
            let (a, b, d, e) = (all(s0[c]), all(s1[c]), all(s2[c]), all(s3[c]));
            u0 = fma(a, ld(&w.ku8[0][c]), u0); u1 = fma(b, ld(&w.ku8[1][c]), u1); u2 = fma(d, ld(&w.ku8[2][c]), u2); u3 = fma(e, ld(&w.ku8[3][c]), u3);
            g0 = fma(a, ld(&w.w8[0][c]), g0); g1 = fma(b, ld(&w.w8[1][c]), g1); g2 = fma(d, ld(&w.w8[2][c]), g2); g3 = fma(e, ld(&w.w8[3][c]), g3);
            h0 = fma(all(k0[c]), ld(&w.kg[0][c]), h0); h1 = fma(all(k1[c]), ld(&w.kg[1][c]), h1); h2 = fma(all(k2[c]), ld(&w.kg[2][c]), h2); h3 = fma(all(k3[c]), ld(&w.kg[3][c]), h3);
        }
        u = add(add(u0, u1), add(u2, u3));
        g = add(add(add(g0, g1), add(g2, g3)), add(add(h0, h1), add(h2, h3)));
        }
        let (mut x, mut hg) = (ZERO, ZERO);
        st(&mut x, u); st(&mut hg, relu(g));
        let (mut a0, mut a1, mut a2, mut a3, mut b0, mut b1, mut b2, mut b3) = (ld(&w.g0), zero(), zero(), zero(), ld(&rs.lp), zero(), zero(), zero());
        for c in 0..4 {
            a0 = fma(all(hg.0[4 * c]), ld(&w.bg[4 * c]), a0); a1 = fma(all(hg.0[4 * c + 1]), ld(&w.bg[4 * c + 1]), a1); a2 = fma(all(hg.0[4 * c + 2]), ld(&w.bg[4 * c + 2]), a2); a3 = fma(all(hg.0[4 * c + 3]), ld(&w.bg[4 * c + 3]), a3);
            b0 = fma(all(x.0[4 * c]), ld(&w.qp[4 * c]), b0); b1 = fma(all(x.0[4 * c + 1]), ld(&w.qp[4 * c + 1]), b1); b2 = fma(all(x.0[4 * c + 2]), ld(&w.qp[4 * c + 2]), b2); b3 = fma(all(x.0[4 * c + 3]), ld(&w.qp[4 * c + 3]), b3);
        }
        let (g, q) = (add(add(a0, a1), add(a2, a3)), add(add(b0, b1), add(b2, b3)));
        let e = rs.o + self.se[v] + sum(fma(u, q, mul(g, fma(g, ld(&rs.qg), ld(&rs.lg)))));
        match &rs.two { None => e, Some(t) => total(e, self.rates(t, p, v, g)) }
    }
    /// how fast do the four kings fall (logarithms), counted from observer v
    #[inline(always)]
    fn rates(&self, t: &Two, p: &Pos, v: usize, g: V) -> [f32; 4] {
        let mut r = sum4(mul(g, fma(g, ld(&t.g2[0]), ld(&t.g1[0]))), mul(g, fma(g, ld(&t.g2[1]), ld(&t.g1[1]))), mul(g, fma(g, ld(&t.g2[2]), ld(&t.g1[2]))), mul(g, fma(g, ld(&t.g2[3]), ld(&t.g1[3]))));
        for k in 0..4 { let i = p.king[(v + k) & 3] as usize; r[k] = if i < N { r[k] + t.b[k] + self.ek[i][v & 3] } else { -30.0 }; }
        r
    }
}

impl Halo2Inc {
    pub fn new() -> Halo2Inc { Halo2Inc { rec: vec![Rec::default(); PLIES], pos: vec![Pos::empty(); PLIES], step: vec![Step { n: 0, e: [Edge::default(); ME], m: 0, v: [(0, 0, 0); 4], cn: 0, c: [Aim::default(); MA] }; PLIES], wd: World::new(), next: 1, check: false, stat: [0; 6], miss: 0.0 } }
    pub fn root(&mut self, w: &Halo2, b: &Board) { self.next += 1; self.rec[0] = Rec { hash: b.hash, serial: self.next, base: true, ready: self.pos[0].read(&w.own, b), ..Default::default() }; }
    #[inline(always)]
    pub fn push(&mut self, ply: usize, b: &Board, u: &Undo) {
        let c = ply + 1;
        if c >= PLIES { return; }
        let (fi, ti, was, cap, parent) = Board::undo_parts(u);
        const VAL: [f32; 8] = [0.0, 1.25, 3.75, 4.4, 6.25, 11.9, 0.0, 0.0];
        let gain = (if cap.0 > 0 { VAL[cap.0 as usize & 7] * if cap.1 & 1 == 0 { -1.0 } else { 1.0 } } else { 0.0 }) + (VAL[b.sq[ti * 2] as usize & 7] - VAL[was.0 as usize & 7]) * if was.1 & 1 == 0 { 1.0 } else { -1.0 };
        self.next += 1;
        let up = self.rec[ply];
        let (rf, rt) = match Board::undo_castle(u) { Some((a, z)) => (a as u8, z as u8), None => (255, 255) };
        self.rec[c] = Rec { hash: b.hash, serial: self.next, parent: up.serial, link: up.hash == parent, ready: false, pass: false, base: false, f: fi as u8, t: ti as u8, nt: b.sq[ti * 2] as u8 - 1, ep: match Board::undo_ep(u) { Some((q, _)) => q as u8, None => 255 }, rf, rt, cap: if cap.0 > 0 { cap.0.min(5) as u8 } else { 0 }, gain, known: false, e: 0.0 };
    }
    #[inline(always)]
    pub fn pass(&mut self, ply: usize, b: &Board) {
        let c = ply + 1;
        if c >= PLIES { return; }
        self.next += 1;
        let up = self.rec[ply];
        self.rec[c] = Rec { hash: b.hash, serial: self.next, parent: up.serial, link: up.hash == b.hash, pass: true, cap: 6, ..Default::default() };
    }
    /// pos and step of ply q from those of the ply before. false: this cannot be told as a change
    fn make(&mut self, w: &Halo2, q: usize) -> bool {
        let r = self.rec[q];
        let (lo, hi) = self.pos.split_at_mut(q);
        let (was, p, st) = (&lo[q - 1], &mut hi[0], &mut self.step[q]);
        *p = was.clone();
        st.n = 0; st.m = 0; st.cn = 0;
        if r.pass { self.rec[q].ready = true; return true; }
        let (f, t) = (r.f as usize, r.t as usize);
        let i = p.slot[f] as usize;
        if i >= N { return false; }
        macro_rules! gone { ($s:expr) => {{ let c = p.slot[$s] as usize; if c < N { let old = p.code(c); st.v[st.m & 3] = (c as u8, old, NO); st.m += 1; } c }} }
        macro_rules! dead { ($c:expr) => {{ let c = $c; if c < N { if p.ty[c] == 5 { p.king[p.ow[c] as usize & 3] = N as u8; } p.of -= officer(p.ty[c]); p.sq[c] = 255; } }} }
        // the fields around the kings: a king that moves or falls takes his field along
        let field = !w.ci.is_empty();
        let mut skip = 0u8;
        if field { for o in 0..4usize { let j = p.king[o] as usize; if j < N && (j == i || j == p.slot[t] as usize || (r.ep != 255 && j == p.slot[r.ep as usize] as usize)) { whole(p, st, o, -1); skip |= 1 << o; } } }
        if r.ep != 255 { let c = gone!(r.ep as usize); if c < N { if field { visit_kings(p, st, r.ep as usize, c, N, skip); } visit(p, st, r.ep as usize, c, N); dead!(c); } }
        let old = p.code(i);
        if field { visit_kings(p, st, f, i, N, skip); }
        visit(p, st, f, i, N);
        let rook = if r.rf != 255 { p.slot[r.rf as usize] as usize } else { N };
        let c = gone!(t);
        p.of += officer(r.nt) - officer(p.ty[i]);
        p.stand(&w.own, i, t, r.nt);
        if field { visit_kings(p, st, t, c, i, skip); }
        visit(p, st, t, c, i);
        dead!(c);
        st.v[st.m & 3] = (i as u8, old, p.code(i)); st.m += 1;
        if rook < N {
            let old = p.code(rook);
            if field { visit_kings(p, st, r.rf as usize, rook, N, skip); }
            visit(p, st, r.rf as usize, rook, N);
            p.stand(&w.own, rook, r.rt as usize, 3);
            if field { visit_kings(p, st, r.rt as usize, N, rook, skip); }
            visit(p, st, r.rt as usize, N, rook);
            st.v[st.m & 3] = (rook as u8, old, p.code(rook)); st.m += 1;
        }
        if skip != 0 { for o in 0..4usize { if skip >> o & 1 != 0 && p.king[o] as usize == i { whole(p, st, o, 1); } } }
        if st.n > ME || st.m > 4 || st.cn > MA { return false; }
        self.rec[q].ready = true;
        true
    }
    fn jump(&mut self, w: &Halo2, a: usize, z: usize) {
        let x = &mut self.wd;
        x.path.push(Stop { ply: z, serial: self.rec[z].serial, log: x.log.len(), sp: x.sp, se: x.se, klog: x.klog.len(), ph: x.ph, old: x.old });
        let (mut dirty, mut kings) = (0u64, 0u8);
        for q in a + 1..=z {
            let s = &self.step[q];
            for e in &s.e[..s.n.min(ME)] {
                let (i, j) = (e.i as usize & 63, e.j as usize & 63);
                x.touch(i, &mut dirty); x.touch(j, &mut dirty);
                tie(w, &mut x.z, &mut x.h, i, j, e.r as usize & 3, e.ci as usize, e.cj as usize, e.plus);
            }
            for e in &s.c[..s.cn.min(MA)] { let o = e.o as usize & 3; if kings >> o & 1 == 0 { kings |= 1 << o; let k = KRow { z: x.zr[o], x: x.kx[o], att: x.att[o], o: o as u8 }; x.klog.push(k); x.touch(e.j as usize & 63, &mut dirty); } x.aim(w, o, e.r as usize & 3, e.ci as usize, e.n as i32); }
            for &(j, old, new) in &s.v[..s.m.min(4)] {
                let j = j as usize & 63;
                x.touch(j, &mut dirty);
                if old != NO { st2(&mut x.h[j], ld(&w.ten[old as usize].0[1]), false); }
                if new != NO { st2(&mut x.h[j], ld(&w.ten[new as usize].0[1]), true); }
            }
        }
        if kings != 0 { x.fields(w, kings); }
        // another phase: everybody is read again
        let ph = phase(w, &self.pos[z]);
        if ph != x.ph { x.ph = ph; for j in 0..N { if self.pos[z].sq[j] != 255 { x.touch(j, &mut dirty); } } }
        x.again(w, &self.pos[z], dirty);
    }
    /// hundredths of a pawn, the mover's view; None: not possible here
    #[inline(never)]
    pub fn eval(&mut self, w: &Halo2, b: &Board, turn: i8, ply: usize) -> Option<f32> {
        if !self.sync(w, b, ply, turn as usize & 3) { return None; }
        self.stat[0] += 1;
        let e = self.wd.read(w, &self.pos[ply], turn as usize & 3) * 100.0;
        if self.check { let f = slow(w, b, turn); let d = (e - f).abs(); if d > self.miss { self.miss = d; } if d > 0.5 { self.stat[5] += 1; } }
        self.rec[ply].e = e; self.rec[ply].known = true;
        Some(e)
    }
    /// what is known about this ply from the board before: the energy there (hundredths of a pawn, the view of the player who moved), what the move took and what that is worth for Red and Yellow
    #[inline(always)]
    pub fn before(&mut self, w: &Halo2, hash: u64, turn: i8, ply: usize) -> Option<(f32, u8, f32)> {
        if ply == 0 || ply >= PLIES { return None; }
        let r = self.rec[ply];
        if !r.link || r.hash != hash || r.base || self.rec[ply - 1].serial != r.parent { return None; }
        if !self.rec[ply - 1].known {
            // (asked for the first time: from now on it helps all the moves of that board)
            if !self.reach(w, ply - 1, (turn as usize + 3) & 3) { return None; }
            self.stat[0] += 1;
            let e = self.wd.read(w, &self.pos[ply - 1], (turn as usize + 3) & 3) * 100.0;
            self.rec[ply - 1].e = e; self.rec[ply - 1].known = true;
        }
        Some((self.rec[ply - 1].e, r.cap, r.gain))
    }
    /// the world as it is at this ply; false: not possible here
    #[inline(always)]
    fn sync(&mut self, w: &Halo2, b: &Board, ply: usize, turn: usize) -> bool {
        if ply >= PLIES { return false; }
        if self.rec[ply].hash != b.hash || !(self.rec[ply].ready || self.rec[ply].link) { if !self.anew(w, b, ply) { return false; } }
        self.reach(w, ply, turn) || (self.anew(w, b, ply) && self.reach(w, ply, turn))
    }
    /// the same for a ply whose move is known. false: it cannot be reached from the plies before
    #[inline(always)]
    fn reach(&mut self, w: &Halo2, ply: usize, v: usize) -> bool {
        let good = |rec: &Vec<Rec>, q: usize| q > 0 && rec[q].link && !rec[q].base && rec[q - 1].serial == rec[q].parent;
        if !self.rec[ply].ready {
            let mut k = ply;
            while !self.rec[k].ready && good(&self.rec, k) { k -= 1; }
            let mut ok = self.rec[k].ready;
            if ok { for q in k + 1..=ply { if !self.make(w, q) { ok = false; break; } } }
            if !ok { return false; }
        }
        // the world: back to the last common ply, then forward
        while let Some(s) = self.wd.path.last() { if s.ply > ply || self.rec[s.ply].serial != s.serial { if self.wd.path.len() == 1 { self.wd.path.clear(); } else { self.wd.back(); } } else { break; } }
        let mut from = match self.wd.path.last() { Some(s) => s.ply, None => usize::MAX };
        if from != usize::MAX { let mut q = ply; while q > from { if !good(&self.rec, q) || !self.rec[q].ready { from = usize::MAX; break; } q -= 1; } }
        if from == usize::MAX {
            let mut k = ply;
            while good(&self.rec, k) && self.rec[k - 1].ready { k -= 1; }
            let s = self.rec[k].serial;
            self.wd.fresh(w, &self.pos[k], k, s);
            self.stat[2] += 1;
            from = k;
        }
        if from + 1 < ply { self.jump(w, from, ply - 1); self.stat[3] += 1; from = ply - 1; }
        if from < ply { self.wd.settle(w, &self.pos[from], v); self.jump(w, from, ply); self.stat[4] += 1; }
        true
    }
    /// Conway's temperature (pawns): what is it worth to move now? The same board read by the player to move and by the one after him
    #[inline(never)]
    pub fn temperature(&mut self, w: &Halo2, b: &Board, turn: i8, ply: usize) -> Option<f32> { if !self.sync(w, b, ply, turn as usize & 3) { return None; } let t = turn as usize & 3; let p = &self.pos[ply]; Some((self.wd.read(w, p, t) + self.wd.read(w, p, (t + 1) & 3)) * 0.5) }
    /// at how many squares next to each king do enemies aim (0 everywhere without the field)
    #[inline(never)]
    pub fn heat(&mut self, w: &Halo2, b: &Board, ply: usize) -> [i32; 4] { if w.ci.is_empty() || !self.sync(w, b, ply, ply & 3) { return [0; 4]; } self.wd.att }
    fn anew(&mut self, w: &Halo2, b: &Board, ply: usize) -> bool { self.next += 1; self.rec[ply] = Rec { hash: b.hash, serial: self.next, base: true, ready: self.pos[ply].read(&w.own, b), ..Default::default() }; self.stat[1] += 1; self.rec[ply].ready }
}
/// everything from the board, nothing remembered (for checks and for boards outside the search)
pub fn slow(w: &Halo2, b: &Board, turn: i8) -> f32 {
    let mut p = Pos::empty();
    if !p.read(&w.own, b) { return 0.0; }
    let mut x = Box::new(World::new());
    x.fresh(w, &p, 0, 1);
    x.read(w, &p, turn as usize & 3) * 100.0
}
