//! point.rs: HALO's finger: which quiet move deserves a look? The law (halo2.rs, lean.rs) says how good a board is; this says which move to try, without trying it.
//! For every quiet move of a piece (kind t, from a to b, squares as its owner sees them):
//!   who hits the square it leaves and the square it goes to (the next enemy's pawns and pieces, the other enemy's, the partner's, the own ones): one table per kind,
//!   whom it attacks from there (kind, which enemy, protected or not), where it comes from and where it goes, and what the piece feels right now (its 16 lanes in HALO's law).
use crate::board::*;

type Set = [u64; 4];
#[inline(always)] fn or(a: &mut Set, b: &Set) { for w in 0..4 { a[w] |= b[w]; } }

/// the squares that every player hits. Players counted from the mover (0: himself, 1: the next enemy, 2: the partner, 3: the other enemy)
#[derive(Clone, Copy)]
pub struct Maps { pub pawn: [Set; 4], pub one: [Set; 4], pub two: Set, pub me: i8 }

fn pawn_sets() -> &'static [[Set; NUM_SQUARES]; 4] {
    static T: std::sync::OnceLock<Box<[[Set; NUM_SQUARES]; 4]>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut v = Box::new([[[0u64; 4]; NUM_SQUARES]; 4]);
        for o in 0..4i8 { for k in 0..NUM_SQUARES { let (r, c) = ((k / 14) as i32, (k % 14) as i32); if is_dead(r, c) { continue; }
            for d in 4..8 { if pawn_hits_from(d, o) { let (dr, dc) = QUEEN_DIRS[d]; let (a, z) = (r + dr, c + dc); if in_bounds(a, z) && !is_dead(a, z) { let f = Board::idx(a, z); v[o as usize][f][k >> 6] |= 1u64 << (k & 63); } } } } }
        v
    })
}
/// what a piece on a square hits (sliders up to the first piece, that one included)
#[inline(always)]
fn hits(g: &Geometry, ps: &[[Set; NUM_SQUARES]; 4], t: i8, o: usize, s: usize, all: &Set) -> Set {
    let i = &g.info[s].0;
    match t {
        PAWN => ps[o][s], KNIGHT => i[10], KING => i[11],
        _ => { let (lo, hi) = match t { ROOK => (0, 4), BISHOP => (4, 8), _ => (0, 8) }; let mut m = [0u64; 4];
            for d in lo..hi { let r = &i[d]; match first_on_ray(g, d, s, all) { Some(q) => { let z = &g.info[q].0[d]; for w in 0..4 { m[w] |= r[w] & !z[w]; } } None => or(&mut m, r) } } m }
    }
}
pub fn maps(b: &Board, turn: i8) -> Maps {
    let (g, ps) = (geo(), pawn_sets());
    let mut m = Maps { pawn: [[0; 4]; 4], one: [[0; 4]; 4], two: [0; 4], me: turn };
    for k in 0..4usize {
        let o = (turn as usize + k) & 3;
        let (mut one, mut two, mut pw) = ([0u64; 4], [0u64; 4], [0u64; 4]);
        for w in 0..4usize { let mut x = b.occ[o][w]; while x != 0 {
            let s = w * 64 + x.trailing_zeros() as usize; x &= x - 1;
            let t = b.sq[s * 2]; let h = hits(g, ps, t, o, s, &b.all);
            if t == PAWN { or(&mut pw, &h); }
            for w in 0..4 { two[w] |= one[w] & h[w]; one[w] |= h[w]; }
        } }
        m.pawn[k] = pw; m.one[k] = one; if k == 0 { m.two = two; }
    }
    m
}
pub const NTH: usize = 6 * 6 * 2 * 2 * 2;
/// facts about one quiet move: kind 0..5, who hits the old square, who hits the new one (6 bits each), whom it attacks from there (up to 8 numbers below NTH, 65535: none)
#[inline(always)]
pub fn facts(b: &Board, z: &Maps, m: &Mv) -> (usize, usize, usize, [u16; 8]) {
    let (g, ps) = (geo(), pawn_sets());
    let (f, q) = (Board::idx(m.fr, m.fc), Board::idx(m.tr, m.tc));
    let t = b.sq[f * 2];
    let bits = |s: usize, own: &Set| -> usize { bb_hit(&z.pawn[1], s) as usize | (bb_hit(&z.one[1], s) as usize) << 1 | (bb_hit(&z.pawn[3], s) as usize) << 2 | (bb_hit(&z.one[3], s) as usize) << 3 | (bb_hit(&z.one[2], s) as usize) << 4 | (bb_hit(own, s) as usize) << 5 };
    let (fa, fb) = (bits(f, &z.one[0]), bits(q, if t == PAWN { &z.one[0] } else { &z.two }));
    let mut all = b.all; all[f >> 6] &= !(1u64 << (f & 63));
    let h = hits(g, ps, t, z.me as usize & 3, q, &all);
    let (e1, e3) = ((z.me as usize + 1) & 3, (z.me as usize + 3) & 3);
    let mut th = [u16::MAX; 8]; let mut n = 0;
    for w in 0..4usize { let mut x = h[w] & (b.occ[e1][w] | b.occ[e3][w]); while x != 0 && n < 8 {
        let s = w * 64 + x.trailing_zeros() as usize; x &= x - 1;
        let (v, o) = (b.sq[s * 2] as usize - 1, b.sq[s * 2 + 1] as usize);
        let far = (o == e3) as usize; let safe = (bb_hit(&z.one[1], s) || bb_hit(&z.one[3], s)) as usize; let known = bb_hit(&z.one[0], s) as usize;
        th[n] = ((((t as usize - 1) * 6 + v.min(5)) * 2 + far) * 2 + safe) as u16 * 2 + known as u16; n += 1;
    } }
    (t as usize - 1, fa, fb, th)
}

// ---- HALO 7: the finger itself. He looks at the whole board once (h: the sums of all pieces and of the last four moves) and then points: every quiet move gets a number, the logarithm of the chance
// that a much stronger player would choose it. It is attention: the board and the piece ask, the squares answer. Lessons: the best moves of Stockfish 4PC (school: work/finger). Costs about as much as one or two glances, not one glance for every move.
use crate::halo::{v::*, P16, ZERO};
pub const NS: usize = 6 * NUM_SQUARES;
pub struct Finger { pub f: Vec<f32>, pub th: Vec<f32>, pub pa: Vec<f32>, pub pb: Vec<f32>, pub g: Vec<f32>, pub e: Vec<P16>, pub d: Vec<P16>, pub w: Vec<P16>, pub c: [P16; 2], pub u: Vec<P16>, big: bool }
fn owns() -> &'static [[u8; NUM_SQUARES]; 4] {
    static T: std::sync::OnceLock<[[u8; NUM_SQUARES]; 4]> = std::sync::OnceLock::new();
    T.get_or_init(|| std::array::from_fn(|o| std::array::from_fn(|s| { let (r, c) = (s / 14, s % 14); (match o { 0 => s, 1 => (13 - c) * 14 + r, 2 => (13 - r) * 14 + 13 - c, _ => c * 14 + 13 - r }) as u8 })))
}
impl Finger {
    /// a: all numbers in the order of the school
    pub fn new(a: &[f32]) -> Option<Finger> {
        let n = [6 * 4096, NTH, NS, NS, 6 * NUM_SQUARES * NUM_SQUARES, NS * 32, NS * 32, 4 * NS * 32, 32, 4 * (NS + 1) * 32]; if a.len() != n.iter().sum::<usize>() { return None; }
        let mut at = 0; let mut cut = |k: usize| { let r = &a[at..at + n[k]]; at += n[k]; r }; let rows = |x: &[f32]| -> Vec<P16> { x.chunks(16).map(|c| { let mut q = ZERO; q.0.copy_from_slice(c); q }).collect() };
        let (f, th, pa, pb, g) = (cut(0).to_vec(), cut(1).to_vec(), cut(2).to_vec(), cut(3).to_vec(), cut(4).to_vec()); let (e, d, w, c, u) = (rows(cut(5)), rows(cut(6)), rows(cut(7)), rows(cut(8)), rows(cut(9)));
        let big = g.iter().any(|x| *x != 0.0); Some(Finger { f, th, pa, pb, g, e, d, w, c: [c[0], c[1]], u, big })
    }
    /// the whole board in 32 numbers. last: kind * 196 + own square of the last four moves (NS: not known)
    #[inline(always)]
    pub fn look(&self, b: &Board, turn: i8, last: &[usize; 4]) -> [P16; 2] {
        let ow = owns(); let (mut x, mut y) = (ld(&self.c[0]), ld(&self.c[1]));
        for o in 0..4usize { let rel = ((o + 4 - turn as usize) & 3) * NS; for w in 0..4usize { let mut z = b.occ[o][w]; while z != 0 { let s = w * 64 + z.trailing_zeros() as usize; z &= z - 1; let j = (rel + (b.sq[s * 2] as usize - 1) * NUM_SQUARES + ow[o][s] as usize) * 2; x = add(x, ld(&self.w[j])); y = add(y, ld(&self.w[j + 1])); } } }
        for (r, l) in last.iter().enumerate() { let j = (r * (NS + 1) + *l) * 2; x = add(x, ld(&self.u[j])); y = add(y, ld(&self.u[j + 1])); }
        let mut h = [ZERO; 2]; st(&mut h[0], relu(x)); st(&mut h[1], relu(y)); h
    }
    /// one quiet move: its number, and whether it attacks a king or something bigger than itself
    #[inline(always)]
    pub fn point(&self, b: &Board, z: &Maps, h: &[P16; 2], m: &Mv) -> (f32, bool) {
        let ow = &owns()[z.me as usize & 3]; let (t, fa, fb, th) = facts(b, z, m); let (a, q) = (ow[Board::idx(m.fr, m.fc)] as usize, ow[Board::idx(m.tr, m.tc)] as usize); let (i, j) = (t * NUM_SQUARES + a, t * NUM_SQUARES + q);
        let mut v = self.pa[i] + self.pb[j] + self.f[t * 4096 + fa * 64 + fb]; if self.big { v += self.g[i * NUM_SQUARES + q]; } let mut loud = false; let from = match t { 0 => 1, 1 | 2 => 3, 3 => 4, _ => 5 };
        for x in th { if x as usize >= NTH { break; } v += self.th[x as usize]; loud |= (x as usize / 8) % 6 >= from; }
        (v + sum(fma(ld(&h[0]), add(ld(&self.e[2 * j]), ld(&self.d[2 * i])), mul(ld(&h[1]), add(ld(&self.e[2 * j + 1]), ld(&self.d[2 * i + 1]))))), loud)
    }
    /// code of a move that was made: kind * 196 + square where it went, as player o sees it
    #[inline(always)] pub fn made(o: usize, pc: usize) -> usize { pc / NUM_SQUARES * NUM_SQUARES + owns()[o & 3][pc % NUM_SQUARES] as usize }
}
