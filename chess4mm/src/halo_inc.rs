//! HALO 1 the fast way: energy after a move = energy before + what the move has changed.
//!  Pos    who stands where and which lines are open, for every ply of the line being searched (the same for all four players)
//!  Step   what a move changes: connections that disappear or appear (i reaches j), pieces that change their vector
//!  View   the sums of one player's view (all vectors depend on who is to move): kept up to date in place, with a log to take changes back
//! The same numbers as halo.rs eval() (set_halo_check compares both on every board).
use crate::board::*;
use crate::halo::{one, v::*, Halo8, Mat, P16, ZERO, W};
use crate::thr::{next_two, pawn_to, steps, Lines, WALLS};

const N: usize = 64;                      // nobody
const NO: u16 = u16::MAX;                 // not on the board
pub const PLIES: usize = 160;
const ME: usize = 256;                    // connections one move can change (more: counted anew)

#[repr(align(64))]
#[derive(Clone, Copy)]
struct Six([P16; 6]);
#[derive(Clone, Copy, Default)]
struct Edge { i: u8, j: u8, f: u8, plus: bool, ci: u16, cj: u16 }          // i reaches j; f: 0 enemy, 1 friend; ci, cj: what stands where (code())
#[derive(Clone)]
struct Step { n: usize, e: [Edge; ME], m: usize, v: [(u8, u16, u16); 4] }
#[derive(Clone)]
struct Pos { slot: [u8; 256], sq: [u8; N], ty: [u8; N], ow: [u8; N], king: [u8; 4], l: Lines }
#[derive(Clone, Copy, Default)]
struct Rec { hash: u64, serial: u64, parent: u64, link: bool, ready: bool, pass: bool, base: bool, f: u8, t: u8, nt: u8, ep: u8, rf: u8, rt: u8 }
#[derive(Clone, Copy)]
struct Stop { ply: usize, serial: u64, log: usize, sp: P16, se: P16, tab: f32 }
type Row = [P16; 5];
struct View { z: [[P16; N]; 2], h: [P16; N], p: [P16; N], ev: [P16; N], sp: P16, se: P16, tab: f32, path: Vec<Stop>, log: Vec<Row>, who: Vec<u8> }

pub struct HaloInc {
    rec: Vec<Rec>, pos: Vec<Pos>, step: Vec<Step>, view: Vec<View>, next: u64,
    all: Vec<Six>,                        // for every piece on every square, side by side: psi, C psi + c, psi x law (4)
    pub check: bool, pub stat: [u64; 6], pub miss: f32,
}

#[inline(always)]
fn code(ty: u8, ow: u8, sq: u8) -> u16 { ((ty as u16) * 4 + ow as u16) * NUM_SQUARES as u16 + sq as u16 }
impl Pos {
    #[inline(always)]
    fn code(&self, i: usize) -> u16 { code(self.ty[i & 63], self.ow[i & 63], self.sq[i & 63]) }
    fn empty() -> Pos { Pos { slot: [N as u8; 256], sq: [255; N], ty: [0; N], ow: [0; N], king: [N as u8; 4], l: WALLS } }
    /// from the board; false: too many pieces
    fn read(&mut self, b: &Board) -> bool {
        *self = Pos::empty();
        let mut n = 0usize;
        for o in 0..4usize { for w in 0..4usize { let mut x = b.occ[o][w]; while x != 0 {
            let s = w * 64 + x.trailing_zeros() as usize; x &= x - 1;
            if n >= N { return false; }
            let t = b.sq[s * 2] as u8 - 1;
            self.sq[n] = s as u8; self.ty[n] = t; self.ow[n] = o as u8; self.slot[s] = n as u8;
            if t == 5 { self.king[o] = n as u8; }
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
/// square s: `old` stood there, `new` stands there now (N: nobody). Writes down every connection that changes, then the change itself.
/// (while this runs, old and new carry the square and the kind that belong to s)
#[inline(always)]
fn visit(p: &mut Pos, st: &mut Step, s: usize, old: usize, new: usize) {
    let (tg, pt) = (steps(), pawn_to());
    let (r, c) = (s / 14, s % 14);
    macro_rules! edge { ($i:expr, $j:expr, $plus:expr) => {{ let (i, j) = ($i, $j); if st.n < ME { st.e[st.n] = Edge { i: i as u8, j: j as u8, f: ((p.ow[i & 63] ^ p.ow[j & 63]) & 1) ^ 1, plus: $plus, ci: p.code(i), cj: p.code(j) }; } st.n += 1; }} }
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
    for &q in &tg[0][s] {
        let k = p.slot[q as usize] as usize;
        if k >= N { continue; }
        if p.ty[k] == 1 { if old < N { edge!(k, old, false); } if new < N { edge!(k, new, true); } }
        if to == 1 { edge!(old, k, false); }
        if tn == 1 { edge!(new, k, true); }
    }
    for &q in &tg[1][s] {
        let k = p.slot[q as usize] as usize;
        if k >= N { continue; }
        let hits = |o: u8, from: usize, at: u8| -> bool { let t = &pt[(o as usize & 3) * NUM_SQUARES + from]; t[0] == at || t[1] == at };
        if p.ty[k] == 5 || (p.ty[k] == 0 && hits(p.ow[k], q as usize, s as u8)) { if old < N { edge!(k, old, false); } if new < N { edge!(k, new, true); } }
        if to == 5 || (to == 0 && hits(p.ow[old & 63], s, q)) { edge!(old, k, false); }
        if tn == 5 || (tn == 0 && hits(p.ow[new & 63], s, q)) { edge!(new, k, true); }
    }
    if (old < N) != (new < N) { flip(&mut p.l, s, new < N); }
    p.slot[s] = new as u8;
}

impl View {
    fn new() -> View { View { z: [[ZERO; N]; 2], h: [ZERO; N], p: [ZERO; N], ev: [ZERO; N], sp: ZERO, se: ZERO, tab: 0.0, path: Vec::with_capacity(PLIES), log: Vec::with_capacity(PLIES * 24), who: Vec::with_capacity(PLIES * 24) } }
    #[inline(always)]
    fn touch(&mut self, j: usize, dirty: &mut u64) {
        if *dirty >> j & 1 == 0 {
            *dirty |= 1 << j;
            let n = self.log.len();
            if n == self.log.capacity() { self.log.reserve(1024); }
            // (written straight into the free place behind the last row)
            unsafe { let r = &mut *self.log.as_mut_ptr().add(n); st(&mut r[0], ld(&self.z[0][j])); st(&mut r[1], ld(&self.z[1][j])); st(&mut r[2], ld(&self.h[j])); st(&mut r[3], ld(&self.p[j])); st(&mut r[4], ld(&self.ev[j])); self.log.set_len(n + 1); }
            self.who.push(j as u8);
        }
    }
    /// takes back the last jump
    #[inline(always)]
    fn back(&mut self) {
        let s = self.path.pop().unwrap();
        let View { z, h, p, ev, log, who, .. } = self;
        let [z0, z1] = z;
        for (r, j) in log[s.log..].iter().zip(who[s.log..].iter()) { let j = *j as usize & 63; st(&mut z0[j], ld(&r[0])); st(&mut z1[j], ld(&r[1])); st(&mut h[j], ld(&r[2])); st(&mut p[j], ld(&r[3])); st(&mut ev[j], ld(&r[4])); }
        log.truncate(s.log); who.truncate(s.log);
        self.sp = s.sp; self.se = s.se; self.tab = s.tab;
    }
    /// the pieces in `dirty` once more: micro step and energy
    #[inline(always)]
    fn again(&mut self, w: &Halo8, all6: &[Six], p: &Pos, v: usize, mut dirty: u64) {
        let ix = &w.idx[v * 4704..(v + 1) * 4704];
        let (q0, wr, wi, w3) = (ld(&w.q0), [ld(&w.wr[0]), ld(&w.wr[1])], [ld(&w.wi[0]), ld(&w.wi[1])], [ld(&w.w3[0]), ld(&w.w3[1]), ld(&w.w3[2])]);
        let (mut sp, mut se) = (ld(&self.sp), ld(&self.se));
        while dirty != 0 {
            let j = dirty.trailing_zeros() as usize & 63; dirty &= dirty - 1;
            sp = sub(sp, ld(&self.p[j])); se = sub(se, ld(&self.ev[j]));
            if p.sq[j] == 255 { self.z[0][j] = ZERO; self.z[1][j] = ZERO; self.h[j] = ZERO; self.p[j] = ZERO; self.ev[j] = ZERO; continue; }
            let mut x = ZERO;
            st(&mut x, relu(ld(&self.h[j])));
            let y = one(&x, &w.b, ld(&all6[ix[p.code(j) as usize] as usize].0[0]));
            let kind = ((p.ow[j] as usize + 4 - v) & 3) * 6 + p.ty[j] as usize;
            let (a, c) = (ld(&self.z[0][j]), ld(&self.z[1][j]));
            let d = fma(wr[0], a, fma(wi[0], swap(a), fma(wr[1], c, mul(wi[1], swap(c)))));
            let mut e = mul(y, add(d, fma(q0, y, ld(&w.l[kind.min(23)]))));
            e = fma(a, fma(w3[0], a, mul(w3[2], c)), e);
            e = fma(mul(w3[1], c), c, e);
            st(&mut self.p[j], y); st(&mut self.ev[j], e);
            sp = add(sp, y); se = add(se, e);
        }
        st(&mut self.sp, sp); st(&mut self.se, se);
    }
    /// from the start: every piece, every connection
    fn fresh(&mut self, w: &Halo8, all6: &[Six], p: &Pos, v: usize, ply: usize, serial: u64) {
        let ix = &w.idx[v * 4704..(v + 1) * 4704];
        self.path.clear(); self.log.clear(); self.who.clear();
        self.z = [[ZERO; N]; 2]; self.h = [ZERO; N]; self.p = [ZERO; N]; self.ev = [ZERO; N]; self.sp = ZERO; self.se = ZERO; self.tab = 0.0;
        let mut all = 0u64;
        for i in 0..N { if p.sq[i] != 255 { let t = ix[p.code(i) as usize] as usize; self.h[i] = all6[t].0[1]; self.tab += w.tab[t]; all |= 1 << i; } }
        let (tg, pt) = (steps(), pawn_to());
        for i in 0..N {
            if p.sq[i] == 255 { continue; }
            let (s, ty) = (p.sq[i] as usize, p.ty[i]);
            let (r, c) = (s / 14, s % 14);
            let (ri, ci) = (r as i32, c as i32);
            let mut hit = |q: usize| { let j = p.slot[q & 255] as usize; if j < N { let f = (((p.ow[i] ^ p.ow[j]) & 1) ^ 1) as usize; let (a, b) = (ix[p.code(i) as usize] as usize, ix[p.code(j) as usize] as usize); st2(&mut self.z[f][j], ld(&all6[a].0[0]), true); st2(&mut self.h[j], ld(&all6[a].0[2 + f]), true); st2(&mut self.h[i], ld(&all6[b].0[4 + f]), true); } };
            match ty {
                0 => for &q in &pt[(p.ow[i] as usize & 3) * NUM_SQUARES + s] { hit(q as usize); },
                1 | 5 => for &q in &tg[(ty == 5) as usize][s] { hit(q as usize); },
                _ => {
                    if ty != 2 { let (x, y) = next_two(p.l.row[r], c); if x >= 0 { hit((ri * 14 + x) as usize); } if y >= 0 { hit((ri * 14 + y) as usize); } let (x, y) = next_two(p.l.col[c], r); if x >= 0 { hit((x * 14 + ci) as usize); } if y >= 0 { hit((y * 14 + ci) as usize); } }
                    if ty != 3 { let d = ri - ci; let (x, y) = next_two(p.l.up[r + 13 - c], c); if x >= 0 { hit(((d + x) * 14 + x) as usize); } if y >= 0 { hit(((d + y) * 14 + y) as usize); } let d = ri + ci; let (x, y) = next_two(p.l.dn[r + c], c); if x >= 0 { hit(((d - x) * 14 + x) as usize); } if y >= 0 { hit(((d - y) * 14 + y) as usize); } }
                }
            }
        }
        self.again(w, all6, p, v, all);
        self.path.push(Stop { ply, serial, log: 0, sp: ZERO, se: ZERO, tab: 0.0 });
    }
}
#[inline(always)]
fn st2(p: &mut P16, x: V, plus: bool) { let y = if plus { add(ld(p), x) } else { sub(ld(p), x) }; st(p, y); }

impl HaloInc {
    pub fn new(w: &Halo8) -> HaloInc {
        let mk = |a: &Mat| -> Vec<P16> { w.p0.iter().map(|p| { let mut o = ZERO; st(&mut o, one(p, a, zero())); o }).collect() };
        HaloInc { rec: vec![Rec::default(); PLIES], pos: vec![Pos::empty(); PLIES], step: vec![Step { n: 0, e: [Edge::default(); ME], m: 0, v: [(0, 0, 0); 4] }; PLIES], view: (0..4).map(|_| View::new()).collect(), next: 1, all: { let q = [mk(&w.law[0]), mk(&w.law[1]), mk(&w.law[2]), mk(&w.law[3])]; (0..w.p0.len()).map(|t| Six([w.p0[t], w.base[t], q[0][t], q[1][t], q[2][t], q[3][t]])).collect() }, check: false, stat: [0; 6], miss: 0.0 }
    }
    /// a new search starts here
    pub fn root(&mut self, b: &Board) { self.next += 1; self.rec[0] = Rec { hash: b.hash, serial: self.next, base: true, ready: self.pos[0].read(b), ..Default::default() }; }
    #[inline(always)]
    pub fn push(&mut self, ply: usize, b: &Board, u: &Undo) {
        let c = ply + 1;
        if c >= PLIES { return; }
        let (fi, ti, _, _, parent) = Board::undo_parts(u);
        self.next += 1;
        let up = self.rec[ply];
        let (rf, rt) = match Board::undo_castle(u) { Some((a, z)) => (a as u8, z as u8), None => (255, 255) };
        self.rec[c] = Rec { hash: b.hash, serial: self.next, parent: up.serial, link: up.hash == parent, ready: false, pass: false, base: false, f: fi as u8, t: ti as u8, nt: b.sq[ti * 2] as u8 - 1, ep: match Board::undo_ep(u) { Some((q, _)) => q as u8, None => 255 }, rf, rt };
    }
    #[inline(always)]
    pub fn pass(&mut self, ply: usize, b: &Board) {
        let c = ply + 1;
        if c >= PLIES { return; }
        self.next += 1;
        let up = self.rec[ply];
        self.rec[c] = Rec { hash: b.hash, serial: self.next, parent: up.serial, link: up.hash == b.hash, pass: true, ..Default::default() };
    }
    /// pos and step of ply q from those of the ply before. false: this cannot be told as a change
    fn make(&mut self, q: usize) -> bool {
        let r = self.rec[q];
        let (lo, hi) = self.pos.split_at_mut(q);
        let (was, p, st) = (&lo[q - 1], &mut hi[0], &mut self.step[q]);
        *p = was.clone();
        st.n = 0; st.m = 0;
        if r.pass { self.rec[q].ready = true; return true; }
        let (f, t) = (r.f as usize, r.t as usize);
        let i = p.slot[f] as usize;
        if i >= N { return false; }
        macro_rules! gone { ($s:expr) => {{ let c = p.slot[$s] as usize; if c < N { let old = p.code(c); st.v[st.m & 3] = (c as u8, old, NO); st.m += 1; } c }} }
        macro_rules! dead { ($c:expr) => {{ let c = $c; if c < N { if p.ty[c] == 5 { p.king[p.ow[c] as usize & 3] = N as u8; } p.sq[c] = 255; } }} }
        if r.ep != 255 { let c = gone!(r.ep as usize); if c < N { visit(p, st, r.ep as usize, c, N); dead!(c); } }
        let old = p.code(i);
        visit(p, st, f, i, N);
        let rook = if r.rf != 255 { p.slot[r.rf as usize] as usize } else { N };
        let c = gone!(t);
        p.sq[i] = t as u8; p.ty[i] = r.nt;
        visit(p, st, t, c, i);
        dead!(c);
        st.v[st.m & 3] = (i as u8, old, p.code(i)); st.m += 1;
        if rook < N {
            let old = p.code(rook);
            visit(p, st, r.rf as usize, rook, N);
            p.sq[rook] = r.rt;
            visit(p, st, r.rt as usize, N, rook);
            st.v[st.m & 3] = (rook as u8, old, p.code(rook)); st.m += 1;
        }
        if st.n > ME || st.m > 4 { return false; }
        self.rec[q].ready = true;
        true
    }
    /// view v goes forward from ply a to ply z in one jump
    fn jump(&mut self, w: &Halo8, v: usize, a: usize, z: usize) {
        let ix = &w.idx[v * 4704..(v + 1) * 4704];
        let x = &mut self.view[v];
        x.path.push(Stop { ply: z, serial: self.rec[z].serial, log: x.log.len(), sp: x.sp, se: x.se, tab: x.tab });
        let mut dirty = 0u64;
        for q in a + 1..=z {
            let s = &self.step[q];
            for e in &s.e[..s.n.min(ME)] {
                let (i, j, f) = (e.i as usize & 63, e.j as usize & 63, e.f as usize & 1);
                x.touch(i, &mut dirty); x.touch(j, &mut dirty);
                let (ti, tj) = (ix[e.ci as usize] as usize, ix[e.cj as usize] as usize);
                let (a6, b6) = (&self.all[ti].0, &self.all[tj].0);
                st2(&mut x.z[f][j], ld(&a6[0]), e.plus);
                st2(&mut x.h[j], ld(&a6[2 + f]), e.plus);
                st2(&mut x.h[i], ld(&b6[4 + f]), e.plus);
            }
            for &(j, old, new) in &s.v[..s.m.min(4)] {
                let j = j as usize & 63;
                x.touch(j, &mut dirty);
                if old != NO { let t = ix[old as usize] as usize; st2(&mut x.h[j], ld(&self.all[t].0[1]), false); x.tab -= w.tab[t]; }
                if new != NO { let t = ix[new as usize] as usize; st2(&mut x.h[j], ld(&self.all[t].0[1]), true); x.tab += w.tab[t]; }
            }
        }
        x.again(w, &self.all, &self.pos[z], v, dirty);
    }
    /// hundredths of a pawn, the mover's view; None: not possible here (then halo.rs does it)
    pub fn eval(&mut self, w: &Halo8, b: &Board, turn: i8, ply: usize) -> Option<f32> {
        if ply >= PLIES { return None; }
        let v = turn as usize & 3;
        // the positions of the line up to here
        if self.rec[ply].hash != b.hash || !(self.rec[ply].ready || self.rec[ply].link) { self.next += 1; self.rec[ply] = Rec { hash: b.hash, serial: self.next, base: true, ready: self.pos[ply].read(b), ..Default::default() }; self.stat[1] += 1; if !self.rec[ply].ready { return None; } }
        let good = |rec: &Vec<Rec>, q: usize| q > 0 && rec[q].link && !rec[q].base && rec[q - 1].serial == rec[q].parent;
        if !self.rec[ply].ready {
            let mut k = ply;
            while !self.rec[k].ready && good(&self.rec, k) { k -= 1; }
            let mut ok = self.rec[k].ready;
            if ok { for q in k + 1..=ply { if !self.make(q) { ok = false; break; } } }
            if !ok { self.next += 1; self.rec[ply] = Rec { hash: b.hash, serial: self.next, base: true, ready: self.pos[ply].read(b), ..Default::default() }; self.stat[1] += 1; if !self.rec[ply].ready { return None; } }
        }
        // the sums of this view: back to the last common ply, then forward
        while let Some(s) = self.view[v].path.last() { if s.ply > ply || self.rec[s.ply].serial != s.serial { if self.view[v].path.len() == 1 { self.view[v].path.clear(); } else { self.view[v].back(); } } else { break; } }
        let mut from = match self.view[v].path.last() { Some(s) => s.ply, None => usize::MAX };
        if from != usize::MAX { let mut q = ply; while q > from { if !good(&self.rec, q) || !self.rec[q].ready { from = usize::MAX; break; } q -= 1; } }
        if from == usize::MAX {
            // from the start, at the lowest ply that is linked to this one: the brothers need it too
            let mut k = ply;
            while good(&self.rec, k) && self.rec[k - 1].ready { k -= 1; }
            let s = self.rec[k].serial;
            self.view[v].fresh(w, &self.all, &self.pos[k], v, k, s);
            self.stat[2] += 1;
            from = k;
        }
        if from + 1 < ply { self.jump(w, v, from, ply - 1); self.stat[3] += 1; from = ply - 1; }
        if from < ply { self.jump(w, v, from, ply); self.stat[4] += 1; }
        self.stat[0] += 1;
        // the whole board
        let x = &self.view[v];
        let mut u = ZERO;
        st(&mut u, mul(ld(&x.sp), all(0.125)));
        let mut acc = fma(ld(&u), one(&u, &w.qp, ld(&w.lp)), ld(&x.se));
        let mut g = one(&u, &w.wm, ld(&w.hg0));
        for k in 0..4usize { let i = self.pos[ply].king[(v + k) & 3] as usize; if i < N { g = one(&x.p[i], &w.kg[k], g); } }
        let mut hg = ZERO;
        st(&mut hg, relu(g));
        let g = one(&hg, &w.bg, ld(&w.g0));
        acc = fma(g, fma(g, ld(&w.q1), ld(&w.lg)), acc);
        let e = (w.o + x.tab + sum(acc)) * 100.0;
        if self.check { let f = w.eval(b, turn); let d = (e - f).abs(); if d > self.miss { self.miss = d; } if d > 0.5 { self.stat[5] += 1; } }
        Some(e)
    }
}
const _: () = assert!(W == 16);
