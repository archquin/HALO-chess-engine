//! 16: threats as facts for the quick score: which pieces every player could win now, how free his pieces are, whom he attacks near the kings.
//! Everything comes from attack maps (bit boards). Order: the player to move, the next one, his partner, the last one.
use crate::board::*;

pub const NT: usize = 10;            // facts per player
pub const NF: usize = 4 * NT;

type B4 = [u64; 4];
#[inline(always)] fn or(a: &mut B4, b: &B4) { for w in 0..4 { a[w] |= b[w]; } }
#[inline(always)] fn cnt(a: &B4) -> u32 { a[0].count_ones() + a[1].count_ones() + a[2].count_ones() + a[3].count_ones() }

/// The squares a line piece on `s` attacks along ray `d` (the first piece it meets included).
#[inline(always)]
pub fn ray_att(g: &Geometry, d: usize, s: usize, occ: &B4) -> B4 {
    let mut r = g.info[s].0[d];
    if let Some(k) = first_on_ray(g, d, s, occ) { let q = &g.info[k].0[d]; for w in 0..4 { r[w] &= !q[w]; } }
    r
}

/// [player][type - 1] -> every square his pieces of this type attack
pub fn maps(b: &Board) -> [[B4; 6]; 4] {
    let g = geo();
    let mut m = [[[0u64; 4]; 6]; 4];
    for p in 0..4usize {
        for w in 0..4usize {
            let mut x = b.occ[p][w];
            while x != 0 {
                let s = w * 64 + x.trailing_zeros() as usize;
                x &= x - 1;
                let t = b.sq[s * 2];
                match t {
                    PAWN => for d in 4..8usize { if g.walk[s].1[d] != 0 && crate::search::pawn_attacks_dir(p as i8, d) { let q = g.walk[s].0[d][0] as usize; m[p][0][q >> 6] |= 1u64 << (q & 63); } },
                    KNIGHT => or(&mut m[p][1], &g.info[s].0[10]),
                    KING => or(&mut m[p][5], &g.info[s].0[11]),
                    BISHOP | ROOK | QUEEN => {
                        let (lo, hi) = match t { BISHOP => (4, 8), ROOK => (0, 4), _ => (0, 8) };
                        for d in lo..hi { let r = ray_att(g, d, s, &b.all); or(&mut m[p][t as usize - 1], &r); }
                    }
                    _ => {}
                }
            }
        }
    }
    m
}

pub fn facts(b: &Board, turn: i8) -> [u8; NF] {
    let g = geo();
    let m = maps(b);
    let mut all = [[0u64; 4]; 4];
    for p in 0..4 { for t in 0..6 { or(&mut all[p], &m[p][t]); } }
    let y = &b.tbb;
    let mut out = [0u8; NF];
    for k in 0..4usize {
        let p = (turn as usize + k) & 3;
        let (v1, v2) = ((p + 1) & 3, (p + 3) & 3);           // the other team
        let mut foe = [0u64; 4];
        let mut open = [0u64; 4];                            // he hits it and nobody protects it
        let mut own = [0u64; 4];
        let mut pw = [0u64; 4];
        for w in 0..4 { foe[w] = b.occ[v1][w] | b.occ[v2][w]; open[w] = all[p][w] & !(all[v1][w] | all[v2][w]); own[w] = b.occ[p][w] | b.occ[(p + 2) & 3][w]; pw[w] = m[v1][0][w] | m[v2][0][w]; }
        let (mut q, mut r, mut mi, mut pa) = ([0u64; 4], [0u64; 4], [0u64; 4], [0u64; 4]);
        for w in 0..4 {
            let small = m[p][0][w] | m[p][1][w] | m[p][2][w];
            q[w] = foe[w] & y[QUEEN as usize][w] & (small | m[p][3][w] | open[w]);
            r[w] = foe[w] & y[ROOK as usize][w] & (small | open[w]);
            mi[w] = foe[w] & (y[KNIGHT as usize][w] | y[BISHOP as usize][w]) & (m[p][0][w] | open[w]);
            pa[w] = foe[w] & y[PAWN as usize][w] & open[w];
        }
        let o = &mut out[k * NT..(k + 1) * NT];
        o[0] = cnt(&q) as u8; o[1] = cnt(&r) as u8; o[2] = cnt(&mi) as u8; o[3] = cnt(&pa) as u8;
        for (j, t) in [KNIGHT, BISHOP, ROOK, QUEEN].iter().enumerate() {
            let a = &m[p][*t as usize - 1];
            let mut c = [0u64; 4];
            for w in 0..4 { c[w] = a[w] & !own[w] & !pw[w]; }
            o[4 + j] = cnt(&c) as u8;
        }
        for v in [v1, v2] {
            let ks = b.king_pos[v];
            if ks < 0 { continue; }
            if bb_hit(&all[p], ks as usize) { o[8] += 1; }
            let n = &g.info[ks as usize].0[11];
            let mut c = [0u64; 4];
            for w in 0..4 { c[w] = n[w] & all[p][w]; }
            o[9] += cnt(&c) as u8;
        }
    }
    out
}

/// The facts -> how much better (or worse) the player to move stands than the quick score says (score units). A straight line, or a small net.
#[derive(Clone, Default)]
pub struct ThrNet { pub h: usize, pub h2: usize, pub scale: Vec<f32>, pub w: [Vec<f32>; 3], pub b: [Vec<f32>; 3] }
impl ThrNet {
    pub fn eval(&self, b: &Board, turn: i8) -> f32 {
        let f = facts(b, turn);
        let mut x = [0f32; NF];
        for i in 0..NF { x[i] = f[i] as f32 * self.scale[i]; }
        let y = if self.h == 0 { let mut s = self.b[0][0]; for i in 0..NF { s += self.w[0][i] * x[i]; } s } else {
            let mut a = [0f32; 64];
            for j in 0..self.h { let w = &self.w[0][j * NF..(j + 1) * NF]; let mut s = self.b[0][j]; for i in 0..NF { s += w[i] * x[i]; } a[j] = s.max(0.0); }
            if self.h2 == 0 { let mut s = self.b[1][0]; for j in 0..self.h { s += self.w[1][j] * a[j]; } s } else {
                let mut c = [0f32; 64];
                for k in 0..self.h2 { let w = &self.w[1][k * self.h..(k + 1) * self.h]; let mut s = self.b[1][k]; for j in 0..self.h { s += w[j] * a[j]; } c[k] = s.max(0.0); }
                let mut s = self.b[2][0]; for k in 0..self.h2 { s += self.w[2][k] * c[k]; } s
            }
        };
        4.0 * (y / 4.0).tanh()
    }
}

// ── the fast version ─────────────────────────────────────────────────────
// Only what a straight line needs: what the next player, the partner and the last player could win (queens, rooks, bishops and knights), and whom they check.
pub const NL: usize = 12;            // [next, partner, last] x [queen, rook, bishop or knight, checked kings]
#[inline(always)] fn shl(x: &B4, n: u32) -> B4 { [x[0] << n, x[1] << n | x[0] >> (64 - n), x[2] << n | x[1] >> (64 - n), x[3] << n | x[2] >> (64 - n)] }
#[inline(always)] fn shr(x: &B4, n: u32) -> B4 { [x[0] >> n | x[1] << (64 - n), x[1] >> n | x[2] << (64 - n), x[2] >> n | x[3] << (64 - n), x[3] >> n] }
#[inline(always)] fn and(a: &B4, b: &B4) -> B4 { [a[0] & b[0], a[1] & b[1], a[2] & b[2], a[3] & b[3]] }
const fn columns(c: usize) -> B4 { let mut m = [0u64; 4]; let mut r = 0; while r < 14 { let i = r * 14 + c; m[i >> 6] |= 1u64 << (i & 63); r += 1; } m }
const LEFT: B4 = columns(0);
const RIGHT: B4 = columns(13);

/// Every square the pawns of one player attack.
#[inline(always)]
fn pawn_hits(x: &B4, p: usize) -> B4 {
    let (mut l, mut r) = (*x, *x);                       // (pawns that can step one column to the left, to the right)
    for w in 0..4 { l[w] &= !LEFT[w]; r[w] &= !RIGHT[w]; }
    let (a, b) = match p { 0 => (shr(&l, 15), shr(&r, 13)), 2 => (shl(&l, 13), shl(&r, 15)), 1 => (shl(&r, 15), shr(&r, 13)), _ => (shl(&l, 13), shr(&l, 15)) };
    [a[0] | b[0], a[1] | b[1], a[2] | b[2], a[3] | b[3]]
}

pub fn line_facts(b: &Board, turn: i8) -> [u8; NL] { line_facts_of(b, turn, &[1, 2, 3]) }
/// The same for some of the attackers only (1 = the next player, 2 = the partner, 3 = the last one).
pub fn line_facts_of(b: &Board, turn: i8, who: &[usize]) -> [u8; NL] {
    let (g, y) = (geo(), &b.tbb);
    let (yp, yn, yb, yr, yq, yk) = (&y[PAWN as usize], &y[KNIGHT as usize], &y[BISHOP as usize], &y[ROOK as usize], &y[QUEEN as usize], &y[KING as usize]);
    let mut out = [0u8; NL];
    for &k in who {
        let p = (turn as usize + k) & 3;
        let own = &b.occ[p];
        let (mut v, mut big) = ([0u64; 4], [0u64; 4]);   // what he can hit: everything but pawns; rooks and queens
        for w in 0..4 { let foe = b.occ[(p + 1) & 3][w] | b.occ[(p + 3) & 3][w]; big[w] = foe & (yr[w] | yq[w]); v[w] = big[w] | foe & (yn[w] | yb[w] | yk[w]); }
        let mut any = [0u64; 4];                         // hit by him
        let mut won = and(&pawn_hits(&and(own, yp), p), &v);          // ... by something smaller
        for w in 0..4usize {
            let mut x = own[w] & (yn[w] | yb[w] | yr[w] | yq[w] | yk[w]);
            while x != 0 {
                let s = w * 64 + x.trailing_zeros() as usize;
                x &= x - 1;
                let (i, t) = (&g.info[s].0, b.sq[s * 2]);
                let (lo, hi) = match t {
                    KNIGHT => { let a = and(&i[10], &v); for z in 0..4 { any[z] |= a[z]; won[z] |= a[z] & big[z]; } continue; }
                    KING => { let a = and(&i[11], &v); for z in 0..4 { any[z] |= a[z]; } continue; }
                    BISHOP => (4usize, 8usize), ROOK => (0, 4), _ => (0, 8),
                };
                if t != QUEEN && !bb_any_and(&i[if t == ROOK { 8 } else { 9 }], &v) { continue; }
                for d in lo..hi {
                    if !bb_any_and(&i[d], &v) { continue; }
                    if let Some(h) = first_on_ray(g, d, s, &b.all) {
                        let (z, m) = (h >> 6, 1u64 << (h & 63));
                        if v[z] & m == 0 { continue; }
                        any[z] |= m;
                        if match t { BISHOP => big[z] & m != 0, ROOK => yq[z] & m != 0, _ => false } { won[z] |= m; }
                    }
                }
            }
        }
        let o = &mut out[(k - 1) * 4..k * 4];
        let team = if p & 1 == 0 { 0b1010u8 } else { 0b0101 };        // (the victims' team)
        for z in 0..4usize {
            o[3] += ((any[z] | won[z]) & yk[z]).count_ones() as u8;
            let mut c = any[z] & !won[z] & !yk[z];
            while c != 0 { let h = z * 64 + c.trailing_zeros() as usize; let m = c & c.wrapping_neg(); c &= c - 1; if !b.attacked_by_set(h, team) { won[z] |= m; } }
            o[0] += (won[z] & yq[z]).count_ones() as u8;
            o[1] += (won[z] & yr[z]).count_ones() as u8;
            o[2] += (won[z] & (yn[z] | yb[z])).count_ones() as u8;
        }
    }
    out
}

// ── 18: the field ────────────────────────────────────────────────────────
/// Every piece shines on the squares it reaches, other pieces throw a shadow. Who reaches whom (kind x kind), and for every piece: the
/// cheapest enemy that hits it and how many friends stand behind it (field/law.c, the terms 3 and 5). Kind = place in the order of play seen
/// from the mover x 6 + piece. Values in hundredths of a pawn, like the big net's.
#[derive(Clone)]
pub struct Field { pub who: [f32; 576], pub three: [f32; 504], pub cx: Option<CxField> }
pub fn pawn_to() -> &'static [[u8; 2]; 4 * NUM_SQUARES] {
    static T: std::sync::OnceLock<Box<[[u8; 2]; 4 * NUM_SQUARES]>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let g = geo();
        let mut t = Box::new([[255u8; 2]; 4 * NUM_SQUARES]);
        for p in 0..4usize { for s in 0..NUM_SQUARES { let mut n = 0; for d in 4..8usize { if g.walk[s].1[d] != 0 && crate::search::pawn_attacks_dir(p as i8, d) { t[p * NUM_SQUARES + s][n] = g.walk[s].0[d][0]; n += 1; } } } }
        t
    })
}

/// where a knight (0) and a king (1) can go from every square: 8 squares each, 255 = off the board
pub fn steps() -> &'static [[[u8; 8]; NUM_SQUARES]; 2] {
    static T: std::sync::OnceLock<Box<[[[u8; 8]; NUM_SQUARES]; 2]>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let g = geo();
        let mut t = Box::new([[[255u8; 8]; NUM_SQUARES]; 2]);
        for f in 0..2usize { for s in 0..NUM_SQUARES { let a = &g.info[s].0[if f == 0 { 10 } else { 11 }]; let mut n = 0; for z in 0..4usize { let mut h = a[z]; while h != 0 && n < 8 { t[f][s][n] = (z * 64 + h.trailing_zeros() as usize) as u8; h &= h - 1; n += 1; } } } }
        t
    })
}

/// 18: rows, columns and diagonals as small bit rows: the next piece on both sides comes from two bit counts. The cut-off corners count as walls.
#[derive(Clone)]
pub struct Lines { pub row: [u16; 14], pub col: [u16; 14], pub up: [u16; 27], pub dn: [u16; 27] }
const fn walls() -> Lines {
    let mut l = Lines { row: [0; 14], col: [0; 14], up: [0; 27], dn: [0; 27] };
    let mut r = 0usize;
    while r < 14 { let mut c = 0usize; while c < 14 { if (r < 3 || r > 10) && (c < 3 || c > 10) { l.row[r] |= 1 << c; l.col[c] |= 1 << r; l.up[r + 13 - c] |= 1 << c; l.dn[r + c] |= 1 << c; } c += 1; } r += 1; }
    l
}
pub const WALLS: Lines = walls();
#[inline(always)]
pub fn next_two(x: u16, i: usize) -> (i32, i32) {
    let x = x as u32;
    let lo = 31 - (x & ((1u32 << i) - 1)).leading_zeros() as i32;
    let up = x >> (i + 1);
    (lo, if up == 0 { -1 } else { (i + 1) as i32 + up.trailing_zeros() as i32 })
}
/// every piece: square, kind of piece 0..5, place in the order of play from the mover; and in `slot` which piece stands on a square (255: none)
#[inline(always)]
pub fn all_pieces(b: &Board, t4: usize, slot: &mut [u8; 256], list: &mut [(u8, u8, u8); 80], l: &mut Lines) -> usize {
    let mut n = 0usize;
    for k in 0..4usize {
        let o = &b.occ[(t4 + k) & 3];
        for w in 0..4usize {
            let mut x = o[w];
            while x != 0 && n < 80 {
                let s = w * 64 + x.trailing_zeros() as usize;
                x &= x - 1;
                let (r, c) = (s / 14, s % 14);
                l.row[r] |= 1 << c; l.col[c] |= 1 << r; l.up[r + 13 - c] |= 1 << c; l.dn[r + c] |= 1 << c;
                slot[s] = n as u8;
                list[n] = (s as u8, b.sq[s * 2] as u8 - 1, k as u8);
                n += 1;
            }
        }
    }
    n
}
/// calls $put!(square) for every piece that the piece ($s, $ty, player $p) reaches
macro_rules! reach { ($b:expr, $g:expr, $pt:expr, $l:expr, $s:expr, $ty:expr, $p:expr, $put:ident) => {{
    match $ty {
        0 => for q in $pt[$p * NUM_SQUARES + $s] { if q != 255 && $b.sq[q as usize * 2] != EMPTY { $put!(q as usize); } },
        1 | 5 => { let a = &$g.info[$s].0[if $ty == 1 { 10 } else { 11 }]; for z in 0..4usize { let mut h = a[z] & $b.all[z]; while h != 0 { let q = z * 64 + h.trailing_zeros() as usize; h &= h - 1; $put!(q); } } }
        _ => {
            let (r, c) = ($s / 14, $s % 14);
            if $ty != 2 {
                let (x, y) = next_two($l.row[r], c);
                if x >= 0 { $put!(r * 14 + x as usize); }
                if y >= 0 { $put!(r * 14 + y as usize); }
                let (x, y) = next_two($l.col[c], r);
                if x >= 0 { $put!(x as usize * 14 + c); }
                if y >= 0 { $put!(y as usize * 14 + c); }
            }
            if $ty != 3 {
                let (x, y) = next_two($l.up[r + 13 - c], c);
                if x >= 0 { $put!((r + x as usize - c) * 14 + x as usize); }
                if y >= 0 { $put!((r + y as usize - c) * 14 + y as usize); }
                let (x, y) = next_two($l.dn[r + c], c);
                if x >= 0 { $put!((r + c - x as usize) * 14 + x as usize); }
                if y >= 0 { $put!((r + c - y as usize) * 14 + y as usize); }
            }
        }
    }
}} }
impl Field {
    pub fn eval(&self, b: &Board, turn: i8) -> f32 {
        if let Some(c) = &self.cx { return c.eval(b, turn); }
        let (g, pt, t4) = (geo(), pawn_to(), turn as usize & 3);
        let (mut slot, mut list, mut l) = ([255u8; 256], [(0u8, 0u8, 0u8); 80], WALLS);
        let n = all_pieces(b, t4, &mut slot, &mut list, &mut l);
        let mut hit = [[7u8, 7, 0, 0]; 80];                // [piece]: cheapest that hits it (team of the mover, the others), how many
        let mut v = 0f32;
        for i in 0..n {
            let (s, ty, k) = (list[i].0 as usize, list[i].1, list[i].2 as usize);
            let row = &self.who[(k * 6 + ty as usize) * 24..(k * 6 + ty as usize) * 24 + 24];
            let m = k & 1;
            macro_rules! put { ($q:expr) => {{
                let j = slot[$q & 255] as usize;
                if j < 80 {
                    v += row[(list[j].2 as usize * 6 + list[j].1 as usize) % 24];
                    let h = &mut hit[j];
                    h[m] = h[m].min(ty);
                    h[2 + m] += 1;
                }
            }} }
            reach!(b, g, pt, l, s, ty, ((t4 + k) & 3), put);
        }
        for i in 0..n {
            let (ty, k) = (list[i].1 as usize, list[i].2 as usize);
            let (h, m) = (&hit[i], k & 1);
            let a = (h[1 - m]).min(6) as usize;
            let mut f = h[2 + m].min(2) as usize;
            if a == 6 && f == 2 { f = 1; }
            v += self.three[((k * 6 + ty) * 7 + a) * 3 + f];
        }
        v
    }
}

/// 18: the field in complex numbers (field/poc.py): every piece has 8 complex numbers psi (kind and square); at every piece the psi of the enemies that
/// reach it are added up, and those of the friends behind it. Then psi* x enemies, psi* x friends, |enemies|^2, |friends|^2, enemies* x friends: a straight line, and perhaps a small net (8 units).
#[derive(Clone)]
pub struct CxField { pub slim: Option<Box<CxSlim>>, pub psi: Vec<[f32; 16]>, pub idx: Vec<u16>, pub w: [[f32; 8]; 7], pub h: Option<Box<CxH>>, pub c: f32 }
#[derive(Clone)]
pub struct CxH { pub a: [[f32; 8]; 56], pub b: [f32; 8], pub o: [f32; 8] }
impl CxField {
    pub fn eval(&self, b: &Board, turn: i8) -> f32 {
        if let Some(s) = &self.slim { return s.eval(b, turn, &self.idx); }
        let (g, pt, t4) = (geo(), pawn_to(), turn as usize & 3);
        let (mut slot, mut list, mut l) = ([255u8; 256], [(0u8, 0u8, 0u8); 80], WALLS);
        let n = all_pieces(b, t4, &mut slot, &mut list, &mut l);
        let mut who = [&self.psi[0]; 80];
        let mut ph: [std::mem::MaybeUninit<[[f32; 16]; 2]>; 80] = [std::mem::MaybeUninit::uninit(); 80];
        let mut met = [0u8; 80];
        for i in 0..n {
            let (s, ty, k) = (list[i].0 as usize, list[i].1 as usize, list[i].2 as usize);
            who[i] = &self.psi[self.idx[((t4 * 6 + ty) * 4 + ((t4 + k) & 3)) * NUM_SQUARES + s] as usize];
            ph[i].write([[0f32; 16]; 2]);
        }
        for i in 0..n {
            let (s, ty, k) = (list[i].0 as usize, list[i].1, list[i].2 as usize);
            let me = who[i];
            macro_rules! put { ($q:expr) => {{
                let j = slot[$q & 255] as usize;
                if j < n {
                    met[j] = 1;
                    let d = unsafe { &mut ph[j].assume_init_mut()[((list[j].2 as usize ^ k) & 1) ^ 1] };
                    for z in 0..16 { d[z] += me[z]; }
                }
            }} }
            reach!(b, g, pt, l, s, ty, ((t4 + k) & 3), put);
        }
        let mut sum = 0f32;
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        if self.h.is_none() {
            unsafe {
                use std::arch::x86_64::*;
                let w: [__m256; 7] = std::array::from_fn(|k| _mm256_loadu_ps(self.w[k].as_ptr()));
                let mut acc = _mm256_setzero_ps();
                for i in 0..n {
                    if met[i] == 0 { continue; }
                    let (p, h) = (who[i].as_ptr(), ph[i].assume_init_ref());
                    let (a, c) = (_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8)));
                    let (ea, eb) = (_mm256_loadu_ps(h[0].as_ptr()), _mm256_loadu_ps(h[0].as_ptr().add(8)));
                    let (oa, ob) = (_mm256_loadu_ps(h[1].as_ptr()), _mm256_loadu_ps(h[1].as_ptr().add(8)));
                    let x = _mm256_fmadd_ps(w[0], ea, _mm256_fmadd_ps(w[1], eb, _mm256_fmadd_ps(w[2], oa, _mm256_mul_ps(w[3], ob))));
                    let y = _mm256_fnmadd_ps(w[1], ea, _mm256_fnmadd_ps(w[3], oa, _mm256_fmadd_ps(w[0], eb, _mm256_mul_ps(w[2], ob))));
                    acc = _mm256_fmadd_ps(a, x, _mm256_fmadd_ps(c, y, acc));
                    let e = _mm256_fmadd_ps(w[4], ea, _mm256_mul_ps(w[6], oa));
                    let f = _mm256_fmadd_ps(w[4], eb, _mm256_mul_ps(w[6], ob));
                    acc = _mm256_fmadd_ps(ea, e, _mm256_fmadd_ps(eb, f, acc));
                    acc = _mm256_fmadd_ps(_mm256_mul_ps(w[5], oa), oa, _mm256_fmadd_ps(_mm256_mul_ps(w[5], ob), ob, acc));
                }
                let mut o = [0f32; 8];
                _mm256_storeu_ps(o.as_mut_ptr(), acc);
                sum = o.iter().sum::<f32>();
            }
            return (sum + self.c * n as f32) * 100.0;
        }
        for i in 0..n {
            let (p, h) = (who[i], unsafe { ph[i].assume_init_ref() });
            let (e, o) = (&h[0], &h[1]);
            let mut f = [[0f32; 8]; 7];
            for z in 0..8 {
                let (a, c, ea, eb, oa, ob) = (p[z], p[z + 8], e[z], e[z + 8], o[z], o[z + 8]);
                f[0][z] = a * ea + c * eb; f[1][z] = a * eb - c * ea; f[2][z] = a * oa + c * ob; f[3][z] = a * ob - c * oa;
                f[4][z] = ea * ea + eb * eb; f[5][z] = oa * oa + ob * ob; f[6][z] = ea * oa + eb * ob;
            }
            for k in 0..7 { for z in 0..8 { sum += self.w[k][z] * f[k][z]; } }
            if let Some(h) = &self.h {
                let mut u = h.b;
                for k in 0..7 { for z in 0..8 { let x = f[k][z]; let r = &h.a[k * 8 + z]; for q in 0..8 { u[q] += x * r[q]; } } }
                for q in 0..8 { sum += u[q].max(0.0) * h.o[q]; }
            }
        }
        (sum + self.c * n as f32) * 100.0
    }
}

/// 18: Ergo Proxy with a small inner dimension: at most 4 complex numbers for each piece (real parts in 0..4, imaginary parts in 4..8), so a piece is one
/// register. Law of the pairs and three bodies as in CxField (w), and the same for the court of every king (w2, we, wo): whoever reaches a square next to him.
#[derive(Clone)]
pub struct CxSlim { pub psi: Vec<[f32; 8]>, pub w: [[f32; 4]; 7], pub court: bool, pub w2: [[f32; 4]; 7], pub we: [f32; 8], pub wo: [f32; 8], pub c: f32 }
#[inline(always)]
fn add8(a: &mut [f32; 8], b: &[f32; 8]) { for z in 0..8 { a[z] += b[z]; } }
/// psi* e, psi* o, |e|^2, |o|^2, e* o, each with its own four weights
#[inline(always)]
fn seven(w: &[[f32; 4]; 7], p: &[f32; 8], e: &[f32; 8], o: &[f32; 8]) -> f32 {
    let mut s = [0f32; 4];
    for z in 0..4 {
        let (a, c, ea, eb, oa, ob) = (p[z], p[z + 4], e[z], e[z + 4], o[z], o[z + 4]);
        s[z] = a * (w[0][z] * ea + w[1][z] * eb + w[2][z] * oa + w[3][z] * ob) + c * (w[0][z] * eb - w[1][z] * ea + w[2][z] * ob - w[3][z] * oa)
            + ea * (w[4][z] * ea + w[6][z] * oa) + eb * (w[4][z] * eb + w[6][z] * ob) + w[5][z] * (oa * oa + ob * ob);
    }
    s[0] + s[1] + s[2] + s[3]
}
impl CxSlim {
    pub fn eval(&self, b: &Board, turn: i8, idx: &[u16]) -> f32 {
        let (g, pt, t4) = (geo(), pawn_to(), turn as usize & 3);
        const NONE: usize = 79;                                  // (a place for everything that hits nothing)
        let (mut slot, mut list, mut l) = ([NONE as u8; 256], [(0u8, 0u8, 0u8); 80], WALLS);
        let n = all_pieces(b, t4, &mut slot, &mut list, &mut l).min(NONE);
        let mut psi = [[0f32; 8]; 80];
        let mut ph = [[[0f32; 8]; 2]; 80];
        for i in 0..n { let (s, ty, k) = (list[i].0 as usize, list[i].1 as usize, list[i].2 as usize); psi[i] = self.psi[idx[((t4 * 6 + ty) * 4 + ((t4 + k) & 3)) * NUM_SQUARES + s] as usize]; }
        for i in 0..n {
            let (s, ty, k) = (list[i].0 as usize, list[i].1, list[i].2 as usize);
            let me = psi[i];
            macro_rules! put { ($q:expr) => {{ let j = slot[$q as usize & 255] as usize; add8(&mut ph[j][((list[j].2 as usize ^ k) & 1) ^ 1], &me); }} }
            let (r, c) = (s / 14, s % 14);
            // (no questions asked: what hits nothing lands on the spare place)
            macro_rules! at { ($x:expr, $r:expr, $c:expr) => {{ let x = $x; let j = if x >= 0 { slot[(($r) * 14 + ($c)) & 255] as usize } else { NONE }; add8(&mut ph[j][((list[j].2 as usize ^ k) & 1) ^ 1], &me); }} }
            match ty {
                0 => { let q = pt[((t4 + k) & 3) * NUM_SQUARES + s]; put!(q[0]); put!(q[1]); }
                1 | 5 => { let a = &g.info[s].0[if ty == 1 { 10 } else { 11 }]; for z in 0..4usize { let mut h = a[z] & b.all[z]; while h != 0 { let q = z * 64 + h.trailing_zeros() as usize; h &= h - 1; put!(q); } } }
                _ => {
                    if ty != 2 { let (x, y) = next_two(l.row[r], c); at!(x, r, x as usize); at!(y, r, y as usize); let (x, y) = next_two(l.col[c], r); at!(x, x as usize, c); at!(y, y as usize, c); }
                    if ty != 3 { let (x, y) = next_two(l.up[r + 13 - c], c); at!(x, r + x as usize - c, x as usize); at!(y, r + y as usize - c, y as usize); let (x, y) = next_two(l.dn[r + c], c); at!(x, r + c - x as usize, x as usize); at!(y, r + c - y as usize, y as usize); }
                }
            }
        }
        let mut v = self.c * n as f32;
        for i in 0..n { v += seven(&self.w, &psi[i], &ph[i][0], &ph[i][1]); }
        if self.court {
            for j in 0..n {
                if list[j].1 != 5 { continue; }
                let (ks, k) = (list[j].0 as usize, list[j].2 as usize);
                let mut c2 = [[0f32; 8]; 2];
                let mut near = g.info[ks].0[11];
                for z in 0..4usize {
                    while near[z] != 0 {
                        let q = z * 64 + near[z].trailing_zeros() as usize;
                        near[z] &= near[z] - 1;
                        let (r, c) = (q / 14, q % 14);
                        if (r < 3 || r > 10) && (c < 3 || c > 10) { continue; }
                        // who reaches q? the first piece on every line, knights, pawns, kings
                        macro_rules! from { ($i:expr) => {{ let i = $i; if i != j { add8(&mut c2[((list[i].2 as usize ^ k) & 1) ^ 1], &psi[i]); } }} }
                        macro_rules! line { ($x:expr, $r:expr, $c:expr, $no:expr) => {{ let x = $x; if x >= 0 { let i = slot[(($r) * 14 + ($c)) & 255] as usize; if i < n { let t = list[i].1; if t == 4 || t == $no { from!(i); } } } }} }
                        let (x, y) = next_two(l.row[r], c); line!(x, r, x as usize, 3); line!(y, r, y as usize, 3);
                        let (x, y) = next_two(l.col[c], r); line!(x, x as usize, c, 3); line!(y, y as usize, c, 3);
                        let (x, y) = next_two(l.up[r + 13 - c], c); line!(x, r + x as usize - c, x as usize, 2); line!(y, r + y as usize - c, y as usize, 2);
                        let (x, y) = next_two(l.dn[r + c], c); line!(x, r + c - x as usize, x as usize, 2); line!(y, r + c - y as usize, y as usize, 2);
                        let i = &g.info[q].0;
                        for w in 0..4usize {
                            let mut h = (i[10][w] & b.tbb[KNIGHT as usize][w]) | (i[11][w] & b.tbb[KING as usize][w]) | (b.tbb[PAWN as usize][w] & ((i[12][w] & b.occ[0][w]) | (i[13][w] & b.occ[1][w]) | (i[14][w] & b.occ[2][w]) | (i[15][w] & b.occ[3][w])));
                            while h != 0 { let p = w * 64 + h.trailing_zeros() as usize; h &= h - 1; let i = slot[p] as usize; if i < n { from!(i); } }
                        }
                    }
                }
                v += seven(&self.w2, &psi[j], &c2[0], &c2[1]);
                for z in 0..8 { v += self.we[z] * c2[0][z] + self.wo[z] * c2[1][z]; }
            }
        }
        v * 100.0
    }
}

/// 18, HALO (Hermitian Attraction Law Operator): the whole judge is one vector of at most 3 complex numbers for each piece on each square, and every law uses the same vector.
/// Lanes: 0..3 real parts, 4..7 imaginary parts; lane 3 carries mass and place (a plain number for each piece on each square).
///   V = c + sum t + P* M P (P = sum of all pieces + o) + for each piece j: psi_j* Phi_enemy, psi_j* Phi_friend, |Phi|^2, enemy x friend (Phi = sum of the pieces that reach j)
///   + the attraction of the kings: sum over the pieces, falling with the distance (table), times one vector for each king
#[derive(Clone)]
pub struct Halo { pub psi: Vec<[f32; 8]>, pub idx: Vec<u16>, pub w: [[f32; 8]; 7], pub o: [f32; 8], pub m: [[f32; 8]; 8], pub c: f32, pub king: Option<Box<HaloKing>> }
#[derive(Clone)]
pub struct HaloKing { pub fall: Vec<f32>, pub d: [[f32; 8]; 4] }       // fall: 2 (enemy, friend) x 196 x 196; d: enemy (as it is, turned), friend (as it is, turned)
#[repr(align(32))]
#[derive(Clone, Copy)]
struct V8([f32; 8]);
impl Halo {
    /// hundredths of a pawn, the mover's view
    #[inline(never)]
    pub fn eval(&self, b: &Board, turn: i8) -> f32 {
        let (tg, pt, t4) = (steps(), pawn_to(), turn as usize & 3);
        const NONE: usize = 64;                                          // (what reaches nobody lands in 64..71, one place for each direction: no waiting for each other)
        let (mut slot, mut list, mut l) = ([NONE as u8; 256], [(0u8, 0u8, 0u8); 80], WALLS);
        let n = all_pieces(b, t4, &mut slot, &mut list, &mut l).min(NONE);
        let mut psi: [std::mem::MaybeUninit<V8>; 80] = [std::mem::MaybeUninit::uninit(); 80];
        let mut ph: [std::mem::MaybeUninit<[V8; 2]>; 80] = [std::mem::MaybeUninit::uninit(); 80];
        let mut tot = V8([0.0; 8]);
        let (mut kinds, mut nk) = ([[0u8; 64]; 6], [0usize; 6]);
        let mut side = [0u8; 80];
        for i in 0..n {
            let (s, ty, k) = (list[i].0 as usize, list[i].1 as usize, list[i].2 as usize);
            let p = V8(self.psi[self.idx[((t4 * 6 + ty) * 4 + ((t4 + k) & 3)) * NUM_SQUARES + s] as usize]);
            for z in 0..8 { tot.0[z] += p.0[z]; }
            psi[i].write(p); ph[i].write([V8([0.0; 8]); 2]);
            side[i] = (k & 1) as u8 ^ 1;
            kinds[ty][nk[ty] & 63] = i as u8; nk[ty] += 1;
        }
        for i in NONE..NONE + 8 { ph[i].write([V8([0.0; 8]); 2]); }
        for ty in 0..6usize {
            for h in 0..nk[ty] {
                let i = kinds[ty][h & 63] as usize & 63;
                let (s, k) = (list[i].0 as usize, list[i].2 as usize & 3);
                let me = unsafe { *psi[i].assume_init_ref() };
                macro_rules! put { ($q:expr, $a:expr) => {{ let j = slot[$q & 255] as usize & 127; let j = j + (j >> 6) * $a; let d = unsafe { &mut ph.get_unchecked_mut(j).assume_init_mut()[(side[j] as usize ^ k) & 1] }; for z in 0..8 { d.0[z] += me.0[z]; } }} }
                let (r, c) = (s / 14, s % 14);
                // (square 0 is a corner: nobody ever stands there)
                macro_rules! at { ($x:expr, $q:expr, $a:expr) => {{ let q = if $x >= 0 { $q as usize } else { 0 }; put!(q, $a); }} }
                match ty {
                    0 => { let q = pt[((t4 + k) & 3) * NUM_SQUARES + s]; put!(q[0] as usize, 0); put!(q[1] as usize, 1); }
                    1 | 5 => { let q = &tg[(ty == 5) as usize][s]; for a in 0..8usize { put!(q[a] as usize, a); } }
                    _ => {
                        if ty != 2 {
                            let (x, y) = next_two(l.row[r], c); at!(x, r as i32 * 14 + x, 0); at!(y, r as i32 * 14 + y, 1);
                            let (x, y) = next_two(l.col[c], r); at!(x, x * 14 + c as i32, 2); at!(y, y * 14 + c as i32, 3);
                        }
                        if ty != 3 {
                            let e = r as i32 - c as i32; let (x, y) = next_two(l.up[r + 13 - c], c); at!(x, (e + x) * 14 + x, 4); at!(y, (e + y) * 14 + y, 5);
                            let e = (r + c) as i32; let (x, y) = next_two(l.dn[r + c], c); at!(x, (e - x) * 14 + x, 6); at!(y, (e - y) * 14 + y, 7);
                        }
                    }
                }
            }
        }
        let mut v = self.c + tot.0[3];
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        unsafe {
            use std::arch::x86_64::*;
            let w: [__m256; 7] = std::array::from_fn(|k| _mm256_loadu_ps(self.w[k].as_ptr()));
            let mut acc = _mm256_setzero_ps();
            for i in 0..n {
                let h = ph[i].assume_init_ref();
                let (p, e, o) = (_mm256_load_ps(psi[i].as_ptr() as *const f32), _mm256_load_ps(h[0].0.as_ptr()), _mm256_load_ps(h[1].0.as_ptr()));
                let (es, os) = (_mm256_permute2f128_ps::<1>(e, e), _mm256_permute2f128_ps::<1>(o, o));
                let x = _mm256_fmadd_ps(w[0], e, _mm256_fmadd_ps(w[1], es, _mm256_fmadd_ps(w[2], o, _mm256_mul_ps(w[3], os))));
                acc = _mm256_fmadd_ps(p, x, acc);
                acc = _mm256_fmadd_ps(e, _mm256_fmadd_ps(w[4], e, _mm256_mul_ps(w[6], o)), acc);
                acc = _mm256_fmadd_ps(_mm256_mul_ps(w[5], o), o, acc);
            }
            // the attraction of all: P* M P
            let p = _mm256_add_ps(_mm256_load_ps(tot.0.as_ptr()), _mm256_loadu_ps(self.o.as_ptr()));
            let mut q = [0f32; 8];
            _mm256_storeu_ps(q.as_mut_ptr(), p);
            let mut y = _mm256_setzero_ps();
            for k in [0usize, 1, 2, 4, 5, 6] { y = _mm256_fmadd_ps(_mm256_set1_ps(q[k]), _mm256_loadu_ps(self.m[k].as_ptr()), y); }
            acc = _mm256_fmadd_ps(p, y, acc);
            if let Some(kg) = &self.king {
                for j in 0..n {
                    if list[j].1 != 5 { continue; }
                    let (ks, kk) = (list[j].0 as usize, list[j].2 as usize);
                    let row = [&kg.fall[ks * NUM_SQUARES..(ks + 1) * NUM_SQUARES], &kg.fall[(NUM_SQUARES + ks) * NUM_SQUARES..(NUM_SQUARES + ks + 1) * NUM_SQUARES]];
                    let mut s = [_mm256_setzero_ps(); 2];
                    for i in 0..n { let f = ((list[i].2 as usize ^ kk) & 1) ^ 1; s[f] = _mm256_fmadd_ps(_mm256_set1_ps(row[f][list[i].0 as usize]), _mm256_load_ps(psi[i].as_ptr() as *const f32), s[f]); }
                    let x = _mm256_load_ps(psi[j].as_ptr() as *const f32);
                    let xs = _mm256_permute2f128_ps::<1>(x, x);
                    for f in 0..2 { acc = _mm256_fmadd_ps(s[f], _mm256_fmadd_ps(x, _mm256_loadu_ps(kg.d[f * 2].as_ptr()), _mm256_mul_ps(xs, _mm256_loadu_ps(kg.d[f * 2 + 1].as_ptr()))), acc); }
                }
            }
            let mut o = [0f32; 8];
            _mm256_storeu_ps(o.as_mut_ptr(), acc);
            v += o.iter().sum::<f32>();
            return v * 100.0;
        }
        #[allow(unreachable_code)]
        {
            let sw = |a: &[f32; 8]| -> [f32; 8] { [a[4], a[5], a[6], a[7], a[0], a[1], a[2], a[3]] };
            for i in 0..n {
                let (p, h) = unsafe { (psi[i].assume_init_ref().0, ph[i].assume_init_ref()) };
                let (e, o) = (&h[0].0, &h[1].0);
                let (es, os) = (sw(e), sw(o));
                for z in 0..8 { v += p[z] * (self.w[0][z] * e[z] + self.w[1][z] * es[z] + self.w[2][z] * o[z] + self.w[3][z] * os[z]) + e[z] * (self.w[4][z] * e[z] + self.w[6][z] * o[z]) + self.w[5][z] * o[z] * o[z]; }
            }
            let mut q = [0f32; 8];
            for z in 0..8 { q[z] = tot.0[z] + self.o[z]; }
            for k in 0..8 { for z in 0..8 { v += q[k] * self.m[k][z] * q[z]; } }
            if let Some(kg) = &self.king {
                for j in 0..n {
                    if list[j].1 != 5 { continue; }
                    let (ks, kk, x) = (list[j].0 as usize, list[j].2 as usize, unsafe { psi[j].assume_init_ref().0 });
                    let xs = sw(&x);
                    for i in 0..n { let f = ((list[i].2 as usize ^ kk) & 1) ^ 1; let a = kg.fall[(f * NUM_SQUARES + ks) * NUM_SQUARES + list[i].0 as usize]; let u = unsafe { psi[i].assume_init_ref().0 }; for z in 0..8 { v += a * u[z] * (x[z] * kg.d[f * 2][z] + xs[z] * kg.d[f * 2 + 1][z]); } }
                }
            }
            v * 100.0
        }
    }
}
