//! 15: "how many pawns does each move win or lose, compared to what the position is worth?"
//! A light version of the diffuser for inside the search. Input: the board (as policy.rs) and 64 quick facts about each move;
//! output: one number per move. (best number - number) * scale = pawns the move is expected to lose.
//! Trained in Python (adv/adv_train.py) on short searches of ALL legal moves; same numbers there and here.
use crate::board::*;
use crate::eval::Evaluator;
use crate::nnue::rotate_sq;
use crate::search::{next_turn, see_stop};

pub const LF: usize = 80;
/// facts 64..72 come from the search (search.rs late_facts): plies left, standing score and first move's result against what is needed, place in the usual order, experience, killer, is it a quiet move, better than two plies ago
/// facts about the position (the same for every move) and about the move itself
const ALL: [usize; 29] = [21, 23, 32, 33, 34, 35, 36, 37, 38, 45, 46, 47, 48, 49, 50, 51, 53, 54, 55, 56, 57, 58, 64, 65, 66, 71, 76, 77, 78];
const OWN: [usize; 51] = [72, 73, 74, 75, 79, 67, 68, 69, 70, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 24, 25, 26, 27, 28, 29, 30, 31, 39, 40, 41, 42, 43, 44, 52, 59, 60, 61, 62, 63];
pub const POUT: usize = 196 * 2 + 6 * 196;
type BB = [u64; 4];

#[derive(Clone)]
pub struct AdvNet {
    pub w: usize, pub hd: usize, pub fh: usize, pub scale: f32,
    pub ft: Vec<f32>, pub b: Vec<f32>, pub l1w: Vec<f32>, pub l1b: Vec<f32>, pub pw: Vec<f32>, pub pb: Vec<f32>,
    pub f1w: Vec<f32>, pub f1b: Vec<f32>, pub f2w: Vec<f32>, pub f2b: f32,
    /// plain weights of the facts (may be empty)
    pub lw: Vec<f32>,
    /// the facts' part of f1w, column by column (stride: fh rounded up to 8); f2w filled up to the same length
    pub f1t: Vec<f32>,
    pub f2p: Vec<f32>,
    /// 32 hidden units: the columns of the facts one after another, 40 numbers each (the 33rd is the plain weight)
    pub own: Vec<f32>,
}

#[inline(always)] fn or_in(a: &mut BB, b: &BB) { for w in 0..4 { a[w] |= b[w]; } }
#[inline(always)] fn or2(a: &BB, b: &BB) -> BB { [a[0] | b[0], a[1] | b[1], a[2] | b[2], a[3] | b[3]] }
#[inline(always)] fn count_and(a: &BB, b: &BB) -> u32 { (a[0] & b[0]).count_ones() + (a[1] & b[1]).count_ones() + (a[2] & b[2]).count_ones() + (a[3] & b[3]).count_ones() }

/// The squares a pawn of player o on square s hits.
fn pawn_hits() -> &'static Vec<BB> {
    static T: std::sync::OnceLock<Vec<BB>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let g = geo(); let mut v = vec![[0u64; 4]; 4 * NUM_SQUARES];
        for o in 0..4usize { for s in 0..NUM_SQUARES { for d in 4..8usize { if g.walk[s].1[d] > 0 && crate::search::pawn_attacks_dir(o as i8, d) { let q = g.walk[s].0[d][0] as usize; v[o * NUM_SQUARES + s][q >> 6] |= 1u64 << (q & 63); } } } }
        v
    })
}

/// Squares attacked by a piece of kind t (player o) on `s`, with the board filled as in occ.
#[inline]
fn attacks(g: &Geometry, pw: &[BB], occ: &BB, s: usize, t: i8, o: usize) -> BB {
    match t {
        KNIGHT => g.info[s].0[10],
        KING => g.info[s].0[11],
        PAWN => pw[o * NUM_SQUARES + s],
        _ => {
            let mut a = [0u64; 4];
            let (d0, d1) = match t { ROOK => (0, 4), BISHOP => (4, 8), _ => (0, 8) };
            for d in d0..d1 {
                let r = &g.info[s].0[d];
                match first_on_ray(g, d, s, occ) {
                    Some(h) => { let q = &g.info[h].0[d]; for x in 0..4 { a[x] |= r[x] & !q[x]; } }
                    None => or_in(&mut a, r),
                }
            }
            a
        }
    }
}

/// What a piece of value v is worth to the taker when the cheapest taker costs a: all of it if nobody takes back. a < 0: no taker.
#[inline(always)] fn at_risk(v: f32, a: f32, guarded: bool) -> f32 { if a < 0.0 { 0.0 } else if guarded { (v - a).max(0.0) } else { v } }
const VAL: [f32; 7] = [0.0, 1.0, 3.0, 3.5, 5.0, 9.5, 20.0];

/// Would a piece of kind t (player o) on square s hit square q, once square `gone` is empty?
pub fn hits(b: &Board, s: usize, t: i8, o: usize, q: usize, gone: usize) -> bool {
    let g = geo();
    match t {
        KNIGHT => bb_hit(&g.info[s].0[10], q),
        KING => bb_hit(&g.info[s].0[11], q),
        PAWN => bb_hit(&pawn_hits()[o * NUM_SQUARES + s], q),
        _ => {
            let d = g.line_dir[s * NUM_SQUARES + q];
            if d == 255 || (t != QUEEN && (d < 4) != (t == ROOK)) { return false; }
            let mut occ = b.all;
            occ[gone >> 6] &= !(1u64 << (gone & 63));
            occ[q >> 6] |= 1u64 << (q & 63);
            first_on_ray(g, d as usize, s, &occ) == Some(q)
        }
    }
}

/// The facts of every move (mover's side), row by row.
/// 0..24: the move itself; 24..40: what hangs on the board, for whom, and whether the move answers it; 40..64: threats the move makes, what it guards or leaves
/// unguarded, safe checks of every player, pressure around the four kings.
pub fn facts(b: &Board, turn: i8, moves: &[Mv], ev: &Evaluator, out: &mut Vec<[f32; LF]>) {
    let g = geo();
    let pw = &pawn_hits()[..];
    let my = (turn & 1) as usize;
    let me = (turn & 3) as usize;
    let (nx, pa, pv) = ((me + 1) & 3, (me + 2) & 3, (me + 3) & 3);
    // who hits what: per player and kind of piece (0 pawn, 1 knight, 2 bishop, 3 rook, 4 queen, 5 king)
    let mut at = [[[0u64; 4]; 6]; 4];
    let mut all = [[0u64; 4]; 4];
    let (mut o1, mut o2) = ([0u64; 4], [0u64; 4]);                                              // own team: at least once, at least twice
    let mut mine: [(usize, BB); 24] = [(999, [0; 4]); 24];                                      // my own pieces and what they hit
    let mut nmine = 0usize;
    let mut npc = 0u32;
    for o in 0..4usize {
        for w in 0..4usize {
            let mut bits = b.occ[o][w];
            npc += bits.count_ones();
            while bits != 0 {
                let s = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let t = b.sq[s * 2];
                let a = attacks(g, pw, &b.all, s, t, o);
                if o & 1 == my { for x in 0..4 { o2[x] |= o1[x] & a[x]; o1[x] |= a[x]; } }
                or_in(&mut at[o][(t as usize - 1).min(5)], &a);
                or_in(&mut all[o], &a);
                if o == me && nmine < 24 { mine[nmine] = (s, a); nmine += 1; }
            }
        }
    }
    let ep = or2(&at[nx][0], &at[pv][0]);
    let em = or2(&or2(&at[nx][1], &at[pv][1]), &or2(&at[nx][2], &at[pv][2]));
    let er = or2(&at[nx][3], &at[pv][3]);
    let ea = or2(&all[nx], &all[pv]);
    // the cheapest piece of player o that hits square s (-1: none; the king only counts where nobody guards)
    let cheapest = |o: usize, s: usize, guarded: bool| -> f32 {
        let a = &at[o];
        if !bb_hit(&all[o], s) { -1.0 } else if bb_hit(&a[0], s) { 1.0 } else if bb_hit(&a[1], s) || bb_hit(&a[2], s) { 3.2 } else if bb_hit(&a[3], s) { 5.0 } else if bb_hit(&a[4], s) { 9.5 } else if !guarded { 0.0 } else { -1.0 }
    };
    // own team's pieces that the next player (r1) or the other enemy (r3) can take: the worst ones, with their squares
    let mut r1 = [(0.0f32, 999usize); 3];
    let mut r3 = [(0.0f32, 999usize); 3];
    let mut lone = [(0usize, 0.0f32); 12];                                                      // attacked pieces with one guard: what is lost when the guard leaves
    let mut nlone = 0usize;
    let (mut sum1, mut n1) = (0.0f32, 0.0f32);
    let put = |r: &mut [(f32, usize); 3], v: f32, s: usize| { if v > r[0].0 { r[2] = r[1]; r[1] = r[0]; r[0] = (v, s); } else if v > r[1].0 { r[2] = r[1]; r[1] = (v, s); } else if v > r[2].0 { r[2] = (v, s); } };
    for o in [me, pa] {
        for w in 0..4usize {
            let mut bits = b.occ[o][w] & ea[w];
            while bits != 0 {
                let s = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let t = b.sq[s * 2];
                if t == KING { continue; }
                let v = VAL[t as usize];
                let gd = bb_hit(&o1, s);
                let x1 = at_risk(v, cheapest(nx, s, gd), gd);
                if x1 > 0.0 { put(&mut r1, x1, s); sum1 += x1; n1 += 1.0; }
                let x3 = at_risk(v, cheapest(pv, s, gd), gd);
                if x3 > 0.0 { put(&mut r3, x3, s); }
                if gd && !bb_hit(&o2, s) && nlone < 12 {
                    let y = at_risk(v, cheapest(nx, s, false), false).max(0.6 * at_risk(v, cheapest(pv, s, false), false)) - x1.max(0.6 * x3);
                    if y > 0.0 { lone[nlone] = (s, y); nlone += 1; }
                }
            }
        }
    }
    // squares where a piece of ours ends the next player's threat on the worst two: the attacker itself or a square between (one attacker only)
    let mut stop = [[0u64; 4]; 2];
    for k in 0..2 {
        if r1[k].1 == 999 { continue; }
        let s = r1[k].1;
        let mut first = true;
        for w in 0..4usize {
            let mut bits = b.occ[nx][w];
            while bits != 0 {
                let q = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let t = b.sq[q * 2];
                let hits = match t {
                    KNIGHT => bb_hit(&g.info[q].0[10], s),
                    KING => bb_hit(&g.info[q].0[11], s),
                    PAWN => bb_hit(&pw[nx * NUM_SQUARES + q], s),
                    _ => { let d = g.line_dir[q * NUM_SQUARES + s]; d != 255 && (t == QUEEN || (d < 4) == (t == ROOK)) && first_on_ray(g, d as usize, q, &b.all) == Some(s) }
                };
                if !hits { continue; }
                let mut x = if matches!(t, BISHOP | ROOK | QUEEN) { let f = [!0u64; 4]; g.between(q, s, &f) } else { [0u64; 4] };
                x[q >> 6] |= 1u64 << (q & 63);
                if first { stop[k] = x; first = false; } else { for y in 0..4 { stop[k][y] &= x[y]; } }
            }
        }
    }
    // what the partner can take after the next player's move; and for every enemy piece what it is worth to a taker of each kind (threats of the moves)
    let (mut pg, mut pg2) = (0.0f32, 0.0f32);
    for o in [nx, pv] {
        for w in 0..4usize {
            let mut bits = b.occ[o][w] & all[pa][w];
            while bits != 0 {
                let s = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let t = b.sq[s * 2];
                if t == KING { continue; }
                let gd = bb_hit(&ea, s);
                let a = at_risk(VAL[t as usize], cheapest(pa, s, gd), gd);
                if o == nx { pg = pg.max(a); } else { pg2 = pg2.max(a); }
            }
        }
    }
    // safe checks: squares from where a piece of `from` could check the king of `on` next, not guarded by that king's team
    let line_from = |k: usize, d0: usize, d1: usize| -> BB { let mut a = [0u64; 4]; for d in d0..d1 { let r = &g.info[k].0[d]; match first_on_ray(g, d, k, &b.all) { Some(h) => { let q = &g.info[h].0[d]; for x in 0..4 { a[x] |= r[x] & !q[x]; } } None => or_in(&mut a, r) } } a };
    let guard = [or2(&all[0], &all[2]), or2(&all[1], &all[3])];
    let mut ks = [([0u64; 4], [0u64; 4]); 4];
    for p in 0..4usize { if b.king_pos[p] >= 0 { let k = b.king_pos[p] as usize; ks[p] = (line_from(k, 0, 4), line_from(k, 4, 8)); } }
    let safe = |from: usize, on: usize| -> f32 {
        if b.king_pos[on] < 0 { return 0.0; }
        let k = b.king_pos[on] as usize;
        let (h, v) = (&at[from], &guard[on & 1]);
        let mut n = 0u32;
        for w in 0..4usize {
            let free = !v[w] & !(b.occ[from][w]);
            n += ((ks[on].0[w] & (h[3][w] | h[4][w]) | ks[on].1[w] & (h[2][w] | h[4][w]) | g.info[k].0[10][w] & h[1][w]) & free).count_ones();
        }
        (n.min(6)) as f32 / 3.0
    };
    let press = |on: usize| -> f32 { if b.king_pos[on] < 0 { 0.0 } else { count_and(&g.info[b.king_pos[on] as usize].0[11], &guard[1 - (on & 1)]) as f32 / 8.0 } };
    let in_chk = |p: usize| -> f32 { (b.king_pos[p] >= 0 && bb_hit(&guard[1 - (p & 1)], b.king_pos[p] as usize)) as i32 as f32 };
    let glob = [safe(nx, me), safe(nx, pa), safe(pv, me), safe(pv, pa), safe(pa, nx), safe(pa, pv), press(me), press(nx), press(pa), press(pv), in_chk(nx), in_chk(pv)];
    let mut zone = [0u64; 4];
    let mut ek = [(-100i32, -100i32); 2];
    let mut nek = 0usize;
    for p in [nx, pv] { if b.king_pos[p] >= 0 { or_in(&mut zone, &g.info[b.king_pos[p] as usize].0[11]); ek[nek] = (b.king_pos[p] / BOARD_SIZE, b.king_pos[p] % BOARD_SIZE); nek += 1; } }
    let kd = |r: i32, c: i32| -> f32 { let mut d = 30i32; for &(a, z) in ek[..nek].iter() { d = d.min((a - r).abs().max((z - c).abs())); } d as f32 };
    let nt = next_turn(b, turn);
    let cs = b.check_squares(turn, nt, -1);
    let checked = b.is_in_check(turn) as i32 as f32;
    let pchk = (b.king_pos[pa] >= 0 && bb_hit(&all[nx], b.king_pos[pa] as usize)) as i32 as f32;
    let nm = moves.len() as f32 / 40.0;
    let sign = if my == 0 { 1.0f32 } else { -1.0 };
    let eocc = or2(&b.occ[nx], &b.occ[pv]);
    let mut bestcap = 0.0f32;
    let mut nsafe = 0.0f32;
    out.clear();
    for m in moves.iter() {
        let mut f = [0f32; LF];
        let (s, t) = (Board::idx(m.fr, m.fc), Board::idx(m.tr, m.tc));
        let (pt, ct) = (b.sq[s * 2], b.sq[t * 2]);
        let np = if m.promo != EMPTY { m.promo } else { pt };
        let mut see = 0.0f32;
        if ct != EMPTY { f[(ct as usize - 1).min(4)] = 1.0; see = if ct == KING { 9.0 } else { see_stop(b, m, turn) }; f[5] = (see / 3.0).clamp(-3.0, 3.0); bestcap = bestcap.max(see); }
        let hit_t = bb_hit(&ea, t);
        if cs.ok && m.promo == EMPTY && !b.moves_two(m) && b.gives_check(&cs, m) { f[6] = 1.0; if !hit_t { f[52] = 1.0; nsafe += 1.0; } }
        if m.promo != EMPTY { f[7] = 1.0; }
        let cheaper = |q: usize| -> bool { match pt { KNIGHT | BISHOP => bb_hit(&ep, q), ROOK => bb_hit(&ep, q) || bb_hit(&em, q), QUEEN => bb_hit(&ep, q) || bb_hit(&em, q) || bb_hit(&er, q), _ => false } };
        if bb_hit(&ea, s) { f[8] = 1.0; if cheaper(s) { f[9] = 1.0; } }
        if bb_hit(&o1, s) { f[10] = 1.0; }
        let guarded = bb_hit(if pt == PAWN && ct == EMPTY { &o1 } else { &o2 }, t);
        if guarded { f[15] = 1.0; }
        if hit_t {
            f[14] = 1.0;
            if bb_hit(&ep, t) { f[11] = 1.0; }
            if bb_hit(&em, t) { f[12] = 1.0; }
            if bb_hit(&er, t) { f[13] = 1.0; }
            if cheaper(t) { f[16] = 1.0; }
        }
        let (d0, d1) = (kd(m.fr, m.fc), kd(m.tr, m.tc));
        f[18] = ((d0 - d1) / 3.0).clamp(-3.0, 3.0);
        f[19] = d1.min(14.0) / 7.0;
        f[20] = (sign * (ev.piece_i(np, turn, t).0 - ev.piece_i(pt, turn, s).0) as f32 / 65536.0 / 2.0).clamp(-3.0, 3.0);
        f[21] = checked;
        f[22] = piece_value(pt) / 9.0;
        f[23] = nm;
        // what the piece hits from its new square: threats, a fork, the enemy kings' squares, a hanging piece it guards; and what it leaves
        let mut occ = b.all;
        occ[s >> 6] &= !(1u64 << (s & 63));
        let a1 = attacks(g, pw, &occ, t, np, me);
        let a0 = mine[..nmine].iter().find(|x| x.0 == s).map_or([0u64; 4], |x| x.1);
        let (mut t1, mut t2, mut bigger) = (0.0f32, 0.0f32, false);
        for w in 0..4usize {
            let mut bits = a1[w] & eocc[w];
            while bits != 0 {
                let q = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let k = b.sq[q * 2];
                if k == KING { continue; }
                if k > np { bigger = true; }
                let v = at_risk(VAL[k as usize], VAL[np as usize].min(9.5), bb_hit(&ea, q));
                if v > t1 { t2 = t1; t1 = v; } else if v > t2 { t2 = v; }
            }
        }
        if bigger { f[17] = 1.0; }
        f[40] = t1 / 3.0;
        f[41] = t2 / 3.0;
        f[42] = (count_and(&a1, &zone) as f32 - count_and(&a0, &zone) as f32) / 4.0;
        if r1[0].1 != 999 && r1[0].1 != s && !bb_hit(&o1, r1[0].1) && bb_hit(&a1, r1[0].1) { let q = r1[0].1; f[43] = (r1[0].0 - at_risk(VAL[b.sq[q * 2] as usize], cheapest(nx, q, true), true)) / 3.0; }
        for x in lone[..nlone].iter() { if x.0 != s && bb_hit(&a0, x.0) && !bb_hit(&a1, x.0) { f[44] = f[44].max(x.1 / 3.0); } }
        f[45..51].copy_from_slice(&glob[0..6]);
        f[53..57].copy_from_slice(&glob[6..10]);
        f[57] = glob[10];
        f[58] = glob[11];
        f[59] = (pt == PAWN) as i32 as f32;
        f[60] = (pt == KNIGHT || pt == BISHOP) as i32 as f32;
        f[61] = (pt == QUEEN) as i32 as f32;
        f[62] = (pt == KING) as i32 as f32;
        f[63] = (ct != EMPTY && hit_t) as i32 as f32;
        // what hangs: the moved piece where it stands and where it goes, the worst two others, what the move parries
        f[24] = r1.iter().find(|x| x.1 == s).map_or(0.0, |x| x.0) / 3.0;
        f[25] = r3.iter().find(|x| x.1 == s).map_or(0.0, |x| x.0) / 3.0;
        let mut k = 0;
        for (q, x) in r1.iter().enumerate() {
            if x.1 == 999 || x.1 == s { continue; }
            if q < 2 && bb_hit(&stop[q], t) { f[29] += x.0 / 3.0; continue; }
            if k < 2 { f[26 + k] = x.0 / 3.0; }
            k += 1;
        }
        f[28] = r3.iter().find(|x| x.1 != 999 && x.1 != s && x.1 != t).map_or(0.0, |x| x.0) / 3.0;
        if pt != KING && hit_t {
            let v = VAL[np as usize];
            f[30] = at_risk(v, cheapest(nx, t, guarded), guarded) / 3.0;
            f[31] = at_risk(v, cheapest(pv, t, guarded), guarded) / 3.0;
        }
        f[32] = pg / 3.0;
        f[33] = pg2 / 3.0;
        f[34] = pchk;
        f[35] = sum1 / 6.0;
        f[36] = n1 / 3.0;
        f[37] = npc as f32 / 64.0;
        f[39] = see / 3.0;                              // (becomes: how much less this move takes than the best capture)
        out.push(f);
    }
    for f in out.iter_mut() { f[38] = (bestcap / 3.0).min(3.0); f[39] = (bestcap / 3.0 - f[39]).clamp(0.0, 4.0); f[51] = nsafe.min(6.0) / 3.0; }
}

fn rot() -> &'static [[u16; NUM_SQUARES]; 4] {
    static T: std::sync::OnceLock<[[u16; NUM_SQUARES]; 4]> = std::sync::OnceLock::new();
    T.get_or_init(|| { let mut t = [[0u16; NUM_SQUARES]; 4]; for v in 0..4 { for s in 0..NUM_SQUARES { t[v][s] = rotate_sq(s, v) as u16; } } t })
}
#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let n = a.len() / 8;
    for c in 0..n { let (x, y) = (&a[c * 8..c * 8 + 8], &b[c * 8..c * 8 + 8]); for j in 0..8 { acc[j] += x[j] * y[j]; } }
    let mut s: f32 = acc.iter().sum();
    for k in n * 8..a.len() { s += a[k] * b[k]; }
    s
}

const OWN_MASK: u128 = { let mut m = 0u128; let mut i = 0; while i < OWN.len() { m |= 1u128 << OWN[i]; i += 1; } m };
/// Which of the facts are not zero, as bits.
#[inline(always)]
fn nonzero(f: &[f32; LF]) -> u128 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx"))]
    unsafe {
        use std::arch::x86_64::*;
        let z = _mm256_setzero_ps();
        let mut m = 0u128;
        for k in 0..LF / 8 { m |= (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NEQ_UQ>(_mm256_loadu_ps(f.as_ptr().add(k * 8)), z)) as u32 as u128) << (k * 8); }
        return m;
    }
    #[allow(unreachable_code)]
    { let mut m = 0u128; for j in 0..LF { m |= ((f[j] != 0.0) as u128) << j; } m }
}

impl AdvNet {
    /// (call once after the weights are set)
    pub fn ready(mut self) -> Self {
        let (st, n_in) = ((self.fh + 7) & !7, LF + self.hd);
        self.f1t = vec![0.0; LF * st];
        for j in 0..LF { for i in 0..self.fh { self.f1t[j * st + i] = self.f1w[i * n_in + j]; } }
        self.f2p = self.f2w.clone();
        self.f2p.resize(st, 0.0);
        self.own = Vec::new();
        if st == 32 && self.lw.len() == LF { for j in 0..LF { self.own.extend_from_slice(&self.f1t[j * 32..j * 32 + 32]); self.own.push(self.lw[j]); self.own.extend_from_slice(&[0.0; 7]); } }
        self
    }
    /// One number per move (higher = better).
    pub fn scores(&self, b: &Board, turn: i8, moves: &[Mv], fx: &[[f32; LF]], out: &mut Vec<f32>) {
        let v = (turn as usize) & 3;
        let r = rot();
        let mut h = [0f32; 64];
        let h = &mut h[..self.hd];
        if self.w > 0 {
            let mut acc = [0f32; 256];
            let acc = &mut acc[..self.w];
            acc.copy_from_slice(&self.b);
            for o in 0..4usize {
                for wi in 0..4usize {
                    let mut bits = b.occ[o][wi];
                    while bits != 0 {
                        let sq = wi * 64 + bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let t = b.sq[sq * 2] as usize;
                        let f = ((r[v][sq] as usize * 6 + t - 1) * 4 + ((o + 4 - v) & 3)) * self.w;
                        let row = &self.ft[f..f + self.w];
                        for k in 0..self.w { acc[k] += row[k]; }
                    }
                }
            }
            for x in acc.iter_mut() { if *x < 0.0 { *x = 0.0; } }
            for i in 0..self.hd { let s = self.l1b[i] + dot(&self.l1w[i * self.w..(i + 1) * self.w], acc); h[i] = if s > 0.0 { s } else { 0.0 }; }
        }
        let n_in = LF + self.hd;
        let st = (self.fh + 7) & !7;
        let mut base = [0f32; 64];
        for i in 0..self.fh { base[i] = self.f1b[i] + dot(&self.f1w[i * n_in + LF..(i + 1) * n_in], h); }
        let lin = self.lw.len() == LF;
        let fast = st == 32 && lin && !self.own.is_empty();
        out.clear();
        if moves.is_empty() { return; }
        // the facts that are the same for every move: once
        let mut all = self.f2b;
        for &j in ALL.iter() {
            let x = fx[0][j];
            if x == 0.0 { continue; }
            if lin { all += self.lw[j] * x; }
            let col = &self.f1t[j * st..(j + 1) * st];
            for (a, c) in base[..st].iter_mut().zip(col) { *a += x * c; }
        }
        for (k, m) in moves.iter().enumerate() {
            let (fs, ts) = (Board::idx(m.fr, m.fc), Board::idx(m.tr, m.tc));
            let (fr, to) = (r[v][fs] as usize, r[v][ts] as usize);
            let pt = (b.sq[fs * 2] as usize).clamp(1, 6) - 1;
            let mut s = all + self.pb[fr] + self.pb[196 + to] + self.pb[392 + pt * 196 + to];
            if self.hd > 0 { let hd = self.hd; for i in [fr, 196 + to, 392 + pt * 196 + to] { s += dot(&self.pw[i * hd..(i + 1) * hd], h); } }
            let f = &fx[k];
            if fast {
                // 32 hidden units and the plain weights (column 32) in one go, no branches
                let mut z: [f32; 40] = base[..40].try_into().unwrap();
                let mask = nonzero(f) & OWN_MASK;
                for (mut m, o) in [(mask as u64, 0usize), ((mask >> 64) as u64, 64)] {
                    while m != 0 { let j = o + m.trailing_zeros() as usize; m &= m - 1; let x = f[j]; let c: &[f32; 40] = self.own[j * 40..j * 40 + 40].try_into().unwrap(); for i in 0..40 { z[i] = x.mul_add(c[i], z[i]); } }
                }
                let w: &[f32; 32] = self.f2p[..32].try_into().unwrap();
                let mut acc = [0f32; 8];
                for c in 0..4 { for i in 0..8 { acc[i] = w[c * 8 + i].mul_add(z[c * 8 + i].max(0.0), acc[i]); } }
                s += z[32] + (acc[0] + acc[4]) + (acc[1] + acc[5]) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
            } else {
                if lin { for &j in OWN.iter() { s += self.lw[j] * f[j]; } }
                let mut z = base;
                for &j in OWN.iter() {
                    let x = f[j];
                    if x != 0.0 { let col = &self.f1t[j * st..(j + 1) * st]; for (a, c) in z[..st].iter_mut().zip(col) { *a += x * c; } }
                }
                for i in 0..self.fh { if z[i] > 0.0 { s += self.f2w[i] * z[i]; } }
            }
            out.push(s);
        }
    }
}
