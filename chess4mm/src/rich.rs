//! 15: what the pieces DO, not only where they stand: active pieces, threats, attacks on the king's surroundings,
//! shelter, balance between partners. The terms follow the evaluation of tonyjh/4pchess ("Titan", MIT license),
//! written anew for our bit boards; the weights are fitted to games (fit_rich.py).
use crate::board::*;
use std::sync::OnceLock;

pub const N_RICH: usize = 14;
pub const RICH_NAMES: [&str; N_RICH] = ["active pieces", "active x partner's active", "mobility", "threats", "hanging", "no shield", "king off home", "both", "king zone attack",
    "attacked by two enemies", "partner imbalance", "two queens", "knight near king", "rook place"];
/// Titan's own weights in pawns (the start of the fit).
pub const RICH_START: [f32; N_RICH] = [0.35, 0.20, 0.02, 1.2, 0.0, -0.75, -0.5, -0.5, -1.0, -1.5, 1.0, 2.0, 1.0, 1.0];

type BB = [u64; 4];
struct Tab { valid: BB, home2: [BB; 4], home1: [BB; 4], edge: BB, kn2: Vec<BB>, mid: BB, fwd6: Vec<BB>, shield: Vec<[[u8; 2]; 3]> }
static TAB: OnceLock<Tab> = OnceLock::new();
fn tab() -> &'static Tab {
    TAB.get_or_init(|| {
        let set = |m: &mut BB, i: usize| m[i >> 6] |= 1u64 << (i & 63);
        let (mut valid, mut edge, mut mid) = ([0u64; 4], [0u64; 4], [0u64; 4]);
        let (mut home2, mut home1) = ([[0u64; 4]; 4], [[0u64; 4]; 4]);
        let n = BOARD_SIZE;
        for r in 0..n { for c in 0..n {
            if !in_bounds(r, c) { continue; }
            let i = (r * n + c) as usize;
            set(&mut valid, i);
            if r == 0 || c == 0 || r == n - 1 || c == n - 1 { set(&mut edge, i); }
            if (4..=10).contains(&r) && (4..=10).contains(&c) { set(&mut mid, i); }
            for (p, d) in [(0usize, n - 1 - r), (1, c), (2, r), (3, n - 1 - c)] { if d <= 1 { set(&mut home2[p], i); } if d == 0 { set(&mut home1[p], i); } }
        } }
        let g = geo();
        let mut kn2 = vec![[0u64; 4]; NUM_SQUARES];
        for s in 0..NUM_SQUARES { for j in 0..g.kn_n[s] as usize { let t = g.kn[s][j] as usize; for k in 0..g.kn_n[t] as usize { set(&mut kn2[s], g.kn[t][k] as usize); } } }
        // squares ahead of a rook (up to 6), per owner; the two squares in each of the three directions ahead of a king (255 = off the board)
        let ahead = [(-1i32, 0i32), (0, 1), (1, 0), (0, -1)];
        let mut fwd6 = vec![[0u64; 4]; 4 * NUM_SQUARES];
        let mut shield = vec![[[255u8; 2]; 3]; 4 * NUM_SQUARES];
        for p in 0..4usize { for s in 0..NUM_SQUARES {
            let (r, c) = ((s as i32) / n, (s as i32) % n);
            for i in 1..7 { let (rr, cc) = (r + i * ahead[p].0, c + i * ahead[p].1); if in_bounds(rr, cc) { set(&mut fwd6[p * NUM_SQUARES + s], (rr * n + cc) as usize); } }
            let (dr, dc) = ahead[p];
            for (k, side) in [-1i32, 0, 1].iter().enumerate() {
                let (a, b) = if dr != 0 { (dr, *side) } else { (*side, dc) };
                for i in 0..2i32 { let (rr, cc) = (r + a * (i + 1), c + b * (i + 1)); if in_bounds(rr, cc) { shield[p * NUM_SQUARES + s][k][i as usize] = (rr * n + cc) as u8; } }
            }
        } }
        Tab { valid, home2, home1, edge, kn2, mid, fwd6, shield }
    })
}
#[inline(always)] fn cnt(a: &BB) -> i32 { (a[0].count_ones() + a[1].count_ones() + a[2].count_ones() + a[3].count_ones()) as i32 }
#[inline(always)] fn and(a: &BB, b: &BB) -> BB { [a[0] & b[0], a[1] & b[1], a[2] & b[2], a[3] & b[3]] }
#[inline(always)] fn andn(a: &BB, b: &BB) -> BB { [a[0] & !b[0], a[1] & !b[1], a[2] & !b[2], a[3] & !b[3]] }
#[inline(always)] fn or(a: &BB, b: &BB) -> BB { [a[0] | b[0], a[1] | b[1], a[2] | b[2], a[3] | b[3]] }

const ATT_VAL: [i32; 7] = [0, 25, 30, 30, 40, 50, 0];
const ATT_W: [i32; 10] = [0, 50, 100, 120, 150, 200, 250, 300, 400, 400];
const IMB: [f32; 8] = [0.0, -0.25, -0.5, -1.5, -3.0, -3.5, -4.0, -4.0];

/// The terms, Red+Yellow minus Blue+Green.
pub fn rich_features(b: &Board) -> [f32; N_RICH] {
    let (g, t) = (geo(), tab());
    let mut f = [0f32; N_RICH];
    let ty = &b.tbb;
    let team = [or(&b.occ[0], &b.occ[2]), or(&b.occ[1], &b.occ[3])];
    // king surroundings: up to 9 squares, those on the edge of the board left out
    let mut zone = [[0u64; 4]; 4];
    let mut zc = [[[0i32; 2]; 9]; 4];          // [king][square of the zone][0 = enemies, 1 = friends]: number
    let mut zv = [[[0i32; 2]; 9]; 4];          // ... and value
    let mut col = [0u8; 4];                    // which enemies attack it
    let mut kp = [-1i32; 4];
    for k in 0..4usize {
        kp[k] = b.king_pos[k];
        if kp[k] < 0 { continue; }
        let mut z = g.info[kp[k] as usize].0[11]; z[kp[k] as usize >> 6] |= 1u64 << (kp[k] as usize & 63);
        zone[k] = andn(&z, &t.edge);
    }
    let zi = |k: usize, s: usize| -> usize { let (r, c) = ((s as i32) / BOARD_SIZE - kp[k] / BOARD_SIZE + 1, (s as i32) % BOARD_SIZE - kp[k] % BOARD_SIZE + 1); (r * 3 + c) as usize };
    let mut act = [0i32; 4]; let mut mob = [0i32; 4]; let mut thr = [0i32; 4]; let mut maj = [0i32; 4]; let mut que = [0i32; 4];
    let mut reach = [[0u64; 4]; 2];            // all squares a team's pieces hit
    let mut rook = [0f32; 4];
    let pawns = [and(&ty[PAWN as usize], &b.occ[0]), and(&ty[PAWN as usize], &b.occ[1]), and(&ty[PAWN as usize], &b.occ[2]), and(&ty[PAWN as usize], &b.occ[3])];
    let brq = or(&or(&ty[BISHOP as usize], &ty[ROOK as usize]), &ty[QUEEN as usize]);
    let rq = or(&ty[ROOK as usize], &ty[QUEEN as usize]);
    let nbrq = or(&brq, &ty[KNIGHT as usize]);
    for p in 0..4usize {
        let tm = p & 1;
        let mine = and(&b.occ[p], &nbrq);
        for w in 0..4usize {
            let mut bits = mine[w];
            while bits != 0 {
                let s = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let pt = b.sq[s * 2];
                let mut a = [0u64; 4];
                if pt == KNIGHT { a = and(&g.info[s].0[10], &t.valid); }
                else {
                    let (d0, d1) = match pt { ROOK => (0, 4), BISHOP => (4, 8), _ => (0, 8) };
                    for d in d0..d1 {
                        let r = &g.info[s].0[d];
                        match first_on_ray(g, d, s, &b.all) {
                            Some(h) => { let q = &g.info[h].0[d]; for x in 0..4 { a[x] |= r[x] & !q[x]; } }
                            None => { for x in 0..4 { a[x] |= r[x]; } }
                        }
                    }
                }
                reach[tm] = or(&reach[tm], &a);
                let mv = andn(&a, &team[tm]);
                let m = cnt(&mv); mob[p] += m;
                maj[p] += 1;
                if pt == QUEEN { que[p] += 1; }
                let on = if pt == KNIGHT { !bb_hit(&t.home1[p], s) } else { cnt(&andn(&mv, &t.home2[p])) >= 5 };
                act[p] += on as i32;
                let vict = match pt { KNIGHT => &brq, BISHOP => &rq, ROOK => &ty[QUEEN as usize], _ => &[0u64; 4] };
                thr[p] += cnt(&and(&and(&a, &team[1 - tm]), vict));
                if pt == ROOK {
                    rook[p] += if bb_hit(&t.mid, s) { 0.5 } else if !bb_any_and(&t.fwd6[p * NUM_SQUARES + s], &ty[PAWN as usize]) { 0.25 } else { 0.0 };
                }
                for k in 0..4usize {
                    if !bb_any_and(&a, &zone[k]) { continue; }
                    let side = ((k ^ p) & 1 == 0) as usize;
                    if side == 0 { col[k] |= 1 << p; }
                    let z = and(&a, &zone[k]);
                    for x in 0..4usize { let mut m = z[x]; while m != 0 { let q = zi(k, x * 64 + m.trailing_zeros() as usize); m &= m - 1; zc[k][q][side] += 1; zv[k][q][side] += ATT_VAL[pt as usize]; } }
                }
            }
        }
    }
    // pawns: threats on pieces, attacks on king zones, squares they hit
    let mut phit = [[0u64; 4]; 2];
    for v in 0..4usize {
        let tgt = and(&b.occ[v], &nbrq);
        for w in 0..4usize { let mut bits = tgt[w]; while bits != 0 {
            let s = w * 64 + bits.trailing_zeros() as usize; bits &= bits - 1;
            for p in 0..4usize { let n = cnt(&and(&g.info[s].0[12 + p], &pawns[p])); if n > 0 { phit[p & 1][s >> 6] |= 1u64 << (s & 63); if (p ^ v) & 1 == 1 { thr[p] += n; } } }
        } }
        if kp[v] < 0 { continue; }
        for x in 0..4usize { let mut m = zone[v][x]; while m != 0 {
            let s = x * 64 + m.trailing_zeros() as usize; m &= m - 1;
            for p in 0..4usize { let n = cnt(&and(&g.info[s].0[12 + p], &pawns[p])); if n > 0 { let side = ((v ^ p) & 1 == 0) as usize; if side == 0 { col[v] |= 1 << p; } let q = zi(v, s); zc[v][q][side] += n; zv[v][q][side] += n * ATT_VAL[1]; } }
        } }
    }
    // hanging: attacked by the other team, not defended by its own (kings defend too)
    for tm in 0..2usize {
        let mut def = or(&reach[tm], &phit[tm]);
        for k in [tm, tm + 2] { if kp[k] >= 0 { def = or(&def, &g.info[kp[k] as usize].0[11]); } }
        let hit = or(&reach[1 - tm], &phit[1 - tm]);
        let lost = andn(&and(&and(&team[tm], &nbrq), &hit), &def);
        let v = 3.0 * cnt(&and(&lost, &ty[KNIGHT as usize])) as f32 + 4.0 * cnt(&and(&lost, &ty[BISHOP as usize])) as f32 + 5.0 * cnt(&and(&lost, &ty[ROOK as usize])) as f32 + 10.0 * cnt(&and(&lost, &ty[QUEEN as usize])) as f32;
        f[4] += if tm == 0 { -v } else { v };
    }
    for tm in 0..2usize {
        let s = if tm == 0 { 1.0f32 } else { -1.0 };
        let (x, y) = (tm, tm + 2);
        f[0] += s * (act[x] + act[y]) as f32;
        f[1] += s * (act[x] * act[y]) as f32;
        f[2] += s * (mob[x] + mob[y]) as f32;
        f[3] += s * (thr[x] + thr[y]) as f32;
        f[10] += s * IMB[((maj[x] - maj[y]).unsigned_abs() as usize).min(7)];
        if que[x] + que[y] >= 2 { f[11] += s; }
        f[13] += s * (rook[x] + rook[y]);
        let enemy_queen = que[1 - tm] + que[3 - tm] > 0;
        for k in [x, y] {
            if kp[k] < 0 { continue; }
            let ks = kp[k] as usize;
            f[12] -= s * cnt(&and(&and(&t.kn2[ks], &ty[KNIGHT as usize]), &team[1 - tm])) as f32;
            if enemy_queen {
                let sh = &t.shield[k * NUM_SQUARES + ks];
                let ok = sh.iter().all(|d| { let mut blocked = false; for q in d.iter() { if *q == 255 || b.sq[*q as usize * 2 + 1] == k as i8 && b.sq[*q as usize * 2] != EMPTY { blocked = true; break; } } blocked });
                let home = bb_hit(&t.edge, ks);
                if !ok { f[5] += s; }
                if !home { f[6] += s; }
                if !ok && !home { f[7] += s; }
            }
            let mut z = 0i32;
            for q in 0..9usize { if zc[k][q][0] > 0 { z += (zv[k][q][0] * ATT_W[(zc[k][q][0] as usize).min(9)] / 100 - zv[k][q][1] * ATT_W[(zc[k][q][1] as usize).min(9)] / 200).max(0); } }
            let h = if enemy_queen { 1.0 } else { 0.5 };
            f[8] += s * h * z as f32 / 100.0;
            if col[k].count_ones() > 1 { f[9] += s * h; }
        }
    }
    f
}
