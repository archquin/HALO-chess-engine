// nnue.rs — NNUE-style learned evaluation for 4-player team chess.
//
// Input: every (square, piece type, owner) on the board, seen from a player's
// seat. The board is rotated so that player sits at the bottom, and owners are
// relabelled relative to them (me / next / partner / previous). The game is
// symmetric under that quarter-turn, so all four players share ONE set of
// weights, and Blue/Green get exactly the evaluator Red/Yellow get.
//
// Two views feed the head: the player to move, and the next player (always an
// opponent). Output is the value for the mover's team, returned RY-relative.
// The accumulator is rebuilt at each leaf (only ~64 pieces, so this is cheap).

use crate::board::*;

pub const NNUE_FEATURES: usize = NUM_SQUARES * 6 * 4; // 196*6*4 = 4704
pub const ACC_SIZE: usize = 8;
pub const L1: usize = 4;
pub const L2: usize = 4;

/// Rotate a square so that player `view` sits at the bottom (Red's home).
/// One quarter turn (r,c) -> (13-c, r) carries Blue's home onto Red's, and
/// the game is exactly symmetric under it (turn order R,B,Y,G is preserved).
#[inline(always)]
pub fn rotate_sq(sq: usize, view: usize) -> usize {
    let r = (sq / 14) as i32;
    let c = (sq % 14) as i32;
    let (rr, cc) = match view & 3 {
        0 => (r, c),
        1 => (13 - c, r),
        2 => (13 - r, 13 - c),
        _ => (c, 13 - r),
    };
    (rr * 14 + cc) as usize
}

/// Feature index of a piece seen from player `view`'s seat. The board is
/// rotated so `view` sits at the bottom and owners are relabelled relative to
/// the viewer: 0 = viewer, 1 = next to move, 2 = partner, 3 = previous.
/// Every player therefore sees the game through the SAME weights.
#[inline(always)]
pub fn feature_index(sq: usize, ptype: i8, owner: i8, view: usize) -> usize {
    let s = rotate_sq(sq, view);
    let o = ((owner as usize) + 4 - (view & 3)) & 3;
    ((s * 6) + (ptype - 1) as usize) * 4 + o
}

#[inline(always)]
fn relu(x: f32) -> f32 { if x > 0.0 { x } else { 0.0 } }

/// Trained weights. ft_w is FEATURE-MAJOR: ft_w[feature * ACC_SIZE + k].
/// The dense layers are output-major like torch nn.Linear.
#[derive(Clone)]
pub struct NnueWeights {
    pub ft_w: Vec<f32>,        // [NNUE_FEATURES * ACC_SIZE], feature-major
    pub ft_b: Vec<f32>,        // [ACC_SIZE]
    pub l1_w: Vec<f32>,        // [L1 * 2*ACC_SIZE]
    pub l1_b: Vec<f32>,        // [L1]
    pub l2_w: Vec<f32>,        // [L2 * L1]
    pub l2_b: Vec<f32>,        // [L2]
    pub out_w: Vec<f32>,       // [L2]
    pub out_b: f32,
    pub scale: f32,
    pub loaded: bool,
    /// Mixture of experts: extra heads, chosen by the number of pieces on
    /// the board (head k when k of `bounds` are <= the count; head 0 = the
    /// fields above). Only one head runs per position.
    pub extra: Vec<Head>,
    pub bounds: Vec<i32>,
    /// Blended experts instead of a switch: with (lo, hi) set, head 1's
    /// weight rises from 0 at `lo` pieces to 1 at `hi` pieces (head 0 the
    /// rest), so the evaluation has no jump at a boundary.
    pub soft: Option<(i32, i32)>,
    /// Value twin's imaginary part (sharpness): Im = sharp_w . (relu(acc_stm)
    /// + relu(acc_next)) + sharp_b, standardized by (sharp_mean, sharp_sd).
    /// Empty = not loaded.
    pub sharp_w: Vec<f32>,
    pub sharp_b: f32,
    pub sharp_mean: f32,
    pub sharp_sd: f32,
}

/// The value twin's sharpness for the player to move (standardized), from
/// the same accumulators as the evaluation.
#[inline]
pub fn sharp4(w: &NnueWeights, acc: &Acc4, stm: i8) -> f32 {
    if w.sharp_w.len() != ACC_SIZE { return 0.0; }
    let a = &acc[(stm as usize) & 3];
    let b = &acc[((stm as usize) + 1) & 3];
    let mut s = w.sharp_b;
    for k in 0..ACC_SIZE {
        s += w.sharp_w[k] * (a[k].max(0.0) + b[k].max(0.0));
    }
    (s - w.sharp_mean) / w.sharp_sd.max(1e-6)
}

/// One head (the layers after the accumulators).
#[derive(Clone)]
pub struct Head {
    pub l1_w: Vec<f32>,
    pub l1_b: Vec<f32>,
    pub l2_w: Vec<f32>,
    pub l2_b: Vec<f32>,
    pub out_w: Vec<f32>,
    pub out_b: f32,
}

impl NnueWeights {
    pub fn zeros() -> Self {
        NnueWeights {
            ft_w: vec![0.0; ACC_SIZE * NNUE_FEATURES],
            ft_b: vec![0.0; ACC_SIZE],
            l1_w: vec![0.0; L1 * 2 * ACC_SIZE],
            l1_b: vec![0.0; L1],
            l2_w: vec![0.0; L2 * L1],
            l2_b: vec![0.0; L2],
            out_w: vec![0.0; L2],
            out_b: 0.0,
            scale: 1.0,
            loaded: false,
            extra: Vec::new(),
            bounds: Vec::new(),
            soft: None,
            sharp_w: Vec::new(),
            sharp_b: 0.0,
            sharp_mean: 0.0,
            sharp_sd: 1.0,
        }
    }
}

/// Two views of the board: `own` from the player to move, `opp` from the next
/// player (always an opponent, since teams alternate every ply).
#[derive(Clone)]
pub struct Accumulator {
    pub own: Vec<f32>,
    pub opp: Vec<f32>,
}

impl Accumulator {
    pub fn new() -> Self {
        Accumulator { own: vec![0.0; ACC_SIZE], opp: vec![0.0; ACC_SIZE] }
    }

    /// Build both views from scratch for player `stm` to move.
    pub fn refresh(&mut self, b: &Board, w: &NnueWeights, stm: i8) {
        let v_own = (stm as usize) & 3;
        let v_opp = (v_own + 1) & 3;
        self.own.copy_from_slice(&w.ft_b);
        self.opp.copy_from_slice(&w.ft_b);
        for r in 0..BOARD_SIZE {
            for c in 0..BOARD_SIZE {
                if is_dead(r, c) { continue; }
                let (t, o) = b.get(r, c);
                if t == EMPTY { continue; }
                let sq = Board::idx(r, c);
                let fo = feature_index(sq, t, o, v_own) * ACC_SIZE;
                let fp = feature_index(sq, t, o, v_opp) * ACC_SIZE;
                let wo = &w.ft_w[fo..fo + ACC_SIZE];
                let wp = &w.ft_w[fp..fp + ACC_SIZE];
                for k in 0..ACC_SIZE {
                    self.own[k] += wo[k];
                    self.opp[k] += wp[k];
                }
            }
        }
    }

    /// Network output for the TEAM of player `stm`, returned RY-relative.
    pub fn evaluate(&self, stm: i8, w: &NnueWeights) -> f32 {
        let mut h1 = [0.0f32; L1];
        for i in 0..L1 {
            let row = &w.l1_w[i * 2 * ACC_SIZE..(i + 1) * 2 * ACC_SIZE];
            let mut s = w.l1_b[i];
            for k in 0..ACC_SIZE {
                s += row[k] * relu(self.own[k]);
                s += row[ACC_SIZE + k] * relu(self.opp[k]);
            }
            h1[i] = relu(s);
        }
        let mut h2 = [0.0f32; L2];
        for i in 0..L2 {
            let row = &w.l2_w[i * L1..(i + 1) * L1];
            let mut s = w.l2_b[i];
            for j in 0..L1 { s += row[j] * h1[j]; }
            h2[i] = relu(s);
        }
        let mut out = w.out_b;
        for i in 0..L2 { out += w.out_w[i] * h2[i]; }
        let v = tanh32(out * w.scale);
        if team_of(stm) == TEAM_RY { v } else { -v }
    }
}


// ── fast path ────────────────────────────────────────────────────────────
// Same network, same numbers (up to float rounding order): accumulators on
// the stack, only occupied squares visited (occupancy bitboards), rotation
// by table, ReLU of the accumulators taken once, dot products in 8 lanes so
// the compiler can vectorise them.

use std::sync::OnceLock;

fn rot4() -> &'static [[u16; NUM_SQUARES]; 4] {
    static T: OnceLock<[[u16; NUM_SQUARES]; 4]> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = [[0u16; NUM_SQUARES]; 4];
        for v in 0..4 {
            for sq in 0..NUM_SQUARES { t[v][sq] = rotate_sq(sq, v) as u16; }
        }
        t
    })
}

#[inline(always)]
fn dot8(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let n = a.len() / 8;
    for c in 0..n {
        let (x, y) = (&a[c * 8..c * 8 + 8], &b[c * 8..c * 8 + 8]);
        for j in 0..8 { acc[j] += x[j] * y[j]; }
    }
    let mut s = 0f32;
    for j in 0..8 { s += acc[j]; }
    for k in n * 8..a.len() { s += a[k] * b[k]; }
    s
}

/// Network output for the TEAM of `stm`, returned RY-relative (tanh, x1).
pub fn evaluate_fast(b: &Board, w: &NnueWeights, stm: i8) -> f32 {
    let v_own = (stm as usize) & 3;
    let v_opp = (v_own + 1) & 3;
    let rot = rot4();
    let mut own = [0f32; ACC_SIZE];
    let mut opp = [0f32; ACC_SIZE];
    own.copy_from_slice(&w.ft_b);
    opp.copy_from_slice(&w.ft_b);
    for owner in 0..4usize {
        let (ro, rp) = ((owner + 4 - v_own) & 3, (owner + 4 - v_opp) & 3);
        for wi in 0..4usize {
            let mut bits = b.occ[owner][wi];
            while bits != 0 {
                let sq = wi * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let t = b.sq[sq * 2] as usize;
                if t == 0 { continue; }
                let fo = ((rot[v_own][sq] as usize * 6 + t - 1) * 4 + ro) * ACC_SIZE;
                let fp = ((rot[v_opp][sq] as usize * 6 + t - 1) * 4 + rp) * ACC_SIZE;
                let wo = &w.ft_w[fo..fo + ACC_SIZE];
                let wp = &w.ft_w[fp..fp + ACC_SIZE];
                for k in 0..ACC_SIZE { own[k] += wo[k]; opp[k] += wp[k]; }
            }
        }
    }
    head2n(w, &own, &opp, stm, count_pieces(b))
}

/// The layers after the accumulators: own view and next player's view in,
/// RY-relative tanh output.
#[inline]
pub fn head2(w: &NnueWeights, own: &[f32; ACC_SIZE], opp: &[f32; ACC_SIZE], stm: i8) -> f32 {
    let v = tanh32(head_raw(w, own, opp, 0) * w.scale);
    if team_of(stm) == TEAM_RY { v } else { -v }
}

/// Pieces on the board (all four players).
#[inline]
pub fn count_pieces(b: &Board) -> i32 {
    let mut n = 0u32;
    for o in 0..4 { for wi in 0..4 { n += b.occ[o][wi].count_ones(); } }
    n as i32
}

/// 16: tanh as one fraction of two polynomials (the coefficients are the usual ones, as in Eigen): the same to about 7 digits as the
/// system's, five times quicker, and equal on every computer.
#[inline(always)]
pub fn tanh32(x: f32) -> f32 {
    let x = x.clamp(-7.905_311, 7.905_311);
    let y = x * x;
    let p = -2.760_768_5e-16f32;
    let p = p * y + 2.000_187_9e-13;
    let p = p * y - 8.604_672e-11;
    let p = p * y + 5.122_297e-8;
    let p = p * y + 1.485_722_4e-5;
    let p = p * y + 6.372_619_3e-4;
    let p = p * y + 4.893_524_6e-3;
    let q = 1.198_258_4e-6f32;
    let q = q * y + 1.185_347_1e-4;
    let q = q * y + 2.268_434_6e-3;
    let q = q * y + 4.893_525_2e-3;
    (x * p) / q
}

/// Which expert head plays a position with `npieces` pieces.
#[inline]
pub fn expert_of(w: &NnueWeights, npieces: i32) -> usize {
    w.bounds.iter().filter(|&&b| npieces >= b).count().min(w.extra.len())
}

/// Pre-tanh output of head `k` (0 = the main fields).
#[inline]
fn head_raw(w: &NnueWeights, own: &[f32; ACC_SIZE], opp: &[f32; ACC_SIZE], k: usize) -> f32 {
    if k == 0 {
        head_core(&w.l1_w, &w.l1_b, &w.l2_w, &w.l2_b, &w.out_w, w.out_b, own, opp)
    } else {
        let h = &w.extra[k - 1];
        head_core(&h.l1_w, &h.l1_b, &h.l2_w, &h.l2_b, &h.out_w, h.out_b, own, opp)
    }
}

/// The network's output (RY-relative tanh) for a position with `npieces`
/// pieces: one expert head, or two blended (soft), or the single head.
#[inline]
pub fn head2n(w: &NnueWeights, own: &[f32; ACC_SIZE], opp: &[f32; ACC_SIZE], stm: i8, npieces: i32) -> f32 {
    let out = match w.soft {
        Some((lo, hi)) if !w.extra.is_empty() && hi > lo => {
            let g = ((npieces - lo) as f32 / (hi - lo) as f32).clamp(0.0, 1.0);
            let mut o = 0.0;
            if g < 1.0 { o += (1.0 - g) * head_raw(w, own, opp, 0); }
            if g > 0.0 { o += g * head_raw(w, own, opp, 1); }
            o
        }
        _ => head_raw(w, own, opp, expert_of(w, npieces)),
    };
    let v = tanh32(out * w.scale);
    if team_of(stm) == TEAM_RY { v } else { -v }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn head_core(l1_w: &[f32], l1_b: &[f32], l2_w: &[f32], l2_b: &[f32], out_w: &[f32], out_b: f32,
             own: &[f32; ACC_SIZE], opp: &[f32; ACC_SIZE]) -> f32 {
    let mut a = [0f32; 2 * ACC_SIZE];
    for k in 0..ACC_SIZE {
        a[k] = if own[k] > 0.0 { own[k] } else { 0.0 };
        a[ACC_SIZE + k] = if opp[k] > 0.0 { opp[k] } else { 0.0 };
    }
    let mut h1 = [0f32; L1];
    for i in 0..L1 {
        let s = l1_b[i] + dot8(&l1_w[i * 2 * ACC_SIZE..(i + 1) * 2 * ACC_SIZE], &a);
        h1[i] = if s > 0.0 { s } else { 0.0 };
    }
    let mut out = out_b;
    for i in 0..L2 {
        let s = l2_b[i] + dot8(&l2_w[i * L1..(i + 1) * L1], &h1);
        if s > 0.0 { out += out_w[i] * s; }
    }
    out
}


// ── incremental accumulators (all four seat views) ───────────────────────
// The search keeps one Acc4 per ply. A move changes at most three pieces
// (the mover leaves its square, a captured piece disappears, the mover - or
// its promotion - appears), so a child's accumulators are the parent's plus
// three rows per view, instead of every piece on the board again.

pub type Acc4 = [[f32; ACC_SIZE]; 4];

/// All four views from scratch.
pub fn refresh4(b: &Board, w: &NnueWeights, out: &mut Acc4) {
    let rot = rot4();
    for v in 0..4 { out[v].copy_from_slice(&w.ft_b); }
    for owner in 0..4usize {
        for wi in 0..4usize {
            let mut bits = b.occ[owner][wi];
            while bits != 0 {
                let sq = wi * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let t = b.sq[sq * 2] as usize;
                if t == 0 { continue; }
                for v in 0..4 {
                    let f = ((rot[v][sq] as usize * 6 + t - 1) * 4 + ((owner + 4 - v) & 3)) * ACC_SIZE;
                    let row = &w.ft_w[f..f + ACC_SIZE];
                    for k in 0..ACC_SIZE { out[v][k] += row[k]; }
                }
            }
        }
    }
}

/// Add (add = true) or remove one piece in all four views.
#[inline]
pub fn update4(acc: &mut Acc4, w: &NnueWeights, sq: usize, t: i8, owner: i8, add: bool) {
    if t <= 0 || !(0..4).contains(&owner) { return; }
    let rot = rot4();
    let (t, owner) = (t as usize, owner as usize);
    for v in 0..4 {
        let f = ((rot[v][sq] as usize * 6 + t - 1) * 4 + ((owner + 4 - v) & 3)) * ACC_SIZE;
        let row = &w.ft_w[f..f + ACC_SIZE];
        if add { for k in 0..ACC_SIZE { acc[v][k] += row[k]; } }
        else { for k in 0..ACC_SIZE { acc[v][k] -= row[k]; } }
    }
}

/// Network output from ready accumulators (RY-relative tanh).
#[inline]
pub fn head4(w: &NnueWeights, acc: &Acc4, stm: i8, npieces: i32) -> f32 {
    let v_own = (stm as usize) & 3;
    head2n(w, &acc[v_own], &acc[(v_own + 1) & 3], stm, npieces)
}
