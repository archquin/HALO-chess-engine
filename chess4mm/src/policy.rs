//! 12.8: the NNUE-style diffuser inside the engine. A small net that says how
//! likely each LEGAL move is to be the one a deep search would play.
//!   piece-square switches (the NNUE's 4704, seen by the mover) -> W -> H
//!   score(move) = from[..] + to[..] + (piece, to)[..]            (read from H)
//!               + small net F(32 facts about the move, H)         (optional)
//! Trained in Python (nnued2_train.py); the numbers here are the same.
use crate::board::*;
use crate::nnue::rotate_sq;
use crate::search::mcts::NF;

pub const PF: usize = 32;                  // facts per move after scaling
pub const POUT: usize = 196 * 2 + 6 * 196; // from, to, (piece, to)

#[derive(Clone)]
pub struct PolicyNet {
    pub w: usize, pub hd: usize, pub fh: usize,
    pub ft: Vec<f32>, pub b: Vec<f32>,
    pub l1w: Vec<f32>, pub l1b: Vec<f32>,
    pub pw: Vec<f32>, pub pb: Vec<f32>,
    pub f1w: Vec<f32>, pub f1b: Vec<f32>, pub f2w: Vec<f32>, pub f2b: f32,
}

fn rot() -> &'static [[u16; NUM_SQUARES]; 4] {
    static T: std::sync::OnceLock<[[u16; NUM_SQUARES]; 4]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut t = [[0u16; NUM_SQUARES]; 4];
        for v in 0..4 { for s in 0..NUM_SQUARES { t[v][s] = rotate_sq(s, v) as u16; } }
        t
    })
}

#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let n = a.len() / 8;
    for c in 0..n {
        let (x, y) = (&a[c * 8..c * 8 + 8], &b[c * 8..c * 8 + 8]);
        for j in 0..8 { acc[j] += x[j] * y[j]; }
    }
    let mut s: f32 = acc.iter().sum();
    for k in n * 8..a.len() { s += a[k] * b[k]; }
    s
}

/// Engine move facts (Searcher::move_features) -> the net's 32 inputs (same as _facts in proposer.py).
#[inline]
pub fn scale_facts(f: &[f32; NF]) -> [f32; PF] {
    let mut x = [0f32; PF];
    let ct = (f[1] as i32).clamp(0, 6) as usize;
    if ct > 0 { x[ct] = 1.0; x[0] = 1.0; }
    x[7] = f[2].clamp(-9.0, 9.0) / 3.0; x[8] = f[3].clamp(0.0, 9.0) / 3.0; x[9] = f[4].clamp(0.0, 9.0) / 3.0;
    x[10] = f[5]; x[11] = f[6]; x[12] = f[7]; x[13] = f[8].clamp(-6.0, 6.0) / 2.0;
    x[14] = f[9]; x[15] = f[10] / 6.0; x[16] = f[11].clamp(0.0, 14.0) / 7.0; x[17] = f[12].clamp(-7.0, 7.0) / 3.0;
    x[18] = f[13] / 7.0; x[19] = f[14] / 40.0; x[20] = f[15];
    x[21] = f[16].clamp(-20.0, 20.0) / 10.0; x[22] = f[17] / 100.0; x[23] = f[18];
    x[24] = f[19].clamp(-10.0, 10.0) / 3.0; x[25] = f[20].clamp(-12.0, 0.0) / 3.0; x[26] = (-f[21] / 3.0).exp(); x[27] = f[22].clamp(-9.0, 0.0) / 3.0;
    x[28] = (f[21] == 0.0) as i32 as f32; x[29] = (f[22] >= -1e-6) as i32 as f32;
    x[30] = (f[2] < 0.0) as i32 as f32; x[31] = (f[3] > 0.0 && f[2] <= 0.0) as i32 as f32;
    x
}

impl PolicyNet {
    /// Score of every move (higher = likelier); `facts`: one row per move, or None for the board part alone.
    pub fn scores(&self, b: &Board, turn: i8, moves: &[Mv], facts: Option<&[[f32; NF]]>, out: &mut Vec<f32>) {
        let v = (turn as usize) & 3;
        let r = rot();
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
                    if t == 0 { continue; }
                    let f = ((r[v][sq] as usize * 6 + t - 1) * 4 + ((o + 4 - v) & 3)) * self.w;
                    let row = &self.ft[f..f + self.w];
                    for k in 0..self.w { acc[k] += row[k]; }
                }
            }
        }
        for x in acc.iter_mut() { if *x < 0.0 { *x = 0.0; } }
        let mut h = [0f32; 64];
        let h = &mut h[..self.hd];
        for i in 0..self.hd {
            let s = self.l1b[i] + dot(&self.l1w[i * self.w..(i + 1) * self.w], acc);
            h[i] = if s > 0.0 { s } else { 0.0 };
        }
        let term = |i: usize| self.pb[i] + dot(&self.pw[i * self.hd..(i + 1) * self.hd], h);
        // the small net's first layer splits into a part from H (the same for every move) and a part from the facts
        let n_in = PF + self.hd;
        let mut base = [0f32; 64];
        let use_f = self.fh > 0 && facts.is_some();
        if use_f {
            for i in 0..self.fh { base[i] = self.f1b[i] + dot(&self.f1w[i * n_in + PF..(i + 1) * n_in], h); }
        }
        out.clear();
        for (k, m) in moves.iter().enumerate() {
            let (fs, ts) = (Board::idx(m.fr, m.fc), Board::idx(m.tr, m.tc));
            let (fr, to) = (r[v][fs] as usize, r[v][ts] as usize);
            let pt = (b.sq[fs * 2] as usize).clamp(1, 6) - 1;
            let mut s = term(fr) + term(196 + to) + term(392 + pt * 196 + to);
            if use_f {
                let x = scale_facts(&facts.unwrap()[k]);
                s += self.f2b;
                for i in 0..self.fh {
                    let z = base[i] + dot(&self.f1w[i * n_in..i * n_in + PF], &x);
                    if z > 0.0 { s += self.f2w[i] * z; }
                }
            }
            out.push(s);
        }
    }
}
