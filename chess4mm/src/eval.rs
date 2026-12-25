// eval.rs — per-piece neural nets, forward pass in pure Rust.
//
// Each piece type (pawn/knight/bishop/rook/queen/king) has its own tiny MLP:
//     13 -> H -> H (+residual) -> 1,  GELU activations, tanh output
//
// These are called at EVERY minimax node, sequentially, so PyTorch's per-call
// overhead would dominate. Implementing the forward pass here removes it
// entirely: no tensor allocation, no dispatch, just flat f32 math.
//
// Weights are pushed in from Python after training (see set_weights).

use crate::board::*;
use crate::nnue::{NnueWeights, Accumulator, rotate_sq};

pub const N_FEATURES: usize = 13;
pub const N_TYPES: usize = 6; // pawn..king

// ── Deep Blue-style "classical" terms ──────────────────────────────────────
// Computed in one pass over the pieces, RY-relative (positive = good for RY):
//   0..4   mobility of knights, bishops, rooks, queens (squares each can move to)
//   4..9   king-zone attacks by pawns, knights, bishops, rooks, queens: zone
//          squares (3x3 around an enemy king) a piece hits, + for attacking BG
//          kings, - for RY kings being attacked
//   9      king pressure squared (weighted zone hits per king, ^2 / 10)
//   10     king escape squares (neighbours not blocked by own pieces and not
//          attacked by an enemy), + for RY kings, - for BG kings
pub const N_CLS: usize = 11;
/// Home squares of each player's knights and bishops (square index r*14+c):
/// Red row 13, Yellow row 0, Blue column 0, Green column 13; files/ranks 4,5,8,9.
const HOME_MINORS: [[usize; 4]; 4] = [
    [13 * 14 + 4, 13 * 14 + 5, 13 * 14 + 8, 13 * 14 + 9],   // Red
    [4 * 14, 5 * 14, 8 * 14, 9 * 14],                       // Blue
    [4, 5, 8, 9],                                           // Yellow
    [4 * 14 + 13, 5 * 14 + 13, 8 * 14 + 13, 9 * 14 + 13],   // Green
];
const PRESS_W: [f32; 5] = [0.5, 1.0, 1.0, 1.5, 2.5];

pub fn classical_features(b: &Board) -> [f32; N_CLS] {
    let mut f = [0f32; N_CLS];
    let mut zone_mask = [0u8; NUM_SQUARES];
    let mut kr = [0i32; 4];
    let mut kc = [0i32; 4];
    let mut alive = [false; 4];
    for k in 0..4usize {
        let kp = b.king_pos[k];
        if kp < 0 || b.eliminated[k] { continue; }
        alive[k] = true;
        kr[k] = kp / BOARD_SIZE;
        kc[k] = kp % BOARD_SIZE;
        for dr in -1..=1 {
            for dc in -1..=1 {
                let (r, c) = (kr[k] + dr, kc[k] + dc);
                if in_bounds(r, c) { zone_mask[(r * BOARD_SIZE + c) as usize] |= 1 << k; }
            }
        }
    }
    let mut natt = [[0f32; 5]; 4];   // [king][attacker type P..Q]
    let mut zone_hit = [0u16; 4];    // zone squares hit by an enemy, bit (dr+1)*3+(dc+1)

    for r in 0..BOARD_SIZE {
        for c in 0..BOARD_SIZE {
            if is_dead(r, c) { continue; }
            let (t, o) = b.get(r, c);
            if t == EMPTY || t == KING || o == NONE_P { continue; }
            let team = team_of(o);
            let enemy_mask: u8 = if team == TEAM_RY {
                (1 << BLUE) | (1 << GREEN)
            } else {
                (1 << RED) | (1 << YELLOW)
            };
            let ti = (t - 1) as usize;
            let mut mob = 0f32;
            // record that this piece hits square (rr, cc)
            let mut hit = |rr: i32, cc: i32| {
                let m = zone_mask[(rr * BOARD_SIZE + cc) as usize] & enemy_mask;
                if m != 0 {
                    for k in 0..4usize {
                        if m & (1 << k) != 0 {
                            natt[k][ti] += 1.0;
                            let bit = (rr - kr[k] + 1) * 3 + (cc - kc[k] + 1);
                            zone_hit[k] |= 1 << bit;
                        }
                    }
                }
            };
            match t {
                PAWN => {
                    let caps: [(i32, i32); 2] = match o {
                        RED => [(r - 1, c + 1), (r - 1, c - 1)],
                        YELLOW => [(r + 1, c + 1), (r + 1, c - 1)],
                        BLUE => [(r + 1, c + 1), (r - 1, c + 1)],
                        _ => [(r + 1, c - 1), (r - 1, c - 1)],
                    };
                    for (cr, cc) in caps.iter() {
                        if in_bounds(*cr, *cc) { hit(*cr, *cc); }
                    }
                }
                KNIGHT => {
                    for (dr, dc) in KNIGHT_MOVES.iter() {
                        let (nr, nc) = (r + dr, c + dc);
                        if in_bounds(nr, nc) {
                            hit(nr, nc);
                            let (tt, oo) = b.get(nr, nc);
                            if tt == EMPTY || team_of(oo) != team { mob += 1.0; }
                        }
                    }
                }
                _ => {
                    let dirs: &[(i32, i32)] = match t {
                        BISHOP => &BISHOP_DIRS,
                        ROOK => &ROOK_DIRS,
                        _ => &[(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)],
                    };
                    for (dr, dc) in dirs.iter() {
                        let (mut nr, mut nc) = (r + dr, c + dc);
                        while in_bounds(nr, nc) {
                            hit(nr, nc);
                            let (tt, oo) = b.get(nr, nc);
                            if tt == EMPTY { mob += 1.0; nr += dr; nc += dc; continue; }
                            if team_of(oo) != team { mob += 1.0; }
                            break;
                        }
                    }
                }
            }
            if t != PAWN {
                let sign = if team == TEAM_RY { 1.0 } else { -1.0 };
                f[(t - 2) as usize] += sign * mob;
            }
        }
    }

    for k in 0..4usize {
        if !alive[k] { continue; }
        let kteam = team_of(k as i8);
        let s_k = if kteam == TEAM_RY { -1.0 } else { 1.0 };
        let mut press = 0f32;
        for ti in 0..5 {
            f[4 + ti] += s_k * natt[k][ti];
            press += PRESS_W[ti] * natt[k][ti];
        }
        f[9] += s_k * press * press / 10.0;
        let mut esc = 0f32;
        for dr in -1..=1 {
            for dc in -1..=1 {
                if dr == 0 && dc == 0 { continue; }
                let (r, c) = (kr[k] + dr, kc[k] + dc);
                if !in_bounds(r, c) { continue; }
                let (tt, oo) = b.get(r, c);
                let blocked = tt != EMPTY && team_of(oo) == kteam;
                let bit = (dr + 1) * 3 + (dc + 1);
                if !blocked && zone_hit[k] & (1 << bit) == 0 { esc += 1.0; }
            }
        }
        f[10] += -s_k * esc;
    }
    f
}

#[inline(always)]
fn erf(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26, |error| < 1.5e-7
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}

#[inline(always)]
fn gelu(x: f32) -> f32 {
    // Matches PyTorch's default (exact, erf-based) GELU.
    x * 0.5 * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// One piece type's MLP. Row-major weights, matching PyTorch's nn.Linear layout.
#[derive(Clone)]
pub struct PieceNet {
    pub hidden: usize,
    pub w1: Vec<f32>, // [hidden * N_FEATURES]
    pub b1: Vec<f32>, // [hidden]
    pub w2: Vec<f32>, // [hidden * hidden]
    pub b2: Vec<f32>, // [hidden]
    pub wo: Vec<f32>, // [hidden]
    pub bo: f32,
}

impl PieceNet {
    pub fn zeros(hidden: usize) -> Self {
        PieceNet {
            hidden,
            w1: vec![0.0; hidden * N_FEATURES],
            b1: vec![0.0; hidden],
            w2: vec![0.0; hidden * hidden],
            b2: vec![0.0; hidden],
            wo: vec![0.0; hidden],
            bo: 0.0,
        }
    }

    /// forward(x) -> tanh(out). Scratch buffers passed in to avoid allocation.
    #[inline]
    pub fn forward(&self, x: &[f32; N_FEATURES], h1: &mut [f32], h2: &mut [f32]) -> f32 {
        let hid = self.hidden;

        // h1 = gelu(W1 x + b1)
        for i in 0..hid {
            let base = i * N_FEATURES;
            let mut s = self.b1[i];
            for j in 0..N_FEATURES {
                s += self.w1[base + j] * x[j];
            }
            h1[i] = gelu(s);
        }

        // h2 = gelu(W2 h1 + b2) + h1     (residual)
        for i in 0..hid {
            let base = i * hid;
            let mut s = self.b2[i];
            for j in 0..hid {
                s += self.w2[base + j] * h1[j];
            }
            h2[i] = gelu(s) + h1[i];
        }

        // out = tanh(wo . h2 + bo)
        let mut s = self.bo;
        for i in 0..hid {
            s += self.wo[i] * h2[i];
        }
        s.tanh()
    }
}

/// Six piece nets + learned per-type base values and a global scale.
#[derive(Clone)]
pub struct Evaluator {
    pub nets: Vec<PieceNet>,     // indexed by (piece_type - 1)
    pub base_value: [f32; N_TYPES],
    pub scale: f32,
    pub loaded: bool,
    pub blend_material: f32,     // 0 = pure NN, 1 = pure material
    // NNUE takes over evaluation when nnue.loaded is true.
    pub nnue: NnueWeights,
    pub use_nnue: bool,
    /// NNUE as a CORRECTION: the table evaluation plus the network's output
    /// (the network learns what the table evaluation misses).
    pub nnue_residual: bool,
    // Piece-square table eval: pst[(type-1)*196 + square seen from the piece
    // OWNER's seat], in pawns. Linear, so it costs no more than counting
    // material. Takes priority over NNUE / piece nets when enabled.
    pub pst: Vec<f32>,
    /// 15: the same table in whole numbers (1/65536), so that running sums stay exact.
    pub pst_i: Vec<i32>,
    pub use_pst: bool,
    // King danger (used with the table eval): kd = [wP,wN,wB,wR,wQ,wK, radius,
    // lin, quad]. Each enemy piece within `radius` (king steps) of a king adds
    // w_type * (radius - dist) / radius; danger = lin*D + quad*D^2 counts
    // against that king's team. Empty = off.
    pub kd: Vec<f32>,
    // Table eval output shaping. grain > 0 rounds the score to multiples of
    // grain (fewer near-ties -> more alpha-beta cutoffs). linear = no tanh
    // squashing (same slope at 0), so a pawn is worth the same when ahead.
    pub grain: f32,
    /// 18: the grid may be shifted (search.rs moving_grid): values lie on multiples of grain minus goff
    pub goff: f32,
    /// 18: from this score on (search units, 0 = off) the finish() terms are added: faster with every point above it
    pub finish: f32,
    pub pst_linear: bool,
    /// 15: a second table that counts fully while all pieces are on the board and fades with every capture (empty = off).
    pub pst2: Vec<f32>,
    /// 15: weights of the terms in rich.rs (empty = off).
    pub rich: Vec<f32>,
    // Weights for the classical terms (len N_CLS; empty = off).
    pub cls: Vec<f32>,
    // For each king square: squares closer than the king-danger radius
    // (Chebyshev). Built by set_kd(); lets the danger sum visit only nearby
    // enemy pieces, in the same order as the full scan.
    pub kd_near: Vec<[u64; 4]>,
    /// 15: for each king square every square that can matter for the two king terms (near, or on a line with it, or its own)
    pub kd_zone: Vec<[u64; 4]>,
    // King lines (empty = off): [w_line, w_pin, w_shelter]. Per king:
    //   lines   = enemy rooks/bishops/queens lined up on it with at most one
    //             piece between (pins, discovered attacks, open lines)
    //   pinned  = the king's own pieces pinned to it
    //   shelter = its own pieces on the 8 squares around it
    // danger = w_line*lines + w_pin*pinned - w_shelter*shelter, against
    // that king's team (like king danger).
    pub kx: Vec<f32>,
    /// Avoid trades: each pawn's worth of knights/bishops/rooks/queens (any
    /// player) taken off the board since the root costs trade_k pawns for the
    /// side that moves at the root (root_sign: +1 Red/Yellow, -1 Blue/Green).
    pub trade_k: f32,
    pub root_sign: f32,
    pub root_mat: f32,
    /// Trade down when ahead: + simp_k * (material lead) * (share of the
    /// pieces already traded off), so the side that is ahead likes trades.
    pub simp_k: f32,
    /// Development (9.4): each knight/bishop still at home costs dev_k (x opening share).
    pub dev_k: f32,
    /// Hit a weakness (9.4): the most endangered enemy king counts obj_k extra.
    pub obj_k: f32,
}

/// [lines, pinned, shelter] for each player's king (zeros if it has none).
/// Does player `p` attack square `sq` with a piece cheaper than `victim`
/// (a queen or rook)? Pins are ignored (a static guess, like the rest).
fn cheaper_attacker(b: &Board, sq: usize, p: i8, victim: i8) -> bool {
    let g = geo();
    for j in 0..g.kn_n[sq] as usize {
        let s = g.kn[sq][j] as usize;
        if b.sq[s * 2] == KNIGHT && b.sq[s * 2 + 1] == p { return true; }
    }
    for d in 0..8usize {
        let n = g.walk[sq].1[d] as usize;
        let ray = &g.walk[sq].0[d];
        for j in 0..n {
            let s = ray[j] as usize;
            let t = b.sq[s * 2];
            if t == EMPTY { continue; }
            if b.sq[s * 2 + 1] == p {
                let hit = if d < 4 { t == ROOK && victim == QUEEN }
                          else { t == BISHOP || (j == 0 && t == PAWN && pawn_hits_from(d, p)) };
                if hit { return true; }
            }
            break;
        }
    }
    false
}

/// Material that counts as "traded": knights, bishops, rooks, queens.
#[inline(always)]
pub fn trade_value(t: i8) -> f32 {
    match t { KNIGHT => 3.0, BISHOP => 3.0, ROOK => 5.0, QUEEN => 9.0, _ => 0.0 }
}

/// Knights, bishops, rooks and queens on the board, in pawns (all players).
pub fn trade_material(b: &Board) -> f32 {
    let mut m = 0.0f32;
    for w in 0..4usize {
        let mut bits = b.occ[0][w] | b.occ[1][w] | b.occ[2][w] | b.occ[3][w];
        while bits != 0 {
            let i = w * 64 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            m += trade_value(b.sq[i * 2]);
        }
    }
    m
}

pub fn king_line_features(b: &Board) -> [[f32; 3]; 4] {
    let mut out = [[0f32; 3]; 4];
    for k in 0..4usize { out[k] = king_line_one(b, k); }
    out
}

/// "Finish him" (18): what brings a won position closer to its end, in search units, for the winning team. The score itself has a ceiling (about 10): above it
/// all moves look the same and a queen walks around a bare king. The closest enemy king counts fully, the other one a little: free squares around him, how near he is to an
/// edge, how near our kings and pieces are; besides that every piece the losing side still has, and our pawns on their way to become queens.
pub fn finish(b: &Board, us: usize) -> f32 {
    let att: u8 = if us == 0 { 0b0101 } else { 0b1010 };
    let (mut near, mut left, mut run) = ([0f32; 2], 0f32, 0f32);
    let mut kings = [(-1i32, -1i32); 2];
    for (j, k) in [1 - us, 3 - us].into_iter().enumerate() {
        let kp = b.king_pos[k];
        if kp < 0 || b.eliminated[k] { continue; }
        let (r, c) = (kp / BOARD_SIZE, kp % BOARD_SIZE);
        kings[j] = (r, c);
        let mut free = 0;
        let mut all = b.all;
        all[kp as usize >> 6] &= !(1u64 << (kp & 63));
        for dr in -1..=1 { for dc in -1..=1 {
            if (dr | dc) == 0 || !in_bounds(r + dr, c + dc) { continue; }
            let q = ((r + dr) * BOARD_SIZE + c + dc) as usize;
            if b.sq[q * 2] != EMPTY && b.sq[q * 2 + 1] >= 0 && (b.sq[q * 2 + 1] as usize & 1) != us { continue; }
            if !b.attacked_through(q, att, &all) { free += 1; }
        } }
        // steps to the next edge of the cross-shaped board, straight on
        let mut edge = 13;
        for (dr, dc) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] { let mut n = 0; while in_bounds(r + dr * (n + 1), c + dc * (n + 1)) { n += 1; } edge = edge.min(n); }
        near[j] = 5.0 - 0.6 * free as f32 - 0.35 * edge as f32;
    }
    for sq in 0..NUM_SQUARES {
        let (t, o) = (b.sq[sq * 2], b.sq[sq * 2 + 1]);
        if t == EMPTY || !(0..4).contains(&o) { continue; }
        let (r, c) = (sq as i32 / BOARD_SIZE, sq as i32 % BOARD_SIZE);
        if (o as usize & 1) == us {
            if t == PAWN { let steps = match o { 0 => 12 - r, 1 => c - 1, 2 => r - 1, _ => 12 - c }; run += 0.03 * (steps * steps) as f32 + 0.3; }
            else { run += 0.3 * match t { KNIGHT => 3.0, BISHOP => 3.5, ROOK => 5.0, QUEEN => 9.0, _ => 0.0 }; for j in 0..2 { if kings[j].0 >= 0 { let d = (r - kings[j].0).abs().max((c - kings[j].1).abs()); near[j] += (if t == KING { 0.3 } else { 0.12 }) * (13 - d) as f32; } } }
        } else if t != KING { left += match t { PAWN => 1.0, KNIGHT => 3.0, BISHOP => 3.5, ROOK => 5.0, _ => 9.0 }; }
    }
    let (x, y) = if near[0] > near[1] { (near[0], near[1]) } else { (near[1], near[0]) };
    (x + 0.2 * y + run - 0.3 * left + 8.0).max(0.0)          // (steps well above the rounding of 0.5)
}

/// One king: (lines, pinned, shelter), see kx.
pub fn king_line_one(b: &Board, k: usize) -> [f32; 3] {
    // 15: with the 256-bit masks (at most two look-ups per line) instead of walking square by square; same numbers
    let kp = b.king_pos[k];
    if kp < 0 { return [0.0; 3]; }
    let g = geo();
    let ks = kp as usize;
    let foe = 1 - (k & 1);                   // players 0 and 2 are one team, 1 and 3 the other
    let mut sl = [[0u64; 4]; 2];             // the other team's rooks/queens, its bishops/queens
    for w in 0..4 {
        let own = b.occ[foe][w] | b.occ[foe + 2][w];
        let q = b.tbb[QUEEN as usize][w];
        sl[0][w] = (b.tbb[ROOK as usize][w] | q) & own;
        sl[1][w] = (b.tbb[BISHOP as usize][w] | q) & own;
    }
    let (mut lines, mut pinned, mut shelter) = (0f32, 0f32, 0f32);
    for w in 0..4 { shelter += (g.info[ks].0[11][w] & b.occ[k][w]).count_ones() as f32; }
    // only the enemy sliders that stand on a line with the king; between each of them and the king: nothing, or one piece
    for kind in 0..2usize {
        let s = &sl[kind];
        let star = &g.info[ks].0[8 + kind];
        for w in 0..4usize {
            let mut bits = s[w] & star[w];
            while bits != 0 {
                let q = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let x = g.between(ks, q, &b.all);
                match x[0].count_ones() + x[1].count_ones() + x[2].count_ones() + x[3].count_ones() {
                    0 => lines += 1.0,
                    1 => if !bb_any_and(&x, s) { lines += 1.0; if bb_any_and(&x, &b.occ[k]) { pinned += 1.0; } },
                    _ => {}
                }
            }
        }
    }
    [lines, pinned, shelter]
}

/// rotate_sq(sq, view) for every square and view, looked up instead of
/// recomputed (same numbers).
fn rot_table() -> &'static [u8] {
    static ROT: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    ROT.get_or_init(|| {
        let mut v = vec![0u8; 4 * NUM_SQUARES];
        for view in 0..4usize {
            for sq in 0..NUM_SQUARES { v[view * NUM_SQUARES + sq] = rotate_sq(sq, view) as u8; }
        }
        v
    })
}

impl Evaluator {
    /// Set the king-danger weights and rebuild the near-square masks.
    pub fn set_kd(&mut self, kd: Vec<f32>) {
        self.kd = kd;
        self.kd_near.clear();
        self.kd_zone.clear();
        if self.kd.len() == 9 {
            let radius = self.kd[6];
            for k in 0..NUM_SQUARES {
                let (kr, kc) = ((k as i32) / BOARD_SIZE, (k as i32) % BOARD_SIZE);
                let mut m = [0u64; 4];
                for i in 0..NUM_SQUARES {
                    let (r, c) = ((i as i32) / BOARD_SIZE, (i as i32) % BOARD_SIZE);
                    let dist = (r - kr).abs().max((c - kc).abs()) as f32;
                    if dist < radius { m[i >> 6] |= 1u64 << (i & 63); }
                }
                self.kd_near.push(m);
                let g = geo();
                for w in 0..4 { m[w] |= g.info[k].0[8][w] | g.info[k].0[9][w] | g.info[k].0[11][w]; }
                m[k >> 6] |= 1u64 << (k & 63);
                self.kd_zone.push(m);
            }
        }
    }

    pub fn new(hidden: usize) -> Self {
        Evaluator {
            nets: (0..N_TYPES).map(|_| PieceNet::zeros(hidden)).collect(),
            // classical values / 20, matching the Python init
            base_value: [
                1.0 / 20.0, 3.0 / 20.0, 3.0 / 20.0,
                5.0 / 20.0, 9.0 / 20.0, 20.0 / 20.0,
            ],
            scale: 1.0,
            loaded: false,
            blend_material: 0.3,
            nnue: NnueWeights::zeros(),
            use_nnue: false,
            nnue_residual: false,
            pst: vec![0.0; 6 * NUM_SQUARES],
            pst_i: vec![0; 6 * NUM_SQUARES],
            use_pst: false,
            kd: Vec::new(),
            kd_near: Vec::new(),
            kd_zone: Vec::new(),
            kx: Vec::new(),
            trade_k: 0.0,
            dev_k: 0.0,
            obj_k: 0.0,
            root_sign: 1.0,
            root_mat: 0.0,
            simp_k: 0.0,
            grain: 0.0,
            goff: 0.0,
            finish: 0.0,
            pst_linear: false,
            pst2: Vec::new(),
            rich: Vec::new(),
            cls: Vec::new(),
        }
    }

    /// Evaluate a position. Positive favours team RY.
    pub fn evaluate(&self, b: &Board, fast: bool) -> f32 {
        // Assumes Red to move; callers with a real turn use evaluate_turn.
        self.evaluate_turn(b, RED, fast)
    }

    /// the score on the grid (grain, goff)
    #[inline(always)]
    pub fn snap(&self, v: f32) -> f32 { if self.grain > 0.0 { if self.goff == 0.0 { (v / self.grain).round() * self.grain } else { ((v + self.goff) / self.grain).round() * self.grain - self.goff } } else { v } }

    /// Turn-aware evaluation. `stm_team` is the side to move; needed by NNUE to
    /// order the own/opponent accumulators. Always returns an RY-relative score.
    pub fn evaluate_turn(&self, b: &Board, stm: i8, fast: bool) -> f32 {
        self.evaluate_turn_inner(b, stm, fast, false, None, None)
    }

    /// The table evaluation alone, unrounded (the search adds the NNUE from its
    /// incremental accumulators, then rounds).
    /// The same with the running sums of the search (sum_i) already known.
    /// (and with the four kings' terms, when they are known: king_terms)
    pub fn evaluate_turn_sum(&self, b: &Board, stm: i8, fast: bool, sum: (i32, i32), kt: Option<&[(f32, f32); 4]>) -> f32 { self.evaluate_turn_inner(b, stm, fast, true, Some(sum), kt) }
    pub fn evaluate_turn_raw(&self, b: &Board, stm: i8, fast: bool) -> f32 {
        self.evaluate_turn_inner(b, stm, fast, true, None, None)
    }

    pub fn set_table(&mut self, t: Vec<f32>) {
        self.pst_i = t.iter().map(|x| (x * 65536.0).round() as i32).collect();
        self.pst = t;
    }
    /// One piece in the running sum: (table value for Red+Yellow, traded material).
    #[inline(always)]
    pub fn piece_i(&self, t: i8, o: i8, sq: usize) -> (i32, i32) {
        let so = rot_table()[(o as usize & 3) * NUM_SQUARES + sq] as usize;
        let v = self.pst_i[(t as usize - 1) * NUM_SQUARES + so];
        (if team_of(o) == TEAM_RY { v } else { -v }, trade_value(t) as i32)
    }
    /// The sum over the whole board.
    pub fn sum_i(&self, b: &Board) -> (i32, i32) {
        let (mut e, mut m) = (0i32, 0i32);
        if self.pst_i.len() != self.pst.len() || self.pst_i.is_empty() { return (0, 0); }
        for w in 0..4usize {
            let mut bits = b.occ[0][w] | b.occ[1][w] | b.occ[2][w] | b.occ[3][w];
            while bits != 0 {
                let i = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let x = self.piece_i(b.sq[i * 2], b.sq[i * 2 + 1], i);
                e += x.0; m += x.1;
            }
        }
        (e, m)
    }
    /// Can the piece loop be replaced by the running sum? (only when no other term needs to see every piece)
    #[inline(always)]
    /// 15: can the two king terms be remembered per king? (they only depend on what stands in its zone)
    pub fn kings_ok(&self) -> bool { self.sums_ok() && self.kd.len() == 9 && self.kd_zone.len() == NUM_SQUARES && self.kx.len() == 3 }
    /// Nothing but the table, the kings and the trade term: then the score follows from the running sum and the kings' terms alone.
    pub fn plain_ok(&self) -> bool { self.kings_ok() && self.cls.len() != N_CLS && self.obj_k == 0.0 }
    /// The same number evaluate_turn_sum gives (same additions in the same order), without looking at the board.
    #[inline(always)]
    pub fn evaluate_plain(&self, sum: (i32, i32), t: &[(f32, f32); 4]) -> f32 {
        let mut e = sum.0 as f32 / 65536.0;
        e -= t[0].0; e += t[1].0; e -= t[2].0; e += t[3].0;
        e -= t[0].1; e += t[1].1; e -= t[2].1; e += t[3].1;
        if self.trade_k != 0.0 { e += self.root_sign * self.trade_k * (sum.1 as f32 - self.root_mat); }
        if self.pst_linear { e * 1.25 } else { crate::nnue::tanh32(e / 8.0) * 10.0 }
    }
    /// A number for everything that stands in the zone of king k (the king included).
    pub fn zone_key(&self, b: &Board, k: usize) -> u64 {
        let kp = b.king_pos[k];
        if kp < 0 { return 0; }
        let (zn, z) = (&self.kd_zone[kp as usize], zobrist());
        let mut h = 0u64;
        for w in 0..4usize {
            let mut bits = b.all[w] & zn[w];
            while bits != 0 {
                let i = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                h ^= z.piece_key(i, b.sq[i * 2], b.sq[i * 2 + 1]);
            }
        }
        h
    }
    /// The two terms of king k: danger from the enemy pieces near it, danger on its lines (as evaluate_turn_inner counts them).
    pub fn king_terms(&self, b: &Board, k: usize) -> (f32, f32) {
        let kp = b.king_pos[k];
        if kp < 0 { return (0.0, 0.0); }
        let (radius, lin, quad) = (self.kd[6], self.kd[7], self.kd[8]);
        let (kr, kc) = (kp / BOARD_SIZE, kp % BOARD_SIZE);
        let near = &self.kd_near[kp as usize];
        let foe = 1 - (k & 1);
        let mut d = 0.0f32;
        for w in 0..4usize {
            let mut bits = (b.occ[foe][w] | b.occ[foe + 2][w]) & near[w];
            while bits != 0 {
                let i = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let (r, c) = ((i as i32) / BOARD_SIZE, (i as i32) % BOARD_SIZE);
                let dist = (r - kr).abs().max((c - kc).abs()) as f32;
                d += self.kd[(b.sq[i * 2] - 1) as usize] * (radius - dist) / radius;
            }
        }
        let f = king_line_one(b, k);
        (lin * d + quad * d * d, self.kx[0] * f[0] + self.kx[1] * f[1] - self.kx[2] * f[2])
    }
    pub fn sums_ok(&self) -> bool {
        self.use_pst && self.kx.len() != 6 && self.simp_k == 0.0 && self.dev_k == 0.0 && self.pst2.is_empty() && self.pst_i.len() == self.pst.len()
            && (self.kd_near.len() == NUM_SQUARES || self.kd.len() != 9)
    }

    #[inline(always)]
    pub fn rich_on(&self) -> bool { self.rich.len() == crate::rich::N_RICH && self.use_pst }
    /// What the pieces do (rich.rs), weighted, in the table's units.
    pub fn rich_sum(&self, b: &Board) -> f32 {
        let f = crate::rich::rich_features(b);
        let mut e = 0.0f32;
        for i in 0..crate::rich::N_RICH { e += self.rich[i] * f[i]; }
        e
    }

    fn evaluate_turn_inner(&self, b: &Board, stm: i8, fast: bool, raw: bool, sum: Option<(i32, i32)>, kt: Option<&[(f32, f32); 4]>) -> f32 {
        if self.use_pst {
            // RY-relative sum of table values; every piece is looked up from
            // its own owner's seat, so all four players are treated alike.
            let mut e = 0.0f32;
            let kd_on = self.kd.len() == 9;
            if self.kd_near.len() == NUM_SQUARES || !kd_on {
                // Fast path: visit occupied squares only (row-major order, as
                // the full scan), and for king danger only nearby enemies.
                let rot = rot_table();
                // extended king/threat terms (kx has 6 entries): collect heavy pieces
                let ext = self.kx.len() == 6;
                let trades = self.trade_k != 0.0;
                let simp = self.simp_k != 0.0;
                let dev = self.dev_k != 0.0;
                let mut pmat = 0.0f32;
                let mut lead = 0.0f32;          // Red/Yellow minus Blue/Green material
                let mut heavy = [(0u8, 0i8, 0i8); 16];
                let mut nheavy = 0usize;
                let mut coord = [0f32; 4];
                let tap = self.pst2.len() == self.pst.len();
                let (mut e2, mut npc) = (0.0f32, 0i32);
                let sum = if self.sums_ok() { Some(sum.unwrap_or_else(|| self.sum_i(b))) } else { None };
                if let Some((x, m)) = sum { e = x as f32 / 65536.0; pmat = m as f32; }
                for w in 0..(if sum.is_some() { 0usize } else { 4 }) {
                    let mut bits = b.occ[0][w] | b.occ[1][w] | b.occ[2][w] | b.occ[3][w];
                    while bits != 0 {
                        let i = w * 64 + bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let (t, o) = (b.sq[i * 2], b.sq[i * 2 + 1]);
                        let so = rot[(o as usize & 3) * NUM_SQUARES + i] as usize;
                        let v = self.pst[(t as usize - 1) * NUM_SQUARES + so];
                        if team_of(o) == TEAM_RY { e += v; } else { e -= v; }
                        if tap { let v2 = self.pst2[(t as usize - 1) * NUM_SQUARES + so]; if team_of(o) == TEAM_RY { e2 += v2; } else { e2 -= v2; } npc += 1; }
                        if ext && (t == QUEEN || t == ROOK) && nheavy < heavy.len() {
                            heavy[nheavy] = (i as u8, t, o); nheavy += 1;
                        }
                        if trades || simp || dev { pmat += trade_value(t); }
                        if simp {
                            let v = if t == PAWN { 1.0 } else { trade_value(t) };
                            if team_of(o) == TEAM_RY { lead += v; } else { lead -= v; }
                        }
                    }
                }
                if tap { e += e2 * ((npc - 12) as f32 / 52.0).clamp(0.0, 1.0); }
                let mut dk = [0f32; 4];                 // king danger per king (hit a weakness)
                if kd_on {
                    let radius = self.kd[6];
                    let (lin, quad) = (self.kd[7], self.kd[8]);
                    for k in 0..4usize {
                        let kp = b.king_pos[k];
                        if kp < 0 { continue; }
                        if let Some(t) = kt {
                            dk[k] = t[k].0;
                            if k & 1 == 0 { e -= t[k].0; } else { e += t[k].0; }
                            continue;
                        }
                        let (kr, kc) = (kp / BOARD_SIZE, kp % BOARD_SIZE);
                        let kteam = team_of(k as i8);
                        let near = &self.kd_near[kp as usize];
                        let mut d = 0.0f32;
                        let mut dby = [0f32; 4];
                        for w in 0..4usize {
                            let mut enemy = 0u64;
                            for p in 0..4usize {
                                if team_of(p as i8) != kteam { enemy |= b.occ[p][w]; }
                            }
                            let mut bits = enemy & near[w];
                            while bits != 0 {
                                let i = w * 64 + bits.trailing_zeros() as usize;
                                bits &= bits - 1;
                                let (r, c) = ((i as i32) / BOARD_SIZE, (i as i32) % BOARD_SIZE);
                                let dist = (r - kr).abs().max((c - kc).abs()) as f32;
                                let t = b.sq[i * 2];
                                let x = self.kd[(t - 1) as usize] * (radius - dist) / radius;
                                d += x;
                                if ext { dby[(b.sq[i * 2 + 1] & 3) as usize] += x; }
                            }
                        }
                        if ext {
                            // the two enemies of king k sit at k+1 and k+3
                            coord[k] = dby[(k + 1) & 3].min(dby[(k + 3) & 3]);
                        }
                        let danger = lin * d + quad * d * d;
                        dk[k] = danger;
                        if kteam == TEAM_RY { e -= danger; } else { e += danger; }
                    }
                    if self.obj_k != 0.0 {
                        // hit a weakness (9.4): the most exposed enemy king counts
                        // extra, so a team presses where the opponents are weakest
                        // (one checkmate wins in Teams)
                        let ry_target = dk[BLUE as usize].max(dk[GREEN as usize]);
                        let bg_target = dk[RED as usize].max(dk[YELLOW as usize]);
                        e += self.obj_k * (ry_target - bg_target);
                    }
                }
                if let Some(t) = kt {
                    for k in 0..4usize { if k & 1 == 0 { e -= t[k].1; } else { e += t[k].1; } }
                } else if self.kx.len() == 3 || ext {
                    let f = king_line_features(b);
                    for k in 0..4usize {
                        let danger = self.kx[0] * f[k][0] + self.kx[1] * f[k][1] - self.kx[2] * f[k][2];
                        if team_of(k as i8) == TEAM_RY { e -= danger; } else { e += danger; }
                    }
                }
                if ext {
                    // two enemies attacking one king together
                    if self.kx[3] != 0.0 {
                        for k in 0..4usize {
                            let x = self.kx[3] * coord[k];
                            if team_of(k as i8) == TEAM_RY { e -= x; } else { e += x; }
                        }
                    }
                    // a queen/rook attacked by a cheaper piece of an enemy who moves
                    // before its owner does (the side to move's own captures are
                    // left to the quiescence search)
                    if self.kx[4] != 0.0 || self.kx[5] != 0.0 {
                        let dist = |x: i8| -> i8 { (x - stm + 4) & 3 };
                        for h in 0..nheavy {
                            let (sq, t, o) = heavy[h];
                            if o == stm { continue; }
                            let w = if t == QUEEN { self.kx[4] } else { self.kx[5] };
                            if w == 0.0 { continue; }
                            let mut hit = false;
                            for p in [(o + 1) & 3, (o + 3) & 3] {
                                if p != stm && dist(p) < dist(o) && cheaper_attacker(b, sq as usize, p, t) {
                                    hit = true; break;
                                }
                            }
                            if hit {
                                if team_of(o) == TEAM_RY { e -= w; } else { e += w; }
                            }
                        }
                    }
                }
                if self.cls.len() == N_CLS {
                    let f = classical_features(b);
                    for i in 0..N_CLS { e += self.cls[i] * f[i]; }
                }
                if !raw && self.rich_on() { e += self.rich_sum(b); }          // (raw: the caller adds it, if it is needed at all)
                if trades {
                    // fewer pieces than at the root: worse for the root side
                    e += self.root_sign * self.trade_k * (pmat - self.root_mat);
                }
                if simp {
                    // 124 = knights, bishops, rooks and queens of all four at the start
                    e += self.simp_k * lead * (1.0 - pmat / 124.0);
                }
                if dev {
                    // development (9.4): a knight or bishop still on its home
                    // square costs dev_k, fading as the pieces come off
                    let mut d = 0.0f32;
                    for (p, sqs) in HOME_MINORS.iter().enumerate() {
                        for &sq in sqs.iter() {
                            let (t, o) = (b.sq[sq * 2], b.sq[sq * 2 + 1]);
                            if o as usize == p && (t == KNIGHT || t == BISHOP) {
                                if team_of(p as i8) == TEAM_RY { d -= 1.0; } else { d += 1.0; }
                            }
                        }
                    }
                    e += self.dev_k * d * (pmat / 124.0);
                }
                let mut v = if self.pst_linear { e * 1.25 } else { crate::nnue::tanh32(e / 8.0) * 10.0 };
                if raw { return v; }
                if self.nnue_residual && self.nnue.loaded {
                    v += crate::nnue::evaluate_fast(b, &self.nnue, stm) * 10.0;
                }
                return self.snap(v);
            }
            let mut pr = [0i8; 64]; let mut pc = [0i8; 64];
            let mut pt = [0i8; 64]; let mut pteam = [0i8; 64]; let mut np = 0usize;
            for r in 0..BOARD_SIZE {
                for c in 0..BOARD_SIZE {
                    let (t, o) = b.get(r, c);
                    if t == EMPTY { continue; }
                    let so = rotate_sq(Board::idx(r, c), o as usize);
                    let v = self.pst[(t as usize - 1) * NUM_SQUARES + so];
                    if team_of(o) == TEAM_RY { e += v; } else { e -= v; }
                    if kd_on && np < 64 {
                        pr[np] = r as i8; pc[np] = c as i8; pt[np] = t;
                        pteam[np] = team_of(o); np += 1;
                    }
                }
            }
            if kd_on {
                let radius = self.kd[6];
                let (lin, quad) = (self.kd[7], self.kd[8]);
                for k in 0..4usize {
                    let kp = b.king_pos[k];
                    if kp < 0 { continue; }
                    let (kr, kc) = (kp / BOARD_SIZE, kp % BOARD_SIZE);
                    let kteam = team_of(k as i8);
                    let mut d = 0.0f32;
                    for i in 0..np {
                        if pteam[i] == kteam { continue; }
                        let dist = (pr[i] as i32 - kr).abs().max((pc[i] as i32 - kc).abs()) as f32;
                        if dist < radius {
                            d += self.kd[(pt[i] - 1) as usize] * (radius - dist) / radius;
                        }
                    }
                    let danger = lin * d + quad * d * d;
                    if kteam == TEAM_RY { e -= danger; } else { e += danger; }
                }
            }
            if self.cls.len() == N_CLS {
                let f = classical_features(b);
                for i in 0..N_CLS { e += self.cls[i] * f[i]; }
            }
            let mut v = if self.pst_linear { e * 1.25 } else { crate::nnue::tanh32(e / 8.0) * 10.0 };
            if raw { return v; }
            if self.nnue_residual && self.nnue.loaded {
                v += crate::nnue::evaluate_fast(b, &self.nnue, stm) * 10.0;
            }
            return self.snap(v);
        }
        if self.use_nnue && self.nnue.loaded {
            let mut acc = Accumulator::new();
            acc.refresh(b, &self.nnue, stm);
            let nn = acc.evaluate(stm, &self.nnue) * 10.0;
            return if self.blend_material > 0.0 {
                let mat = (b.material() / 8.0).tanh() * 10.0;
                (1.0 - self.blend_material) * nn + self.blend_material * mat
            } else {
                nn
            };
        }

        if !self.loaded {
            return b.material();
        }

        let nn = self.evaluate_nn(b, fast);
        if self.blend_material > 0.0 {
            // Put material on the same tanh*10 scale as the NN output so the
            // blend actually balances them instead of material dominating.
            let mat = (b.material() / 8.0).tanh() * 10.0;
            (1.0 - self.blend_material) * nn + self.blend_material * mat
        } else {
            nn
        }
    }

    /// Build per-piece features. Returns (types, owners, flat_feats).
    /// This is the single source of truth for features -- both the search
    /// evaluation and the Python trainer call it, so they cannot drift.
    pub fn features_for(&self, b: &Board, fast: bool) -> (Vec<i8>, Vec<i8>, Vec<f32>) {
        let pieces = collect_pieces(b);
        let ctx = FeatureCtx::build(b, &pieces, fast);
        let mut types = Vec::with_capacity(pieces.len());
        let mut owners = Vec::with_capacity(pieces.len());
        let mut feats = Vec::with_capacity(pieces.len() * N_FEATURES);
        for &(t, o, r, c) in pieces.iter() {
            let x = ctx.piece_features(b, t, o, r, c);
            types.push(t);
            owners.push(o);
            feats.extend_from_slice(&x);
        }
        (types, owners, feats)
    }

    fn evaluate_nn(&self, b: &Board, fast: bool) -> f32 {
        let pieces = collect_pieces(b);
        let ctx = FeatureCtx::build(b, &pieces, fast);

        // Size scratch for the largest net so a differing `hidden` can't
        // index out of bounds.
        let hid = self.nets.iter().map(|n| n.hidden).max().unwrap_or(0);
        let mut h1 = vec![0.0f32; hid];
        let mut h2 = vec![0.0f32; hid];
        let mut total = 0.0f32;

        for &(t, o, r, c) in pieces.iter() {
            let ti = (t - 1) as usize;
            if ti >= N_TYPES { continue; }
            let x = ctx.piece_features(b, t, o, r, c);
            let score = self.nets[ti].forward(&x, &mut h1, &mut h2);
            let value = self.base_value[ti] + 0.5 * score;
            let sign = if team_of(o) == TEAM_RY { 1.0 } else { -1.0 };
            total += value * sign;
        }

        // Must match train_mm.py exactly: normalise the ~50-piece sum by
        // /10 (keeps it in tanh's useful range), apply scale, tanh, then
        // expand to a pawn-like range for search resolution (far below MATE).
        ((total / 10.0) * self.scale).tanh() * 10.0
    }
}


// ── shared feature construction ──────────────────────────────────────────

/// (type, owner, row, col) for every piece on the board.
fn collect_pieces(b: &Board) -> Vec<(i8, i8, i32, i32)> {
    let mut v = Vec::with_capacity(64);
    for r in 0..BOARD_SIZE {
        for c in 0..BOARD_SIZE {
            if is_dead(r, c) { continue; }
            let (t, o) = b.get(r, c);
            if t == EMPTY { continue; }
            v.push((t, o, r, c));
        }
    }
    v
}

/// Position-wide context computed once, then reused for every piece.
struct FeatureCtx {
    ry_mat: f32,
    bg_mat: f32,
    phase: f32,
    fast: bool,
    mobility: Vec<u16>,
}

impl FeatureCtx {
    fn build(b: &Board, pieces: &[(i8, i8, i32, i32)], fast: bool) -> Self {
        let mut mat = [0.0f32; 4];
        for &(t, o, _, _) in pieces.iter() {
            mat[o as usize] += piece_value(t);
        }
        let ry_mat = mat[RED as usize] + mat[YELLOW as usize];
        let bg_mat = mat[BLUE as usize] + mat[GREEN as usize];
        let phase = pieces.len() as f32 / 64.0;

        // True mobility is ~half the feature cost, so `fast` skips it and the
        // per-piece code substitutes an empty-neighbour proxy.
        let mut mobility = vec![0u16; NUM_SQUARES];
        if !fast {
            let mut buf: Vec<Mv> = Vec::with_capacity(128);
            for player in [RED, BLUE, YELLOW, GREEN].iter() {
                buf.clear();
                b.pseudo_moves(*player, &mut buf);
                for m in buf.iter() {
                    mobility[Board::idx(m.fr, m.fc)] += 1;
                }
            }
        }

        FeatureCtx { ry_mat, bg_mat, phase, fast, mobility }
    }

    fn piece_features(&self, b: &Board, _t: i8, o: i8, r: i32, c: i32)
        -> [f32; N_FEATURES]
    {
        let same_team = team_of(o);
        let own_mat = if same_team == TEAM_RY { self.ry_mat } else { self.bg_mat };
        let opp_mat = if same_team == TEAM_RY { self.bg_mat } else { self.ry_mat };

        let mut defenders = 0.0f32;
        let mut attackers = 0.0f32;
        for dr in -1i32..=1 {
            for dc in -1i32..=1 {
                if dr == 0 && dc == 0 { continue; }
                let (rr, cc) = (r + dr, c + dc);
                if rr >= 0 && rr < BOARD_SIZE && cc >= 0 && cc < BOARD_SIZE
                    && !is_dead(rr, cc)
                {
                    let (tt, oo) = b.get(rr, cc);
                    if tt != EMPTY {
                        if team_of(oo) == same_team { defenders += 1.0; }
                        else { attackers += 1.0; }
                    }
                }
            }
        }

        let mob = if self.fast {
            (8.0 - defenders - attackers).max(0.0)
        } else {
            self.mobility[Board::idx(r, c)] as f32
        };

        let centre = (BOARD_SIZE as f32 - 1.0) / 2.0;
        let dr_ = r as f32 - centre;
        let dc_ = c as f32 - centre;
        let dist = (dr_ * dr_ + dc_ * dc_).sqrt() / centre;

        [
            r as f32 / (BOARD_SIZE as f32 - 1.0),
            c as f32 / (BOARD_SIZE as f32 - 1.0),
            dist,
            mob.min(20.0) / 20.0,
            defenders / 8.0,
            attackers / 8.0,
            own_mat.min(60.0) / 60.0,
            opp_mat.min(60.0) / 60.0,
            self.phase,
            if o == RED { 1.0 } else { 0.0 },
            if o == BLUE { 1.0 } else { 0.0 },
            if o == YELLOW { 1.0 } else { 0.0 },
            if o == GREEN { 1.0 } else { 0.0 },
        ]
    }
}
