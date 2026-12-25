//! FCM-AB: a static fuzzy cognitive map steers the alpha-beta search.
//!
//! At a node with enough depth left, every move's concepts (does it check,
//! capture, threaten ...) are the map's starting state A0. The map then runs a
//! fixed number of steps with the residual (self-memory) rule
//!     A(t+1) = f( A(t) + W^T A(t) ),   f = sigmoid with slope lam,
//! where every concept updates (like transformer layers that share one W), and
//! its four output concepts decide what the search does with the move:
//!     priority  search it earlier
//!     extend    search it one ply deeper
//!     reduce    search it shallower (late quiet moves)
//!     prune     do not search it at all
//! W is static: trained offline (train_fcm.py), then fixed. New concepts
//! (coded patterns) can be added as new rows/columns.
//!
//! With the default settings (k_prio 0, thresholds 2 = never, k_red 0) the map
//! is computed but changes nothing: the search is identical to the plain one.

use crate::board::*;
use super::{attacks_bigger, partner_threatened, next_turn, is_capture, see, pawn_attacks_dir};

/// Input concepts (A0), all in 0..1:
///  0 check      the move checks (or leaves the next player's partner king hanging)
///  1 capture    value taken / 9 (king = 1)
///  2 threat     the moved piece attacks a bigger enemy piece
///  3 near_king  destination next to an enemy king = 1, 5+ squares away = 0
///  4 danger     own king: in check = 1, else enemy pieces within 2 squares / 4
///  5 material   0.5 + (own team material - other team) / 20
///  6 landing    the destination is attacked by the other team after the move
///  7 depth      plies left / 12
/// coded patterns:
///  8 escape     the moved piece was attacked before the move
///  9 see        0.5 + exchange gain on the destination / 18 (captures; quiet = 0.5)
/// 10 piece      value of the moved piece / 9 (king 0.3)
/// 11 defended   our team covers the destination after the move
/// 12 fork       from the destination it attacks 2+ enemy pieces worth >= 3 (or kings)
/// 13 centre     0.5 + (closeness to the centre after - before) / 2
/// 14 promo      promotion
/// 15 qrel       quick look: quiescence score after the move compared with the
///               best move's, 1 = as good as the best, 0 = 4+ pawns worse
///               (needs use_q; costs one quiescence search per move)
pub const FCM_IN: usize = 16;
pub const QREL: usize = 15;
/// Output concepts: 0 priority, 1 extend, 2 reduce, 3 prune.
pub const FCM_OUT: usize = 4;
pub const FCM_N: usize = FCM_IN + FCM_OUT;
pub const OUT_PRIO: usize = 0;
pub const OUT_EXT: usize = 1;
pub const OUT_RED: usize = 2;
pub const OUT_PRUNE: usize = 3;

#[derive(Clone)]
pub struct Fcm {
    pub on: bool,
    /// w[from][to]
    pub w: [[f32; FCM_N]; FCM_N],
    pub lam: f32,
    pub steps: usize,
    /// used at nodes with at least this many plies left
    pub min_depth: i32,
    /// move order: key = classical rank - k_prio * moves * (priority - 0.5)
    pub k_prio: f32,
    /// extend when the extend output is above this
    pub ext_thr: f32,
    /// late quiet moves: reduction += round(k_red * (reduce - 0.5))
    pub k_red: f32,
    /// prune when the prune output is above this (with the guards)
    pub prune_thr: f32,
    /// never prune one of the first min_keep moves
    pub min_keep: usize,
    /// compute the qrel concept (one quiescence search per move)
    pub use_q: bool,
    /// how deep that quiescence search goes (plies of captures)
    pub q_depth: i32,
}

impl Default for Fcm {
    fn default() -> Self {
        Fcm { on: false, w: [[0.0; FCM_N]; FCM_N], lam: 1.0, steps: 3, min_depth: 3,
              k_prio: 0.0, ext_thr: 2.0, k_red: 0.0, prune_thr: 2.0, min_keep: 4, use_q: false, q_depth: 8 }
    }
}

impl Fcm {
    /// The output concepts after `steps` residual steps from A0 = the concepts.
    pub fn run(&self, a0: &[f32; FCM_IN]) -> [f32; FCM_OUT] {
        let mut a = [0f32; FCM_N];
        a[..FCM_IN].copy_from_slice(a0);
        for _ in 0..self.steps {
            let mut nx = [0f32; FCM_N];
            for j in 0..FCM_N {
                let mut s = a[j];
                for i in 0..FCM_N { s += self.w[i][j] * a[i]; }
                nx[j] = 1.0 / (1.0 + (-self.lam * s).exp());
            }
            a = nx;
        }
        let mut out = [0f32; FCM_OUT];
        out.copy_from_slice(&a[FCM_IN..]);
        out
    }
}

/// Concepts that are the same for every move of a node.
pub struct NodeConcepts {
    pub danger: f32,
    pub material: f32,
    pub depth: f32,
}

/// "Must respond" for 4 players: own king attacked, or the partner's king
/// hangs to the next player.
pub fn in_check_4p(b: &Board, turn: i8, qs_threats: bool) -> bool {
    b.is_in_check(turn) || (qs_threats && partner_threatened(b, turn))
}

/// Own king danger: in check = 1, else enemy pieces within 2 squares / 4.
pub fn king_danger(b: &Board, turn: i8, in_check: bool) -> f32 {
    let team = team_of(turn);
    if in_check { 1.0 } else if let Some((kr, kc)) = b.king_square(turn) {
        let mut n = 0;
        for r in (kr - 2).max(0)..=(kr + 2).min(BOARD_SIZE - 1) {
            for c in (kc - 2).max(0)..=(kc + 2).min(BOARD_SIZE - 1) {
                if is_dead(r, c) { continue; }
                let (t, o) = b.get(r, c);
                if t != EMPTY && o < 4 && team_of(o) != team { n += 1; }
            }
        }
        (n as f32 / 4.0).min(1.0)
    } else { 0.0 }
}

/// Distance-based closeness of square (r, c) to the nearest enemy king:
/// next to it = 1, 5+ squares away = 0.
pub fn near_enemy_king(b: &Board, turn: i8, r: i32, c: i32) -> f32 {
    let team = team_of(turn);
    let mut dmin = 99;
    for p in 0..4i8 {
        if team_of(p) == team || b.eliminated[p as usize] { continue; }
        if let Some((kr, kc)) = b.king_square(p) {
            dmin = dmin.min((kr - r).abs().max((kc - c).abs()));
        }
    }
    if dmin >= 99 { 0.0 } else { (1.0 - (dmin - 1).max(0) as f32 / 4.0).max(0.0) }
}

pub fn node_concepts(b: &Board, turn: i8, depth: i32, in_check: bool) -> NodeConcepts {
    let team = team_of(turn);
    let danger = king_danger(b, turn, in_check);
    let m = b.material();
    let mt = if team == TEAM_RY { m } else { -m };
    NodeConcepts {
        danger,
        material: (0.5 + mt / 20.0).clamp(0.0, 1.0),
        depth: (depth as f32 / 12.0).min(1.0),
    }
}

/// How many enemy pieces worth >= 3 (knight .. king) the piece on `sq` attacks.
pub fn valuable_targets(b: &Board, sq: usize, owner: i8) -> u32 {
    let t = b.sq[sq * 2];
    let g = geo();
    let team = team_of(owner);
    let hit = |s: usize| -> bool {
        let (tt, oo) = (b.sq[s * 2], b.sq[s * 2 + 1]);
        tt != EMPTY && oo < 4 && team_of(oo) != team && tt >= KNIGHT
    };
    let mut n = 0;
    match t {
        PAWN => {
            for d in 4..8usize {
                if g.walk[sq].1[d] == 0 { continue; }
                let s = g.walk[sq].0[d][0] as usize;
                if pawn_attacks_dir(owner, d) && hit(s) { n += 1; }
            }
        }
        KNIGHT => {
            for j in 0..g.kn_n[sq] as usize {
                if hit(g.kn[sq][j] as usize) { n += 1; }
            }
        }
        KING => {
            for d in 0..8usize {
                if g.walk[sq].1[d] == 0 { continue; }
                if hit(g.walk[sq].0[d][0] as usize) { n += 1; }
            }
        }
        BISHOP | ROOK | QUEEN => {
            let (lo, hi) = match t { BISHOP => (4usize, 8usize), ROOK => (0, 4), _ => (0, 8) };
            for d in lo..hi {
                let k = g.walk[sq].1[d] as usize;
                let ray = &g.walk[sq].0[d];
                for j in 0..k {
                    let s = ray[j] as usize;
                    if b.sq[s * 2] == EMPTY { continue; }
                    if hit(s) { n += 1; }
                    break;
                }
            }
        }
        _ => {}
    }
    n
}

/// qrel for every move from its quiescence score (mover's team, clipped).
pub fn qrel_from(q: &[f32]) -> Vec<f32> {
    let best = q.iter().cloned().fold(f32::MIN, f32::max);
    q.iter().map(|&v| (1.0 + (v - best) / 4.0).clamp(0.0, 1.0)).collect()
}

#[inline]
fn closeness(r: i32, c: i32) -> f32 {
    let d = (r as f32 - 6.5).abs().max((c as f32 - 6.5).abs());
    1.0 - (d - 0.5) / 6.0
}

/// Is `sq` attacked by any piece of the team that is not `team`?
pub fn attacked_by_enemy(b: &Board, sq: usize, team: i8) -> bool {
    let g = geo();
    for j in 0..g.kn_n[sq] as usize {
        let s = g.kn[sq][j] as usize;
        if b.sq[s * 2] == KNIGHT {
            let o = b.sq[s * 2 + 1];
            if o < 4 && team_of(o) != team { return true; }
        }
    }
    for d in 0..8usize {
        let n = g.walk[sq].1[d] as usize;
        let ray = &g.walk[sq].0[d];
        for j in 0..n {
            let s = ray[j] as usize;
            let t = b.sq[s * 2];
            if t != EMPTY {
                let o = b.sq[s * 2 + 1];
                if o < 4 && team_of(o) != team {
                    if d < 4 {
                        if t == ROOK || t == QUEEN { return true; }
                    } else {
                        if t == BISHOP || t == QUEEN { return true; }
                        if j == 0 && t == PAWN && pawn_hits_from(d, o) { return true; }
                    }
                    if j == 0 && t == KING { return true; }
                }
                break;
            }
        }
    }
    false
}

/// The move's concepts (A0). Plays the move on the board and takes it back.
pub fn move_concepts(b: &mut Board, turn: i8, m: &Mv, node: &NodeConcepts, qs_threats: bool) -> [f32; FCM_IN] {
    let team = team_of(turn);
    let from = Board::idx(m.fr, m.fc);
    let to = Board::idx(m.tr, m.tc);
    let mover = b.get(m.fr, m.fc).0;
    let is_cap = is_capture(b, m);
    let capture = if is_cap {
        let ct = b.get(m.tr, m.tc).0;
        if ct == KING { 1.0 } else { piece_value(ct) / 9.0 }
    } else { 0.0 };
    let see_v = if is_cap { (0.5 + see(b, m, turn) / 18.0).clamp(0.0, 1.0) } else { 0.5 };
    let escape = attacked_by_enemy(b, from, team);
    let mut dmin = 99;
    for p in 0..4i8 {
        if team_of(p) == team || b.eliminated[p as usize] { continue; }
        if let Some((kr, kc)) = b.king_square(p) {
            dmin = dmin.min((kr - m.tr).abs().max((kc - m.tc).abs()));
        }
    }
    let near_king = if dmin >= 99 { 0.0 } else { (1.0 - (dmin - 1).max(0) as f32 / 4.0).max(0.0) };
    let piece = if mover == KING { 0.3 } else { piece_value(mover) / 9.0 };
    let centre = (0.5 + (closeness(m.tr, m.tc) - closeness(m.fr, m.fc)) / 2.0).clamp(0.0, 1.0);
    let u = b.make(m, turn);
    let nt = next_turn(b, turn);
    let check = b.is_in_check(nt) || (qs_threats && partner_threatened(b, nt));
    let threat = attacks_bigger(b, to, turn);
    let landing = attacked_by_enemy(b, to, team);
    let defended = attacked_by_enemy(b, to, 1 - team);       // pieces of our own team cover it
    let fork = valuable_targets(b, to, turn) >= 2;
    b.unmake(u);
    [check as i32 as f32, capture, threat as i32 as f32, near_king,
     node.danger, node.material, landing as i32 as f32, node.depth,
     escape as i32 as f32, see_v, piece, defended as i32 as f32, fork as i32 as f32, centre,
     (m.promo != EMPTY) as i32 as f32, 1.0]
}
