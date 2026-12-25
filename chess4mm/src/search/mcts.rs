// mcts.rs — Monte Carlo tree search (PUCT) on the alpha-beta engine's board,
// moves and evaluation. A child module of `search`, so it calls the
// searcher's quiescence search and helpers directly.
//
// * Priors (which moves get looked at first): softmax over a score per move.
//     prior_mode 0 = uniform
//     prior_mode 1 = "gradient": how much the move raises the evaluation,
//                    minus what the moved piece can lose on its new square,
//                    plus what it saves by leaving a threatened square,
//                    plus a little for checks
//     prior_mode 2 = a learned tree ensemble (random forest / gradient
//                    boosted trees) over the same move features
// * Leaf value: quiescence search (or a shallow alpha-beta when
//   leaf_depth > 0), squashed to [-1, 1] by tanh(score / vscale).
//   Values are team-RY-relative everywhere, like the rest of the engine.
// * Solver: a side to move that can capture a king has won (proven); a node
//   whose moves all lose by proof is lost by proof.

use super::*;
use crate::board::*;
use std::sync::Arc;
use std::time::Instant;
use std::sync::atomic::Ordering;

/// Number of move features (see move_features for the list).
pub const NF: usize = 23;
const NONE_IX: u32 = u32::MAX;
const PASS: u32 = u32::MAX;

/// A tree ensemble: every tree is a set of nodes; an internal node sends x
/// left when x[feat] <= thr. Leaves (left == NONE) hold the value. The score
/// is the sum over trees (gradient boosting), or ln(sum) when log_out
/// (random forest leaves hold class probabilities / number of trees).
#[derive(Clone)]
pub struct TreePolicy {
    pub feat: Vec<u16>,
    pub thr: Vec<f32>,
    pub left: Vec<u32>,
    pub right: Vec<u32>,
    pub val: Vec<f32>,
    pub roots: Vec<u32>,
    pub log_out: bool,
}

impl TreePolicy {
    #[inline]
    pub fn score(&self, x: &[f32; NF]) -> f32 {
        let mut s = 0.0f32;
        for &r in self.roots.iter() {
            let mut i = r as usize;
            loop {
                let l = self.left[i];
                if l == NONE_IX { s += self.val[i]; break; }
                i = if x[self.feat[i] as usize] <= self.thr[i] { l as usize } else { self.right[i] as usize };
            }
        }
        if self.log_out { s.max(1.0e-4).ln() } else { s }
    }
}

#[derive(Clone)]
pub struct MctsCfg {
    pub on: bool,
    pub cpuct: f32,
    pub temp: f32,
    pub vscale: f32,
    pub fpu: f32,
    pub leaf_depth: i32,
    pub prior_mode: u8,
    /// implicit minimax backups (Lanctot et al. 2014): an edge's value is
    /// (1 - mmw) * mean + mmw * minimax of the evaluations below it
    pub mmw: f32,
    pub max_edges: usize,
    pub policy: Option<Arc<TreePolicy>>,
    /// statistics of the last search
    pub last_playouts: u64,
    pub last_tree_depth: i32,
    /// root moves of the last search: (move, prior, visits, RY-relative mean value)
    pub last_root: Vec<(Mv, f32, u32, f32)>,
}

impl Default for MctsCfg {
    fn default() -> Self {
        MctsCfg { on: false, cpuct: 1.5, temp: 1.0, vscale: 5.0, fpu: 0.3, leaf_depth: 0,
                  prior_mode: 1, mmw: 0.0, max_edges: 40_000_000, policy: None,
                  last_playouts: 0, last_tree_depth: 0, last_root: Vec::new() }
    }
}

#[derive(Clone, Copy)]
struct Node {
    first: u32,
    cnt: u32,
    expanded: bool,
    proven: i8,     // +1 team RY wins, -1 team BG wins (by proof), 0 not known
    turn: i8,
    n: u32,
    w: f32,         // sum of the values backed up through this node (RY-relative)
    mm: f32,        // minimax of the evaluations in this node's subtree (RY-relative)
}

#[derive(Clone, Copy)]
struct Edge {
    mv: u32,        // packed move, PASS = no legal move (the turn passes)
    prior: f32,
    n: u32,
    w: f32,
    child: u32,
}

#[inline(always)]
fn pack(m: &Mv) -> u32 {
    (m.fr as u32) | ((m.fc as u32) << 4) | ((m.tr as u32) << 8) | ((m.tc as u32) << 12)
        | (((m.promo as u32) & 7) << 16)
}

#[inline(always)]
fn unpack(p: u32) -> Mv {
    Mv { fr: (p & 15) as i32, fc: ((p >> 4) & 15) as i32, tr: ((p >> 8) & 15) as i32,
         tc: ((p >> 12) & 15) as i32, promo: ((p >> 16) & 7) as i8 }
}

/// The hand-made prior score: the evaluation's change along the move (its
/// gradient in that direction), minus what the moved piece can lose on its
/// new square, plus what it saves by leaving a threatened square, a little
/// for checks, and a large penalty for leaving the partner's king hanging.
#[inline]
pub fn gradient_score(f: &[f32; NF]) -> f32 {
    let mut s = f[8] - f[3];
    if f[3] == 0.0 { s += f[4]; }
    s + 0.3 * f[5] + 0.15 * f[6] - 20.0 * f[7]
}

#[inline(always)]
fn team_sign(turn: i8) -> f32 { if team_of(turn) == TEAM_RY { 1.0 } else { -1.0 } }

/// How far a pawn standing on (r, c) has come from its starting line.
#[inline]
fn pawn_progress(owner: i8, r: i32, c: i32) -> f32 {
    (match owner { RED => 12 - r, YELLOW => r - 1, BLUE => c - 1, _ => 12 - c }) as f32
}

struct Tree {
    nodes: Vec<Node>,
    edges: Vec<Edge>,
}

impl Searcher {
    /// What the opposing team wins by capturing on (r, c) right now: the
    /// exchange value of their cheapest capture there, 0 if none or if the
    /// exchange loses for them.
    fn square_loss(&self, b: &mut Board, r: i32, c: i32, my_team: i8) -> f32 {
        match cheapest_attacker(b, r, c, my_team) {
            None => 0.0,
            Some((cm, _)) => {
                let o = b.get(cm.fr, cm.fc).1;
                see(b, &cm, o).max(0.0)
            }
        }
    }

    /// Features of every move, from the mover's point of view. The search
    /// and Python (training data) both use this, so they see the same numbers.
    ///  0 moving piece type          1 captured piece type
    ///  2 exchange value of the capture (SEE)
    ///  3 what the moved piece can lose on its new square
    ///  4 what the moved piece could lose where it stands now
    ///  5 checks the next player     6 checks the other opponent
    ///  7 leaves the partner's king hanging to the next player
    ///  8 evaluation change (the evaluation's gradient along the move)
    ///  9 promotion                 10 pawn progress after the move
    /// 11 distance to the nearest enemy king after the move
    /// 12 how much closer to it      13 distance from the centre
    /// 14 number of legal moves      15 side to move must respond (check / partner)
    /// 16 material lead of the mover's team   17 material on the board
    /// 18 the moved piece attacks a bigger enemy piece
    /// 19 the hand-made "gradient" score h (prior_mode 1)
    /// 20 h minus the best h in the position   21 rank of h (0 = best)
    /// 22 evaluation change minus the best evaluation change in the position
    pub fn move_features(&mut self, b: &mut Board, turn: i8, moves: &[Mv]) -> Vec<[f32; NF]> {
        let sign = team_sign(turn);
        let my_team = team_of(turn);
        // unrounded evaluation here: rounding to 0.5 pawns would make most
        // quiet moves tie
        let grain = self.eval.grain;
        self.eval.grain = 0.0;
        let e0 = self.eval.evaluate_turn(b, turn, self.fast_features);
        let nmoves = moves.len() as f32;
        let urgent = if must_respond(b, turn) { 1.0 } else { 0.0 };
        let (mut lead, mut total) = (0.0f32, 0.0f32);
        for i in 0..NUM_SQUARES {
            let (t, o) = (b.sq[i * 2], b.sq[i * 2 + 1]);
            if t != EMPTY && o != NONE_P {
                let v = piece_value(t);
                total += v;
                if team_of(o) == my_team { lead += v } else { lead -= v }
            }
        }
        let mut ek = [(-100i32, -100i32); 2];
        let mut nek = 0usize;
        for p in 0..4i8 {
            if team_of(p) != my_team && nek < 2 {
                let kp = b.king_pos[p as usize];
                if kp >= 0 { ek[nek] = (kp / BOARD_SIZE, kp % BOARD_SIZE); nek += 1; }
            }
        }
        let kdist = |r: i32, c: i32| -> f32 {
            let mut d = 30i32;
            for &(kr, kc) in ek[..nek].iter() {
                let dd = (kr - r).abs().max((kc - c).abs());
                if dd < d { d = dd; }
            }
            d as f32
        };
        let partner = (turn + 2) % 4;
        let other_opp = (turn + 3) % 4;
        let mut origin_risk = [-1.0f32; NUM_SQUARES];
        let mut out = Vec::with_capacity(moves.len());
        for m in moves.iter() {
            let mut f = [0f32; NF];
            let pt = b.get(m.fr, m.fc).0;
            let ct = b.get(m.tr, m.tc).0;
            f[0] = pt as f32;
            f[1] = ct as f32;
            f[2] = if ct != EMPTY { see(b, m, turn) } else { 0.0 };
            let fi = Board::idx(m.fr, m.fc);
            if origin_risk[fi] < 0.0 { origin_risk[fi] = self.square_loss(b, m.fr, m.fc, my_team); }
            f[4] = origin_risk[fi];
            let u = b.make(m, turn);
            let nt = next_turn(b, turn);
            f[3] = self.square_loss(b, m.tr, m.tc, my_team);
            f[5] = if b.is_in_check(nt) { 1.0 } else { 0.0 };
            f[6] = if !b.eliminated[other_opp as usize] && other_opp != nt && b.is_in_check(other_opp) { 1.0 } else { 0.0 };
            f[7] = if !b.eliminated[partner as usize] && b.king_attacked_by(partner, nt) { 1.0 } else { 0.0 };
            let e1 = self.eval.evaluate_turn(b, nt, self.fast_features);
            f[8] = sign * (e1 - e0);
            f[18] = if attacks_bigger(b, Board::idx(m.tr, m.tc), turn) { 1.0 } else { 0.0 };
            b.unmake(u);
            f[9] = if m.promo != EMPTY { 1.0 } else { 0.0 };
            f[10] = if pt == PAWN { pawn_progress(turn, m.tr, m.tc) } else { 0.0 };
            let (d0, d1) = (kdist(m.fr, m.fc), kdist(m.tr, m.tc));
            f[11] = d1;
            f[12] = d0 - d1;
            f[13] = (m.tr as f32 - 6.5).abs().max((m.tc as f32 - 6.5).abs());
            f[14] = nmoves;
            f[15] = urgent;
            f[16] = lead;
            f[17] = total;
            f[19] = gradient_score(&f);
            out.push(f);
        }
        // position-relative features: how each move compares with the others
        let hmax = out.iter().map(|f| f[19]).fold(f32::NEG_INFINITY, f32::max);
        let emax = out.iter().map(|f| f[8]).fold(f32::NEG_INFINITY, f32::max);
        let hs: Vec<f32> = out.iter().map(|f| f[19]).collect();
        for f in out.iter_mut() {
            f[20] = f[19] - hmax;
            f[21] = hs.iter().filter(|&&h| h > f[19]).count() as f32;
            f[22] = f[8] - emax;
        }
        self.eval.grain = grain;
        out
    }

    /// Score of each move for the priors (before the softmax).
    pub fn prior_scores(&mut self, b: &mut Board, turn: i8, moves: &[Mv]) -> Vec<f32> {
        match self.mcts.prior_mode {
            0 => vec![0.0; moves.len()],
            2 if self.mcts.policy.is_some() => {
                let feats = self.move_features(b, turn, moves);
                let pol = self.mcts.policy.clone().unwrap();
                feats.iter().map(|f| pol.score(f)).collect()
            }
            _ => {
                let feats = self.move_features(b, turn, moves);
                feats.iter().map(|f| f[19]).collect()
            }
        }
    }

    fn softmax_priors(&self, scores: &[f32]) -> Vec<f32> {
        let t = self.mcts.temp.max(1.0e-3);
        let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut p: Vec<f32> = scores.iter().map(|s| ((s - mx) / t).exp()).collect();
        let z: f32 = p.iter().sum();
        for x in p.iter_mut() { *x /= z; }
        p
    }

    fn leaf_value(&mut self, b: &mut Board, turn: i8, hm: i32, ply: usize) -> f32 {
        let ply = ply.min(24);
        let s = if self.mcts.leaf_depth > 0 {
            self.alphabeta(b, turn, hm, self.mcts.leaf_depth, -INF, INF, ply, true)
        } else {
            let qd = self.quiesce_depth;
            self.quiesce(b, turn, hm, -INF, INF, qd, ply)
        };
        if s >= MATE_THRESHOLD { 0.999 } else if s <= -MATE_THRESHOLD { -0.999 } else { (s / self.mcts.vscale).tanh() }
    }

    /// Expand a leaf node and return its value (RY-relative).
    fn expand(&mut self, tree: &mut Tree, ni: usize, b: &mut Board, turn: i8, hm: i32, ply: usize) -> f32 {
        let r = position_result(b, hm, self.max_halfmoves);
        if r != ONGOING {
            let v = match r { RY_WIN => 1.0, BG_WIN => -1.0, _ => 0.0 };
            if r != DRAW { tree.nodes[ni].proven = v as i8; }
            tree.nodes[ni].expanded = true;     // terminal: no edges
            return v;
        }
        let moves = b.legal_moves(turn);
        let sgn = team_sign(turn);
        // a king we can take ends the game: proven win for the side to move
        if moves.iter().any(|m| b.get(m.tr, m.tc).0 == KING) {
            tree.nodes[ni].proven = sgn as i8;
            tree.nodes[ni].expanded = true;
            return sgn;
        }
        if moves.is_empty() {
            // checkmate (in check: the side to move loses) or stalemate (draw)
            let v = if b.is_in_check(turn) { -sgn } else { 0.0 };
            if v != 0.0 { tree.nodes[ni].proven = v as i8; }
            tree.nodes[ni].expanded = true;     // terminal: no edges
            return v;
        }
        let v = self.leaf_value(b, turn, hm, ply);
        tree.nodes[ni].mm = v;
        if tree.edges.len() + moves.len() + 1 > self.mcts.max_edges {
            return v;                           // tree full: stay a leaf
        }
        let first = tree.edges.len() as u32;
        if moves.is_empty() {
            tree.edges.push(Edge { mv: PASS, prior: 1.0, n: 0, w: 0.0, child: NONE_IX });
        } else {
            let sc = self.prior_scores(b, turn, &moves);
            let pr = self.softmax_priors(&sc);
            for (m, p) in moves.iter().zip(pr.iter()) {
                tree.edges.push(Edge { mv: pack(m), prior: *p, n: 0, w: 0.0, child: NONE_IX });
            }
        }
        let nd = &mut tree.nodes[ni];
        nd.first = first;
        nd.cnt = tree.edges.len() as u32 - first;
        nd.expanded = true;
        v
    }

    /// PUCT choice at an expanded node.
    fn select(&self, tree: &Tree, ni: usize) -> usize {
        let nd = tree.nodes[ni];
        let s = team_sign(nd.turn);
        let sqrt_n = (nd.n.max(1) as f32).sqrt();
        let parent_q = if nd.n > 0 { s * nd.w / nd.n as f32 } else { 0.0 };
        let fpu = parent_q - self.mcts.fpu;
        let mut best = nd.first as usize;
        let mut best_v = f32::NEG_INFINITY;
        for ei in nd.first as usize..(nd.first + nd.cnt) as usize {
            let e = tree.edges[ei];
            let v = if e.child != NONE_IX && tree.nodes[e.child as usize].proven != 0 {
                // decided: no exploration bonus
                s * tree.nodes[e.child as usize].proven as f32
            } else {
                let q = if e.n > 0 {
                    let mean = s * e.w / e.n as f32;
                    if self.mcts.mmw > 0.0 && e.child != NONE_IX {
                        (1.0 - self.mcts.mmw) * mean + self.mcts.mmw * s * tree.nodes[e.child as usize].mm
                    } else { mean }
                } else { fpu };
                q + self.mcts.cpuct * e.prior * sqrt_n / (1.0 + e.n as f32)
            };
            if v > best_v { best_v = v; best = ei; }
        }
        best
    }

    /// One playout from the root: select down to a leaf, expand and evaluate
    /// it, back the value up. Returns the depth reached.
    fn playout(&mut self, tree: &mut Tree, root: &Board, root_turn: i8, root_hm: i32) -> usize {
        let mut b = root.clone();
        let mut turn = root_turn;
        let mut hm = root_hm;
        let mut ni = 0usize;
        let mut path_nodes: Vec<usize> = Vec::with_capacity(32);
        let mut path_edges: Vec<usize> = Vec::with_capacity(32);
        let v;
        loop {
            let nd = tree.nodes[ni];
            if nd.proven != 0 { v = nd.proven as f32; break; }
            if !nd.expanded {
                v = self.expand(tree, ni, &mut b, turn, hm, path_edges.len());
                break;
            }
            if nd.cnt == 0 { v = 0.0; break; }        // terminal draw
            let ei = self.select(tree, ni);
            path_nodes.push(ni);
            path_edges.push(ei);
            let mv = tree.edges[ei].mv;
            if mv != PASS { b.make(&unpack(mv), turn); }
            turn = next_turn(&b, turn);
            hm += 1;
            if tree.edges[ei].child == NONE_IX {
                tree.nodes.push(Node { first: 0, cnt: 0, expanded: false, proven: 0, turn, n: 0, w: 0.0, mm: 0.0 });
                tree.edges[ei].child = (tree.nodes.len() - 1) as u32;
            }
            ni = tree.edges[ei].child as usize;
        }
        // back up
        tree.nodes[ni].n += 1;
        tree.nodes[ni].w += v;
        let depth = path_edges.len();
        for k in (0..depth).rev() {
            let (pi, ei) = (path_nodes[k], path_edges[k]);
            tree.edges[ei].n += 1;
            tree.edges[ei].w += v;
            tree.nodes[pi].n += 1;
            tree.nodes[pi].w += v;
            // implicit minimax: the best child for the side to move
            if self.mcts.mmw > 0.0 {
                let nd = tree.nodes[pi];
                let s = team_sign(nd.turn);
                let mut best = f32::NEG_INFINITY;
                for k in nd.first..nd.first + nd.cnt {
                    let c = tree.edges[k as usize].child;
                    if c != NONE_IX {
                        let cn = tree.nodes[c as usize];
                        if cn.n == 0 { continue; }
                        let val = if cn.proven != 0 { cn.proven as f32 } else { cn.mm };
                        if s * val > best { best = s * val; }
                    }
                }
                if best > f32::NEG_INFINITY { tree.nodes[pi].mm = s * best; }
            }
            // solver
            let child = tree.edges[ei].child as usize;
            let cp = tree.nodes[child].proven;
            if cp != 0 && tree.nodes[pi].proven == 0 {
                let s = team_sign(tree.nodes[pi].turn) as i8;
                if cp == s {
                    tree.nodes[pi].proven = s;
                } else {
                    let nd = tree.nodes[pi];
                    let all_lost = (nd.first..nd.first + nd.cnt).all(|e| {
                        let c = tree.edges[e as usize].child;
                        c != NONE_IX && tree.nodes[c as usize].proven == -s
                    });
                    if all_lost { tree.nodes[pi].proven = -s; }
                }
            }
        }
        depth
    }

    /// MCTS move choice. Returns (move, score in pawns, depth of the most
    /// visited line, playouts).
    pub fn mcts_search(&mut self, b: &Board, turn: i8, halfmoves: i32, max_depth: i32, time_budget: f64)
        -> (Option<Mv>, f32, i32, u64)
    {
        let start = Instant::now();
        self.deadline = None;
        self.mate_deadline = None;
        self.nodes = 0;
        // the forced-mate probe (alpha-beta), like the alpha-beta engine, when on
        if self.mate_plies > 0 {
            let mb = if time_budget > 0.0 { (time_budget * 0.2).min(1.5) } else { 1.0 };
            self.mate_deadline = Some(start + std::time::Duration::from_secs_f64(mb));
            self.mate_timed_out = false;
            let found = self.mate_search(b, turn, halfmoves, self.mate_plies);
            self.mate_deadline = None;
            if let Some((mv, dist)) = found {
                let score = team_sign(turn) * (MATE - dist as f32);
                return (Some(mv), score, dist, self.nodes);
            }
        }
        let mut board = b.clone();
        let legal = board.legal_moves(turn);
        if legal.is_empty() { return (None, 0.0, 0, 0); }
        if let Some(m) = legal.iter().find(|m| board.get(m.tr, m.tc).0 == KING) {
            return (Some(*m), team_sign(turn) * (MATE - 1.0), 1, 0);    // take the king
        }
        if legal.len() == 1 { return (Some(legal[0]), 0.0, 1, 0); }
        let mut tree = Tree { nodes: Vec::with_capacity(1 << 16), edges: Vec::with_capacity(1 << 20) };
        tree.nodes.push(Node { first: 0, cnt: 0, expanded: false, proven: 0, turn, n: 0, w: 0.0, mm: 0.0 });
        let max_playouts: u64 = if time_budget > 0.0 { u64::MAX } else { (max_depth.max(1) as u64) * 1000 };
        let mut playouts = 0u64;
        let mut max_d = 0usize;
        loop {
            let d = self.playout(&mut tree, b, turn, halfmoves);
            if d > max_d { max_d = d; }
            playouts += 1;
            if tree.nodes[0].proven != 0 { break; }
            if playouts >= max_playouts { break; }
            if self.ext_stop.load(Ordering::Relaxed) { break; }
            if time_budget > 0.0 && start.elapsed().as_secs_f64() >= time_budget { break; }
        }
        self.mcts.last_playouts = playouts;
        self.mcts.last_tree_depth = max_d as i32;
        // the move: a proven win, else the most visited move that is not lost by proof
        let root = tree.nodes[0];
        self.mcts.last_root = (root.first..root.first + root.cnt).map(|k| {
            let e = tree.edges[k as usize];
            let q = if e.child != NONE_IX && tree.nodes[e.child as usize].proven != 0 {
                tree.nodes[e.child as usize].proven as f32 * 9.0
            } else if e.n > 0 { e.w / e.n as f32 } else { 0.0 };
            (if e.mv == PASS { Mv::new(-1, -1, -1, -1) } else { unpack(e.mv) }, e.prior, e.n, q)
        }).collect();
        let s = team_sign(turn);
        let mut best: Option<usize> = None;
        let mut best_key = (i32::MIN, f32::NEG_INFINITY);
        for ei in root.first as usize..(root.first + root.cnt) as usize {
            let e = tree.edges[ei];
            let cp = if e.child != NONE_IX { tree.nodes[e.child as usize].proven } else { 0 };
            let rank: i32 = if cp as f32 == s { 2 } else if cp as f32 == -s { 0 } else { 1 };
            let q = if e.n > 0 { s * e.w / e.n as f32 } else { -2.0 };
            let key = (rank * 1_000_000_000 + e.n.min(999_999_999) as i32, q);
            if key.0 > best_key.0 || (key.0 == best_key.0 && key.1 > best_key.1) { best_key = key; best = Some(ei); }
        }
        let ei = match best { Some(e) => e, None => return (Some(legal[0]), 0.0, 0, playouts) };
        let e = tree.edges[ei];
        let q = if e.n > 0 { e.w / e.n as f32 } else { 0.0 };            // RY-relative
        let score = self.mcts.vscale * q.clamp(-0.999, 0.999).atanh();
        // length of the most visited line
        let mut pv = 0i32;
        let mut cur = e.child;
        while cur != NONE_IX && pv < 64 {
            pv += 1;
            let nd = tree.nodes[cur as usize];
            if !nd.expanded || nd.cnt == 0 { break; }
            let mut bc = NONE_IX; let mut bn = 0u32;
            for k in nd.first..nd.first + nd.cnt {
                let ed = tree.edges[k as usize];
                if ed.n > bn { bn = ed.n; bc = ed.child; }
            }
            cur = bc;
        }
        let mv = if e.mv == PASS { None } else { Some(unpack(e.mv)) };
        (mv, score, pv + 1, playouts)
    }
}
