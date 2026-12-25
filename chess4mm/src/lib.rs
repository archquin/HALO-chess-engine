// lib.rs — Python bindings for the Rust minimax chess engine.
//
// Everything except training runs here: board, move generation, feature
// extraction, per-piece network inference, and the full alpha-beta search.
// Python's only jobs are (1) training the piece nets with autograd and
// (2) pushing the resulting weights in via set_piece_weights.
//
// Feature extraction lives ONLY in Rust and is exposed to Python via
// `features()`, so the training features and the inference features are
// guaranteed identical -- they're the same code.

use pyo3::prelude::*;

mod board;
mod eval;
mod rich;
mod adv;
mod halo;
mod halo_inc;
mod halo2;
mod lean;
mod thr;
mod tnet;
mod nnue;
mod search;
mod policy;
mod point;
mod mate;

use board::*;
use eval::{Evaluator, N_FEATURES, N_TYPES, N_CLS, classical_features};
use search::{Searcher, position_result, ONGOING, RY_WIN, BG_WIN, DRAW};
use search::mcts::{TreePolicy, NF};
use nnue::{NNUE_FEATURES, ACC_SIZE, L1, L2, feature_index};

#[pyclass]
pub struct Engine {
    board: Board,
    #[pyo3(get, set)]
    turn: i8,
    #[pyo3(get, set)]
    halfmoves: i32,
    searcher: Searcher,
    trade: [f32; 8],                                            // 18: what the pieces are worth in an exchange
}

#[pymethods]
impl Engine {
    #[new]
    #[pyo3(signature = (hidden=32))]
    fn new(hidden: usize) -> Self {
        Engine {
            board: Board::new(),
            turn: RED,
            halfmoves: 0,
            searcher: Searcher::new(Evaluator::new(hidden)),
            trade: [0.0, 1.0, 3.0, 3.0, 5.0, 9.0, 0.0, 0.0],
        }
    }

    // ── position setup ─────────────────────────────────────────

    fn reset(&mut self) {
        self.board.reset();
        self.turn = RED;
        self.halfmoves = 0;
    }

    fn set_fen4(&mut self, fen4: &str) {
        self.board.set_fen4(fen4);
    }

    /// Set the board from a flat [28*14*14] plane encoding
    /// (plane = owner*6 + type-1), matching the training data format.
    fn set_planes(&mut self, planes: Vec<f32>) -> PyResult<()> {
        if planes.len() < 24 * NUM_SQUARES {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "planes too short: expected at least 24*196",
            ));
        }
        self.board = Board::empty();
        for plane in 0..24usize {
            let owner = (plane / 6) as i8;
            let ptype = (plane % 6) as i8 + 1;
            let base = plane * NUM_SQUARES;
            for s in 0..NUM_SQUARES {
                if planes[base + s] > 0.5 {
                    let r = (s / BOARD_SIZE as usize) as i32;
                    let c = (s % BOARD_SIZE as usize) as i32;
                    if !is_dead(r, c) {
                        self.board.set(r, c, ptype, owner);
                    }
                }
            }
        }
        Ok(())
    }

    fn piece_at(&self, r: i32, c: i32) -> (i8, i8) {
        self.board.get(r, c)
    }

    /// The board as 392 bytes, (piece type, owner) for each of the 196
    /// squares (type 0 = empty). A fast export for self-play code.
    fn board_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, pyo3::types::PyBytes> {
        let v: Vec<u8> = self.board.sq.iter().map(|&x| x as u8).collect();
        pyo3::types::PyBytes::new_bound(py, &v)
    }

    /// Set the position from board_bytes() output, the side to move and the
    /// half-move count.
    fn set_board_bytes(&mut self, data: &[u8], turn: i8, halfmoves: i32) -> PyResult<()> {
        if data.len() < NUM_SQUARES * 2 {
            return Err(pyo3::exceptions::PyValueError::new_err("need 392 bytes"));
        }
        self.board = Board::empty();
        for s in 0..NUM_SQUARES {
            let (t, o) = (data[s * 2] as i8, data[s * 2 + 1] as i8);
            if t != EMPTY {
                let (r, c) = ((s / BOARD_SIZE as usize) as i32, (s % BOARD_SIZE as usize) as i32);
                if !is_dead(r, c) { self.board.set(r, c, t, o); }
            }
        }
        self.turn = turn;
        self.halfmoves = halfmoves;
        Ok(())
    }

    fn points(&self) -> Vec<i32> {
        self.board.points.to_vec()
    }

    fn material(&self) -> f32 {
        self.board.material()
    }

    // ── moves ──────────────────────────────────────────────────

    /// Legal moves for the side to move, as (fr, fc, tr, tc, promo) tuples.
    fn legal_moves(&mut self) -> Vec<(i32, i32, i32, i32, i8)> {
        self.board
            .legal_moves(self.turn)
            .into_iter()
            .map(|m| (m.fr, m.fc, m.tr, m.tc, m.promo))
            .collect()
    }

    fn apply_move(&mut self, mv: (i32, i32, i32, i32, i8)) {
        let m = Mv { fr: mv.0, fc: mv.1, tr: mv.2, tc: mv.3, promo: mv.4 };
        self.board.apply(&m, self.turn);
        self.halfmoves += 1;
        let mut t = self.turn;
        for _ in 0..4 {
            t = (t + 1) % 4;
            if !self.board.eliminated[t as usize] { break; }
        }
        self.turn = t;
    }

    fn advance_turn(&mut self) {
        self.board.ep_pass(self.turn);            // a pass uses up this player's en passant chance
        let mut t = self.turn;
        for _ in 0..4 {
            t = (t + 1) % 4;
            if !self.board.eliminated[t as usize] { break; }
        }
        self.turn = t;
        self.halfmoves += 1;
    }

    /// 0 = ongoing, 1 = team RY win, 2 = team BG win, 3 = draw
    /// Game result (Chess.com Teams rules): a king taken, or the side to
    /// move checkmated (its team loses) or stalemated (a draw).
    fn result(&mut self) -> i32 {
        crate::search::full_result(&mut self.board, self.turn, self.halfmoves,
                                   self.searcher.max_halfmoves)
    }

    fn is_terminal(&mut self) -> bool {
        self.result() != ONGOING
    }

    // ── evaluation ─────────────────────────────────────────────

    /// Static evaluation of the current position (positive favours team RY).
    #[pyo3(signature = (fast=true))]
    fn evaluate(&self, fast: bool) -> f32 {
        self.searcher.eval.evaluate_turn(&self.board, self.turn, fast)
    }

    /// Per-piece features for the current board.
    /// Returns (types, owners, flat_features) where flat_features is
    /// len(types) * 13 laid out row-major. Used by the Python trainer so that
    /// training and inference share one feature implementation.
    #[pyo3(signature = (fast=true))]
    fn features(&self, fast: bool) -> (Vec<i8>, Vec<i8>, Vec<f32>) {
        self.searcher.eval.features_for(&self.board, fast)
    }

    // ── weights ────────────────────────────────────────────────

    /// Push one piece type's trained weights (type_idx 0..5 = pawn..king).
    /// Layouts match PyTorch nn.Linear: w1 [hidden*13], w2 [hidden*hidden],
    /// wo [hidden].
    #[allow(clippy::too_many_arguments)]
    fn set_piece_weights(
        &mut self,
        type_idx: usize,
        hidden: usize,
        w1: Vec<f32>,
        b1: Vec<f32>,
        w2: Vec<f32>,
        b2: Vec<f32>,
        wo: Vec<f32>,
        bo: f32,
    ) -> PyResult<()> {
        if type_idx >= N_TYPES {
            return Err(pyo3::exceptions::PyValueError::new_err("type_idx must be 0..5"));
        }
        if w1.len() != hidden * N_FEATURES
            || b1.len() != hidden
            || w2.len() != hidden * hidden
            || b2.len() != hidden
            || wo.len() != hidden
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "weight shape mismatch",
            ));
        }
        let net = &mut self.searcher.eval.nets[type_idx];
        net.hidden = hidden;
        net.w1 = w1;
        net.b1 = b1;
        net.w2 = w2;
        net.b2 = b2;
        net.wo = wo;
        net.bo = bo;
        Ok(())
    }

    fn set_base_values(&mut self, vals: Vec<f32>, scale: f32) -> PyResult<()> {
        if vals.len() != N_TYPES {
            return Err(pyo3::exceptions::PyValueError::new_err("need 6 base values"));
        }
        for i in 0..N_TYPES {
            self.searcher.eval.base_value[i] = vals[i];
        }
        self.searcher.eval.scale = scale;
        Ok(())
    }

    /// Load the NNUE feature transformer (ft_w is [ACC_SIZE*NNUE_FEATURES]).
    fn set_nnue_transformer(&mut self, ft_w: Vec<f32>, ft_b: Vec<f32>) -> PyResult<()> {
        if ft_w.len() != ACC_SIZE * NNUE_FEATURES || ft_b.len() != ACC_SIZE {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "nnue transformer shape mismatch"));
        }
        self.searcher.eval.nnue.ft_w = ft_w;
        self.searcher.eval.nnue.ft_b = ft_b;
        Ok(())
    }

    /// Load the NNUE dense head.
    #[allow(clippy::too_many_arguments)]
    fn set_nnue_head(&mut self, l1_w: Vec<f32>, l1_b: Vec<f32>,
                     l2_w: Vec<f32>, l2_b: Vec<f32>,
                     out_w: Vec<f32>, out_b: f32, scale: f32) -> PyResult<()> {
        if l1_w.len() != L1 * 2 * ACC_SIZE || l1_b.len() != L1
            || l2_w.len() != L2 * L1 || l2_b.len() != L2
            || out_w.len() != L2 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "nnue head shape mismatch"));
        }
        let n = &mut self.searcher.eval.nnue;
        n.l1_w = l1_w; n.l1_b = l1_b;
        n.l2_w = l2_w; n.l2_b = l2_b;
        n.out_w = out_w; n.out_b = out_b;
        n.scale = scale;
        n.loaded = true;
        Ok(())
    }

    /// Turn the NNUE evaluation on/off. When on (and loaded), it replaces the
    /// per-piece nets entirely.
    /// (features, acc, l1, l2) so a loader can verify a weights file fits.
    fn nnue_dims(&self) -> (usize, usize, usize, usize) {
        (NNUE_FEATURES, ACC_SIZE, L1, L2)
    }

    /// Piece-square table eval (6*196 values, owner frame, pawns).
    fn set_pst(&mut self, table: Vec<f32>) -> PyResult<()> {
        if table.len() != 6 * NUM_SQUARES {
            return Err(pyo3::exceptions::PyValueError::new_err("pst needs 6*196 values"));
        }
        self.searcher.eval.set_table(table);
        Ok(())
    }

    /// King danger weights for the table eval: [wP,wN,wB,wR,wQ,wK, radius, lin, quad].
    /// Pass an empty list to switch it off.
    fn set_king_danger(&mut self, kd: Vec<f32>) -> PyResult<()> {
        if !(kd.is_empty() || kd.len() == 9) {
            return Err(pyo3::exceptions::PyValueError::new_err("king danger needs 9 values (or none)"));
        }
        self.searcher.eval.set_kd(kd);
        Ok(())
    }

    fn set_use_pst(&mut self, on: bool) {
        self.searcher.eval.use_pst = on;
    }

    fn set_use_nnue(&mut self, on: bool) {
        self.searcher.eval.use_nnue = on;
    }

    /// NNUE as a correction added to the table evaluation (needs weights loaded).
    fn set_nnue_residual(&mut self, on: bool) {
        self.searcher.eval.nnue_residual = on;
    }

    /// Mixture of experts for the NNUE: extra heads (l1_w, l1_b, l2_w, l2_b,
    /// out_w, out_b) after the main one, chosen by the number of pieces on the
    /// board (head k when k of `bounds` are <= the count). Empty = one head.
    #[allow(clippy::type_complexity)]
    fn set_nnue_experts(&mut self, bounds: Vec<i32>,
                        heads: Vec<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, f32)>) -> PyResult<()> {
        use crate::nnue::{Head, ACC_SIZE, L1, L2};
        if bounds.len() != heads.len() {
            return Err(pyo3::exceptions::PyValueError::new_err("need one bound per extra head"));
        }
        let mut extra = Vec::new();
        for (l1_w, l1_b, l2_w, l2_b, out_w, out_b) in heads {
            if l1_w.len() != L1 * 2 * ACC_SIZE || l1_b.len() != L1 || l2_w.len() != L2 * L1
                || l2_b.len() != L2 || out_w.len() != L2 {
                return Err(pyo3::exceptions::PyValueError::new_err("expert head has the wrong size for this build"));
            }
            extra.push(Head { l1_w, l1_b, l2_w, l2_b, out_w, out_b });
        }
        self.searcher.eval.nnue.extra = extra;
        self.searcher.eval.nnue.bounds = bounds;
        Ok(())
    }

    /// Blend the two NNUE expert heads by the number of pieces: head 1's
    /// weight rises from 0 at `lo` pieces to 1 at `hi` (lo = hi = 0: off).
    fn set_nnue_soft(&mut self, lo: i32, hi: i32) {
        self.searcher.eval.nnue.soft = if hi > lo { Some((lo, hi)) } else { None };
    }

    /// Singular extensions: from `depth` plies of remaining depth (0 = off), a
    /// table move that beats every other move by `margin` pawns in a half-depth
    /// search is searched one ply deeper.
    #[pyo3(signature = (depth=6, margin=0.5))]
    fn set_singular(&mut self, depth: i32, margin: f32) {
        self.searcher.se_depth = depth;
        self.searcher.se_margin = margin;
    }

    /// Search extras (all off by default): ordering bits (1 counter-move,
    /// 2 losing captures last, 4 follow-up history), razoring margin (pawns per
    /// ply), ProbCut margin (pawns), MTD(f) at the root, helper threads skipping
    /// depths in blocks.
    #[pyo3(signature = (ord_mode=0, razor=0.0, probcut=0.0, mtdf=false, smp_skip=false))]
    fn set_search_extras(&mut self, ord_mode: u8, razor: f32, probcut: f32, mtdf: bool, smp_skip: bool) {
        self.searcher.set_extras(ord_mode, razor, probcut, mtdf, smp_skip);
    }

    /// FCM-AB (search/fcm.rs): a static fuzzy cognitive map orders, extends,
    /// reduces and prunes moves at nodes with >= min_depth plies left.
    /// weights: 20*20 floats, w[from*20 + to]; concepts 0-15 are the inputs
    /// (check, capture, threat, near_king, danger, material, landing, depth,
    /// escape, see, piece, defended, fork, centre, promo, qrel), 16-19 the outputs
    /// (priority, extend, reduce, prune). The defaults change nothing
    /// (k_prio 0, thresholds 2 = never, k_red 0).
    #[pyo3(signature = (on=true, weights=None, lam=1.0, steps=3, min_depth=3, k_prio=0.0,
                        ext_thr=2.0, k_red=0.0, prune_thr=2.0, min_keep=4, use_q=false, q_depth=8))]
    #[allow(clippy::too_many_arguments)]
    fn set_fcm(&mut self, on: bool, weights: Option<Vec<f32>>, lam: f32, steps: usize, min_depth: i32,
               k_prio: f32, ext_thr: f32, k_red: f32, prune_thr: f32, min_keep: usize, use_q: bool,
               q_depth: i32) -> PyResult<()> {
        use search::fcm::FCM_N;
        let f = &mut self.searcher.fcm;
        if let Some(w) = weights {
            if w.len() != FCM_N * FCM_N {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("need {} weights", FCM_N * FCM_N)));
            }
            for i in 0..FCM_N { for j in 0..FCM_N { f.w[i][j] = w[i * FCM_N + j]; } }
        }
        f.on = on; f.lam = lam; f.steps = steps; f.min_depth = min_depth; f.k_prio = k_prio;
        f.ext_thr = ext_thr; f.k_red = k_red; f.prune_thr = prune_thr; f.min_keep = min_keep;
        f.use_q = use_q; f.q_depth = q_depth;
        Ok(())
    }

    /// The FCM input concepts of every legal move here, exactly as the search
    /// computes them at a node with `depth` plies left: [(move, [16 floats])] (qrel included).
    fn fcm_concepts(&mut self, depth: i32) -> Vec<((i32, i32, i32, i32, i8), Vec<f32>)> {
        let (turn, hm) = (self.turn, self.halfmoves);
        self.searcher.fcm_concepts_all(&self.board, turn, hm, depth).into_iter()
            .map(|(m, a)| ((m.fr, m.fc, m.tr, m.tc, m.promo), a.to_vec())).collect()
    }

    /// The map's outputs (priority, extend, reduce, prune) for the 16 input concepts.
    fn fcm_eval(&self, a0: Vec<f32>) -> PyResult<Vec<f32>> {
        use search::fcm::FCM_IN;
        if a0.len() != FCM_IN {
            return Err(pyo3::exceptions::PyValueError::new_err(format!("need {} concepts", FCM_IN)));
        }
        let mut a = [0f32; FCM_IN];
        a.copy_from_slice(&a0);
        Ok(self.searcher.fcm.run(&a).to_vec())
    }

    /// Reduction polynomial for late quiet moves: 12 weights in the order of
    /// lmr_poly_names() (plies per unit of each term). All 0 = plain reductions.
    fn set_lmr_poly(&mut self, weights: Vec<f32>) -> PyResult<()> {
        use search::LMR_TERMS;
        if weights.len() != LMR_TERMS {
            return Err(pyo3::exceptions::PyValueError::new_err(format!("need {} weights", LMR_TERMS)));
        }
        for k in 0..LMR_TERMS { self.searcher.lmr_poly[k] = weights[k]; }
        self.searcher.lmr_poly_on = weights.iter().any(|w| *w != 0.0);
        Ok(())
    }

    /// The value twin's imaginary part (sharpness) on the NNUE accumulators:
    /// Im = w . (relu(acc_stm) + relu(acc_next)) + b, used standardized,
    /// (Im - mean) / sd, as the reduction polynomial's "sharp" term.
    fn set_nnue_sharp(&mut self, w: Vec<f32>, b: f32, mean: f32, sd: f32) -> PyResult<()> {
        if w.len() != ACC_SIZE {
            return Err(pyo3::exceptions::PyValueError::new_err(format!("need {} weights", ACC_SIZE)));
        }
        let n = &mut self.searcher.eval.nnue;
        n.sharp_w = w; n.sharp_b = b; n.sharp_mean = mean; n.sharp_sd = sd;
        Ok(())
    }

    /// Names of the reduction polynomial's terms, in weight order.
    #[staticmethod]
    fn lmr_poly_names() -> Vec<String> {
        search::LMR_TERM_NAMES.iter().map(|s| s.to_string()).collect()
    }

    /// Deepest ply the last search reached (selective depth).
    fn last_seldepth(&self) -> usize {
        self.searcher.seldepth
    }

    /// Incremental NNUE accumulators in the search (default on; off = recompute
    /// at every evaluation, for checking).
    fn set_nnue_inc(&mut self, on: bool) {
        self.searcher.nnue_inc = on;
    }

    /// Quiescence-search score of the current position (RY-relative).
    fn qsearch_score(&mut self) -> f32 {
        self.searcher.qscore(&self.board, self.turn, self.halfmoves)
    }

    /// Feature indices that fire for the current board, RY perspective.
    /// Returns the list of active feature indices (for training / debugging).
    fn nnue_features(&self, view: usize) -> Vec<u32> {
        let mut out = Vec::new();
        for r in 0..14 {
            for c in 0..14 {
                let (t, o) = self.board.get(r, c);
                if t == 0 { continue; }
                let sq = (r * 14 + c) as usize;
                out.push(feature_index(sq, t, o, view) as u32);
            }
        }
        out
    }

    /// Mark the evaluator as trained (otherwise it falls back to material).
    fn set_loaded(&mut self, loaded: bool) {
        self.searcher.eval.loaded = loaded;
    }

    /// 0 = pure network eval, 1 = pure material. Blending stabilises a
    /// lightly-trained network.
    fn set_blend_material(&mut self, blend: f32) {
        self.searcher.eval.blend_material = blend.clamp(0.0, 1.0);
    }

    fn set_fast_features(&mut self, fast: bool) {
        self.searcher.fast_features = fast;
    }

    fn set_max_halfmoves(&mut self, n: i32) {
        self.searcher.max_halfmoves = n;
    }

    fn set_quiesce_depth(&mut self, d: i32) {
        self.searcher.quiesce_depth = d;
    }

    /// 4-player threat awareness in quiescence (default on): no "stand pat"
    /// when our king, or our partner's king, is about to be taken; a king
    /// capture always counts. Off = the old capture-only quiescence.
    fn set_qs_threats(&mut self, on: bool) {
        self.searcher.qs_threats = on;
    }

    /// Order root moves by an unrounded shallow search first (default on),
    /// so ties between equally-scored moves follow the eval, not move order.
    fn set_root_presort(&mut self, on: bool) {
        self.searcher.root_presort = on;
    }

    /// Quiescence plies that also follow quiet checks (0 = captures only).
    fn set_qs_checks(&mut self, n: i32) {
        self.searcher.qs_checks = n.max(0);
    }

    /// Principal-variation search (default on).
    fn set_pvs(&mut self, on: bool) {
        self.searcher.use_pvs = on;
    }

    /// Threads share one hash table (Lazy SMP, default) or split the root moves.
    fn set_lazy_smp(&mut self, on: bool) {
        self.searcher.lazy_smp = on;
    }

    /// 0 = old pruning, 1 = logarithmic LMR + late-move & futility pruning.
    /// King-line weights for the table eval: [w_line, w_pin, w_shelter], or
    /// an empty list for off.
    fn set_king_lines(&mut self, kx: Vec<f32>) -> PyResult<()> {
        if !(kx.is_empty() || kx.len() == 3 || kx.len() == 6) {
            return Err(pyo3::exceptions::PyValueError::new_err("king lines need 3 or 6 values (or none)"));
        }
        self.searcher.eval.kx = kx;
        Ok(())
    }

    /// [lines, pinned, shelter] per player's king for the current board.
    fn king_line_features(&self) -> Vec<Vec<f32>> {
        crate::eval::king_line_features(&self.board).iter().map(|f| f.to_vec()).collect()
    }

    /// Reverse futility pruning margin per ply (eval units); 0 = off.
fn set_bold_t(&mut self, lo: f32, hi: f32) { self.searcher.bold_t = [lo, hi]; }
    fn set_bold(&mut self, rfp_depth: i32, tt_less: i32, tt_margin: f32, heat: i32) -> Vec<u64> { let s = &mut self.searcher; s.bold_heat = heat; s.rfp_depth = rfp_depth; s.tt_less = tt_less; s.tt_m = tt_margin; let n = s.bold_n.to_vec(); s.bold_n = [0; 3]; n }
        fn set_rfp(&mut self, margin: f32) {
        self.searcher.rfp_margin = margin.max(0.0);
    }

    /// Internal iterative reduction on/off.
    fn set_iir(&mut self, on: bool) {
        self.searcher.iir = on;
    }

    fn set_pruning(&mut self, level: i32) {
        self.searcher.pruning = level;
    }

    /// A move that loses material (after the forced captures) is played only
    /// if it beats the best material-keeping move by this many units (0 = off).
    fn set_sac_margin(&mut self, margin: f32) {
        self.searcher.sac_margin = margin.max(0.0);
    }

    /// Table eval: round the score to multiples of `g` (0 = off).
    fn set_eval_grain(&mut self, g: f32) {
        self.searcher.eval.grain = g; self.searcher.eval.goff = 0.0;
    }

    /// Deep Blue-style terms (mobility, king-zone attacks, escape squares):
    /// weights in pawns, length N_CLS, or empty to switch them off.
    fn set_classical(&mut self, w: Vec<f32>) -> PyResult<()> {
        if !w.is_empty() && w.len() != N_CLS {
            return Err(pyo3::exceptions::PyValueError::new_err(
                format!("set_classical: need {} weights, got {}", N_CLS, w.len())));
        }
        self.searcher.eval.cls = w;
        Ok(())
    }

    /// The raw classical feature values of the current position (RY-relative).
    fn classical_features(&self) -> Vec<f32> {
        classical_features(&self.board).to_vec()
    }

    /// For every legal move: (move, quiescence score, leaf pieces
    /// [(square, type, owner)], leaf classical features). Tuning data only.
    fn move_leaves(&mut self, qdepth: i32)
        -> Vec<((i32, i32, i32, i32, i8), f32, Vec<(i32, i8, i8)>, Vec<f32>)>
    {
        let res = self.searcher.move_leaves(&self.board, self.turn, self.halfmoves, qdepth);
        res.into_iter().map(|(m, s, leaf)| {
            let mut pcs = Vec::with_capacity(64);
            for r in 0..BOARD_SIZE {
                for c in 0..BOARD_SIZE {
                    if is_dead(r, c) { continue; }
                    let (t, o) = leaf.get(r, c);
                    if t != EMPTY { pcs.push((r * BOARD_SIZE + c, t, o)); }
                }
            }
            ((m.fr, m.fc, m.tr, m.tc, m.promo), s, pcs, classical_features(&leaf).to_vec())
        }).collect()
    }

    /// Table eval: linear score instead of 10*tanh(E/8).
    /// 15: weights of the terms in rich.rs (what the pieces do); [] = off.
    fn set_rich(&mut self, w: Vec<f32>) -> PyResult<()> {
        if !(w.is_empty() || w.len() == rich::N_RICH) { return Err(pyo3::exceptions::PyValueError::new_err(format!("set_rich: need {} weights", rich::N_RICH))); }
        self.searcher.eval.rich = w; Ok(())
    }
    /// 15: the raw terms of the current position, Red+Yellow minus Blue+Green, and their names.
    fn rich_features(&self) -> Vec<f32> { rich::rich_features(&self.board).to_vec() }
    #[staticmethod]
    fn rich_names() -> Vec<&'static str> { rich::RICH_NAMES.to_vec() }
    /// 15: the early-game part of the table (see eval.rs pst2); [] = off.
    fn set_pst2(&mut self, t: Vec<f32>) -> PyResult<()> {
        if !(t.is_empty() || t.len() == self.searcher.eval.pst.len()) { return Err(pyo3::exceptions::PyValueError::new_err("pst2 needs as many values as pst")); }
        self.searcher.eval.pst2 = t; Ok(())
    }

    fn set_pst_linear(&mut self, on: bool) {
        self.searcher.eval.pst_linear = on;
    }

    /// Transposition table on/off (big strength gain; leave on).
    fn set_use_tt(&mut self, on: bool) {
        self.searcher.use_tt = on;
    }

    /// Null-move pruning on/off.
    fn set_use_null_move(&mut self, on: bool) {
        self.searcher.use_null_move = on;
    }

    /// Late move reductions on/off.
    fn set_use_lmr(&mut self, on: bool) {
        self.searcher.use_lmr = on;
    }

    /// Wipe TT / killers / history (call between unrelated positions).
    fn clear_tables(&mut self) {
        self.searcher.clear_tables();
    }

    /// Parallel root search across N threads (1 = single-threaded).
    /// Each thread keeps its own transposition table.
    /// Time management on/off. On: best_move's time budget is a target; the
    /// engine moves sooner when its choice is stable and takes up to 2.5x the
    /// target (never more than `max_seconds`) when it is not.
    #[pyo3(signature = (on, max_seconds=25.0))]
    fn set_time_management(&mut self, on: bool, max_seconds: f64) {
        self.searcher.tm_on = on;
        self.searcher.tm_max = max_seconds.max(0.1);
    }

    /// 12.7 deeper search on alarms (needs time management): when the search
    /// is unsure it may think up to `cap` seconds (0 = off).
    fn set_tm_alarm(&mut self, cap: f64) {
        self.searcher.tm_alarm_cap = cap.max(0.0);
    }

    /// 12.8 mating nets: a check against a king with at most one safe square
    /// is searched one more ply (off by default).
    fn set_net_ext(&mut self, on: bool) {
        self.searcher.net_ext = on;
    }

    /// 12.8: load the NNUE-style diffuser (nnued2_*.pt through policy_net.py). dims = (W, H, F); F = 0: no facts part.
    #[allow(clippy::too_many_arguments)]
    fn set_policy_net(&mut self, dims: (usize, usize, usize), ft: Vec<f32>, b: Vec<f32>, l1w: Vec<f32>, l1b: Vec<f32>, pw: Vec<f32>, pb: Vec<f32>,
                      f1w: Vec<f32>, f1b: Vec<f32>, f2w: Vec<f32>, f2b: f32) -> PyResult<()> {
        let (w, hd, fh) = dims;
        if w == 0 || w > 256 || hd > 64 || fh > 64 || ft.len() != 4704 * w || b.len() != w || l1w.len() != hd * w || l1b.len() != hd
            || pw.len() != policy::POUT * hd || pb.len() != policy::POUT || f1w.len() != fh * (policy::PF + hd) || f1b.len() != fh || f2w.len() != fh {
            return Err(pyo3::exceptions::PyValueError::new_err("set_policy_net: shape mismatch"));
        }
        self.searcher.policy = Some(std::sync::Arc::new(policy::PolicyNet { w, hd, fh, ft, b, l1w, l1b, pw, pb, f1w, f1b, f2w, f2b }));
        Ok(())
    }

    /// 12.8: use it in the search from `depth` plies up (0 = off), with the move facts from `facts` plies up.
    #[pyo3(signature = (depth, facts=99, mode=1, red=0.0))]
    fn set_policy_search(&mut self, depth: i32, facts: i32, mode: u8, red: f32) {
        let s = &mut self.searcher;
        s.pol_depth = depth; s.pol_facts = facts; s.pol_mode = mode; s.pol_red = red;
    }

    /// 15: skip moves inside the search whose share (0..1) by the net is below `below`; never the first `keep`.
    #[pyo3(signature = (below, keep=4))]
    fn set_policy_skip(&mut self, below: f32, keep: usize) { let s = &mut self.searcher; s.pol_skip = below; s.pol_skip_ln = if below > 0.0 { below.ln() } else { -99.0 }; s.pol_keep = keep; }
    fn policy_skipped(&self) -> u64 { self.searcher.pol_skipped }
    /// The net's score of every legal move here (with the facts, or the board part alone).
    fn policy_net_scores(&mut self, facts: bool) -> Vec<((i32, i32, i32, i32, i8), f32)> {
        let Some(net) = self.searcher.policy.clone() else { return Vec::new() };
        let mut b = self.board.clone();
        let moves = b.legal_moves(self.turn);
        let mut out = Vec::new();
        if facts && net.fh > 0 {
            let f = self.searcher.move_features(&mut b, self.turn, &moves);
            net.scores(&b, self.turn, &moves, Some(&f), &mut out);
        } else { net.scores(&b, self.turn, &moves, None, &mut out); }
        moves.iter().zip(out).map(|(m, s)| ((m.fr, m.fc, m.tr, m.tc, m.promo), s)).collect()
    }

    /// 15: shortcuts. cache_bits: remember 2^bits scores (0 = off); delta: skip hopeless captures (pawns, 0 = off);
    /// promo: quiet queen promotions in quiescence.
    /// lazy: skip the slow eval terms when the quick score is this far outside the window (0 = never).
    #[pyo3(signature = (cache_bits = 0, delta = 0.0, promo = false, lazy = 0.0))]
    fn set_shortcuts(&mut self, cache_bits: u32, delta: f32, promo: bool, lazy: f32) {
        self.searcher.lazy_margin = lazy;
        self.searcher.eval_cache = if cache_bits > 0 { vec![(0, 0.0); 1usize << cache_bits.min(22)] } else { Vec::new() };
        self.searcher.delta = delta; self.searcher.qs_promo = promo;
    }
    /// 15: move ordering by richer experience (see search.rs hist2).
    fn set_hist2(&mut self, on: bool) { self.searcher.set_hist2(on); }
    /// 15: tree shape, see search.rs nm_eval.
    #[pyo3(signature = (nm_eval = 999.0, ext_max = 0, ext_first = 0, lmr_from = 3, lmr_depth = 3, cap_fut = 0.0, red_mode = 0))]
    fn set_tree(&mut self, nm_eval: f32, ext_max: i32, ext_first: usize, lmr_from: usize, lmr_depth: i32, cap_fut: f32, red_mode: u8) {
        let s = &mut self.searcher;
        s.nm_eval = nm_eval; s.ext_max = ext_max; s.ext_first = ext_first; s.lmr_from = lmr_from.max(1); s.lmr_depth = lmr_depth.max(2); s.cap_fut = cap_fut; s.red_mode = red_mode;
    }
    /// 15: load the net of adv.rs. dims = (W, H, F); scale = pawns per unit of its number.
    #[pyo3(signature = (dims, scale, ft, b, l1w, l1b, pw, pb, f1w, f1b, f2w, f2b, lw = Vec::new()))]
    #[allow(clippy::too_many_arguments)]
    fn set_adv_net(&mut self, dims: (usize, usize, usize), scale: f32, ft: Vec<f32>, b: Vec<f32>, l1w: Vec<f32>, l1b: Vec<f32>, pw: Vec<f32>, pb: Vec<f32>, f1w: Vec<f32>, f1b: Vec<f32>, f2w: Vec<f32>, f2b: f32, lw: Vec<f32>) -> PyResult<()> {
        let (w, hd, fh) = dims;
        if w > 256 || (!lw.is_empty() && lw.len() != adv::LF) || hd > 64 || fh > 64 || ft.len() != 4704 * w || b.len() != w || l1w.len() != hd * w || l1b.len() != hd || pw.len() != adv::POUT * hd || pb.len() != adv::POUT
            || f1w.len() != fh * (adv::LF + hd) || f1b.len() != fh || f2w.len() != fh { return Err(pyo3::exceptions::PyValueError::new_err("set_adv_net: shape mismatch")); }
        self.searcher.adv = Some(std::sync::Arc::new(adv::AdvNet { w, hd, fh, scale, ft, b, l1w, l1b, pw, pb, f1w, f1b, f2w, f2b, lw, f1t: Vec::new(), f2p: Vec::new(), own: Vec::new() }.ready())); Ok(())
    }
    /// 18, the complex engine (search.rs feel): the net now set as ABD's becomes the feeling at the top (K, CLIP in pawns); K = 0 turns it off.
    /// ABCD's second voice for the next search: [(move, pawns)], an empty list = silent (search.rs feel2)
    fn set_feel2(&mut self, moves: Vec<((i32, i32, i32, i32, i8), f32)>) { self.searcher.feel2 = moves.into_iter().map(|(m, b)| (Mv { fr: m.0, fc: m.1, tr: m.2, tc: m.3, promo: m.4 }, b)).collect(); }
    fn set_feel2_depth(&mut self, low: f32, mid: f32, high: f32) { self.searcher.feel2_dep = [low, mid, high]; }
    /// 18: feelings as rewards inside the search, from depth FROM on (search.rs feel_in); returns how often they were asked since the last call
    fn set_feel_inside(&mut self, from: i32, k: f32) -> u64 { let s = &mut self.searcher; s.feel_in = from; s.feel_in_k = k; std::mem::take(&mut s.feel_in_n) }
    /// 18: "finish him", from this score on (search units; 1.25 = one pawn; 0 = off)
    fn set_finish(&mut self, from: f32) { self.searcher.eval.finish = from; for e in self.searcher.eval_cache.iter_mut() { *e = (0, 0.0); } }
    fn finish_terms(&self) -> (f32, f32) { (crate::eval::finish(&self.board, 0), crate::eval::finish(&self.board, 1)) }
    fn set_feel_depth(&mut self, low: f32, mid: f32, high: f32) { self.searcher.feel_dep = Some([low, mid, high]); }
    fn set_feel_swing(&mut self, k0: f32, k1: f32, kmax: f32) { self.searcher.feel_sw = Some((k0, k1, kmax)); }
    /// the K of the last search
    fn last_feel_k(&self) -> f32 { self.searcher.feel_k }
    fn adv_to_feel(&mut self, k: f32, clip: f32) -> bool { if k == 0.0 { self.searcher.feel = None; self.searcher.root_bonus.clear(); return true; } match self.searcher.adv.take() { Some(n) => { self.searcher.feel = Some((n, k, clip)); true } None => false } }
    /// 15: the facts of adv.rs for every legal move: (moves, rows of 80 numbers as f32 bytes; the last 16 are 0 here).
    fn adv_facts<'py>(&mut self, py: Python<'py>) -> (Vec<(i32, i32, i32, i32, i8)>, Bound<'py, pyo3::types::PyBytes>) {
        let mut b = self.board.clone(); let mv = b.legal_moves(self.turn); let mut f = Vec::new(); adv::facts(&b, self.turn, &mv, &self.searcher.eval, &mut f);
        let mut o: Vec<u8> = Vec::with_capacity(f.len() * adv::LF * 4); for r in f.iter() { for x in r.iter() { o.extend_from_slice(&x.to_le_bytes()); } }
        (mv.iter().map(|m| (m.fr, m.fc, m.tr, m.tc, m.promo)).collect(), pyo3::types::PyBytes::new_bound(py, &o))
    }
    /// 15: use the net of adv.rs inside the search from `depth` plies up (0 = off). order: 1 = it orders the moves; skip when the expected loss is over
    /// cut0 + cut1 * depth; one ply less over red0, another over red1, one more under red2 (pawns).
    #[pyo3(signature = (depth, order = 1, cut0 = 99.0, cut1 = 0.0, red0 = 99.0, red1 = 99.0, red2 = -1.0))]
    fn set_adv(&mut self, depth: i32, order: u8, cut0: f32, cut1: f32, red0: f32, red1: f32, red2: f32) { let s = &mut self.searcher; s.adv_depth = depth; s.adv_order = order; s.adv_cut = [cut0, cut1]; s.adv_red = [red0, red1, red2]; }
    /// 15: the shortcut (search.rs adv_max): numbers in pawns, the second of each pair for every ply more above the leaves. The net is not asked above `top` plies; one look counts as `cost` positions.
    #[pyo3(signature = (max, fut0 = 99.0, fut1 = 0.0, stop0 = 99.0, stop1 = 0.0, low0 = 99.0, low1 = 0.0, top = 99, cost = 2))]
    fn set_adv_cut(&mut self, max: i32, fut0: f32, fut1: f32, stop0: f32, stop1: f32, low0: f32, low1: f32, top: i32, cost: u64) {
        let s = &mut self.searcher; s.adv_max = max; s.adv_fut = [fut0, fut1]; s.adv_stop = [stop0, stop1]; s.adv_low = [low0, low1]; s.adv_top = top; s.adv_cost = cost;
    }
    /// 15: the late look (search.rs adv_late): only when the first move did not end the node.
    #[pyo3(signature = (on, rho = 0.5, mix = 0.3))]
    fn set_adv_late(&mut self, on: bool, rho: f32, mix: f32) { let s = &mut self.searcher; s.adv_late = on; s.adv_rho = rho; s.adv_mix = mix; }
    /// 15: the net answers "is this move good enough?" (log-odds) instead of "how many pawns".
    fn set_adv_yes(&mut self, on: bool) { self.searcher.adv_yes = on; }
    /// 15: ABD decides the depth (search.rs adv_plans): edges between the ranges of its answer, and one plan per depth and range.
    fn set_adv_plans(&mut self, edges: Vec<f32>, plans: Vec<(i8, i8)>) -> PyResult<()> {
        if !plans.is_empty() && plans.len() % (edges.len() + 1) != 0 { return Err(pyo3::exceptions::PyValueError::new_err("set_adv_plans: one plan per depth and range")); }
        self.searcher.adv_edges = edges; self.searcher.adv_plans = plans; Ok(())
    }
    /// 15: limits for the last three plies of the main search (search.rs m_lim): 54 numbers; empty = off.
    fn set_m_limits(&mut self, v: Vec<f32>) { self.searcher.m_lim = if v.len() == 54 { let mut l = [[[0.0; 6]; 3]; 3]; for (i, x) in v.iter().enumerate() { l[i / 18][i / 6 % 3][i % 6] = *x; } Some(l) } else { None }; }
    /// 16: the engine corrects its quick score from its own searches (search.rs cor_on).
    #[pyo3(signature = (on, lr=0.05, max=3.0, w=(1.0, 1.0, 1.0, 1.0)))]
    fn set_corrections(&mut self, on: u32, lr: f32, max: f32, w: (f32, f32, f32, f32)) { self.searcher.set_cor(on, lr, max, [w.0, w.1, w.2, w.3]); }
    fn correction_stats(&self) -> Vec<f64> { self.searcher.cor_stat.to_vec() }
    /// 16: at the end of a line the net is only asked when the rest of the score is less than this outside the window (search.rs lazy_nn; 0 = always asked).
    fn set_lazy_nn(&mut self, margin: f32) { self.searcher.lazy_nn = margin.max(0.0); }
    /// 16: quiet moves by experience and trend (search.rs hr).
    #[pyo3(signature = (on, hist_hi=300.0, place=3.0, worse=-1.0, better=2.0, skip_depth=0.0, skip_place=4.0))]
    #[allow(clippy::too_many_arguments)]
    fn set_quiet_rules(&mut self, on: u8, hist_hi: f32, place: f32, worse: f32, better: f32, skip_depth: f32, skip_place: f32) { self.searcher.hr_on = on; self.searcher.hr = [hist_hi, place, worse, better, skip_depth, skip_place]; }
    /// 16: how much less deep a pass is searched (base + depth / div), and from which depth on a position without a remembered move is.
    #[pyo3(signature = (base=2, div=4, iir_min=4))]
    fn set_null_iir(&mut self, base: i32, div: i32, iir_min: i32) { self.searcher.null_base = base.max(1); self.searcher.null_div = div.max(1); self.searcher.iir_min = iir_min.max(2); }
    /// 16: quiet moves that lose their piece: skipped up to `depth` when they lose `per_ply` pawns per ply, else reduced by `red` more (search.rs qsee).
    #[pyo3(signature = (depth, per_ply=0.5, red=0))]
    fn set_quiet_see(&mut self, depth: i32, per_ply: f32, red: i32) { let s = &mut self.searcher; s.qsee = depth; s.qsee_m = per_ply; s.qsee_r = red; }
    /// 16: moves of a piece in danger come first (points per pawn of its value, 0 = off).
    fn set_escape(&mut self, w: f32) { self.searcher.esc = w; }
    /// 16: less depth where a cut is expected: late quiet moves, and nodes without a remembered move.
    fn set_cut_nodes(&mut self, red: i32, iir: i32) { self.searcher.cn_red = red; self.searcher.cn_iir = iir; }
    /// 16: a node that skipped moves does not claim less than those could bring (search.rs floor: 0..3).
    fn set_floor(&mut self, mode: u8) { self.searcher.floor = mode; }
    /// 16: the big net from the bytes of a Tetrarch .nnue file (empty: off), and how much of table + small net, threats and big net goes into the quick score.
    #[pyo3(signature = (raw, now=1.0, thr=1.0, big=0.0))]
    fn set_big_net(&mut self, raw: Vec<u8>, now: f32, thr: f32, big: f32) -> PyResult<()> {
        let net = if raw.is_empty() { None } else { Some(std::sync::Arc::new(tnet::TetNet::read(&raw).map_err(pyo3::exceptions::PyValueError::new_err)?)) };
        self.searcher.set_tn(net, [now, thr, big]); Ok(())
    }
    /// 18: ask the big net from all four chairs: shares of the mover, the next one, the partner, the last one, a constant (pawns); empty: off. lazy: only where the score is this near to the window (0: always).
    fn set_chairs(&mut self, w: Vec<f32>, lazy: f32) { let s = &mut self.searcher; s.chairs = w.len() == 5; if s.chairs { s.chair_w.copy_from_slice(&w); } s.chair_lazy = lazy; s.chair_stat = [0; 2]; }
    /// 18: the field: 576 numbers who reaches whom, 504 numbers three bodies (hundredths of a pawn, the mover's view); empty: off. lazy as in set_chairs.
    fn set_field(&mut self, who: Vec<f32>, three: Vec<f32>, lazy: f32) { let s = &mut self.searcher; s.field = if who.len() == 576 && three.len() == 504 { let mut f = thr::Field { who: [0.0; 576], three: [0.0; 504], cx: None }; f.who.copy_from_slice(&who); f.three.copy_from_slice(&three); Some(std::sync::Arc::new(f)) } else { None }; s.field_lazy = lazy; s.field_stat = [0; 2]; }
    /// 18: the field in complex numbers: psi 3840 x 16, the straight line 7 x 8, a constant per piece; and perhaps a net: 56 x 8, 8, 8 (one after the other)
    fn set_cx_field(&mut self, psi: Vec<f32>, w: Vec<f32>, c: f32, net: Vec<f32>, lazy: f32) -> PyResult<()> {
        if psi.len() != 3840 * 16 || w.len() != 56 || !(net.is_empty() || net.len() == 56 * 8 + 16) { return Err(pyo3::exceptions::PyValueError::new_err("complex field: wrong shape")); }
        let mut p = vec![[0f32; 16]; 3841];
        for i in 0..3840 { p[i].copy_from_slice(&psi[i * 16..i * 16 + 16]); }
        let mut q = [[0f32; 8]; 7];
        for k in 0..7 { q[k].copy_from_slice(&w[k * 8..k * 8 + 8]); }
        let h = if net.is_empty() { None } else { let mut h = Box::new(thr::CxH { a: [[0.0; 8]; 56], b: [0.0; 8], o: [0.0; 8] }); for k in 0..56 { h.a[k].copy_from_slice(&net[k * 8..k * 8 + 8]); } h.b.copy_from_slice(&net[448..456]); h.o.copy_from_slice(&net[456..464]); Some(h) };
        let s = &mut self.searcher;
        s.field = Some(std::sync::Arc::new(thr::Field { who: [0.0; 576], three: [0.0; 504], cx: Some(thr::CxField { slim: None, psi: p, idx: tnet::inputs(), w: q, h, c }) })); s.field_lazy = lazy; s.field_stat = [0; 2]; Ok(())
    }
    /// 18, continuity: where the score has just jumped, cut less; where it is calm, more (search.rs cliff). usual = 0: off
    fn set_cliff(&mut self, margin: f32, quiet: f32, depth: f32, usual: f32) { self.searcher.cliff = [margin, quiet, depth, usual]; }
    /// 18: Ergo Proxy with at most 4 complex numbers for each piece: psi 3840 x 8, the law 7 x 4, a constant; the court of the kings: 7 x 4, 8, 8 (one after the other; empty: none)
    fn set_cx_slim(&mut self, psi: Vec<f32>, w: Vec<f32>, c: f32, court: Vec<f32>, lazy: f32) -> PyResult<()> {
        if psi.len() != 3840 * 8 || w.len() != 28 || !(court.is_empty() || court.len() == 44) { return Err(pyo3::exceptions::PyValueError::new_err("slim field: wrong shape")); }
        let mut p = vec![[0f32; 8]; 3841];
        for i in 0..3840 { p[i].copy_from_slice(&psi[i * 8..i * 8 + 8]); }
        let seven = |v: &[f32]| -> [[f32; 4]; 7] { let mut q = [[0f32; 4]; 7]; for k in 0..7 { q[k].copy_from_slice(&v[k * 4..k * 4 + 4]); } q };
        let mut s = thr::CxSlim { psi: p, w: seven(&w), court: !court.is_empty(), w2: [[0.0; 4]; 7], we: [0.0; 8], wo: [0.0; 8], c };
        if s.court { s.w2 = seven(&court[..28]); s.we.copy_from_slice(&court[28..36]); s.wo.copy_from_slice(&court[36..44]); }
        let r = &mut self.searcher;
        r.field = Some(std::sync::Arc::new(thr::Field { who: [0.0; 576], three: [0.0; 504], cx: Some(thr::CxField { slim: Some(Box::new(s)), psi: vec![[0.0; 16]; 1], idx: tnet::inputs(), w: [[0.0; 8]; 7], h: None, c: 0.0 }) })); r.field_lazy = lazy; r.field_stat = [0; 2]; Ok(())
    }
    /// 18, HALO: the judge without any net. psi: 3840 x 8 (lanes 0..2 real, 3 mass and place, 4..6 imaginary), w: 7 x 8, o: 8, m: 8 x 8, c; king: empty or fall 2 x 196 x 196 and d 4 x 8; k: units for one pawn. Empty psi: off
    #[pyo3(signature = (psi, w, o, m, c, fall, d, k=1.0))]
    fn set_halo(&mut self, psi: Vec<f32>, w: Vec<f32>, o: Vec<f32>, m: Vec<f32>, c: f32, fall: Vec<f32>, d: Vec<f32>, k: f32) -> PyResult<()> {
        if psi.is_empty() { self.searcher.halo = None; return Ok(()); }
        if psi.len() != 3840 * 8 || w.len() != 56 || o.len() != 8 || m.len() != 64 || !(fall.is_empty() || fall.len() == 2 * 196 * 196 && d.len() == 32) { return Err(pyo3::exceptions::PyValueError::new_err("halo: wrong shape")); }
        let e = |v: &[f32]| -> [f32; 8] { let mut q = [0f32; 8]; q.copy_from_slice(&v[..8]); q };
        let mut p = vec![[0f32; 8]; 3841];
        for i in 0..3840 { p[i] = e(&psi[i * 8..]); }
        let king = if fall.is_empty() { None } else { Some(Box::new(thr::HaloKing { fall, d: std::array::from_fn(|i| e(&d[i * 8..])) })) };
        self.searcher.halo = Some(std::sync::Arc::new(thr::Halo { psi: p, idx: tnet::inputs(), w: std::array::from_fn(|i| e(&w[i * 8..])), o: e(&o), m: std::array::from_fn(|i| e(&m[i * 8..])), c, king })); self.searcher.halo_k = k; Ok(())
    }
    /// 18: HALO beside the net: his share (0: he judges alone), and the margin around the window outside of which he is not asked
    fn set_halo_mix(&mut self, mix: f32, lazy: f32) { self.searcher.halo_mix = mix; self.searcher.halo_lazy = lazy; self.searcher.halo_stat = [0; 2]; }
    /// HALO: score units a pawn (all margins of the search are in score units)
    fn set_halo_k(&mut self, k: f32) { self.searcher.halo_k = k; }
    /// HALO 2 (halo2.rs). v, in this order: ten 960x10x16, B, KU 4, W 4, KG 4, BG, QP (each 16x16), cg, g0, qg, lg, lp, l 24x16, read 4x8x16, tab 4x960, o; own: 4 x 196 (square -> square as the owner sees it, 255: none). Empty: off
    fn set_halo2(&mut self, v: Vec<Vec<f32>>, own: Vec<u8>, k: f32) -> PyResult<()> {
        let s = &mut self.searcher;
        if v.is_empty() { s.h2o = None; s.h2x = None; s.ln = None; s.lx = None; return Ok(()); }
        // v: the state (ten, b, ku, w, kg, bg, qp, cg, g0, [the field: 4 laws, or nothing]), then for every phase qg, lg, lp, l, read, tab, o, and rc, c3 with the field, and r, g1, g2, b of the second equation (or nothing)
        // (one list more at the end, 3 x 4 x 2 x 16: one law for the four chairs and its turns)
        let mut v = v;
        let turns = if v.len() > 10 && (v.len() - 10) % 13 == 1 { v.pop().unwrap() } else { Vec::new() };
        let bad = || pyo3::exceptions::PyValueError::new_err("halo2: wrong shape");
        let head = [153600usize, 256, 1024, 1024, 1024, 256, 256, 16, 16];
        let each = [16usize, 16, 16, 384, 512, 3840, 1, 256, 192, 1024, 64, 64, 4];
        if v.len() < 10 + 13 || (v.len() - 10) % 13 != 0 || own.len() != 784 || v.iter().zip(head.iter()).any(|(a, n)| a.len() != *n) || !(v[9].is_empty() || v[9].len() == 1024) { return Err(bad()); }
        if (0..v.len() - 10).any(|i| { let (a, n) = (v[10 + i].len(), each[i % 13]); a != n && !(a == 0 && i % 13 > 6) }) { return Err(bad()); }
        let row = |a: &[f32], i: usize| -> halo::P16 { let mut q = halo::ZERO; if !a.is_empty() { q.0.copy_from_slice(&a[i * 16..i * 16 + 16]); } q };
        let mat = |a: &[f32], i: usize| -> halo::Mat { std::array::from_fn(|r| row(a, i * 16 + r)) };
        let own: Vec<u8> = own.iter().map(|x| if *x == 255 { 0 } else { *x }).collect();
        let rd = v[10..].chunks(13).map(|v| halo2::Reading { qg: row(&v[0], 0), lg: row(&v[1], 0), lp: row(&v[2], 0), l: std::array::from_fn(|i| row(&v[3], i)), read: std::array::from_fn(|k| std::array::from_fn(|r| row(&v[4], k * 8 + r))), tab: (0..4).map(|k| { let mut q = [0f32; 960]; q.copy_from_slice(&v[5][k * 960..k * 960 + 960]); q }).collect(), o: v[6][0], tb4: Vec::new(), rc: std::array::from_fn(|k| std::array::from_fn(|r| row(&v[7], k * 4 + r))), c3: std::array::from_fn(|k| std::array::from_fn(|r| row(&v[8], k * 3 + r))), two: if v[9].is_empty() { None } else { Some(Box::new(halo2::Two { r: std::array::from_fn(|k| std::array::from_fn(|r| row(&v[9], k * 16 + r))), g1: std::array::from_fn(|k| row(&v[10], k)), g2: std::array::from_fn(|k| row(&v[11], k)), b: [v[12][0], v[12][1], v[12][2], v[12][3]] })) } }).collect();
        let mut h = halo2::Halo2 { ten: (0..960).map(|t| halo2::Ten(std::array::from_fn(|r| row(&v[0], t * 10 + r)))).collect(), b: mat(&v[1], 0), ku: std::array::from_fn(|i| mat(&v[2], i)), w: std::array::from_fn(|i| mat(&v[3], i)), kg: std::array::from_fn(|i| mat(&v[4], i)), bg: mat(&v[5], 0), qp: mat(&v[6], 0), cg: row(&v[7], 0), g0: row(&v[8], 0), own, rd, ku8: [[halo::ZERO; 16]; 4], w8: [[halo::ZERO; 16]; 4], ci: if v[9].is_empty() { Vec::new() } else { (0..4).map(|r| mat(&v[9], r)).collect() }, tn: if turns.len() == 384 { Some(Box::new(std::array::from_fn(|t| std::array::from_fn(|k| std::array::from_fn(|c| row(&turns, (t * 4 + k) * 2 + c)))))) } else { None } };
        h.arrange();
        s.ln = lean::Lean::from(&h).map(std::sync::Arc::new);
        s.lx = s.ln.as_ref().map(|_| Box::new(lean::LeanInc::new()));
        s.h2o = Some(std::sync::Arc::new(h));
        s.h2x = if s.lx.is_some() { None } else { Some(Box::new(halo2::Halo2Inc::new())) }; s.halo_k = k; Ok(())
    }
    /// 18, HALO 1: energy by changes on (as it is after set_halo8) or off
    /// HALO 6: the new walk through the boards (four.rs). bits: size of its memory (2^bits entries of 16 bytes); 0: the old walk
    fn set_four(&mut self, bits: u32) { self.searcher.four = if bits == 0 { None } else { Some(Box::new(search::four::Four::new(bits, Default::default()))) }; }
    /// the hunter (mate.rs): can the player to move force mate by checks? At most `lim` boards -> (move, plies) or None, and how many boards he looked at
    #[allow(clippy::type_complexity)]
    fn hunt(&mut self, lim: u64) -> (Option<((i32, i32, i32, i32, i8), i32)>, u64) { let mut b = self.board.clone(); let h = &mut self.searcher.hunter; let r = h.hunt(&mut b, self.turn, lim); (r.map(|(m, n)| ((m.fr, m.fc, m.tr, m.tc, m.promo), n)), h.nodes) }
    /// lessons for the finger from his own walk (four.rs, `dig`): hands out what was written down, and writes one in `every` from now on (0: off)
    fn walk_dig<'py>(&mut self, py: Python<'py>, every: u32) -> Bound<'py, pyo3::types::PyBytes> { match &mut self.searcher.four { Some(f) => { f.dig = every; let b = std::mem::take(&mut f.dl); pyo3::types::PyBytes::new_bound(py, &b) } None => pyo3::types::PyBytes::new_bound(py, &[]) } }
    /// the finger (point.rs): all its numbers in the order of the school (empty: off)
    fn set_finger(&mut self, a: Vec<f32>) -> bool { match &mut self.searcher.four { Some(f) => { f.fi = point::Finger::new(&a).map(std::sync::Arc::new); f.fi.is_some() || a.is_empty() } None => false } }
    /// what the finger says about every quiet move of the board on the table: (square from, square to, number). last: the last four moves (kind * 196 + own square, 1176: not known)
    fn finger_now(&self, last: [usize; 4]) -> Vec<(u32, u32, f32)> { let (b, t) = (&self.board, self.turn); let w = match self.searcher.four.as_ref().and_then(|f| f.fi.clone()) { Some(w) => w, None => return Vec::new() }; let mut c = b.clone(); let z = point::maps(b, t); let h = w.look(b, t, &last); c.legal_moves(t).iter().filter(|m| b.sq[Board::idx(m.tr, m.tc) * 2] == EMPTY && m.promo == EMPTY).map(|m| (Board::idx(m.fr, m.fc) as u32, Board::idx(m.tr, m.tc) as u32, w.point(b, &z, &h, m).0)).collect() }
    /// one knob of the new walk. False: there is no such knob
    fn set_walk(&mut self, name: &str, v: f32) -> bool { match &mut self.searcher.four { Some(f) => { let ok = f.k.set(name, v); f.tune(); ok } None => false } }
    /// all knobs of the new walk: name, value, what it is
    fn walk(&self) -> Vec<(String, f32, String)> { self.searcher.four.as_ref().map_or(Vec::new(), |f| f.k.list().into_iter().map(|(a, b, c)| (a.to_string(), b, c.to_string())).collect()) }
    /// how many glances the last search needed
    /// lessons for the finger (point.rs). boards: n x 392 bytes, turns: n bytes. For every quiet legal move (nobody attacked, no queen made): 28 bytes: move code u32, glance after the move f32 (hundredths, the mover's view), kind, old square's facts, new square's facts, 0, 8 x u16 whom it attacks. First the number of moves of every board (n x u16)
    fn point_lessons<'py>(&mut self, py: Python<'py>, boards: &[u8], turns: &[u8]) -> Bound<'py, pyo3::types::PyBytes> {
        let n = turns.len(); let (mut head, mut out) = (Vec::with_capacity(2 * n), Vec::new());
        for i in 0..n {
            let mut b = Board::empty();
            for s in 0..NUM_SQUARES { let (t, o) = (boards[(i * NUM_SQUARES + s) * 2] as i8, boards[(i * NUM_SQUARES + s) * 2 + 1] as i8); if t != EMPTY { let (r, c) = ((s / BOARD_SIZE as usize) as i32, (s % BOARD_SIZE as usize) as i32); if !is_dead(r, c) { b.set(r, c, t, o); } } }
            let t = turns[i] as i8; let z = point::maps(&b, t); let l = b.legal_moves(t); let mut k = 0u16;
            if let (Some(x), Some(w)) = (&mut self.searcher.lx, &self.searcher.ln) { x.root(w, &b); }
            for m in l.iter() {
                if b.sq[Board::idx(m.tr, m.tc) * 2] != EMPTY || m.promo != EMPTY { continue; }
                let f = point::facts(&b, &z, m); let u = b.make(m, t); let nt = search::next_turn(&b, t); let e = self.searcher.leap_look(&b, &u, nt); b.unmake(u);
                out.extend((Board::idx(m.fr, m.fc) as u32 | (Board::idx(m.tr, m.tc) as u32) << 8 | 1 << 24).to_le_bytes()); out.extend((-e).to_le_bytes()); out.extend([f.0 as u8, f.1 as u8, f.2 as u8, 0]); for q in f.3 { out.extend(q.to_le_bytes()); } k += 1;
            }
            head.extend(k.to_le_bytes());
        }
        head.extend(out); pyo3::types::PyBytes::new_bound(py, &head)
    }
    /// his doubt (lean.rs, `Doubt`): a, b, k (4 x 16 each), c (3), d. Empty: off
    fn set_doubt4(&mut self, a: Vec<f32>, b: Vec<f32>, k: Vec<f32>, c: Vec<f32>, d: f32) -> PyResult<()> {
        let x = match &mut self.searcher.lx { Some(x) => x, None => return Err(pyo3::exceptions::PyValueError::new_err("no law")) };
        if a.is_empty() { x.dt = None; return Ok(()); }
        if a.len() != 64 || b.len() != 64 || k.len() != 64 || c.len() != 3 { return Err(pyo3::exceptions::PyValueError::new_err("doubt: wrong shape")); }
        let m = |v: &[f32]| -> [halo::P16; 4] { std::array::from_fn(|i| { let mut q = halo::ZERO; q.0.copy_from_slice(&v[i * 16..i * 16 + 16]); q }) };
        x.dt = Some(Box::new(lean::Doubt { a: m(&a), b: m(&b), k: m(&k), c: [c[0], c[1], c[2]], d })); Ok(())
    }
    fn halo_unsure(&mut self) -> f32 { let (b, t) = (self.board.clone(), self.turn); let s = &mut self.searcher; if let (Some(x), Some(w)) = (&mut s.lx, &s.ln) { x.root(w, &b); } s.halo_ply0(&b, t); s.lx.as_ref().map_or(0.0, |x| x.felt(0)) }
    /// the memory of feelings (lean.rs, `Memo`): h typical feelings (16, 32, 64, 128; 0: off), w (208 x h), b (h), then for every output u (h), a (208), c
    #[pyo3(signature = (h, w, b, u, a, c, g = Vec::new()))]
    #[allow(clippy::too_many_arguments)]
    fn set_memo(&mut self, h: usize, w: Vec<f32>, b: Vec<f32>, u: Vec<f32>, a: Vec<f32>, c: Vec<f32>, g: Vec<f32>) -> PyResult<()> {
        let x = match &mut self.searcher.lx { Some(x) => x, None => return Err(pyo3::exceptions::PyValueError::new_err("no law")) };
        if h == 0 { x.me = None; return Ok(()); }
        if ![16, 32, 64, 128].contains(&h) || w.len() != 208 * h || b.len() != h || c.is_empty() || c.len() > 4 || u.len() != h * c.len() || a.len() != 208 * c.len() || !(g.is_empty() || h >= 32 && g.len() == h / 2) { return Err(pyo3::exceptions::PyValueError::new_err("memo: wrong shape")); }
        let m = |v: &[f32]| -> Vec<halo::P16> { v.chunks(16).map(|x| { let mut q = halo::ZERO; q.0.copy_from_slice(x); q }).collect() };
        x.me = Some(std::sync::Arc::new(lean::Memo { h, w: m(&w), b: m(&b), u: m(&u), a: m(&a), c, g: m(&g) })); Ok(())
    }
    /// the feeling net, HALO's second layer (lean.rs, `Feel`): al, be (3 each), f (4 x 961 x 64 whole numbers, the last row of every player: nobody), la (64). Empty: off
    fn set_feel(&mut self, al: Vec<f32>, be: Vec<f32>, f: Vec<i16>, la: Vec<f32>) -> PyResult<()> {
        let x = match &mut self.searcher.lx { Some(x) => x, None => return Err(pyo3::exceptions::PyValueError::new_err("no law")) };
        if f.is_empty() { x.fe = None; return Ok(()); }
        if al.len() != 3 || be.len() != 3 || f.len() != 4 * 961 * 64 || la.len() != 64 { return Err(pyo3::exceptions::PyValueError::new_err("feel: wrong shape")); }
        x.fe = Some(std::sync::Arc::new(lean::Feel { al: [al[0], al[1], al[2]], be: [be[0], be[1], be[2]], f: f.chunks(64).map(|c| { let mut r = lean::Row([0; 64]); r.0.copy_from_slice(c); r }).collect(), la: std::array::from_fn(|k| { let mut q = halo::ZERO; q.0.copy_from_slice(&la[k * 16..k * 16 + 16]); q }), f2: Vec::new(), la2: [halo::ZERO; 4] })); Ok(())
    }
    /// 64 more squares for the second layer (after set_feel)
    fn set_feel_wide(&mut self, f: Vec<i16>, la: Vec<f32>) -> PyResult<()> {
        let e = || pyo3::exceptions::PyValueError::new_err("wide feel: wrong shape or no feel"); if f.len() != 4 * 961 * 64 || la.len() != 64 { return Err(e()); }
        let x = self.searcher.lx.as_mut().ok_or_else(e)?; let mut w = std::sync::Arc::try_unwrap(x.fe.take().ok_or_else(e)?).map_err(|_| e())?;
        w.f2 = f.chunks(64).map(|c| { let mut r = lean::Row([0; 64]); r.0.copy_from_slice(c); r }).collect(); w.la2 = std::array::from_fn(|k| { let mut q = halo::ZERO; q.0.copy_from_slice(&la[k * 16..k * 16 + 16]); q }); x.fe = Some(std::sync::Arc::new(w)); Ok(())
    }
    /// the fast glance at this board with everything that belongs to it (hundredths of a pawn, the mover's view)
    fn halo_now(&mut self) -> f32 { let (b, t) = (self.board.clone(), self.turn); let s = &mut self.searcher; if let (Some(x), Some(w)) = (&mut s.lx, &s.ln) { x.root(w, &b); } s.halo_ply0(&b, t) }
    /// lessons from the whole tree (four.rs, `tree`): hands out what was written down (f32, 200 a lesson) and writes one in `every` boards from now on (0: off)
    fn walk_tree<'py>(&mut self, py: Python<'py>, every: u32) -> Bound<'py, pyo3::types::PyBytes> { match &mut self.searcher.four { Some(f) => { f.tree = every; let b = std::mem::take(&mut f.tl); let v: &[u8] = unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u8, b.len() * 4) }; pyo3::types::PyBytes::new_bound(py, v) } None => pyo3::types::PyBytes::new_bound(py, &[]) } }
    /// parallel universes on several cores: for every helper a list of (knob, value) on top of the common ones (search.rs, `crew`)
    fn set_crew(&mut self, crew: Vec<Vec<(String, f32)>>) { self.searcher.crew = crew; }
    /// tests with more heads than cores: the heads take turns, `every` boards each (0: off)
    fn set_lockstep(&mut self, every: u64) { self.searcher.lockstep = every; }
    /// where the boards go: switches the counting on or off and hands out what was counted
    fn walk_count(&mut self, on: bool) -> Vec<u64> { match &mut self.searcher.four { Some(f) => { f.cnt = on; let r = f.st.to_vec(); f.st = [0; 64]; r } None => Vec::new() } }
    fn walk_leaps(&self) -> u64 { self.searcher.four.as_ref().map_or(0, |f| f.leaps) }
    fn walk_looks(&self) -> u64 { self.searcher.four.as_ref().map_or(0, |f| f.looks) }
    /// lessons for the choice of moves (four.rs, `spy`): hands out what was written down and writes one in `every` boards from now on (0: off)
    fn walk_spy<'py>(&mut self, py: Python<'py>, every: u32) -> Bound<'py, pyo3::types::PyBytes> { match &mut self.searcher.four { Some(f) => { f.spy = every; let b = std::mem::take(&mut f.log); pyo3::types::PyBytes::new_bound(py, &b) } None => pyo3::types::PyBytes::new_bound(py, &[]) } }
    fn set_halo_fast(&mut self, on: bool) { self.searcher.hx = if on { self.searcher.halo8.as_ref().map(|h| Box::new(halo_inc::HaloInc::new(h))) } else { None }; }
    /// 18, HALO 2: see halo_skip in search.rs. Returns how often a look was saved
    fn set_halo_skip(&mut self, margin: f32, bias: Vec<f32>) -> u64 { let s = &mut self.searcher; s.halo_skip = margin; for (a, b) in s.halo_bias.iter_mut().zip(bias.iter()) { *a = *b; } let n = s.skips; s.skips = 0; n }
    /// HALO (lean): gives the boards written down so far (393 bytes each: squares, who is to move) and from now on writes down about one of `every` boards he is asked about (0: none)
    fn halo_book<'py>(&mut self, py: Python<'py>, every: u32) -> Bound<'py, pyo3::types::PyBytes> { match &mut self.searcher.lx { Some(x) => { x.every = every; let b = std::mem::take(&mut x.book); pyo3::types::PyBytes::new_bound(py, &b) } None => pyo3::types::PyBytes::new_bound(py, &[]) } }
    /// compare the fast way with the slow one on every board
    fn set_halo_check(&mut self, on: bool) { if let Some(x) = &mut self.searcher.hx { x.check = on; x.stat = [0; 6]; x.miss = 0.0; } if let Some(x) = &mut self.searcher.h2x { x.check = on; x.stat = [0; 6]; x.miss = 0.0; } if let Some(x) = &mut self.searcher.lx { x.check = on; x.stat = [0; 6]; x.miss = 0.0; } }
    /// looks, positions read from the board, views from the start, long jumps, single jumps, looks that were off by more than half a hundredth; the largest difference (hundredths of a pawn)
    fn halo_fast_stats(&self) -> (Vec<u64>, f32) { if let Some(x) = &self.searcher.lx { return (x.stat.to_vec(), x.miss); } if let Some(x) = &self.searcher.h2x { return (x.stat.to_vec(), x.miss); } match &self.searcher.hx { Some(x) => (x.stat.to_vec(), x.miss), None => (Vec::new(), 0.0) } }
    fn halo_stats(&mut self) -> (u64, u64) { let x = self.searcher.halo_stat; self.searcher.halo_stat = [0; 2]; (x[0], x[1]) }
    /// HALO 1 (halo.rs). v, in this order: p0 3840x16, base 3840x16, tab 3840, laws 4x16x16, B, W, kings 4x16x16, Bg, Qp, hg0, g0, q0, q1, lg, lp, l 24x16, wr 2x16, wi 2x16, w3 3x16, o. Empty: off
    fn set_halo8(&mut self, v: Vec<Vec<f32>>, k: f32) -> PyResult<()> {
        if v.is_empty() { self.searcher.halo8 = None; self.searcher.hx = None; return Ok(()); }
        let want = [61440, 61440, 3840, 1024, 256, 256, 1024, 256, 256, 16, 16, 16, 16, 16, 16, 384, 32, 32, 48, 1];
        if v.len() != want.len() || v.iter().zip(want.iter()).any(|(a, n)| a.len() != *n) { return Err(pyo3::exceptions::PyValueError::new_err("halo8: wrong shape")); }
        let row = |a: &[f32], i: usize| -> halo::P16 { let mut q = halo::ZERO; q.0.copy_from_slice(&a[i * 16..i * 16 + 16]); q };
        let mat = |a: &[f32], i: usize| -> halo::Mat { std::array::from_fn(|r| row(a, i * 16 + r)) };
        let many = |a: &[f32]| -> Vec<halo::P16> { let mut q: Vec<halo::P16> = (0..3840).map(|i| row(a, i)).collect(); q.push(halo::ZERO); q };
        let mut tab = v[2].clone(); tab.push(0.0);
        self.searcher.halo8 = Some(std::sync::Arc::new(halo::Halo8 { p0: many(&v[0]), base: many(&v[1]), tab, idx: tnet::inputs(), law: std::array::from_fn(|i| mat(&v[3], i)), b: mat(&v[4], 0), wm: mat(&v[5], 0), kg: std::array::from_fn(|i| mat(&v[6], i)), bg: mat(&v[7], 0), qp: mat(&v[8], 0), hg0: row(&v[9], 0), g0: row(&v[10], 0), q0: row(&v[11], 0), q1: row(&v[12], 0), lg: row(&v[13], 0), lp: row(&v[14], 0), l: std::array::from_fn(|i| row(&v[15], i)), wr: std::array::from_fn(|i| row(&v[16], i)), wi: std::array::from_fn(|i| row(&v[17], i)), w3: std::array::from_fn(|i| row(&v[18], i)), o: v[19][0] }));
        self.searcher.hx = self.searcher.halo8.as_ref().map(|h| Box::new(halo_inc::HaloInc::new(h)));
        self.searcher.halo_k = k; Ok(())
    }
    /// HALO's score of this position (hundredths of a pawn, the mover's view)
    fn halo_score(&self) -> f32 { self.searcher.halo_look(&self.board, self.turn) }
    /// nanoseconds for one look of HALO at this position (n looks)
    fn halo_time(&self, n: u32) -> f64 { let t = std::time::Instant::now(); let mut s = 0f32; for i in 0..n { s += self.searcher.halo_look(std::hint::black_box(&self.board), ((self.turn as u32 + (i & 1)) & 3) as i8); } std::hint::black_box(s); t.elapsed().as_nanos() as f64 / n as f64 }
    fn field_stats(&mut self) -> (u64, u64) { let x = self.searcher.field_stat; self.searcher.field_stat = [0; 2]; (x[0], x[1]) }
    /// the field's part of this position (hundredths of a pawn, the mover's view)
    fn field_score(&self) -> f32 { match &self.searcher.field { Some(f) => f.eval(&self.board, self.turn), None => 0.0 } }
    /// how often the other chairs were left out / asked
    fn chair_stats(&mut self) -> (u64, u64) { let x = self.searcher.chair_stat; self.searcher.chair_stat = [0; 2]; (x[0], x[1]) }
    /// 18: what the pieces are worth in an exchange: pawn, knight, bishop, rook, queen (empty: normal chess)
    fn set_trade(&mut self, v: Vec<f32>) { self.trade = [0.0, 1.0, 3.0, 3.0, 5.0, 9.0, 0.0, 0.0]; if v.len() == 5 { self.trade[1..6].copy_from_slice(&v); } unsafe { board::TRADE = self.trade; } }
    /// 18: the complex judge in the big net's place (tnet.rs CxNet; one/to_cx.py writes its numbers)
    fn set_complex_net(&mut self, v: Vec<Vec<f32>>, now: f32, thr: f32, big: f32) -> PyResult<()> {
        let net = tnet::TetNet::complex(v).map_err(pyo3::exceptions::PyValueError::new_err)?;
        self.searcher.set_tn(Some(std::sync::Arc::new(net)), [now, thr, big]); Ok(())
    }
    /// 16: threats the fast way (thr.rs line_facts): 12 weights and a constant (empty: off); lazy = not looked at where the score is this far outside the window.
    #[pyo3(signature = (w, lazy=0.0, mode=1))]
    fn set_threats(&mut self, w: Vec<f32>, lazy: f32, mode: u8) -> PyResult<()> {
        let s = &mut self.searcher;
        s.tl_mode = mode;
        if w.is_empty() { s.tl_on = false; return Ok(()); }
        if w.len() != thr::NL + 1 { return Err(pyo3::exceptions::PyValueError::new_err("set_threats: 13 numbers")); }
        s.tl.copy_from_slice(&w); s.tl_on = true; s.tl_lazy = lazy; Ok(())
    }
    /// (for training) write down every n-th position the big net is asked about; hands over what was written so far (inputs as u16 bytes, table scores as f32 bytes).
    fn big_net_book<'py>(&mut self, py: Python<'py>, every: u32) -> (Bound<'py, pyo3::types::PyBytes>, Bound<'py, pyo3::types::PyBytes>) {
        let s = &mut self.searcher; s.tn_rec = every;
        let (a, b) = (std::mem::take(&mut s.tn_book), std::mem::take(&mut s.tn_books));
        let (x, y): (Vec<u8>, Vec<u8>) = (a.iter().flat_map(|v| v.to_le_bytes()).collect(), b.iter().flat_map(|v| v.to_le_bytes()).collect());
        (pyo3::types::PyBytes::new_bound(py, &x), pyo3::types::PyBytes::new_bound(py, &y))
    }
    fn threat_facts(&self) -> Vec<u8> { thr::line_facts(&self.board, self.turn).to_vec() }
    /// 16: the big net is not asked where a guess is at least this far outside the window.
    fn set_big_lazy(&mut self, margin: f32) { self.searcher.tn_lazy = margin; }
    /// (test) how far off the guesses are: counts in steps of a quarter.
    fn big_net_guesses(&mut self) -> Vec<Vec<u64>> { let x = self.searcher.tn_hist; self.searcher.tn_hist = [[0; 64]; 3]; x.iter().map(|v| v.to_vec()).collect() }
    /// 16: only the shares of table, threats and big net (the net itself stays).
    fn set_big_mix(&mut self, now: f32, thr: f32, big: f32) { self.searcher.tn_mix = [now, thr, big]; }
    /// 16: does the small net still count next to the big one?
    fn set_small_net(&mut self, on: bool) { self.searcher.tn_small = on;
    }
    /// (test) compare the running sums of the big net with sums counted anew; answers how often it was asked, wrong, counted anew.
    fn big_net_check(&mut self, on: bool) -> (u64, u64, u64) { let s = &mut self.searcher; s.tn_check = on; let x = s.tn_stat; s.tn_stat = [0; 3]; (x[0], x[1], x[2]) }
    /// 18: the rounding grid moves with every deeper look (search.rs moving_grid); FROM = first depth, 0 = off.
    fn set_moving_grid(&mut self, from: u8) { self.searcher.moving_grid = from; if from == 0 { self.searcher.eval.goff = 0.0; } }
    /// 18: the complex ABD (search.rs root_bonus): (move, bonus) for the moves at the top; an empty list turns it off.
    fn set_root_bonus(&mut self, moves: Vec<((i32, i32, i32, i32, i8), f32)>) { self.searcher.root_bonus = moves.into_iter().map(|(m, b)| (Mv { fr: m.0, fc: m.1, tr: m.2, tc: m.3, promo: m.4 }, b)).collect(); }
    /// 18: reductions that grow with depth, for long games (search.rs deep_from).
    #[pyo3(signature = (from_depth=99, quiet=0.0, bad_capture=0.0, other=0.0))]
    fn set_deep(&mut self, from_depth: i32, quiet: f32, bad_capture: f32, other: f32) { let s = &mut self.searcher; s.deep_from = from_depth; s.deep_q = quiet; s.deep_b = bad_capture; s.deep_g = other; }
    /// 17: (test) where the boards go (search.rs prof): turns the count on or off and hands over what was counted.
    fn search_profile(&mut self, on: bool) -> Vec<(u64, u64, u64, u64)> { let v = std::mem::take(&mut self.searcher.prof); if on { self.searcher.prof = vec![[0; 4]; 25 * 6]; } v.iter().map(|x| (x[0], x[1], x[2], x[3])).collect() }
    /// 16: the big net's score of this position, counted anew (hundredths of a pawn, view of the player to move).
    fn big_net_score(&self) -> i32 {
        match &self.searcher.tn { Some(n) => { let mut a = tnet::Acc([0; tnet::H]); n.fresh(&self.board, self.turn as usize & 3, &mut a); n.score(&a) } None => 0 }
    }
    /// 16: the small net that turns the threat facts into a correction of the quick score (h = 0: a straight line; no numbers: off).
    fn set_thr(&mut self, h: usize, h2: usize, scale: Vec<f32>, w: Vec<Vec<f32>>, b: Vec<Vec<f32>>) -> PyResult<()> {
        if scale.is_empty() { self.searcher.thr = None; return Ok(()); }
        let want: Vec<(usize, usize)> = if h == 0 { vec![(thr::NF, 1)] } else if h2 == 0 { vec![(thr::NF * h, h), (h, 1)] } else { vec![(thr::NF * h, h), (h * h2, h2), (h2, 1)] };
        if scale.len() != thr::NF || h > 64 || h2 > 64 || w.len() != want.len() || b.len() != want.len() || want.iter().zip(w.iter().zip(b.iter())).any(|(x, (p, q))| p.len() != x.0 || q.len() != x.1) { return Err(pyo3::exceptions::PyValueError::new_err("set_thr: shape mismatch")); }
        let mut t = thr::ThrNet { h, h2, scale, ..Default::default() };
        for (i, x) in w.into_iter().enumerate() { t.w[i] = x; }
        for (i, x) in b.into_iter().enumerate() { t.b[i] = x; }
        self.searcher.thr = Some(std::sync::Arc::new(t)); Ok(())
    }
    /// 16: the correction for this position (player to move's view).
    fn thr_score(&self) -> f32 { self.searcher.thr.as_ref().map_or(0.0, |t| t.eval(&self.board, self.turn)) }
    /// 16: the threat facts of the position (thr.rs), 10 for each player from the one to move on.
    fn thr_facts(&self) -> Vec<u8> { thr::facts(&self.board, self.turn).to_vec() }
    /// 16 (for study): what every player could win by one capture if it were his turn now, in playing order from the player to move:
    /// [best, second best (another target), number of winning captures, does he attack a king, best check-giving count] x 4, then the danger values of the four players' pieces.
    fn capture_threats(&mut self) -> Vec<f32> {
        let mut out = Vec::with_capacity(28);
        let t0 = self.turn;
        for k in 0..4i8 {
            let p = (t0 + k) & 3;
            if self.board.eliminated[p as usize] { out.extend_from_slice(&[0.0; 5]); continue; }
            let caps = self.board.legal_captures_calm(p, false);
            let mut best: Vec<(f32, usize)> = Vec::new();
            for m in caps.iter() {
                let v = crate::search::see_at(&self.board, m, p);
                let to = crate::board::Board::idx(m.tr, m.tc);
                if v > 0.0 { if let Some(x) = best.iter_mut().find(|x| x.1 == to) { x.0 = x.0.max(v); } else { best.push((v, to)); } }
            }
            best.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
            let v = |i: usize| best.get(i).map_or(0.0, |x| x.0.min(12.0));
            out.push(v(0)); out.push(v(1)); out.push(best.len() as f32);
            let mut kings = 0.0;
            for q in 0..4i8 { if (q & 1) != (p & 1) && !self.board.eliminated[q as usize] && self.board.king_attacked_by(q, p) { kings += 1.0; } }
            out.push(kings);
            out.push(self.board.legal_moves_calm(p, false).len() as f32);
        }
        for k in 0..4i8 {
            let p = (t0 + k) & 3;
            let d = crate::search::in_danger(&self.board, p);
            let mut v: Vec<f32> = Vec::new();
            for w in 0..4usize { let mut x = d[w]; while x != 0 { let s = w * 64 + x.trailing_zeros() as usize; x &= x - 1; v.push(crate::board::piece_value(self.board.sq[s * 2])); } }
            v.sort_by(|a, b| b.partial_cmp(a).unwrap());
            out.push(v.first().copied().unwrap_or(0.0)); out.push(v.get(1).copied().unwrap_or(0.0));
        }
        out
    }
    /// 16: fine tuning of the search rules (search.rs lmp_imp ... hist_base).
    fn set_fine(&mut self, lmp_imp: f32, lmr_imp: f32, lmr_pv: f32, lmr_cut: f32, lmr_hist: f32, nm_ev: f32, hist_base: f32) {
        let s = &mut self.searcher;
        s.lmp_imp = lmp_imp; s.lmr_imp = lmr_imp; s.lmr_pv = lmr_pv; s.lmr_cut = lmr_cut; s.lmr_hist = lmr_hist; s.nm_ev = nm_ev;
        s.hist_base = hist_base;
        if hist_base != 2.0 { s.hist_mode = 3; } else if s.hist_mode == 3 { s.hist_mode = 0; }
    }
    /// 16: use the remembered score as the quick score where it says more.
    fn set_tt_eval(&mut self, on: bool) { self.searcher.tt_eval = on; }
    /// HALO 5, least work: see `lw` in search.rs (0: off)
    #[pyo3(signature = (lw, most=2.0))]
    fn set_least_work(&mut self, lw: f32, most: f32) { self.searcher.lw = lw; self.searcher.lw_max = most; }
    /// HALO 5, least action: see `la` in search.rs (weight 0: off). Gives how many moves were asked about, how many got more and how many less depth since the last call
    fn set_least_action(&mut self, w: f32, unit: f32, more: f32, less: f32) -> Vec<u64> { let s = &mut self.searcher; s.la = [w, unit.max(0.01), more, less]; let n = s.la_n.to_vec(); s.la_n = [0; 3]; n }
    fn set_hist_mal(&mut self, on: bool) { self.searcher.hist_mal = on; }
    /// 16: how much one search result counts in the experience tables: 0 doubles with every ply, 1 square, 2 grows by half.
    fn set_hist_mode(&mut self, mode: u8) { self.searcher.hist_mode = mode; }
    /// 16: look at the quiet moves only when they are needed (search.rs staged: 0, 1, 2).
    fn set_staged(&mut self, mode: u8) { self.searcher.staged = mode; }
    /// 15: limits for the end of the lines (search.rs q_lim): 8 numbers each (one per ply) for quiet checks, captures, captures with check.
    fn set_q_limits(&mut self, checks: [f32; 8], captures: [f32; 8], capture_checks: [f32; 8]) { self.searcher.q_lim = [checks, captures, capture_checks]; }
    /// 15: count what the moves at the end of the lines are good for (search.rs q_stat): on = start again at 0; returns the table so far (32 kinds and plies, 40 ranges, 3 numbers).
    fn q_stats(&mut self, on: bool) -> Vec<u64> { let s = &mut self.searcher; let o = s.q_stat.iter().chain(s.m_stat.iter()).flat_map(|x| x.iter().copied()).collect(); s.q_rec = on; s.q_stat = if on { vec![[0; 3]; 32 * 40] } else { Vec::new() }; s.m_stat = if on { vec![[0; 3]; 54 * 40] } else { Vec::new() }; o }
    /// 15: record what every move of one node in `rate` was worth (label_node), up to `cap` rows.
    fn set_record(&mut self, rate: u32, cap: usize) { let s = &mut self.searcher; s.rec_rate = rate; s.rec_cap = cap; s.rec_x.clear(); s.rec_y.clear(); s.rec_c.clear(); }
    /// 15: the recorded rows: (facts as f32 bytes, node numbers, depths, good enough? (bit r: with r plies less), score minus what was needed, boards per search: 6 a row); the store is empty again.
    #[allow(clippy::type_complexity)]
    fn take_record<'py>(&mut self, py: Python<'py>) -> (Bound<'py, pyo3::types::PyBytes>, Vec<u32>, Vec<u8>, Vec<u8>, Vec<f32>, Vec<u32>) {
        let s = &mut self.searcher; let x = std::mem::take(&mut s.rec_x); let y = std::mem::take(&mut s.rec_y); let c = std::mem::take(&mut s.rec_c);
        let mut o: Vec<u8> = Vec::with_capacity(x.len() * 4); for v in x.iter() { o.extend_from_slice(&v.to_le_bytes()); }
        (pyo3::types::PyBytes::new_bound(py, &o), y.iter().map(|q| q.0).collect(), y.iter().map(|q| q.1).collect(), y.iter().map(|q| q.2).collect(), y.iter().map(|q| q.3).collect(), c.iter().flat_map(|q| q.iter().copied()).collect())
    }
    /// 15: looks so far, nodes ended high, nodes ended low, moves skipped.
    fn adv_stats(&self) -> (u64, u64, u64, u64) { let s = &self.searcher; (s.adv_calls, s.adv_stat[0], s.adv_stat[1], s.adv_stat[2]) }
    /// 15: (the standing score in the mover's view, in pawns; the net's number of every legal move) as the search sees them.
    fn adv_numbers(&mut self) -> (f32, Vec<((i32, i32, i32, i32, i8), f32)>) {
        let Some(net) = self.searcher.adv.clone() else { return (0.0, Vec::new()) };
        let mut b = self.board.clone(); let mv = b.legal_moves(self.turn); let (mut f, mut s) = (Vec::new(), Vec::new()); adv::facts(&b, self.turn, &mv, &self.searcher.eval, &mut f); net.scores(&b, self.turn, &mv, &f, &mut s);
        (crate::search::pawns(self.searcher.static_now(&b, self.turn), self.searcher.eval.pst_linear), mv.iter().zip(s).map(|(m, x)| ((m.fr, m.fc, m.tr, m.tc, m.promo), x * net.scale)).collect())
    }
    /// 15: how long one look takes here: (nanoseconds for the facts, for the net), averaged over n.
    fn adv_bench(&mut self, n: usize) -> (f64, f64, usize) {
        let Some(net) = self.searcher.adv.clone() else { return (0.0, 0.0, 0) };
        let mut b = self.board.clone(); let mv = b.legal_moves(self.turn); let (mut f, mut s) = (Vec::new(), Vec::new()); let mut z = 0.0f32;
        let t = std::time::Instant::now(); for _ in 0..n { adv::facts(std::hint::black_box(&b), self.turn, &mv, &self.searcher.eval, &mut f); z += f[0][0]; } let a = t.elapsed().as_nanos() as f64 / n as f64;
        let t = std::time::Instant::now(); for _ in 0..n { net.scores(std::hint::black_box(&b), self.turn, &mv, &f, &mut s); z += s[0]; } let c = t.elapsed().as_nanos() as f64 / n as f64;
        std::hint::black_box(z); (a, c, mv.len())
    }
    /// 15: what the net says about every legal move: expected loss in pawns against the best one.
    fn adv_losses(&mut self) -> Vec<((i32, i32, i32, i32, i8), f32)> {
        let Some(net) = self.searcher.adv.clone() else { return Vec::new() };
        let mut b = self.board.clone(); let mv = b.legal_moves(self.turn); let (mut f, mut s) = (Vec::new(), Vec::new()); adv::facts(&b, self.turn, &mv, &self.searcher.eval, &mut f); net.scores(&b, self.turn, &mv, &f, &mut s);
        let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max); mv.iter().zip(s).map(|(m, x)| ((m.fr, m.fc, m.tr, m.tc, m.promo), (mx - x) * net.scale)).collect()
    }
    /// 15: a short calculation for every legal move (search.rs move_scores): [(move, [score after depths[0], depths[1], ...])], mover's view; and the positions it took.
    #[pyo3(signature = (depths, margin = 6.0, limit = 60000))]
    fn move_scores(&mut self, depths: Vec<i32>, margin: f32, limit: u64) -> (Vec<((i32, i32, i32, i32, i8), Vec<f32>)>, u64) {
        let r = self.searcher.move_scores(&self.board, self.turn, self.halfmoves, &depths, margin, limit);
        (r.into_iter().map(|(m, v)| ((m.fr, m.fc, m.tr, m.tc, m.promo), v)).collect(), self.searcher.nodes)
    }
    /// 15: count exchanges with the right to stop (search.rs see_stop).
    fn set_see2(&mut self, on: bool) { self.searcher.see2 = on; }
    /// Tests: for every legal capture (move, exchange value the old way, the new way).
    fn see_both(&self) -> Vec<((i32, i32, i32, i32, i8), f32, f32)> {
        let mut b = self.board.clone();
        b.see2 = false;
        b.legal_captures(self.turn).iter().map(|m| ((m.fr, m.fc, m.tr, m.tc, m.promo), search::see_mut(&mut b, m, self.turn), search::see_stop(&b, m, self.turn))).collect()
    }
    /// 15: futility and reduction numbers (see search.rs fut_margin).
    #[pyo3(signature = (fut_margin = 1.5, fut_depth = 2, lmr_div = 2.0, lmr_off = 0.5))]
    fn set_margins(&mut self, fut_margin: f32, fut_depth: i32, lmr_div: f32, lmr_off: f32) { let s = &mut self.searcher; s.fut_margin = fut_margin; s.fut_depth = fut_depth; s.lmr_div = lmr_div.max(0.5); s.lmr_off = lmr_off; }
    /// 15: slim quiet search (see search.rs qs_max).
    #[pyo3(signature = (max_caps = 0, quiet = 99, remember = false))]
    fn set_quiet_search(&mut self, max_caps: usize, quiet: usize, remember: bool) { let s = &mut self.searcher; s.qs_max = max_caps; s.qs_quiet = quiet; s.qs_tt = remember; }
    /// 15: how often a remembered score was used since the engine was made.
    fn eval_cache_hits(&self) -> u64 { self.searcher.ecache_hits }
    /// 15: (scores asked for, scores where the slow terms were skipped).
    fn lazy_count(&self) -> (u64, u64) { (self.searcher.lazy_all, self.searcher.lazy_skipped) }

    /// 15, test: (moves compared, wrong answers, 1 if the position could be judged) of the fast check test.
    fn check_parity(&mut self) -> (u32, u32, u32) {
        let mut b = self.board.clone();
        let t = self.turn as i8;
        search::check_parity(&mut b, t)
    }

    /// 15: prune more, like Titan: at every depth only the first base + depth^2 / div quiet moves are searched
    /// (full-window nodes: pv + depth^2). div 0 = off. cap_red: plies taken off losing and late captures.
    /// when: 0 = always, 1 = only while winning (last depth's score for the side to move >= thr), 2 = only while losing.
    #[pyo3(signature = (base, div, pv = 5.0, cap_red = 0, when = 0, thr = 0.0))]
    fn set_prune_more(&mut self, base: f32, div: f32, pv: f32, cap_red: i32, when: u8, thr: f32) {
        self.searcher.lmp_when = when; self.searcher.lmp_thr = thr;
        self.searcher.lmp_base = base; self.searcher.lmp_div = div; self.searcher.lmp_pv = pv; self.searcher.cap_red = cap_red;
    }

    /// Tests: stop a search after n nodes (0 = off); a policy call counts as cost.0 (board part) or cost.1 (with facts) nodes.
    #[pyo3(signature = (n, cost=(1, 45)))]
    fn set_node_limit(&mut self, n: u64, cost: (u64, u64)) { self.searcher.node_limit = n; self.searcher.pol_cost = [cost.0, cost.1]; }

    /// Policy calls of the last search: (board part only, with facts).
    fn policy_calls(&self) -> (u64, u64) { (self.searcher.pol_calls[0], self.searcher.pol_calls[1]) }

    /// Did the last search think past its normal cap on an alarm?
    fn last_tm_alarm(&self) -> bool {
        self.searcher.last_tm_alarm
    }

    fn set_threads(&mut self, n: usize) {
        self.searcher.threads = n.max(1);
    }

    /// Transposition table size as a power of two, e.g. 22 = 4M entries.
    fn set_tt_bits(&mut self, bits: u32) {
        self.searcher.resize_tt(bits.clamp(10, 26));
    }

    /// Forced-mate search horizon in PLIES. 10 = mate-in-5. The engine runs a
    /// dedicated mate search first and plays any forced mate it finds.
    fn set_mate_plies(&mut self, plies: i32) {
        self.searcher.mate_plies = plies.clamp(0, 20);
    }

    /// Nodes searched by the last search.
    fn nodes(&self) -> u64 {
        self.searcher.nodes
    }

    // ── search ─────────────────────────────────────────────────

    /// Trade down when ahead: k * material lead * share of pieces traded (0 = off).
    fn set_simplify(&mut self, k: f32) {
        self.searcher.eval.simp_k = k;
    }

    /// Avoid trades: pieces (N/B/R/Q, in pawns) traded off since the root cost
    /// k pawns each for the side moving at the root (0 = off).
    fn set_trade_avoid(&mut self, k: f32) {
        self.searcher.eval.trade_k = k;
    }

    /// Development (9.4): each knight or bishop still on its home square costs
    /// k (table units), fading as pieces come off (0 = off).
    fn set_development(&mut self, k: f32) {
        self.searcher.eval.dev_k = k;
    }

    /// Hit a weakness (9.4): the most endangered enemy king's danger counts
    /// k times extra, so the team presses the weakest king (0 = off).
    fn set_objective(&mut self, k: f32) {
        self.searcher.eval.obj_k = k;
    }

    /// Extra extensions: 1 = only-move (default), 2 = recapture, 3 = both, 0 = off.
    fn set_ext_mode(&mut self, mode: u8) {
        self.searcher.ext_mode = mode;
    }

    /// Lazy SMP: play a helper's deeper result (default on).
    fn set_smp_vote(&mut self, on: bool) {
        self.searcher.smp_vote = on;
    }

    /// Time management also weighs the position (sharp / decided).
    fn set_tm_sharp(&mut self, on: bool) {
        self.searcher.tm_sharp = on;
    }

    /// Keep partial results of a search cut short out of the table (default on).
    fn set_tt_guard(&mut self, on: bool) {
        self.searcher.tt_guard = on;
    }

    /// Alpha-beta search. Returns (move_or_None, score, depth_reached, nodes).
    /// Other Python threads keep running meanwhile (the GIL is released), so
    /// a search can be stopped early with stop_handle().stop().
    #[pyo3(signature = (depth=3, time_budget=5.0))]
    fn best_move(&mut self, py: Python<'_>, depth: i32, time_budget: f64)
        -> (Option<(i32, i32, i32, i32, i8)>, f32, i32, u64)
    {
        unsafe { board::TRADE = self.trade; }
        let (board, turn, hm) = (&self.board, self.turn, self.halfmoves);
        let searcher = &mut self.searcher;
        let (mv, score, d, nodes) = py.allow_threads(move || {
            searcher.best_move(board, turn, hm, depth, time_budget)
        });
        (mv.map(|m| (m.fr, m.fc, m.tr, m.tc, m.promo)), score, d, nodes)
    }

    /// En passant: opponents may still take the pawns that just passed these squares ("f3" or "f3,c7"; "-" or "" = none).
    /// False if one of them has no such pawn, or nobody who could take it.
    fn set_ep(&mut self, sq: &str) -> bool {
        self.board.clear_ep();
        if sq.is_empty() || sq == "-" { return true; }
        let mut ok = true;
        for s in sq.split(',') { ok &= match chess_sq(s) { Some(t) => self.board.add_ep(t, self.turn), None => false }; }
        ok
    }

    /// The en passant squares of now, for set_ep: "f3", "f3,c7" or "-".
    fn ep_squares(&self) -> String { self.board.ep_text() }

    /// 12.5: keep searching quiet moves while every move so far loses to a mate
    /// (on by default; off = the old pruning, for tests).
    fn set_mate_guard(&mut self, on: bool) {
        self.searcher.mate_guard = on;
    }

    /// The GUI's deadline for the next search, in seconds from now (0 = none):
    /// the main search and its sacrifice / CCT re-searches all end before it.
    fn set_deadline(&mut self, secs: f64) {
        self.searcher.abs_deadline = if secs > 0.0 {
            Some(std::time::Instant::now() + std::time::Duration::from_secs_f64(secs))
        } else { None };
    }

    /// Castling rights now, FEN4 style ("rKrQbKbQyKyQgKgQ", "-" = none).
    fn castling(&self) -> String {
        let mut out = String::new();
        for p in 0..4 {
            for sd in 0..2 {
                if self.board.castle & (1 << (p * 2 + sd)) != 0 {
                    out.push(['r', 'b', 'y', 'g'][p]);
                    out.push(['K', 'Q'][sd]);
                }
            }
        }
        if out.is_empty() { "-".to_string() } else { out }
    }

    /// Test aid: does the position's key, kept up to date move by move, equal
    /// the key computed from scratch?
    fn debug_hash_ok(&self) -> bool {
        let mut b = self.board.clone();
        b.refresh();
        b.hash == self.board.hash
    }

    /// The en passant captures of the player to move: [(target row, col, pawn row, col)].
    fn ep(&self) -> Vec<(i32, i32, i32, i32)> {
        let b = &self.board;
        if !b.ep_open(self.turn) { return vec![]; }
        let p = self.turn as usize;
        [(p + 1) & 3, (p + 3) & 3].iter().filter(|&&x| b.ep[x] != 255 && b.pawn_attacks(b.ep[x] as usize, self.turn)).map(|&x| {
            let t = b.ep[x] as usize; let v = b.ep_victim(self.turn, t).max(0);
            ((t / 14) as i32, (t % 14) as i32, v / 14, v % 14) }).collect()
    }

    /// The line the last search expects (from the hash table), at most n moves.
    #[pyo3(signature = (n=8))]
    fn pv(&mut self, n: usize) -> Vec<(i32, i32, i32, i32, i8)> {
        self.searcher.tt_pv(&self.board, self.turn, n).into_iter()
            .map(|m| (m.fr, m.fc, m.tr, m.tc, m.promo)).collect()
    }

    /// Move proposer (12): moves a network proposes for this position are
    /// searched first at the root, and `plies` deeper (0 = order only, at most 4).
    /// An empty list turns it off.
    #[pyo3(signature = (moves, plies=0, only=false))]
    fn set_root_proposals(&mut self, moves: Vec<(i32, i32, i32, i32, i8)>, plies: i32, only: bool) {
        self.searcher.root_prop_only = only;
        self.searcher.root_props = moves.into_iter()
            .map(|m| Mv { fr: m.0, fc: m.1, tr: m.2, tc: m.3, promo: m.4 }).collect();
        self.searcher.root_prop_plies = plies.clamp(0, 4);
    }

    /// 12.6 test: proposer picks for positions inside the tree, as
    /// (key, move) with key from child_positions() / hash_key(). Empty = off.
    fn set_hints(&mut self, hints: Vec<(u64, (i32, i32, i32, i32, i8))>) {
        self.searcher.hints = hints.into_iter()
            .map(|(k, m)| (k, Mv { fr: m.0, fc: m.1, tr: m.2, tc: m.3, promo: m.4 })).collect();
    }

    /// 12.6 test (threat alarm): these root moves are searched `plies` deeper.
    fn set_root_extensions(&mut self, ext: Vec<((i32, i32, i32, i32, i8), i32)>) {
        self.searcher.root_ext = ext.into_iter()
            .map(|(m, p)| (Mv { fr: m.0, fc: m.1, tr: m.2, tc: m.3, promo: m.4 }, p.clamp(0, 3))).collect();
    }

    /// For (our move, the next player's expected reply) pairs: the value of
    /// our team's piece the reply takes (0 = none), and whether it checks a
    /// king of our team.
    #[allow(clippy::type_complexity)]
    fn classify_replies(&mut self, pairs: Vec<((i32, i32, i32, i32, i8), (i32, i32, i32, i32, i8))>) -> Vec<(f32, bool)> {
        let us = team_of(self.turn);
        let mut out = Vec::with_capacity(pairs.len());
        for (a, r) in pairs {
            let m = Mv { fr: a.0, fc: a.1, tr: a.2, tc: a.3, promo: a.4 };
            let rm = Mv { fr: r.0, fc: r.1, tr: r.2, tc: r.3, promo: r.4 };
            let mut b = self.board.clone();
            b.apply(&m, self.turn);
            let mut t = self.turn;
            for _ in 0..4 {
                t = (t + 1) % 4;
                if !b.eliminated[t as usize] { break; }
            }
            let (pt, po) = b.get(rm.tr, rm.tc);
            let cap = if pt != EMPTY && po >= 0 && po < 4 && team_of(po) == us { piece_value(pt) } else { 0.0 };
            b.apply(&rm, t);
            let check = (0..4i8).any(|p| team_of(p) == us && !b.eliminated[p as usize] && b.is_in_check(p));
            out.push((cap, check));
        }
        out
    }

    /// 12.7: what the next player could do if the side to move passed: their
    /// legal moves that take a piece of ours or check one of our kings, as
    /// (move, value taken, check, exchange result for them).
    #[allow(clippy::type_complexity)]
    fn threats(&mut self) -> Vec<((i32, i32, i32, i32, i8), f32, bool, f32)> {
        let us = team_of(self.turn);
        let mut t = self.turn;
        for _ in 0..4 {
            t = (t + 1) % 4;
            if !self.board.eliminated[t as usize] { break; }
        }
        let mut b = self.board.clone();
        let mut out = Vec::new();
        for m in b.legal_moves(t) {
            let (pt, po) = b.get(m.tr, m.tc);
            let cap = if pt != EMPTY && po >= 0 && po < 4 && team_of(po) == us { piece_value(pt) } else { 0.0 };
            let mut c = b.clone();
            c.apply(&m, t);
            let check = (0..4i8).any(|p| team_of(p) == us && !c.eliminated[p as usize] && c.is_in_check(p));
            if cap > 0.0 || check {
                let see = search::see_mut(&mut b, &m, t);
                out.push(((m.fr, m.fc, m.tr, m.tc, m.promo), cap, check, see));
            }
        }
        out
    }

    /// 12.7 threat check: the position after our move `mv`, searched for the
    /// next player for `secs` seconds with the same hash table (so a search
    /// that follows knows what was found). Returns (score, as always for
    /// Red-Yellow; depth reached; their best reply).
    #[allow(clippy::type_complexity)]
    fn verify_move(&mut self, py: Python<'_>, mv: (i32, i32, i32, i32, i8), secs: f64)
        -> (f32, i32, Option<(i32, i32, i32, i32, i8)>)
    {
        let m = Mv { fr: mv.0, fc: mv.1, tr: mv.2, tc: mv.3, promo: mv.4 };
        let mut b = self.board.clone();
        b.apply(&m, self.turn);
        let mut t = self.turn;
        for _ in 0..4 {
            t = (t + 1) % 4;
            if !b.eliminated[t as usize] { break; }
        }
        let hm = self.halfmoves + 1;
        let s = &mut self.searcher;
        // the root settings belong to our own root: off for this search
        let saved = (std::mem::take(&mut s.root_props), std::mem::take(&mut s.root_ext),
                     s.root_prop_only, s.sac_margin, s.cct_check, s.tm_on);
        s.root_prop_only = false;
        s.sac_margin = 0.0;
        s.cct_check = false;
        s.tm_on = false;
        let (r, score, d, _) = py.allow_threads(|| s.best_move(&b, t, hm, 40, secs.max(0.01)));
        s.root_props = saved.0;
        s.root_ext = saved.1;
        s.root_prop_only = saved.2;
        s.sac_margin = saved.3;
        s.cct_check = saved.4;
        s.tm_on = saved.5;
        (score, d, r.map(|m| (m.fr, m.fc, m.tr, m.tc, m.promo)))
    }

    /// This position's key for set_hints (board hash ^ side-to-move key).
    fn hash_key(&self) -> u64 {
        self.board.hash ^ zobrist().turn[self.turn as usize]
    }

    /// Every legal move here with the position after it: (move, key for
    /// set_hints, board_bytes, side to move, its legal moves).
    #[allow(clippy::type_complexity)]
    fn child_positions<'py>(&mut self, py: Python<'py>) -> Vec<((i32, i32, i32, i32, i8), u64, Bound<'py, pyo3::types::PyBytes>, i8, Vec<(i32, i32, i32, i32, i8)>)> {
        let mut out = Vec::new();
        for m in self.board.legal_moves(self.turn) {
            let mut b = self.board.clone();
            b.apply(&m, self.turn);
            let mut t = self.turn;
            for _ in 0..4 {
                t = (t + 1) % 4;
                if !b.eliminated[t as usize] { break; }
            }
            let bytes: Vec<u8> = b.sq.iter().map(|&x| x as u8).collect();
            let lm: Vec<(i32, i32, i32, i32, i8)> = b.legal_moves(t).into_iter()
                .map(|x| (x.fr, x.fc, x.tr, x.tc, x.promo)).collect();
            out.push(((m.fr, m.fc, m.tr, m.tc, m.promo), b.hash ^ zobrist().turn[t as usize],
                      pyo3::types::PyBytes::new_bound(py, &bytes), t, lm));
        }
        out
    }

    /// Beam: below the root only the best k quiet moves are searched (checks,
    /// captures and threats always); strict = any move past the k-th (0 = off).
    #[pyo3(signature = (k=0, strict=false))]
    fn set_beam(&mut self, k: usize, strict: bool) {
        self.searcher.beam_k = k;
        self.searcher.beam_strict = strict;
    }

    /// CCT check (9.4): a sacrifice is searched again, deeper, with checks,
    /// captures and threats followed further, before it is played.
    #[pyo3(signature = (on=true, share=0.25))]
    fn set_cct_check(&mut self, on: bool, share: f32) {
        self.searcher.cct_check = on;
        self.searcher.cct_share = share.clamp(0.05, 0.6);
    }

    /// The last CCT check: (move, score before, score after, depth) or None.
    fn last_cct(&mut self) -> Option<((i32, i32, i32, i32, i8), f32, f32, i32)> {
        self.searcher.last_cct.take().map(|(m, a, b, d)| ((m.fr, m.fc, m.tr, m.tc, m.promo), a, b, d))
    }

    /// Monte Carlo tree search instead of alpha-beta: best_move then runs
    /// MCTS (priors: 0 uniform, 1 evaluation gradient, 2 learned trees).
    #[pyo3(signature = (on=true, cpuct=1.5, temp=1.0, vscale=5.0, fpu=0.3, leaf_depth=0, prior_mode=1, mmw=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn set_mcts(&mut self, on: bool, cpuct: f32, temp: f32, vscale: f32, fpu: f32,
                leaf_depth: i32, prior_mode: u8, mmw: f32) {
        let c = &mut self.searcher.mcts;
        c.on = on; c.cpuct = cpuct; c.temp = temp; c.vscale = vscale; c.fpu = fpu;
        c.leaf_depth = leaf_depth; c.prior_mode = prior_mode; c.mmw = mmw;
    }

    /// Load a tree ensemble for the MCTS priors (flattened nodes; a leaf has
    /// left == 2**32-1). log_out: score = ln(sum) (random forest probabilities).
    #[allow(clippy::too_many_arguments)]
    fn set_policy_trees(&mut self, feat: Vec<u16>, thr: Vec<f32>, left: Vec<u32>, right: Vec<u32>,
                        val: Vec<f32>, roots: Vec<u32>, log_out: bool) -> PyResult<()> {
        let n = feat.len();
        if thr.len() != n || left.len() != n || right.len() != n || val.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err("tree arrays differ in length"));
        }
        for i in 0..n {
            if left[i] != u32::MAX && (left[i] as usize >= n || right[i] as usize >= n || feat[i] as usize >= NF) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("bad tree node {i}")));
            }
        }
        if roots.iter().any(|&r| r as usize >= n) {
            return Err(pyo3::exceptions::PyValueError::new_err("bad tree root"));
        }
        self.searcher.mcts.policy = Some(std::sync::Arc::new(TreePolicy { feat, thr, left, right, val, roots, log_out }));
        Ok(())
    }

    /// Every legal move with its policy features (mover's point of view).
    fn move_features(&mut self) -> Vec<((i32, i32, i32, i32, i8), Vec<f32>)> {
        let mut b = self.board.clone();
        let moves = b.legal_moves(self.turn);
        let f = self.searcher.move_features(&mut b, self.turn, &moves);
        moves.iter().zip(f.iter()).map(|(m, x)| ((m.fr, m.fc, m.tr, m.tc, m.promo), x.to_vec())).collect()
    }

    /// Prior scores (before the softmax) of every legal move, in legal_moves order.
    fn policy_scores(&mut self) -> Vec<f32> {
        let mut b = self.board.clone();
        let moves = b.legal_moves(self.turn);
        self.searcher.prior_scores(&mut b, self.turn, &moves)
    }

    /// Root moves of the last MCTS search: (move, prior, visits, mean value RY-relative;
    /// +-9 = won/lost by proof).
    fn mcts_root(&self) -> Vec<((i32, i32, i32, i32, i8), f32, u32, f32)> {
        self.searcher.mcts.last_root.iter().map(|(m, p, n, q)| ((m.fr, m.fc, m.tr, m.tc, m.promo), *p, *n, *q)).collect()
    }

    /// (playouts, deepest line) of the last MCTS search.
    fn mcts_stats(&self) -> (u64, i32) {
        (self.searcher.mcts.last_playouts, self.searcher.mcts.last_tree_depth)
    }

    /// A handle that can stop this engine's search from another thread.
    fn stop_handle(&self) -> StopHandle {
        StopHandle { flag: self.searcher.ext_stop.clone() }
    }

    /// Rank every legal move: [((fr,fc,tr,tc,promo), score), ...] best first.
    #[pyo3(signature = (depth=3, time_budget=5.0))]
    fn rank_moves(&mut self, depth: i32, time_budget: f64)
        -> Vec<((i32, i32, i32, i32, i8), f32)>
    {
        self.searcher
            .rank_moves(&self.board, self.turn, self.halfmoves, depth, time_budget)
            .into_iter()
            .map(|(m, s)| ((m.fr, m.fc, m.tr, m.tc, m.promo), s))
            .collect()
    }

    /// Play a full self-play game with the current evaluator.
    /// Returns (result, halfmoves, points).
    #[pyo3(signature = (depth=2, time_budget=1.0, max_moves=200))]
    fn play_game(&mut self, depth: i32, time_budget: f64, max_moves: i32)
        -> (i32, i32, Vec<i32>)
    {
        self.reset();
        let mut moves_played = 0;
        while moves_played < max_moves
            && position_result(&self.board, self.halfmoves, self.searcher.max_halfmoves)
                == ONGOING
        {
            let (mv, _, _, _) = self.searcher.best_move(
                &self.board, self.turn, self.halfmoves, depth, time_budget,
            );
            match mv {
                Some(m) => {
                    self.board.apply(&m, self.turn);
                    self.halfmoves += 1;
                    let mut t = self.turn;
                    for _ in 0..4 {
                        t = (t + 1) % 4;
                        if !self.board.eliminated[t as usize] { break; }
                    }
                    self.turn = t;
                    moves_played += 1;
                }
                None => {
                    self.advance_turn();
                }
            }
        }
        (
            position_result(&self.board, self.halfmoves, self.searcher.max_halfmoves),
            self.halfmoves,
            self.board.points.to_vec(),
        )
    }

    /// Pretty-print the board (for debugging from Python).
    fn render(&self) -> String {
        let chars = [".", "P", "N", "B", "R", "Q", "K"];
        let mut s = String::new();
        for r in 0..BOARD_SIZE {
            for c in 0..BOARD_SIZE {
                if is_dead(r, c) {
                    s.push_str("## ");
                    continue;
                }
                let (t, o) = self.board.get(r, c);
                if t == EMPTY {
                    s.push_str(" . ");
                } else {
                    let ch = chars[t as usize];
                    let owned = if o == BLUE || o == GREEN {
                        ch.to_lowercase()
                    } else {
                        ch.to_string()
                    };
                    s.push_str(&format!("{}{} ", owned, o));
                }
            }
            s.push('\n');
        }
        s
    }
}

/// Constants exposed for the Python side.
#[pyfunction]
fn constants() -> (i32, usize, usize, usize, i32, i32, i32, i32) {
    (
        BOARD_SIZE,
        NUM_SQUARES,
        N_FEATURES,
        N_TYPES,
        ONGOING,
        RY_WIN,
        BG_WIN,
        DRAW,
    )
}

/// Stops (and re-arms) an engine's search from another thread.
#[pyclass]
pub struct StopHandle {
    flag: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

#[pymethods]
impl StopHandle {
    fn stop(&self) { self.flag.store(true, std::sync::atomic::Ordering::Relaxed); }
    fn clear(&self) { self.flag.store(false, std::sync::atomic::Ordering::Relaxed); }
    fn is_set(&self) -> bool { self.flag.load(std::sync::atomic::Ordering::Relaxed) }
}

#[pymodule]
fn chess4mm(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Engine>()?;
    m.add_class::<StopHandle>()?;
    m.add_function(wrap_pyfunction!(constants, m)?)?;
    Ok(())
}

/// "f3" style square -> index (see Board::parse_square).
fn chess_sq(s: &str) -> Option<usize> {
    crate::board::Board::parse_square(s)
}
