// search.rs — alpha-beta minimax for 4-player TEAM chess.
//
// Turn order R -> B -> Y -> G means the teams alternate every ply
// (RY, BG, RY, BG...), so this collapses to ordinary 2-player minimax and
// standard alpha-beta applies: team RY maximises, team BG minimises.
//
// DEPTH NOTE: four plies is only ONE move per player. Seeing your own reply
// needs 8+. With a ~50-100 move branching factor that demands aggressive
// pruning, so this implements:
//
//   * transposition table keyed on the board's incremental Zobrist hash
//   * killer moves + history heuristic (ordering drives pruning)
//   * null-move pruning, late move reductions, check extensions
//   * aspiration windows at the root
//   * make/unmake instead of cloning the board per move
//   * optional Lazy-SMP-style parallel root search

use std::time::{Duration, Instant};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::board::*;
use crate::eval::Evaluator;
use crate::nnue::{Acc4, ACC_SIZE};

/// Plies of NNUE accumulators kept by each searcher (deeper plies refresh).
const NNUE_STACK: usize = 160;
const COR_N: usize = 16;                 // (12 groups used; a power of two)
const COR_BITS: usize = 12;             // 16: places per group of corrections (2^13)
const COR_ONE: f32 = 1024.0;
const KC_BITS: usize = 11;              // 15: how many surroundings are remembered per king (2^11)

pub mod mcts;
pub mod fcm;
pub mod four;

pub const INF: f32 = 1.0e9;
pub const MATE: f32 = 1.0e6;
/// Scores at least this large are mates (MATE minus a ply distance).
/// Lets mate detection still fire even though closer mates score < MATE.
pub const MATE_THRESHOLD: f32 = MATE - 1000.0;
/// Time management: stop starting new iterations after TM_SOFT x target
/// (scaled by how unstable the best move is); never think past TM_HARD x target.
const TM_SOFT: f64 = 0.65;
const TM_HARD: f64 = 2.5;
/// 12.7: on an alarm, at most this x target (and never past tm_alarm_cap).
const TM_HARD_ALARM: f64 = 4.5;
const NET_EXT_INIT: bool = false;

pub const ONGOING: i32 = 0;
pub const RY_WIN: i32 = 1;
pub const BG_WIN: i32 = 2;
pub const DRAW: i32 = 3;

const MAX_PLY: usize = 64;
const NO_PC: u16 = u16::MAX;
const PSQ: usize = 6 * NUM_SQUARES;
/// Null-window width for principal-variation search (scores are f32 pawns).
const PVS_EPS: f32 = 1.0e-3;
/// follow-up history: (square the last move landed on) x (piece type, destination)
const FOLLOWUP_SIZE: usize = NUM_SQUARES * 6 * NUM_SQUARES;
/// helper threads skip depths in blocks (Stockfish 9's pattern)
const SKIP_SIZE: [i32; 20] = [1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4];
const SKIP_PHASE: [i32; 20] = [0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7];

// ── Transposition table ──────────────────────────────────────────────────

#[derive(Clone, Copy, PartialEq)]
enum Bound { Exact, Lower, Upper }

#[derive(Clone, Copy)]
struct TtEntry {
    depth: i32,
    score: f32,
    bound: Bound,
    best: Option<Mv>,
}

/// Lock-free table that all search threads can share (Lazy SMP). Each slot
/// holds `data` (the packed entry) and `check` = key ^ data. A write torn by
/// another thread fails the XOR check and is simply a miss.
pub struct Tt {
    /// slot i: data at [2i], check at [2i+1] -- one cache line per probe
    slots: Big<AtomicU64>,
    mask: usize,
    /// Search generation (2 bits are stored per entry). An entry from an
    /// older search may be overwritten whatever its depth, so a table kept
    /// across moves does not fill up with deep but stale positions.
    gen: AtomicU64,
}

impl Tt {
    fn new(bits: u32) -> Self {
        let size = 1usize << bits.max(2);
        Tt { slots: Big::new(2 * size), mask: size - 1, gen: AtomicU64::new(0) }
    }

    /// Call once at the start of every search (not per iteration).
    pub fn new_search(&self) {
        self.gen.fetch_add(1, Ordering::Relaxed);
    }

    #[inline(always)]
    fn pack(depth: i32, score: f32, bound: Bound, best: Option<Mv>, gen: u64) -> u64 {
        let d = (depth.clamp(-127, 127) + 128) as u64;          // 1..255: never 0
        let b = match bound { Bound::Exact => 0u64, Bound::Lower => 1, Bound::Upper => 2 };
        let mut v = (score.to_bits() as u64) | (d << 32) | (b << 40) | ((gen & 3) << 62);
        if let Some(m) = best {
            v |= 1u64 << 42;
            v |= ((m.fr as u64) & 15) << 43 | ((m.fc as u64) & 15) << 47
               | ((m.tr as u64) & 15) << 51 | ((m.tc as u64) & 15) << 55
               | ((m.promo as u64) & 7) << 59;
        }
        v
    }

    #[inline(always)]
    fn unpack(v: u64) -> TtEntry {
        let best = if (v >> 42) & 1 == 1 {
            Some(Mv { fr: ((v >> 43) & 15) as i32, fc: ((v >> 47) & 15) as i32,
                      tr: ((v >> 51) & 15) as i32, tc: ((v >> 55) & 15) as i32,
                      promo: ((v >> 59) & 7) as i8 })
        } else { None };
        TtEntry {
            depth: ((v >> 32) & 255) as i32 - 128,
            score: f32::from_bits(v as u32),
            bound: match (v >> 40) & 3 { 0 => Bound::Exact, 1 => Bound::Lower, _ => Bound::Upper },
            best,
        }
    }

    #[inline(always)]
    fn probe(&self, key: u64) -> Option<TtEntry> {
        // 16: four places per position, side by side in one cache line
        let i = (((key as usize) & self.mask) << 1) & !7;
        for j in [i, i + 2, i + 4, i + 6] {
            let d = self.slots[j].load(Ordering::Relaxed);
            if d != 0 && self.slots[j + 1].load(Ordering::Relaxed) ^ d == key { return Some(Self::unpack(d)); }
        }
        None
    }

    /// The memory of this position is needed soon: start loading it now.
    #[inline(always)]
    fn fetch(&self, key: u64) { fetch_early(&self.slots[(((key as usize) & self.mask) << 1) & !7]); }

    #[inline(always)]
    fn store(&self, key: u64, depth: i32, score: f32, bound: Bound, best: Option<Mv>) {
        let b = (((key as usize) & self.mask) << 1) & !7;
        let gen = self.gen.load(Ordering::Relaxed) & 3;
        // the place this position has already, else an empty one, else the one worth least: from an older search first, then the shallowest
        let (mut i, mut least) = (b, i32::MAX);
        for j in [b, b + 2, b + 4, b + 6] {
            let od = self.slots[j].load(Ordering::Relaxed);
            let d = ((od >> 32) & 255) as i32 - 128;
            if od != 0 && self.slots[j + 1].load(Ordering::Relaxed) ^ od == key {
                if depth == 0 && d > 0 { return; }      // 15: a quiet-search result never replaces a real one
                i = j;
                break;
            }
            let worth = if od == 0 { -1000 } else { d + if (od >> 62) == gen { 512 } else { 0 } };
            if worth < least { least = worth; i = j; }
        }
        let v = Self::pack(depth, score, bound, best, gen);
        self.slots[i].store(v, Ordering::Relaxed);
        self.slots[i + 1].store(key ^ v, Ordering::Relaxed);
    }

    fn clear(&self) {
        for a in self.slots.iter() { a.store(0, Ordering::Relaxed); }
    }
}

// ── memory for the big tables ────────────────────────────────────────────
/// A list of zeros that never grows. 16: big ones ask Linux for large memory pages (2 MB instead of 4 KB): the processor
/// then finds an address in them without looking it up in the page tables every time. No effect on results.
pub struct Big<T> { p: *mut T, n: usize }
pub trait Zeros {}
impl Zeros for i16 {}
impl Zeros for i32 {}
impl Zeros for u32 {}
impl Zeros for AtomicU64 {}
impl Zeros for std::sync::atomic::AtomicI16 {}
impl Zeros for std::sync::atomic::AtomicU32 {}
unsafe impl<T: Send> Send for Big<T> {}
unsafe impl<T: Sync> Sync for Big<T> {}
impl<T: Zeros> Big<T> {
    fn layout(n: usize) -> std::alloc::Layout {
        let size = n * std::mem::size_of::<T>();
        std::alloc::Layout::from_size_align(size, if size >= 1 << 20 { 1 << 21 } else { 64 }).unwrap()
    }
    pub fn new(n: usize) -> Self {
        if n == 0 { return Big { p: std::ptr::NonNull::dangling().as_ptr(), n: 0 }; }
        let l = Self::layout(n);
        unsafe {
            let p = std::alloc::alloc(l);
            if p.is_null() { std::alloc::handle_alloc_error(l); }
            #[cfg(target_os = "linux")]
            if l.size() >= 1 << 20 {
                extern "C" { fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32; }
                madvise(p, l.size(), 14);            // MADV_HUGEPAGE
            }
            std::ptr::write_bytes(p, 0, l.size());
            Big { p: p as *mut T, n }
        }
    }
}
impl<T> Drop for Big<T> {
    fn drop(&mut self) {
        if self.n > 0 {
            let size = self.n * std::mem::size_of::<T>();
            unsafe { std::alloc::dealloc(self.p as *mut u8, std::alloc::Layout::from_size_align(size, if size >= 1 << 20 { 1 << 21 } else { 64 }).unwrap()); }
        }
    }
}
impl<T> std::ops::Deref for Big<T> { type Target = [T]; #[inline(always)] fn deref(&self) -> &[T] { unsafe { std::slice::from_raw_parts(self.p, self.n) } } }
impl<T> std::ops::DerefMut for Big<T> { #[inline(always)] fn deref_mut(&mut self) -> &mut [T] { unsafe { std::slice::from_raw_parts_mut(self.p, self.n) } } }

/// A move as one number (0 = none), and back.
#[inline(always)]
fn mv_code(m: &Mv) -> u32 { Board::idx(m.fr, m.fc) as u32 | (Board::idx(m.tr, m.tc) as u32) << 8 | (m.promo as u8 as u32) << 16 | 1 << 24 }
fn code_mv(c: u32) -> Option<Mv> {
    if c == 0 { return None; }
    let (f, t) = ((c & 255) as i32, (c >> 8 & 255) as i32);
    Some(Mv { fr: f / BOARD_SIZE, fc: f % BOARD_SIZE, tr: t / BOARD_SIZE, tc: t % BOARD_SIZE, promo: (c >> 16 & 255) as i8 })
}

// ── helpers ──────────────────────────────────────────────────────────────

/// Ask the processor to load this memory (no effect on results).
#[inline(always)]
pub(crate) fn fetch_early<T>(x: &T) {
    #[cfg(target_arch = "x86_64")]
    unsafe { std::arch::x86_64::_mm_prefetch(x as *const T as *const i8, std::arch::x86_64::_MM_HINT_T0) }
    #[cfg(target_arch = "aarch64")]
    unsafe { std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) x as *const T, options(nostack, preserves_flags, readonly)) }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = x;
}

/// Mate scores are kept in the table as distance from the stored node, not
/// from the root, so they stay right when reached by another path or when the
/// table is reused by a later search.
#[inline(always)]
fn score_to_tt(s: f32, ply: usize) -> f32 {
    if s >= MATE_THRESHOLD { s + ply as f32 } else if s <= -MATE_THRESHOLD { s - ply as f32 } else { s }
}
#[inline(always)]
fn score_from_tt(s: f32, ply: usize) -> f32 {
    if s >= MATE_THRESHOLD { s - ply as f32 } else if s <= -MATE_THRESHOLD { s + ply as f32 } else { s }
}

#[inline(always)]
fn is_capture(b: &Board, m: &Mv) -> bool {
    b.get(m.tr, m.tc).0 != EMPTY
}

/// Static Exchange Evaluation: net material gain from the capture sequence on
/// move `m`'s target square, assuming both sides recapture with their cheapest
/// piece. Positive => the capture WINS material (a hanging piece or good
/// trade); negative => it loses material (walks into a bad recapture).
///
/// This is what lets the engine tell "grab a free piece" from "grab a defended
/// pawn and lose the queen that recaptures".
fn see(b: &Board, m: &Mv, mover: i8) -> f32 {
    let (vt, _) = b.get(m.tr, m.tc);
    if vt == EMPTY { return 0.0; }   // not a capture
    let mut board = b.clone();
    see_mut(&mut board, m, mover)
}

/// 15: the exchange again, faster (bit boards, no moves are made) and with the right to stop: a side only goes on
/// taking when that is good for it. (see_mut plays every exchange to the last piece.)
pub fn see_stop(b: &Board, m: &Mv, mover: i8) -> f32 {
    if b.sq[Board::idx(m.tr, m.tc) * 2] == EMPTY { return 0.0; }
    see_at(b, m, mover)
}

/// The same for any move. For a quiet move: 0 = the piece is safe on its new square, below 0 = what it loses there.
pub fn see_at(b: &Board, m: &Mv, mover: i8) -> f32 {
    let g = geo();
    let (fs, t) = (Board::idx(m.fr, m.fc), Board::idx(m.tr, m.tc));
    let vt = b.sq[t * 2];
    // everything that could ever take on the square, both teams: knights, neighbours, and the pieces on its lines
    let ty = &b.tbb;
    let mut h = [0u64; 4];
    let f = 1 - (mover & 1) as usize;
    let mut any = 0u64;
    {
        let (s0, s1, kn, ad) = (&g.info[t].0[8], &g.info[t].0[9], &g.info[t].0[10], &g.info[t].0[11]);
        let (p0, p1, p2, p3) = (&g.info[t].0[12], &g.info[t].0[13], &g.info[t].0[12 + 2], &g.info[t].0[12 + 3]);
        for w in 0..4usize {
            let q = ty[QUEEN as usize][w];
            let pawns = ty[PAWN as usize][w] & ((p0[w] & b.occ[0][w]) | (p1[w] & b.occ[1][w]) | (p2[w] & b.occ[2][w]) | (p3[w] & b.occ[3][w]));
            h[w] = (kn[w] & ty[KNIGHT as usize][w]) | (ad[w] & ty[KING as usize][w]) | pawns | (s0[w] & (ty[ROOK as usize][w] | q)) | (s1[w] & (ty[BISHOP as usize][w] | q));
            any |= h[w] & (b.occ[f][w] | b.occ[f + 2][w]);
        }
    }
    // nobody of the other team even points at the square: the piece is simply won
    if any == 0 { return trade_value(vt); }
    let mut occ = b.all;
    occ[fs >> 6] &= !(1u64 << (fs & 63));
    h[fs >> 6] &= !(1u64 << (fs & 63));
    // who hits the square: the first piece on every line (looked up again when it leaves), knights, pawns, kings
    let mut line: [usize; 8] = [usize::MAX; 8];
    let mut knights = [0usize; 8];
    let mut nk = 0usize;
    for w in 0..4usize { let mut x = h[w] & g.info[t].0[10][w]; while x != 0 { knights[nk] = w * 64 + x.trailing_zeros() as usize; nk += 1; x &= x - 1; } }
    // can this piece take on t? A piece that shields its own king from a line may not leave it
    let free = |s: usize, occ: &[u64; 4]| -> bool {
        let o = b.sq[s * 2 + 1];
        if o < 0 || o > 3 { return false; }
        let k = b.king_pos[o as usize];
        if k < 0 || k as usize == s { return true; }
        let k = k as usize;
        let d = g.line_dir[k * NUM_SQUARES + s];
        if d == 255 || g.line_dir[k * NUM_SQUARES + t] == d { return true; }
        let d = d as usize;
        if first_on_ray(g, d, k, occ) != Some(s) { return true; }
        match first_on_ray(g, d, s, occ) {
            Some(x) => { let (p, q) = (b.sq[x * 2], b.sq[x * 2 + 1]); !(team_of(q) != team_of(o) && (p == QUEEN || p == if d < 4 { ROOK } else { BISHOP })) }
            None => true,
        }
    };
    // for each line the kind of piece at its front if it can take on t (else 100), and its team
    let mut kind = [[100i8; 8]; 2];
    macro_rules! front { ($d:expr) => {{
        let d = $d;
        if let Some(s) = first_on_ray(g, d, t, &occ) { if bb_hit(&h, s) { line[d] = s; kind[(b.sq[s * 2 + 1] & 1) as usize][d] = b.sq[s * 2]; } }
    }} }
    for d in 0..8usize { if bb_any_and(&g.info[t].0[d], &h) { front!(d); } }
    let mut gain = [0f32; 34];
    gain[0] = trade_value(vt);
    let mut on = trade_value(if m.promo != EMPTY { m.promo } else { b.sq[fs * 2] });
    let mut side = 1 - (mover & 1) as usize;            // the team that may take back
    let mut n = 0usize;
    loop {
        // the cheapest piece of `side` that hits the square
        let (mut best, mut bs, mut bd) = (100i8, usize::MAX, 8usize);
        let kd = &kind[side & 1];
        for d in 0..8usize { if kd[d] < best && free(line[d], &occ) { best = kd[d]; bs = line[d]; bd = d; } }
        if best > KNIGHT {
            for k in 0..nk { let s = knights[k]; if s != usize::MAX && (b.sq[s * 2 + 1] & 1) as usize == side && free(s, &occ) { best = KNIGHT; bs = s; bd = 8 + k; break; } }
        }
        if bs == usize::MAX { break; }
        if best == KING {
            // a king may only take when nobody of the other team hits the square any more
            let mut other = false;
            if kind[(1 - side) & 1] != [100i8; 8] { other = true; }
            for k in 0..nk { let s = knights[k]; if s != usize::MAX && (b.sq[s * 2 + 1] & 1) as usize != side { other = true; } }
            if other { break; }
        }
        n += 1;
        gain[n] = on - gain[n - 1];
        if n >= 32 { break; }
        on = trade_value(best);
        occ[bs >> 6] &= !(1u64 << (bs & 63));
        if bd < 8 { kind[side & 1][bd] = 100; front!(bd); } else { knights[bd - 8] = usize::MAX; }
        side = 1 - side;
        if best == KING { break; }
    }
    while n > 0 { gain[n - 1] = -((-gain[n - 1]).max(gain[n])); n -= 1; }
    gain[0]
}

/// see() on the board itself: plays the exchange with make_lite() and takes
/// it all back afterwards, so no copy of the board is needed.
pub fn see_mut(b: &mut Board, m: &Mv, mover: i8) -> f32 {
    if b.see2 { return see_stop(b, m, mover); }
    use std::mem::MaybeUninit;
    let (vt, _) = b.get(m.tr, m.tc);
    if vt == EMPTY { return 0.0; }   // not a capture
    let mut st: [MaybeUninit<LiteUndo>; 17] = unsafe { MaybeUninit::uninit().assume_init() };
    let tr = m.tr; let tc = m.tc;
    let gain = trade_value(vt);
    st[0].write(b.make_lite(m));
    let mut n = 1usize;
    let mut cur_team_attacker = team_of(mover);
    let mut on_square = b.get(tr, tc).0;
    let mut swing = gain;
    let mut sign = -1.0;
    for _ in 0..16 {
        match cheapest_attacker(b, tr, tc, cur_team_attacker) {
            None => break,
            Some((cm, _)) => {
                swing += sign * trade_value(on_square);
                let (_, owner2) = b.get(cm.fr, cm.fc);
                st[n].write(b.make_lite(&cm));
                n += 1;
                on_square = b.get(tr, tc).0;
                cur_team_attacker = team_of(owner2);
                sign = -sign;
            }
        }
    }
    for i in (0..n).rev() {
        b.unmake_lite(unsafe { st[i].assume_init_read() });
    }
    swing
}

#[allow(dead_code)]
fn see_old(b: &Board, m: &Mv, mover: i8) -> f32 {
    let (vt, _) = b.get(m.tr, m.tc);
    if vt == EMPTY { return 0.0; }   // not a capture

    // Simulate the exchange on the target square by repeatedly making the
    // cheapest available capture from each side, using a scratch board.
    let mut board = b.clone();
    let tr = m.tr; let tc = m.tc;

    // First capture is the move itself.
    let gain = trade_value(vt);
    let u0 = board.make(m, mover);
    let mut cur_team_attacker = team_of(mover);
    // The piece now sitting on the square (the attacker) is at risk of recapture.
    let mut on_square = board.get(tr, tc).0;

    let mut swing = gain;
    let mut sign = -1.0;   // next capture is by the OTHER side, subtracts

    // Up to a bounded number of recaptures.
    for _ in 0..16 {
        // Find the cheapest enemy piece that can capture on (tr,tc).
        let best_attacker = cheapest_attacker(&mut board, tr, tc, cur_team_attacker);
        match best_attacker {
            None => break,   // no more recaptures
            Some((cm, _)) => {
                // The piece currently on the square is captured.
                swing += sign * trade_value(on_square);
                let (_, owner2) = board.get(cm.fr, cm.fc);
                let mover2 = owner2;
                let u = board.make(&cm, mover2);
                let _ = u;   // we don't unmake -- fresh board each SEE call
                on_square = board.get(tr, tc).0;
                cur_team_attacker = team_of(mover2);
                sign = -sign;
            }
        }
    }
    let _ = u0;
    swing
}

const TN_CACHE: u32 = 16;
/// 16: what the big net knows about one ply: the board, which of the four players' sums are ready, the changes since the ply before (link: the ply before is known).
#[derive(Clone, Copy, Default)]
struct TnPly { hash: u64, from: u64, ready: u8, link: bool, n: u8, ch: [crate::tnet::Change; 6] }

/// 16: the pieces of `turn` (knight and more) that are about to be lost: a smaller enemy piece hits them, or any enemy piece does and nobody protects them.
pub fn in_danger(b: &Board, turn: i8) -> [u64; 4] {
    let (g, y) = (geo(), &b.tbb);
    let (me, f) = (turn as usize, 1 - (turn & 1) as usize);
    let mut out = [0u64; 4];
    let mut foe = [0u64; 4];
    for w in 0..4 { foe[w] = b.occ[f][w] | b.occ[f + 2][w]; }
    for w in 0..4usize {
        let mut x = b.occ[me][w] & (y[KNIGHT as usize][w] | y[BISHOP as usize][w] | y[ROOK as usize][w] | y[QUEEN as usize][w]);
        while x != 0 {
            let s = w * 64 + x.trailing_zeros() as usize;
            x &= x - 1;
            let i = &g.info[s].0;
            let t = b.sq[s * 2];
            let (mut pawn, mut near, mut diag, mut line) = (0u64, 0u64, 0u64, 0u64);
            let mut hit = [0u64; 4];                    // the enemy line pieces that point at it
            for v in 0..4usize {
                pawn |= y[PAWN as usize][v] & ((i[12 + f][v] & b.occ[f][v]) | (i[14 + f][v] & b.occ[f + 2][v]));
                near |= i[10][v] & y[KNIGHT as usize][v] & foe[v];
                let q = y[QUEEN as usize][v];
                let (a, c) = (i[9][v] & (y[BISHOP as usize][v] | q) & foe[v], i[8][v] & (y[ROOK as usize][v] | q) & foe[v]);
                diag |= a;
                line |= c;
                hit[v] = a | c;
            }
            let mut lost = pawn != 0 || (near != 0 && t >= ROOK);
            if !lost && (near | diag | line) != 0 {
                let mut any = near != 0;
                if diag | line != 0 {
                    for d in 0..8usize {
                        if !bb_any_and(&i[d], &hit) { continue; }
                        if let Some(k) = first_on_ray(g, d, s, &b.all) {
                            if bb_hit(&hit, k) { any = true; let a = b.sq[k * 2]; if (a == BISHOP && t >= ROOK) || (a == ROOK && t == QUEEN) { lost = true; break; } }
                        }
                    }
                }
                if !lost && any { lost = !b.attacked_by_set(s, if turn & 1 == 0 { 0b0101 } else { 0b1010 }); }
            }
            if lost { out[w] |= 1u64 << (s & 63); }
        }
    }
    out
}

/// After a move: does the piece now on `sq` (owned by `owner`) attack an enemy
/// piece worth more than itself? (pawn -> any piece, knight/bishop -> rook or
/// queen, rook -> queen). Pins are ignored.
fn attacks_bigger(b: &Board, sq: usize, owner: i8) -> bool { attacks_bigger_from(b, sq, owner, b.sq[sq * 2], usize::MAX) }

/// The same before the move is made: a piece of type `t` that goes from `gone` to `sq`.
pub fn attacks_bigger_from(b: &Board, sq: usize, owner: i8, t: i8, gone: usize) -> bool {
    let (g, y) = (geo(), &b.tbb);
    let f = 1 - (owner & 1) as usize;
    let mut big = [0u64; 4];             // the enemy pieces that count
    for w in 0..4 {
        let k = match t { PAWN => y[KNIGHT as usize][w] | y[BISHOP as usize][w] | y[ROOK as usize][w] | y[QUEEN as usize][w], KNIGHT | BISHOP => y[ROOK as usize][w] | y[QUEEN as usize][w], ROOK => y[QUEEN as usize][w], _ => 0 };
        big[w] = k & (b.occ[f][w] | b.occ[f + 2][w]);
    }
    match t {
        PAWN => {
            for d in 4..8usize {
                // a pawn of `owner` standing on sq attacks along d if a pawn on
                // the far square would be "hit from" the opposite direction
                if g.walk[sq].1[d] != 0 && pawn_attacks_dir(owner, d) && bb_hit(&big, g.walk[sq].0[d][0] as usize) { return true; }
            }
            false
        }
        KNIGHT => bb_any_and(&g.info[sq].0[10], &big),
        BISHOP | ROOK => {
            if !bb_any_and(&g.info[sq].0[if t == BISHOP { 9 } else { 8 }], &big) { return false; }
            let mut occ = b.all;
            if gone < NUM_SQUARES { occ[gone >> 6] &= !(1u64 << (gone & 63)); }
            let (lo, hi) = if t == BISHOP { (4usize, 8usize) } else { (0usize, 4usize) };
            for d in lo..hi {
                if !bb_any_and(&g.info[sq].0[d], &big) { continue; }
                if let Some(s) = first_on_ray(g, d, sq, &occ) { if bb_hit(&big, s) { return true; } }
            }
            false
        }
        _ => false,
    }
}

/// Does a pawn of `owner` capture in queen direction d (4..7, diagonals)?
#[inline(always)]
pub fn pawn_attacks_dir(owner: i8, d: usize) -> bool {
    let (dr, dc) = QUEEN_DIRS[d];
    match owner {
        RED => dr == -1,      // Red pawns move up (row decreases)
        YELLOW => dr == 1,
        BLUE => dc == 1,      // Blue pawns move right
        GREEN => dc == -1,
        _ => false,
    }
}

/// The cheapest LEGAL capture onto (tr,tc) by a player of the team that is not
/// `cur_team`. Looks outward from the target square (knight jumps, the first
/// piece along each of the 8 lines, pawn and king contacts) instead of
/// generating every legal move of both opponents. The choice is exactly the
/// one a scan of `legal_moves(p)` for p = 0..3 would make: lowest piece value
/// (king = 0), then lowest player number, then lowest square index; a pawn
/// capturing onto its promotion square promotes to a queen (generated first).
fn cheapest_attacker(board: &mut Board, tr: i32, tc: i32, cur_team: i8) -> Option<(Mv, f32)> {
    // 256-bit masks: every attacker of the target square of the other team,
    // grouped by value class: king (0), pawn (1), knight/bishop (3), rook (5),
    // queen (9). Inside a class by player, then square: exactly the order of
    // the (value, player, square) sort this replaces.
    let g = geo();
    let tsq = (tr * BOARD_SIZE + tc) as usize;
    let mut team = [0u64; 4];
    let mut players = 0u8;
    for p in 0..4usize {
        if team_of(p as i8) != cur_team && !board.eliminated[p] {
            players |= 1 << p;
            for w in 0..4 { team[w] |= board.occ[p][w]; }
        }
    }
    if players == 0 { return None; }
    let mut kings = [0u64; 4];
    let mut pawns = [0u64; 4];
    let mut minors = [0u64; 4];
    let mut rooks = [0u64; 4];
    let mut queens = [0u64; 4];
    {
        let t = &board.tbb;
        for w in 0..4 {
            kings[w] = g.info[tsq].0[11][w] & t[KING as usize][w] & team[w];
            minors[w] = g.info[tsq].0[10][w] & t[KNIGHT as usize][w] & team[w];
        }
        for p in 0..4usize {
            if players & (1 << p) != 0 {
                let pf = &g.info[tsq].0[12 + p];
                for w in 0..4 { pawns[w] |= pf[w] & t[PAWN as usize][w] & board.occ[p][w]; }
            }
        }
    }
    for d in 0..8usize {
        if let Some(s) = first_on_ray(g, d, tsq, &board.all) {
            if bb_hit(&team, s) {
                let ty = board.sq[s * 2];
                let bit = 1u64 << (s & 63);
                if ty == QUEEN { queens[s >> 6] |= bit; }
                else if d < 4 { if ty == ROOK { rooks[s >> 6] |= bit; } }
                else if ty == BISHOP { minors[s >> 6] |= bit; }
            }
        }
    }
    let mut in_check: [i8; 4] = [-1; 4];          // per player, computed when needed
    for class in [&kings, &pawns, &minors, &rooks, &queens] {
        if (class[0] | class[1] | class[2] | class[3]) == 0 { continue; }
        for p in 0..4usize {
            if players & (1 << p) == 0 { continue; }
            for w in 0..4 {
                let mut bits = class[w] & board.occ[p][w];
                while bits != 0 {
                    let sq = w * 64 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let pl = p as i8;
                    let (r, c) = (sq as i32 / BOARD_SIZE, sq as i32 % BOARD_SIZE);
                    let t = board.sq[sq * 2];
                    let promo = if t == PAWN && Board::is_promo_rank(pl, tr, tc) { QUEEN } else { EMPTY };
                    let cm = Mv { fr: r, fc: c, tr, tc, promo };
                    // Legal without trying it: not the king, not in check, and
                    // not on a line with its own king (only such a piece can
                    // uncover an attack; the capture lands on the target).
                    let kp = board.king_pos[p];
                    if t != KING && (kp < 0 || g.line_dir[kp as usize * NUM_SQUARES + sq] == 255) {
                        if in_check[p] < 0 { in_check[p] = board.is_in_check(pl) as i8; }
                        if in_check[p] == 0 { return Some((cm, piece_value(t))); }
                    }
                    let u = board.make_lite(&cm);
                    let ok = !board.is_in_check(pl);
                    board.unmake_lite(u);
                    if ok { return Some((cm, piece_value(t))); }
                }
            }
        }
    }
    None
}

#[inline(always)]
fn mvv_lva(b: &Board, m: &Mv) -> i32 {
    let (vt, _) = b.get(m.tr, m.tc);
    if vt == EMPTY {
        if m.promo != EMPTY { 5 } else { 0 }
    } else {
        let (at, _) = b.get(m.fr, m.fc);
        (10.0 * trade_value(vt) - trade_value(at)) as i32 + 1000
    }
}

pub fn position_result(b: &Board, halfmoves: i32, max_halfmoves: i32) -> i32 {
    // Teams rules: the FIRST king captured ends the game; that king's team loses.
    let ry_lost = b.eliminated[RED as usize] || b.eliminated[YELLOW as usize];
    let bg_lost = b.eliminated[BLUE as usize] || b.eliminated[GREEN as usize];
    if ry_lost && bg_lost { return DRAW; }
    if ry_lost { return BG_WIN; }
    if bg_lost { return RY_WIN; }
    if halfmoves >= max_halfmoves { return DRAW; }
    ONGOING
}

/// Chess.com Teams rules: a player without a legal move when its turn comes
/// is checkmated if in check (its team loses at once) and stalemated if not
/// (a draw). Nobody "passes". Scored with mate distance, like a taken king.
#[inline]
pub fn no_move_score(b: &Board, turn: i8, ply: usize) -> f32 {
    if b.is_in_check(turn) {
        let p = ply as f32;
        if team_of(turn) == TEAM_RY { -(MATE - p) } else { MATE - p }
    } else {
        0.0
    }
}

/// The game result with checkmate and stalemate (Chess.com Teams rules):
/// a king was taken, or `turn` is to move without a legal move.
pub fn full_result(b: &mut Board, turn: i8, halfmoves: i32, max_halfmoves: i32) -> i32 {
    let r = position_result(b, halfmoves, i32::MAX);
    if r != ONGOING { return r; }
    if b.legal_moves(turn).is_empty() {
        if b.is_in_check(turn) {
            return if team_of(turn) == TEAM_RY { BG_WIN } else { RY_WIN };
        }
        return DRAW;
    }
    if halfmoves >= max_halfmoves { return DRAW; }
    ONGOING
}

#[inline(always)]
pub fn next_turn(b: &Board, turn: i8) -> i8 {
    let mut t = turn;
    for _ in 0..4 {
        t = (t + 1) % 4;
        if !b.eliminated[t as usize] { break; }
    }
    t
}

/// The partner of `turn` has its king attacked by the player who moves right
/// after `turn`. That player would capture it before the partner gets a move,
/// so `turn` has to deal with it NOW (block, capture, or lose).
/// A score as pawns on the straight scale, and back (straight: 1.25 a pawn; squeezed: 10 * tanh(pawns / 8)).
#[inline] pub fn pawns(v: f32, lin: bool) -> f32 { if lin { v / 1.25 } else { 8.0 * (v / 10.0).clamp(-0.9995, 0.9995).atanh() } }
#[inline] pub fn unpawns(e: f32, lin: bool) -> f32 { if lin { e * 1.25 } else { 10.0 * (e / 8.0).tanh() } }

pub fn partner_threatened(b: &Board, turn: i8) -> bool {
    let partner = (turn + 2) % 4;
    if b.eliminated[partner as usize] { return false; }
    let nt = next_turn(b, turn);
    team_of(nt) != team_of(turn) && b.king_attacked_by(partner, nt)
}

/// The player who could take the king of `nt`'s partner before that partner moves (what partner_threatened(b, nt)
/// looks at), or -1.
#[inline]
pub fn second_attacker(b: &Board, nt: i8, on: bool) -> i8 {
    if !on || b.eliminated[((nt + 2) % 4) as usize] { return -1; }
    let n2 = next_turn(b, nt);
    if team_of(n2) != team_of(nt) { n2 } else { -1 }
}

/// 15, test: for every legal move that can be judged without playing it, compare with playing it: (tested, wrong, positions judged).
pub fn check_parity(b: &mut Board, turn: i8) -> (u32, u32, u32) {
    let nt0 = next_turn(b, turn);
    let c = b.check_squares(turn, nt0, second_attacker(b, nt0, true));
    if !c.ok { return (0, 0, 0); }
    let (mut n, mut bad) = (0, 0);
    for m in b.legal_moves(turn).iter() {
        if m.promo != EMPTY || b.get(m.tr, m.tc).0 == KING || b.moves_two(m) { continue; }
        let quick = b.gives_check(&c, m);
        let u = b.make(m, turn);
        let nt = next_turn(b, turn);
        let slow = b.is_in_check(nt) || partner_threatened(b, nt);
        b.unmake(u);
        n += 1;
        if quick != slow { bad += 1; }
    }
    (n, bad, 1)
}

/// `turn` cannot simply "pass": its own king is attacked, or its partner's
/// king hangs to the next player. Standing pat in quiescence is wrong here.
#[inline]
/// 12.8 mating nets: squares the king of player `p` could step to that are
/// neither held by its own team nor attacked by the other team (0..8).
fn king_safe_squares(b: &Board, p: i8) -> u32 {
    let kp = b.king_pos[p as usize];
    if kp < 0 { return 8; }
    let (kr, kc) = (kp / BOARD_SIZE, kp % BOARD_SIZE);
    let team = team_of(p);
    let mut att: u8 = 0;
    for q in 0..4i8 {
        if team_of(q) != team && !b.eliminated[q as usize] { att |= 1 << q; }
    }
    let mut n = 0;
    for dr in -1..=1 {
        for dc in -1..=1 {
            if dr == 0 && dc == 0 { continue; }
            let (r, c) = (kr + dr, kc + dc);
            if !in_bounds(r, c) { continue; }
            let (t, o) = b.get(r, c);
            if t != EMPTY && o >= 0 && o < 4 && team_of(o) == team { continue; }   // its own piece
            if b.attacked_by_set((r * BOARD_SIZE + c) as usize, att) { continue; }
            n += 1;
        }
    }
    n
}

fn must_respond(b: &Board, turn: i8) -> bool {
    b.is_in_check(turn) || partner_threatened(b, turn)
}

// ── searcher ─────────────────────────────────────────────────────────────

/// For tests on a computer with few cores: many heads take turns, one after the other, `every` boards each, as if every head had a core of its own (HALO 7)
pub struct Baton { turn: std::sync::atomic::AtomicUsize, over: AtomicBool, alive: Vec<AtomicBool>, who: std::sync::Mutex<Vec<Option<std::thread::Thread>>>, pub every: u64 }
impl Baton {
    fn new(n: usize, every: u64) -> Baton { Baton { turn: std::sync::atomic::AtomicUsize::new(0), over: AtomicBool::new(false), alive: (0..n).map(|_| AtomicBool::new(true)).collect(), who: std::sync::Mutex::new(vec![None; n]), every } }
    fn wait(&self, id: usize) { while self.turn.load(Ordering::Acquire) != id && !self.over.load(Ordering::Relaxed) { std::thread::park_timeout(Duration::from_micros(500)); } }
    fn give(&self, id: usize) { let n = self.alive.len(); let mut k = (id + 1) % n; while k != id && !self.alive[k].load(Ordering::Relaxed) { k = (k + 1) % n; } self.turn.store(k, Ordering::Release); if k != id { if let Some(t) = &self.who.lock().unwrap()[k] { t.unpark(); } } }
    fn enter(&self, id: usize) { self.who.lock().unwrap()[id] = Some(std::thread::current()); self.wait(id); }
    #[cold] fn pass(&self, id: usize) { if !self.over.load(Ordering::Relaxed) { self.give(id); self.wait(id); } }
    fn leave(&self, id: usize) { self.alive[id].store(false, Ordering::Relaxed); if self.turn.load(Ordering::Acquire) == id { self.give(id); } }
    fn end(&self) { self.over.store(true, Ordering::Relaxed); for t in self.who.lock().unwrap().iter().flatten() { t.unpark(); } }
}

pub struct Searcher {
    pub eval: Evaluator,
    pub nodes: u64,
    pub fast_features: bool,
    pub max_halfmoves: i32,
    pub quiesce_depth: i32,
    pub use_tt: bool,
    pub use_null_move: bool,
    pub use_lmr: bool,
    pub threads: usize,
    pub tt_bits: u32,
    pub mate_plies: i32,   // forced-mate search horizon (plies)
    pub qs_threats: bool,  // quiescence knows about 4-player king threats
    pub root_presort: bool, // order root moves by an unrounded shallow search
    pub qs_checks: i32,     // quiescence plies that also follow quiet checks
    pub use_pvs: bool,      // principal-variation search (null windows)
    pub lazy_smp: bool,     // threads share one table (else: split root moves)
    pub pruning: i32,       // 0 = old, 1 = log LMR + late-move & futility pruning near leaves
    /// Reverse futility pruning: at depth <= 3, a node whose static eval is
    /// already `margin * depth` past the bound for the side to move is cut.
    pub rfp_margin: f32,    // 0 = off
    /// 18, bold: the rule above up to so many plies from the end; a remembered look that is up to tt_less plies too shallow is believed when it beats the bound by tt_m for every missing ply. bold_n: how often (clearly won, memory)
    pub rfp_depth: i32,
    pub tt_less: i32,
    pub tt_m: f32,
    pub bold_n: [u64; 3],
    /// the lock: no bold cut while enemies aim at more than so many squares next to a king of the side that is thought to be winning (99: no lock). bold_n[2]: how often it held
    pub bold_heat: i32,
    /// the thermometer: no bold cut when the move is worth less than bold_t[0] or more than bold_t[1] pawns
    pub bold_t: [f32; 2],
    /// Internal iterative reduction: no table move at depth >= 4 -> one ply less.
    pub iir: bool,
    pub sac_margin: f32,    // a move that loses material must beat the best safe move by this (0 = off)
    /// CCT check (9.4): before a sacrifice is played, search it again deeper with
    /// checks, captures and threats followed further for both sides.
    /// Beam (9.5 test): below the root only the best `beam_k` quiet moves are
    /// searched (checks, captures, threats always); strict: any move past k.
    /// Move proposer (11): moves a network proposed for the root, searched
    /// first, and `root_prop_plies` deeper (0 = order only).
    pub root_props: Vec<Mv>,
    pub root_prop_plies: i32,
    pub root_prop_only: bool,          // search ONLY the proposed root moves
    /// 12.6 test: the move proposer's pick for positions inside the tree
    /// (key = board hash ^ side-to-move key); ordered right after the TT move
    pub hints: std::collections::HashMap<u64, Mv>,
    /// 12.6 test (threat alarm): root moves searched this many plies deeper
    pub root_ext: Vec<(Mv, i32)>,
    /// 18: the complex ABD: what each move at the top gets on top of its search score (the mover's view, score units): how much more often such moves ended in a won game.
    pub root_bonus: Vec<(Mv, f32)>,
    /// 18: moving grid. Scores are rounded (many equal scores = many cut-offs), so moves that are really a little better or worse look equal.
    /// Every deeper look shifts the grid a bit: an order can only come out right or equal, never wrong, so the better move steps out sooner or later.
    pub moving_grid: u8,
    /// 18, the complex engine: (net, k, clip). The feeling of every move at the top, k x (feeling - the middle one), at most clip pawns, is added to its score (root_bonus).
    pub feel: Option<(std::sync::Arc<crate::adv::AdvNet>, f32, f32)>,
    /// How loud the feeling is: K = k0 + k1 x swing, at most kmax. swing = how far our team's winning chance moved since our last search
    /// (calm game: the search knows better; turning point: the feeling knows more; measured on 110,000 moves).
    pub feel_sw: Option<(f32, f32, f32)>,
    /// feelings before K; the last search of our team (board, player, winning chance); that chance, if it belongs to this game; the last K
    feel_base: Vec<(Mv, f32)>,
    feel_prev: Option<(Vec<i8>, i8, f32)>,
    feel_was: Option<f32>,
    pub feel_k: f32,
    /// K by the depth of the look: up to 7, 8-9, 10 and more (a feeling helps only while its teacher looked deeper than the engine: worth 0.97, 0.39, 0.19 on 240,000 unseen moves)
    pub feel_dep: Option<[f32; 3]>,
    /// 18, the complex idea inside the search: from this depth on (0 = off) every move brings its feeling along as a small reward, K x feeling:
    /// value of a line = score at its end + our feelings on the way - theirs. (node: best over m of reward(m) + value after m; so the table stays right)
    pub feel_in: i32,
    pub feel_in_k: f32,
    pub feel_in_n: u64,
    /// 18, ABCD's second voice: what each move brings by Enigma's rules 5-10 plies later (pawns, set from outside before the search), and its K by the depth of the look (0.3, 0.11, 0: a deep search has seen that board already)
    pub feel2: Vec<(Mv, f32)>,
    pub feel2_dep: [f32; 3],
    pub beam_k: usize,
    pub beam_strict: bool,
    pub cct_check: bool,
    pub cct_share: f32,     // share of the move's time the CCT check may use
    /// The GUI's deadline for this move: no part of the search (main search,
    /// sacrifice and CCT re-searches) runs past it. None = no such deadline.
    pub abs_deadline: Option<Instant>,
    /// 12.5: no pruning of quiet moves while every move so far loses to a mate
    pub mate_guard: bool,
    pub last_cct: Option<(Mv, f32, f32, i32)>,   // (sacrifice, score before, after, depth)
    /// Time management: the move's time budget is a TARGET; the search stops
    /// early when its choice is stable and thinks longer (up to TM_HARD x the
    /// target, never past tm_max seconds) when the best move keeps changing.
    pub tm_on: bool,
    pub tm_max: f64,
    tm_target: f64,
    tm_start: Option<Instant>,
    tm_hard_end: Option<Instant>,
    /// 12.7 deeper search on alarms: when the search is unsure (its best move just
    /// changed, its score dropped, or the network alarm flags the move) it may
    /// think past the normal cap, up to this many seconds (0 = off).
    pub tm_alarm_cap: f64,
    tm_alarm_end: Option<Instant>,
    pub last_tm_alarm: bool,
    /// 12.8 mating nets: a check against a king with at most one safe square
    /// is searched one more ply (two in all) - the net may be closing.
    pub net_ext: bool,
    /// 12.8: the NNUE-style diffuser in the search: from `pol_depth` plies up it orders the moves (and
    /// from `pol_facts` plies up it also uses the facts about each move); `pol_mode` 1 = every move after
    /// the table move, 2 = only the quiet ones; likely moves are reduced less, unlikely ones more (pol_red).
    pub policy: Option<Arc<crate::policy::PolicyNet>>,
    /// 16: threats and mobility, added to the quick score (thr.rs)
    pub thr: Option<Arc<crate::thr::ThrNet>>,
    /// 16: the big net (tnet.rs) and how much of everything goes into the quick score: table + small net, threats, big net (its pawns as score units)
    pub tn: Option<Arc<crate::tnet::TetNet>>,
    pub tn_mix: [f32; 3],
    /// 17: (test) where the boards go: [depth * 6 + kind of move] -> (moves, boards below them, plies less, plies more), in null-window nodes. Kinds: first move, quiet, good capture, bad capture, check, new piece.
    pub prof: Vec<[u64; 4]>,
    /// (test: count the sums anew every time and compare: asked, wrong, counted anew)
    pub tn_check: bool,
    pub tn_stat: [u64; 3],
    tp: Vec<TnPly>,
    tacc: Vec<[crate::tnet::Acc; 4]>,
    tcache: Vec<u64>,                // the big net's last answers: position (48 bits) and score (16 bits)
    pub tn_small: bool,              // the small net still counts too
    /// 16: the full score of a ply and its table part, with the position they belong to: a guess for the next ply (its score plus what the table says the move changed)
    tn_full: Vec<(u64, f32, f32)>,
    pub tn_hist: [[u64; 64]; 3],     // (test: how far off are the guesses? from the ply before, from two plies before, from the table alone; steps of a quarter)
    /// 16: the big net is not asked where the guess is at least this far outside the window (0 = always ask)
    pub tn_lazy: f32,
    /// 18: the big net is asked from all four chairs ("and if it were his turn?"): shares of the mover, the next one, the partner, the last one, and a constant; only where the score is within chair_lazy of the window
    pub chairs: bool,
    pub chair_w: [f32; 5],
    pub chair_lazy: f32,
    pub chair_stat: [u64; 2],
    /// 18: the field (thr.rs Field), only where the score is within field_lazy of the window
    pub field: Option<Arc<crate::thr::Field>>,
    pub field_lazy: f32,
    /// 18: HALO, the judge without any net (thr.rs Halo), and how many units of the engine one of its pawns is
    pub halo: Option<Arc<crate::thr::Halo>>,
    /// 18: HALO 1 (halo.rs), 8 dimensions and a micro step; goes before the small one
    pub halo8: Option<Arc<crate::halo::Halo8>>,
    pub hx: Option<Box<crate::halo_inc::HaloInc>>,
    /// HALO 2 (halo2.rs) goes before the others
    pub h2o: Option<Arc<crate::halo2::Halo2>>,
    pub h2x: Option<Box<crate::halo2::Halo2Inc>>,
    /// the lean law (lean.rs): goes before h2x
    pub ln: Option<Arc<crate::lean::Lean>>,
    pub lx: Option<Box<crate::lean::LeanInc>>,
    /// HALO 6: the new walk through the boards (four.rs); None: the old one
    pub four: Option<Box<four::Four>>,
    /// the hunter (mate.rs)
    pub hunter: crate::mate::Hunter,
    /// ... and the experience of the other cores, kept between the moves
    pub twins: Vec<Box<four::Four>>,
    /// tests: heads take turns (0: off, they run at the same time); the baton of this search and my number
    pub lockstep: u64, baton: Option<Arc<Baton>>, head: usize,
    /// parallel universes: helper i walks with its own knobs crew[i % len] on top of the common ones; all share one memory
    pub crew: Vec<Vec<(String, f32)>>,
    /// the helpers stay awake between the moves (HALO 7; before, they were built anew for every move): as long as law, memory and number are the same
    mates: Vec<Searcher>, mates_key: (usize, usize, usize),
    /// 18, HALO 2: no look when the board before says that the score is outside the window by more than halo_skip (score units, 0: always look); halo_bias: how much better the player to move usually stands than the board before says, by what was taken (0 nothing, 1-5 pawn..queen, 6 a pass)
    pub halo_skip: f32,
    pub halo_bias: [f32; 8],
    pub skips: u64,
    pub halo_k: f32,
    /// 18: HALO as the second judge beside the net: his share, and how near to the window the net's score must be for him to be asked (0: always)
    pub halo_mix: f32,
    pub halo_lazy: f32,
    pub halo_stat: [u64; 2],
    pub field_stat: [u64; 2],
    /// 18, continuity: how much did the score jump in the last plies (the biggest of three jumps)? Calm: cut more, wild (a cliff may be near): cut less.
    /// [share of the margin, of the number of quiet moves, plies of depth; the usual jump in score units (0: off)]
    pub cliff: [f32; 4],
    /// 16: threats, the fast way: points per fact of thr::line_facts, and a constant (all 0 = off); not looked at where the rest of the score is this far outside the window
    pub tl: [f32; crate::thr::NL + 1],
    pub tl_on: bool,
    pub tl_lazy: f32,
    /// 1 = all threats; 2 = only what the opponents threaten, and only where the score would be good enough for the player to move (is it safe to believe it?)
    pub tl_mode: u8,
    /// (for training) every n-th position the big net is asked about is written down: its inputs (64 numbers) and our table score
    pub tn_rec: u32,
    pub tn_recn: u32,
    pub tn_book: Vec<u16>,
    pub tn_books: Vec<f32>,
    pub pol_depth: i32,
    pub pol_facts: i32,
    pub pol_mode: u8,
    pub pol_red: f32,
    pub pol_calls: [u64; 2],
    /// Tests: stop after this many nodes (0 = off); a policy call counts as pol_cost nodes.
    pub node_limit: u64,
    pub pol_cost: [u64; 2],
    /// 15: prune more, like Titan: at EVERY depth only the first lmp_base + depth^2 / lmp_div quiet moves
    /// are searched (a full-window node keeps lmp_pv + depth^2). lmp_div 0 = off (only depths 1-3, as before).
    pub lmp_base: f32,
    pub lmp_div: f32,
    pub lmp_pv: f32,
    /// 15 (your idea): 0 = prune more always, 1 = only while we are winning (the score of the last depth, seen from
    /// the side to move at the root, is at least lmp_thr), 2 = only while we are losing (below lmp_thr).
    pub lmp_when: u8,
    /// 15: scores of positions seen a moment ago (empty = off); quiescence skips captures that win less than what is
    /// missing minus `delta` pawns (0 = off); quiet promotions in quiescence.
    pub eval_cache: Vec<(u64, f32)>,
    pub ecache_hits: u64,
    /// skip the slow terms when the quick score is this far outside the window (0 = never skip), and how often that happened
    pub lazy_margin: f32,
    /// 15: count exchanges with the right to stop (see_stop)
    pub see2: bool,
    /// 15: inside the search, moves whose share by the diffuser is below pol_skip are skipped (0 = off); the first pol_keep moves never
    pub pol_skip: f32,
    pub pol_skip_ln: f32,
    /// 15: the light net of adv.rs and how the search uses it (set_adv)
    pub adv: Option<std::sync::Arc<crate::adv::AdvNet>>,
    pub adv_depth: i32,
    pub adv_order: u8,
    pub adv_cut: [f32; 2],
    pub adv_red: [f32; 3],
    pub adv_calls: u64,
    /// 15: the shortcut. s = the standing score, n = the net's number of a move (what it brings), in the mover's view and in pawns:
    /// a move is skipped when s + n + (fut0 + fut1 * (depth - 1)) can't reach the bound; the node ends at once when s + best n - (stop0 + stop1 * (depth - 1))
    /// already beats it, or when s + best n + (low0 + low1 * (depth - 1)) can't reach it. Only up to adv_max plies from the leaves; the net is not asked above adv_top.
    pub adv_max: i32,
    pub adv_top: i32,
    pub adv_fut: [f32; 2],
    pub adv_stop: [f32; 2],
    pub adv_low: [f32; 2],
    /// the late look: the net is only asked when the first move did not end the node. It then orders the other moves: number of the net - mix * ln(1 + place in the usual order).
    /// What the first move really brought shows how wrong the net is here: rho of that error is taken off all numbers.
    pub adv_late: bool,
    /// 1: the net's number is a yes/no answer (log-odds that the move is good enough), learned from this search itself (label_node)
    pub adv_yes: bool,
    /// ABD decides the depth: for every depth (2, 3, ...; the last one also for all above) and every range of the net's answer (edges between them) a plan:
    /// (-1, _) = skip the move, (a, b) = first a plies less, if good b plies less, if good the full search (0 = leave this step out)
    pub adv_edges: Vec<f32>,
    pub adv_plans: Vec<(i8, i8)>,
    /// at the end of the lines, how far behind (score minus what is needed, after winning its exchange) a move may be to be worth its boards: quiet checks, captures, captures with check; by ply. Measured with q_stat.
    pub q_lim: [[f32; 8]; 3],
    /// the same for the last plies of the main search (measured with m_stat): [depth 1..3][quiet, capture, check][place in the list], replaces the rules "after so many quiet moves" and "too far behind" there
    pub m_lim: Option<[[[f32; 6]; 3]; 3]>,
    /// counting what every move at the end of the lines was good for: [kind * 8 + ply][how far behind after winning its exchange, half pawns] -> (tried, good enough, boards)
    pub q_rec: bool,
    pub q_stat: Vec<[u64; 3]>,
    /// the same for the moves of the last plies of the main search: [depth 1..3][quiet, capture, check][place in the list: 2nd, 3rd, 4-5, 6-9, 10-17, later][how far behind before the move, half pawns]
    pub m_stat: Vec<[u64; 3]>,
    /// recording for that: one of rec_rate nodes at depth 2, twice as often every ply higher; rows of LF facts, and (node, depth, good enough?, score against what was needed)
    pub rec_rate: u32,
    pub rec_cap: usize,
    pub rec_x: Vec<f32>,
    pub rec_y: Vec<(u32, u8, u8, f32)>,
    /// boards that every search of the move took: full depth, one ply less, ... five plies less (0 = not possible); bit r of the answer above: the search with r plies less said "good enough"
    pub rec_c: Vec<[u32; 6]>,
    rec_busy: bool,
    rec_rng: u64,
    rec_node: u32,
    pub adv_rho: f32,
    pub adv_mix: f32,
    /// for every ply: (position, must the side to move answer an attack on its own or its partner's king?), written by the move that led there
    known: Vec<(u64, bool)>,
    /// 16: the quiet moves are only looked at when the captures, the killers and the table's move did not end the node; and those that no rule lets
    /// through anyway are taken out in one go instead of one by one. 0 = off, 1 = with the experience as it was at the start of the node (the same
    /// search as with 0, for testing), 2 = with the experience of that moment (less work: most nodes never ask)
    pub staged: u8,
    qk_buf: Vec<Vec<u64>>,
    ord_q: Vec<Mv>,
    /// how often: ended high, ended low, moves skipped
    pub adv_stat: [u64; 3],
    /// what one look counts as when the search is limited by positions
    pub adv_cost: u64,
    adv_fx: Vec<[f32; crate::adv::LF]>,
    adv_sc: Vec<f32>,
    pub pol_keep: usize,
    pub pol_skipped: u64,
    /// 15: per ply: (position, table sum, traded material), kept up to date move by move
    ps: Vec<(u64, i32, i32)>,
    sums: bool,
    /// 15: per ply a number for what stands around each king (valid together with ps), and what the two king terms were for it
    zk: Vec<[u64; 4]>,
    kc: Vec<(u64, f32, f32)>,
    kings: bool,
    plain: bool,
    pub kc_stat: [u64; 2],
    ord_keys: Vec<u64>,
    mv_buf: Vec<Vec<Mv>>,
    qs_buf: Vec<Vec<Mv>>,
    tr_buf: Vec<Vec<Mv>>,
    sc_buf: Vec<(Mv, f32)>,
    /// 16: the engine corrects its quick score while it thinks. What a search finds is compared with the quick score of the position, and the
    /// difference is remembered for what the position looks like: what stands around each king (4 numbers), each player's pawns (4), each player's
    /// pieces (4). cor_on: which groups are used (1, 2, 4); cor_lr: how fast it learns; cor_w: how much of it counts, by group.
    pub cor_on: u32,
    pub cor_lr: f32,
    pub cor_max: f32,
    pub cor_w: [f32; 4],
    cor_mask: [usize; 4],
    cor: Vec<i16>,
    pk: Vec<[u64; 8]>,
    pub cor_stat: [f64; 4],
    ord_old: Vec<Mv>,
    /// 15, slim quiet search: at most qs_max captures per position (0 = all, as before), qs_quiet quiet answers to a check, results remembered (qs_tt).
    pub qs_max: usize,
    /// 15: numbers that were fixed before: quiet moves are skipped at depth <= fut_depth when fut_margin * depth cannot reach the bound; late quiet moves lose ln(depth) * ln(move) / lmr_div + lmr_off plies.
    pub fut_margin: f32,
    pub fut_depth: i32,
    pub lmr_div: f32,
    pub lmr_off: f32,
    /// 18: reductions that grow with depth, for long games: beyond depth `deep_from` a late quiet move loses deep_q more plies per ply of depth, a late capture that
    /// loses material deep_b, any other late capture or check deep_g. (0 = off; nothing changes in fast games, which never get that deep.)
    pub deep_from: i32,
    pub deep_q: f32,
    pub deep_b: f32,
    pub deep_g: f32,
    pub qs_quiet: usize,
    pub qs_tt: bool,
    pub qtt_hits: u64,
    pub lazy_all: u64,
    pub lazy_skipped: u64,
    pub delta: f32,
    pub qs_promo: bool,
    /// 15, tree shape (set_tree). nm_eval: null move only in null-window nodes where the score is at least beta - this (999 = always, as before);
    /// ext_max: at most this many extra plies in one line (0 = no limit); ext_first: checks get a ply more only among the first moves (0 = all);
    /// lmr_from: reduce from this move on, at depth >= lmr_depth; cap_fut: skip captures that cannot reach the bound (pawns, 0 = off).
    pub nm_eval: f32,
    pub ext_max: i32,
    pub ext_first: usize,
    pub lmr_from: usize,
    pub lmr_depth: i32,
    pub cap_fut: f32,
    pub ext_used: Vec<i32>,
    /// red_mode 1: reductions that grow with depth for every later move, captures and checks too (the shape used by tonyjh/4pchess, MIT license):
    /// 1 + (depth-5)/3 + move/30, quiet moves 1 + depth/8 more, one less for checks, full-window nodes, winning captures and when our score is rising, one more when it is falling.
    pub red_mode: u8,
    /// 15, hist2: what worked before, kept apart by piece and by the last moves (1, 2, 3, 4 and 6 plies back); moves that were tried and failed lose points.
    /// (the idea and the sizes of the steps: tonyjh/4pchess, MIT license)
    pub hist2: bool,
    h2: Big<i32>,           // [piece][from][to]
    caph: Big<i32>,         // [piece][captured][to]
    ch: Big<i16>,           // [earlier piece, to][piece, to]
    cur_pc: Vec<u16>,       // the move that led to each ply: piece * 196 + to (NO_PC = none)
    pub evals: Vec<f32>,
    pub lmp_thr: f32,
    lmp_on: bool,
    /// 15: captures that lose material, and late captures, are searched this many plies shallower (0 = off).
    pub cap_red: i32,
    deadline: Option<Instant>,
    mate_deadline: Option<Instant>,
    mate_timed_out: bool,
    tt: Arc<Tt>,
    stop: Option<Arc<AtomicBool>>,
    killers: Vec<[Option<Mv>; 2]>,
    history: Vec<i32>,
    clock_tick: std::cell::Cell<u32>,
    expired_for: std::cell::Cell<Option<Instant>>,
    /// Don't store results of a search cut short by the clock or a stop
    /// (they are partial and would mislead later searches through the table).
    pub tt_guard: bool,
    /// Set from another thread to stop the current search (pondering).
    pub ext_stop: Arc<AtomicBool>,
    /// Extra extensions: bit 1 = a node with only one legal move, bit 2 = a
    /// recapture on the square the previous move captured on.
    pub ext_mode: u8,
    /// Lazy SMP: play a helper thread's result when it finished a deeper
    /// iteration than the main thread.
    pub smp_vote: bool,
    /// Time management also looks at the position: more time when the side
    /// to move must respond or has a piece hanging, less when it is decided.
    pub tm_sharp: bool,
    prev_cap: Vec<i16>,
    /// Table key salt while trades are avoided: the evaluation then depends on
    /// the root side and root material, so those searches keep their own entries.
    tt_salt: u64,
    /// Monte Carlo tree search settings (on = best_move uses MCTS).
    pub mcts: mcts::MctsCfg,
    /// NNUE accumulators per ply (all four seat views) and the board hash each
    /// belongs to; updated move by move instead of recomputed.
    nnue_acc: Vec<Acc4>,
    nnue_key: Vec<u64>,
    /// 16: the last move of every ply (board after it, piece that arrived, what it changed): the net's sums are only brought up to date when they are asked for
    pend: Vec<(u64, i8, Undo)>,
    /// 16: the net is not asked at the end of a line when the rest of the score is at least this far outside the window (score units, 0 = off)
    pub lazy_nn: f32,
    /// 16: quiet moves by experience (measured: of the reduced quiet moves 1.5% turn out good; with a history above 0 it is 4-8%, else 0.3-0.5%; 5% when the
    /// score got better since the team's last turn, 0.3% when it got worse). hr = [history from which a move gets a ply more, place from which one without
    /// history gets a ply less, trend below which it gets a ply less, trend above which it gets a ply more, depth up to which moves without history are
    /// skipped, place from which they are]; hr_on: which of them are used (1 history, 2 trend, 4 skipping)
    pub hr_on: u8,
    pub hr: [f32; 6],
    /// 16: a pass is searched null_base + depth / null_div plies less deep; from which depth on a position without a remembered move is searched one ply less deep
    pub null_base: i32,
    pub null_div: i32,
    pub iir_min: i32,
    /// 16: how much one search result counts in the experience tables (learn2)
    pub hist_mode: u8,
    /// 16: the tried moves that were not good enough also lose points in the tables about the moves before
    pub hist_mal: bool,
    /// HALO 5, least action: the law looks at the board after a late quiet move. [weight, unit (score), most plies back, most plies less]: far below what is needed = unnatural = less depth, above it = more depth. Nothing is left out because of it
    pub la: [f32; 4],
    pub la_n: [u64; 3],
    /// HALO 5, least work: any good answer ends a node, so the cheapest one should come first. What a move costs (boards) against the others tried at the same node changes what it gains or loses in the tables: factor (mean cost / its cost)^lw for the one that ended the node, (its cost / mean cost)^lw for those that failed, at most `lw_max` times more or less
    pub lw: f32,
    pub lw_max: f32,
    tn_buf: Vec<Vec<u32>>,
    /// 16: quiet moves that lose the piece they move (see_at): skipped up to this depth (0 = off) when they lose at least qsee_m pawns per ply of depth; else no threat and reduced by qsee_r more
    pub qsee: i32,
    pub qsee_m: f32,
    pub qsee_r: i32,
    /// 16: quiet moves of a piece in danger come first: this many points per pawn of its value (0 = off)
    pub esc: f32,
    /// 16: where a cut is expected: late quiet moves this much less deep, and without a remembered move the whole node this much less deep
    pub cn_red: i32,
    pub cn_iir: i32,
    cut: Vec<bool>,
    /// 16: a node that skipped moves must not claim more than it knows: its score is at least what the skipped moves could still bring.
    /// 1 = the moves skipped because the score is too low (quick score + margin), 2 = the moves skipped by counting (up to the bound), 3 = both
    pub floor: u8,
    /// 16, fine tuning of the rules (all 0 = off). `up` = is our quick score better than at our team's last turn (-1..1).
    /// lmp_imp: that much more (less) quiet moves when it is; lmr_imp, lmr_pv, lmr_cut, lmr_hist: plies less when it is, less in a full-window node, more where a cut is expected, less (more) with good (no) experience;
    /// nm_ev: free turn: plies less deep per score unit above the bound (at most 3)
    pub lmp_imp: f32,
    pub lmr_imp: f32,
    pub lmr_pv: f32,
    pub lmr_cut: f32,
    pub lmr_hist: f32,
    pub nm_ev: f32,
    /// 16: how fast the weight of a result grows with its depth (hist_mode 3)
    pub hist_base: f32,
    /// 16: the remembered score is the better quick score where it says more
    pub tt_eval: bool,
    /// incremental NNUE accumulators (false = recompute at every evaluation)
    pub nnue_inc: bool,
    /// Singular extensions (Deep Blue): when the table move is better than
    /// every other move by se_margin in a shallower search, it is searched one
    /// ply deeper. se_depth = 0: off; else the smallest depth where it is tried.
    pub se_depth: i32,
    pub se_margin: f32,
    /// the move left out while testing whether the table move is singular
    excluded: Vec<Option<Mv>>,
    /// deepest ply reached in the last search (selective depth)
    pub seldepth: usize,
    /// Move ordering extras (bits): 1 counter-move (the reply that refuted the
    /// opponent's last move before), 2 losing captures after the quiet moves,
    /// 4 follow-up history (quiet moves that worked after that opponent move).
    pub ord_mode: u8,
    counter: Big<u32>,
    followup: Vec<i32>,
    /// the move that led to each ply
    cur_move: Vec<Option<Mv>>,
    /// Razoring (pawns per ply, 0 = off): near the leaves, a position far below
    /// the bound is checked with quiescence only.
    pub razor_margin: f32,
    /// ProbCut (pawns, 0 = off): from depth 5, a good capture that beats the
    /// bound by this margin in a 4-ply-shallower search cuts the node.
    pub probcut_margin: f32,
    /// MTD(f) at the root instead of aspiration windows + PVS.
    pub mtdf: bool,
    /// Helper threads skip depths in staggered blocks (spread over depths).
    pub smp_skip: bool,
    /// FCM-AB: a static fuzzy cognitive map orders, extends, reduces and prunes
    /// moves (search/fcm.rs); off by default
    pub fcm: fcm::Fcm,
    /// Reduction polynomial: late quiet moves are reduced by
    ///   floor(base(depth, move number) + sum_k w_k * term_k)
    /// (terms: LMR_TERM_NAMES). All weights 0 = the plain reductions.
    pub lmr_poly: [f32; LMR_TERMS],
    pub lmr_poly_on: bool,
}

pub const LMR_TERMS: usize = 13;
pub const LMR_TERM_NAMES: [&str; LMR_TERMS] = ["hist", "escape", "landing", "defended", "threat", "fork",
    "near_king", "piece", "killer", "pv", "danger", "bias", "sharp"];

/// winning chance for a score in search units (1.25 = one pawn), the mover's view (fitted on test games: 0.3 per pawn)
fn chance(s: f32) -> f32 { 1.0 / (1.0 + (-0.24 * s).exp()) }

impl Searcher {
    pub fn new(eval: Evaluator) -> Self {
        Searcher::with_tt_bits(eval, 22)     // 4M entries
    }

    pub fn with_tt_bits(eval: Evaluator, bits: u32) -> Self {
        Searcher {
            eval,
            nodes: 0,
            fast_features: true,
            max_halfmoves: 200,
            quiesce_depth: 4,
            use_tt: true,
            use_null_move: true,
            use_lmr: true,
            threads: 1,
            tt_bits: bits,
            mate_plies: 10,   // mate-in-5
            qs_threats: true,
            root_presort: true,
            qs_checks: 0,
            use_pvs: true,
            lazy_smp: true,
            pruning: 1,
            rfp_margin: 0.0,
            rfp_depth: 3, tt_less: 0, tt_m: 1.5, bold_n: [0; 3], bold_heat: 99, bold_t: [-1e9, 1e9],
            iir: false,
            sac_margin: 1.0,
            root_props: Vec::new(),
            root_prop_plies: 0,
            root_prop_only: false,
            hints: std::collections::HashMap::new(),
            root_ext: Vec::new(),
            root_bonus: Vec::new(),
            moving_grid: 0,
            feel: None, feel_sw: None, feel_base: Vec::new(), feel_prev: None, feel_was: None, feel_k: 0.0, feel_in: 0, feel_in_k: 0.5, feel_in_n: 0, feel_dep: None, feel2: Vec::new(), feel2_dep: [0.3, 0.11, 0.0],
            beam_k: 0,
            beam_strict: false,
            cct_check: false,
            cct_share: 0.25,
            abs_deadline: None,
            mate_guard: true,
            last_cct: None,
            tm_on: false,
            tm_max: 25.0,
            tm_target: 0.0,
            tm_start: None,
            tm_hard_end: None,
            tm_alarm_cap: 0.0,
            tm_alarm_end: None,
            last_tm_alarm: false,
            net_ext: NET_EXT_INIT,
            chairs: false, chair_w: [1.0, 0.0, 0.0, 0.0, 0.0], chair_lazy: 0.0, chair_stat: [0; 2], field: None, field_lazy: 0.0, halo: None, halo8: None, hx: None, h2o: None, h2x: None, ln: None, lx: None, four: None, hunter: Default::default(), twins: Vec::new(), crew: Vec::new(), mates: Vec::new(), mates_key: (0, 0, 0), lockstep: 0, baton: None, head: 0, halo_skip: 0.0, halo_bias: [0.0; 8], skips: 0, halo_k: 1.0, halo_mix: 0.0, halo_lazy: 0.0, halo_stat: [0; 2], field_stat: [0; 2], cliff: [0.0; 4],
            tn: None, tn_mix: [1.0, 1.0, 0.0], prof: Vec::new(), tn_check: false, tn_stat: [0; 3], tp: Vec::new(), tacc: Vec::new(), tcache: Vec::new(), tn_small: true, tn_full: Vec::new(), tn_hist: [[0; 64]; 3], tn_lazy: 0.0, tl: [0.0; crate::thr::NL + 1], tl_on: false, tl_lazy: 0.0, tl_mode: 1, tn_rec: 0, tn_recn: 0, tn_book: Vec::new(), tn_books: Vec::new(), thr: None, policy: None, pol_depth: 0, pol_facts: 99, pol_mode: 1, pol_red: 0.0, pol_calls: [0; 2], node_limit: 0, pol_cost: [1, 45],
            deep_from: 99, deep_q: 0.0, deep_b: 0.0, deep_g: 0.0,
            lmp_base: 1.0, lmp_div: 0.0, lmp_pv: 5.0, cap_red: 0, lmp_when: 0, lmp_thr: 0.0, lmp_on: true, eval_cache: Vec::new(), ecache_hits: 0, lazy_margin: 0.0, see2: false, pol_skip: 0.0, pol_skip_ln: -99.0, adv: None, known: vec![(0, false); MAX_PLY + 66], staged: 0, qk_buf: vec![Vec::new(); MAX_PLY + 66], ord_q: Vec::new(), m_lim: None, q_lim: [[99.0; 8]; 3], q_rec: false, q_stat: Vec::new(), m_stat: Vec::new(), adv_edges: Vec::new(), adv_plans: Vec::new(), adv_yes: false, rec_rate: 0, rec_cap: 0, rec_x: Vec::new(), rec_y: Vec::new(), rec_c: Vec::new(), rec_busy: false, rec_rng: 0x9E37_79B9_7F4A_7C15, rec_node: 0, adv_late: false, adv_rho: 0.5, adv_mix: 0.3, adv_max: 0, adv_top: 99, adv_fut: [99.0, 0.0], adv_stop: [99.0, 0.0], adv_low: [99.0, 0.0], adv_stat: [0; 3], adv_cost: 2, adv_depth: 0, adv_order: 1, adv_cut: [99.0, 0.0], adv_red: [99.0, 99.0, -1.0], adv_calls: 0, adv_fx: Vec::new(), adv_sc: Vec::new(), pol_keep: 4, pol_skipped: 0, ps: vec![(0, 0, 0); NNUE_STACK], sums: false, zk: vec![[0; 4]; NNUE_STACK], kc: Vec::new(), kings: false, plain: false, kc_stat: [0; 2], ord_keys: Vec::new(), mv_buf: vec![Vec::new(); MAX_PLY + 66], qs_buf: vec![Vec::new(); MAX_PLY + 130], tr_buf: vec![Vec::new(); MAX_PLY + 66], sc_buf: Vec::new(), cor_on: 0, cor_lr: 0.05, cor_max: 3.0, cor_w: [1.0; 4], cor_mask: [0; 4], cor: Vec::new(), pk: vec![[0; 8]; NNUE_STACK], cor_stat: [0.0; 4], ord_old: Vec::new(), qs_max: 0, fut_margin: 1.5, fut_depth: 2, lmr_div: 2.0, lmr_off: 0.5, qs_quiet: 99, qs_tt: false, qtt_hits: 0, lazy_all: 0, lazy_skipped: 0, delta: 0.0, qs_promo: false, nm_eval: 999.0, ext_max: 0, ext_first: 0, lmr_from: 3, lmr_depth: 3, cap_fut: 0.0, ext_used: vec![0; MAX_PLY + 64], red_mode: 0, evals: vec![f32::NAN; MAX_PLY + 64], hist2: false, h2: Big::new(0), caph: Big::new(0), ch: Big::new(0), cur_pc: vec![NO_PC; MAX_PLY + 64],
            deadline: None,
            mate_deadline: None,
            mate_timed_out: false,
            tt: Arc::new(Tt::new(bits)),
            stop: None,
            killers: vec![[None, None]; MAX_PLY],
            history: vec![0; NUM_SQUARES * NUM_SQUARES],
            clock_tick: std::cell::Cell::new(0),
            expired_for: std::cell::Cell::new(None),
            tt_guard: true,
            ext_stop: Arc::new(AtomicBool::new(false)),
            ext_mode: 1,               // only-move extension on (53.7% over 80 games)
            smp_vote: true,            // play a deeper helper result (55.8% over 120 games)
            tm_sharp: false,
            prev_cap: vec![-1; MAX_PLY + 2],
            tt_salt: 0,
            mcts: mcts::MctsCfg::default(),
            nnue_acc: vec![[[0.0; ACC_SIZE]; 4]; NNUE_STACK],
            nnue_key: vec![0; NNUE_STACK],
            pend: vec![(0, 0, Undo::nothing()); NNUE_STACK],
            lazy_nn: 0.0, hr_on: 0, hr: [300.0, 3.0, -1.0, 2.0, 0.0, 4.0], null_base: 2, null_div: 4, iir_min: 4, hist_mode: 0, hist_mal: false, la: [0.0, 2.0, 1.0, 1.5], la_n: [0; 3], lw: 0.0, lw_max: 2.0, tn_buf: vec![Vec::new(); MAX_PLY + 66], qsee: 0, qsee_m: 0.5, qsee_r: 0, esc: 0.0, cn_red: 0, cn_iir: 0, cut: vec![false; MAX_PLY + 64], floor: 0, lmp_imp: 0.0, lmr_imp: 0.0, lmr_pv: 0.0, lmr_cut: 0.0, lmr_hist: 0.0, nm_ev: 0.0, hist_base: 2.0, tt_eval: false,
            nnue_inc: true,
            se_depth: 0,
            se_margin: 0.5,
            excluded: vec![None; MAX_PLY + 2],
            seldepth: 0,
            ord_mode: 7,       // counter-move + losing captures last + follow-up history (59.4%)
            counter: Big::new(NUM_SQUARES * NUM_SQUARES),
            followup: vec![0; FOLLOWUP_SIZE],
            cur_move: vec![None; MAX_PLY + 2],
            razor_margin: 0.0,
            probcut_margin: 0.0,
            mtdf: false,
            smp_skip: false,
            fcm: fcm::Fcm::default(),
            lmr_poly: [0.0; LMR_TERMS],
            lmr_poly_on: false,
        }
    }

    pub fn clear_tables(&mut self) {
        self.tt.clear();
        for k in self.killers.iter_mut() { *k = [None, None]; }
        for h in self.history.iter_mut() { *h = 0; }
        for x in self.cor.iter_mut() { *x = 0; }
        if let Some(f) = &mut self.four { f.forget(); }
        for f in self.twins.iter_mut() { f.forget(); }
    }

    pub fn resize_tt(&mut self, bits: u32) {
        self.tt_bits = bits;
        if let Some(f) = &mut self.four { if f.bits != bits { f.bits = bits; f.tt = Arc::new(four::Tt4::new(bits)); self.twins.clear(); } self.tt = Arc::new(Tt::new(10)); return; }      // (the new walk has its own memory)
        self.tt = Arc::new(Tt::new(bits));
    }

    /// A helper thread for Lazy SMP: same settings, SAME table, own killers
    /// and history.
    fn helper(&self) -> Searcher {
        Searcher {
            eval: self.eval.clone(),
            nodes: 0,
            fast_features: self.fast_features,
            max_halfmoves: self.max_halfmoves,
            quiesce_depth: self.quiesce_depth,
            use_tt: self.use_tt,
            use_null_move: self.use_null_move,
            use_lmr: self.use_lmr,
            threads: 1,
            tt_bits: self.tt_bits,
            mate_plies: 0,
            qs_threats: self.qs_threats,
            root_presort: false,
            qs_checks: self.qs_checks,
            use_pvs: self.use_pvs,
            lazy_smp: self.lazy_smp,
            pruning: self.pruning,
            rfp_margin: self.rfp_margin,
            rfp_depth: self.rfp_depth, tt_less: self.tt_less, tt_m: self.tt_m, bold_n: [0; 3], bold_heat: self.bold_heat, bold_t: self.bold_t,
            iir: self.iir,
            sac_margin: 0.0,
            root_props: self.root_props.clone(),
            root_prop_plies: self.root_prop_plies,
            root_prop_only: self.root_prop_only,
            hints: self.hints.clone(),
            root_ext: self.root_ext.clone(),
            root_bonus: self.root_bonus.clone(),
            moving_grid: self.moving_grid,
            feel: self.feel.clone(), feel_sw: self.feel_sw, feel_base: self.feel_base.clone(), feel_prev: None, feel_was: self.feel_was, feel_k: self.feel_k, feel_in: self.feel_in, feel_in_k: self.feel_in_k, feel_in_n: 0, feel_dep: self.feel_dep, feel2: self.feel2.clone(), feel2_dep: self.feel2_dep,
            beam_k: self.beam_k,
            beam_strict: self.beam_strict,
            cct_check: false,
            cct_share: 0.25,
            abs_deadline: self.abs_deadline,
            mate_guard: self.mate_guard,
            last_cct: None,
            tm_on: false,
            tm_max: self.tm_max,
            tm_target: 0.0,
            tm_start: None,
            tm_hard_end: None,
            tm_alarm_cap: 0.0,
            tm_alarm_end: None,
            last_tm_alarm: false,
            net_ext: self.net_ext,
            chairs: self.chairs, chair_w: self.chair_w, chair_lazy: self.chair_lazy, chair_stat: [0; 2], field: self.field.clone(), field_lazy: self.field_lazy, halo: self.halo.clone(), halo8: self.halo8.clone(), four: None, hunter: Default::default(), twins: Vec::new(), crew: Vec::new(), mates: Vec::new(), mates_key: (0, 0, 0), lockstep: 0, baton: None, head: 0, halo_skip: self.halo_skip, halo_bias: self.halo_bias, skips: 0, h2o: self.h2o.clone(), h2x: if self.ln.is_some() { None } else { self.h2o.as_ref().map(|_| Box::new(crate::halo2::Halo2Inc::new())) }, ln: self.ln.clone(), lx: self.ln.as_ref().map(|_| { let mut x = crate::lean::LeanInc::new(); if let Some(o) = &self.lx { x.fe = o.fe.clone(); x.me = o.me.clone(); } Box::new(x) }), hx: if self.hx.is_some() { self.halo8.as_ref().map(|h| Box::new(crate::halo_inc::HaloInc::new(h))) } else { None }, halo_k: self.halo_k, halo_mix: self.halo_mix, halo_lazy: self.halo_lazy, halo_stat: [0; 2], field_stat: [0; 2], cliff: self.cliff,
            tn: self.tn.clone(), tn_mix: self.tn_mix, prof: Vec::new(), tn_check: false, tn_stat: [0; 3], tp: self.tp.clone(), tacc: self.tacc.clone(), tcache: self.tcache.clone(), tn_small: self.tn_small, tn_full: self.tn_full.clone(), tn_hist: [[0; 64]; 3], tn_lazy: self.tn_lazy, tl: self.tl, tl_on: self.tl_on, tl_lazy: self.tl_lazy, tl_mode: self.tl_mode, tn_rec: 0, tn_recn: 0, tn_book: Vec::new(), tn_books: Vec::new(), thr: self.thr.clone(), policy: self.policy.clone(), pol_depth: self.pol_depth, pol_facts: self.pol_facts, pol_mode: self.pol_mode, pol_red: self.pol_red, pol_calls: [0; 2], node_limit: self.node_limit, pol_cost: self.pol_cost,
            deep_from: self.deep_from, deep_q: self.deep_q, deep_b: self.deep_b, deep_g: self.deep_g,
            lmp_base: self.lmp_base, lmp_div: self.lmp_div, lmp_pv: self.lmp_pv, cap_red: self.cap_red, lmp_when: self.lmp_when, lmp_thr: self.lmp_thr, lmp_on: self.lmp_on, eval_cache: vec![(0, 0.0); self.eval_cache.len()], ecache_hits: 0, lazy_margin: self.lazy_margin, see2: self.see2, pol_skip: self.pol_skip, pol_skip_ln: self.pol_skip_ln, adv: self.adv.clone(), known: vec![(0, false); MAX_PLY + 66], staged: self.staged, qk_buf: vec![Vec::new(); MAX_PLY + 66], ord_q: Vec::new(), m_lim: self.m_lim, q_lim: self.q_lim, q_rec: false, q_stat: Vec::new(), m_stat: Vec::new(), adv_edges: self.adv_edges.clone(), adv_plans: self.adv_plans.clone(), adv_yes: self.adv_yes, rec_rate: 0, rec_cap: 0, rec_x: Vec::new(), rec_y: Vec::new(), rec_c: Vec::new(), rec_busy: false, rec_rng: 1, rec_node: 0, adv_late: self.adv_late, adv_rho: self.adv_rho, adv_mix: self.adv_mix, adv_max: self.adv_max, adv_top: self.adv_top, adv_fut: self.adv_fut, adv_stop: self.adv_stop, adv_low: self.adv_low, adv_stat: [0; 3], adv_cost: self.adv_cost, adv_depth: self.adv_depth, adv_order: self.adv_order, adv_cut: self.adv_cut, adv_red: self.adv_red, adv_calls: 0, adv_fx: Vec::new(), adv_sc: Vec::new(), pol_keep: self.pol_keep, pol_skipped: 0, ps: vec![(0, 0, 0); NNUE_STACK], sums: self.sums, zk: vec![[0; 4]; NNUE_STACK], kc: vec![(0, 0.0, 0.0); self.kc.len()], kings: self.kings, plain: self.plain, kc_stat: [0; 2], ord_keys: Vec::new(), mv_buf: vec![Vec::new(); MAX_PLY + 66], qs_buf: vec![Vec::new(); MAX_PLY + 130], tr_buf: vec![Vec::new(); MAX_PLY + 66], sc_buf: Vec::new(), cor_on: self.cor_on, cor_lr: self.cor_lr, cor_max: self.cor_max, cor_w: self.cor_w, cor_mask: self.cor_mask, cor: vec![0; self.cor.len()], pk: vec![[0; 8]; NNUE_STACK], cor_stat: [0.0; 4], ord_old: Vec::new(), qs_max: self.qs_max, fut_margin: self.fut_margin, fut_depth: self.fut_depth, lmr_div: self.lmr_div, lmr_off: self.lmr_off, qs_quiet: self.qs_quiet, qs_tt: self.qs_tt, qtt_hits: 0, lazy_all: 0, lazy_skipped: 0, delta: self.delta, qs_promo: self.qs_promo, nm_eval: self.nm_eval, ext_max: self.ext_max, ext_first: self.ext_first, lmr_from: self.lmr_from, lmr_depth: self.lmr_depth, cap_fut: self.cap_fut, ext_used: vec![0; MAX_PLY + 64], red_mode: self.red_mode, evals: vec![f32::NAN; MAX_PLY + 64], hist2: self.hist2, h2: Big::new(self.h2.len()), caph: Big::new(self.caph.len()), ch: Big::new(self.ch.len()), cur_pc: vec![NO_PC; MAX_PLY + 64],
            deadline: self.deadline,
            mate_deadline: None,
            mate_timed_out: false,
            tt: self.tt.clone(),
            stop: self.stop.clone(),
            killers: vec![[None, None]; MAX_PLY],
            history: vec![0; NUM_SQUARES * NUM_SQUARES],
            clock_tick: std::cell::Cell::new(0),
            expired_for: std::cell::Cell::new(None),
            tt_guard: self.tt_guard,
            ext_stop: self.ext_stop.clone(),
            ext_mode: self.ext_mode,
            smp_vote: false,
            tm_sharp: false,
            prev_cap: vec![-1; MAX_PLY + 2],
            tt_salt: self.tt_salt,
            mcts: self.mcts.clone(),
            nnue_acc: vec![[[0.0; ACC_SIZE]; 4]; NNUE_STACK],
            nnue_key: vec![0; NNUE_STACK],
            pend: vec![(0, 0, Undo::nothing()); NNUE_STACK],
            lazy_nn: self.lazy_nn, hr_on: self.hr_on, hr: self.hr, null_base: self.null_base, null_div: self.null_div, iir_min: self.iir_min, hist_mode: self.hist_mode, hist_mal: self.hist_mal, la: self.la, la_n: [0; 3], lw: self.lw, lw_max: self.lw_max, tn_buf: vec![Vec::new(); MAX_PLY + 66], qsee: self.qsee, qsee_m: self.qsee_m, qsee_r: self.qsee_r, esc: self.esc, cn_red: self.cn_red, cn_iir: self.cn_iir, cut: vec![false; MAX_PLY + 64], floor: self.floor, lmp_imp: self.lmp_imp, lmr_imp: self.lmr_imp, lmr_pv: self.lmr_pv, lmr_cut: self.lmr_cut, lmr_hist: self.lmr_hist, nm_ev: self.nm_ev, hist_base: self.hist_base, tt_eval: self.tt_eval,
            nnue_inc: self.nnue_inc,
            se_depth: self.se_depth,
            se_margin: self.se_margin,
            excluded: vec![None; MAX_PLY + 2],
            seldepth: 0,
            ord_mode: self.ord_mode,
            counter: Big::new(NUM_SQUARES * NUM_SQUARES),
            followup: if self.ord_mode & 4 != 0 { vec![0; FOLLOWUP_SIZE] } else { Vec::new() },
            cur_move: vec![None; MAX_PLY + 2],
            razor_margin: self.razor_margin,
            probcut_margin: self.probcut_margin,
            mtdf: self.mtdf,
            smp_skip: self.smp_skip,
            fcm: self.fcm.clone(),
            lmr_poly: self.lmr_poly,
            lmr_poly_on: self.lmr_poly_on,
        }
    }

    /// A deadline, never later than the GUI's (abs_deadline).
    #[inline]
    fn cap_deadline(&self, d: Option<Instant>) -> Option<Instant> {
        match (d, self.abs_deadline) {
            (Some(x), Some(a)) => Some(if x < a { x } else { a }),
            (None, Some(a)) => Some(a),
            (x, None) => x,
        }
    }

    /// The line the last search expects, read from the hash table: from
    /// (b, turn) follow each stored best move while it is legal (at most n).
    pub fn tt_pv(&self, b: &Board, turn: i8, n: usize) -> Vec<Mv> {
        let mut bb = b.clone();
        let mut t = turn;
        let mut out = Vec::new();
        for _ in 0..n {
            let key = bb.hash ^ zobrist().turn[t as usize] ^ self.tt_salt;
            let m = match self.tt.probe(key).and_then(|e| e.best) { Some(m) => m, None => break };
            if !bb.legal_moves(t).contains(&m) { break; }
            bb.apply(&m, t);
            out.push(m);
            t = next_turn(&bb, t);
        }
        out
    }

    #[inline(always)]
    /// Root side and root material for the trade-avoiding term (no-op when off).
    fn set_root(&mut self, b: &Board, turn: i8) {
        if self.eval.trade_k == 0.0 {
            self.tt_salt = 0;
            return;
        }
        self.eval.root_sign = if team_of(turn) == TEAM_RY { 1.0 } else { -1.0 };
        self.eval.root_mat = crate::eval::trade_material(b);
        let mut z = (team_of(turn) as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ ((self.eval.root_mat as u64) << 20) ^ ((self.eval.trade_k * 1000.0) as u64);
        z ^= z >> 31; z = z.wrapping_mul(0xBF58_476D_1CE4_E5B9); z ^= z >> 29;
        self.tt_salt = z | 1;
    }

    /// Out of time? Reads the clock only every 128th call (the clock read
    /// was a noticeable part of every node); once the deadline is seen as
    /// passed it stays passed until a new deadline is set.
    #[inline(always)]
    fn out_of_time(&self) -> bool {
        if let Some(t) = &self.baton { if self.nodes % t.every == 0 { t.pass(self.head); } }
        if self.node_limit > 0 && self.nodes >= self.node_limit { return true; }
        if self.ext_stop.load(Ordering::Relaxed) { return true; }
        if let Some(st) = &self.stop {
            if st.load(Ordering::Relaxed) { return true; }
        }
        match self.deadline {
            Some(d) => {
                if self.expired_for.get() == Some(d) { return true; }
                let t = self.clock_tick.get().wrapping_add(1);
                self.clock_tick.set(t);
                if t & 127 != 0 { return false; }
                if Instant::now() >= d { self.expired_for.set(Some(d)); true } else { false }
            }
            None => false,
        }
    }

    /// Was this search cut short? (no clock read: a deadline nobody has
    /// noticed yet did not cut anything short)
    #[inline(always)]
    fn aborted(&self) -> bool {
        if self.node_limit > 0 && self.nodes >= self.node_limit { return true; }
        if self.ext_stop.load(Ordering::Relaxed) { return true; }
        if let Some(st) = &self.stop {
            if st.load(Ordering::Relaxed) { return true; }
        }
        match self.deadline {
            Some(d) => self.expired_for.get() == Some(d),
            None => false,
        }
    }

    /// Same, but always reads the clock (for the root's checks).
    fn out_of_time_now(&self) -> bool {
        if self.node_limit > 0 && self.nodes >= self.node_limit { return true; }
        if self.ext_stop.load(Ordering::Relaxed) { return true; }
        if let Some(st) = &self.stop {
            if st.load(Ordering::Relaxed) { return true; }
        }
        match self.deadline {
            Some(d) => {
                if self.expired_for.get() == Some(d) { return true; }
                if Instant::now() >= d { self.expired_for.set(Some(d)); true } else { false }
            }
            None => false,
        }
    }

    #[inline(always)]
    fn hist_idx(m: &Mv) -> usize {
        Board::idx(m.fr, m.fc) * NUM_SQUARES + Board::idx(m.tr, m.tc)
    }

fn order(&self, b: &mut Board, moves: &mut Vec<Mv>, ply: usize, tt_move: Option<Mv>, _turn: i8) {
        let killers = if ply < MAX_PLY { self.killers[ply] } else { [None, None] };
        // Priority tiers (most negative sorts first):
        //   TT move        -1_000_000
        //   captures       -(mvv_lva + 20_000)   [~ -20_000..-30_000]
        //   checks         -15_000               (checks THEN captures inside)
        //   promotions     -12_000
        //   killer 1 / 2   -9_000 / -8_000
        //   quiet          -history
        // Order by CHEAP signals only. Detecting checks here would require a
        // board clone per move per comparison (sort_by_key calls the key fn
        // repeatedly) -> ~50x slowdown, measured. Check-priority is not worth
        // that; the check EXTENSION in the search already handles finding
        // forcing lines, and MVV-LVA capture ordering drives the pruning.
        let prev = if ply < self.cur_move.len() { self.cur_move[ply] } else { None };
        let counter = if self.ord_mode & 1 != 0 {
            prev.and_then(|p| code_mv(self.counter[Searcher::hist_idx(&p)]))
        } else { None };
        let fu_row = if self.ord_mode & 4 != 0 && !self.followup.is_empty() {
            prev.map(|p| Board::idx(p.tr, p.tc) * 6 * NUM_SQUARES)
        } else { None };
        let bad_last = self.ord_mode & 2 != 0;
        let hint = if self.hints.is_empty() { None }
                   else { self.hints.get(&(b.hash ^ zobrist().turn[_turn as usize])).copied() };
        moves.sort_by_cached_key(|m| {
            if let Some(tm) = tt_move {
                if *m == tm { return -1_000_000i32; }
            }
            if is_capture(b, m) {
                if bad_last && see_mut(b, m, _turn) < 0.0 {
                    return 1_000 - mvv_lva(b, m);   // losing capture: after the quiet moves
                }
                return -(mvv_lva(b, m) + 20_000);
            }
            if m.promo != EMPTY {
                return -12_000;
            }
            if Some(*m) == killers[0] { return -9_000; }
            if Some(*m) == killers[1] { return -8_000; }
            if hint == Some(*m) { return -7_500; }        // the proposer's pick: first of the quiet moves
            if counter == Some(*m) { return -7_000; }
            let mut h = self.history[Searcher::hist_idx(m)];
            if let Some(r) = fu_row {
                let pt = (b.get(m.fr, m.fc).0 as usize).clamp(1, 6) - 1;
                h += self.followup[r + pt * NUM_SQUARES + Board::idx(m.tr, m.tc)];
            }
            -h
        });
    }

    pub fn set_hist2(&mut self, on: bool) {
        if self.hist2 == on && self.h2.is_empty() != on { return; }          // (asked again before every move: the experience stays)
        self.hist2 = on;
        self.h2 = Big::new(if on { 6 * NUM_SQUARES * NUM_SQUARES } else { 0 });
        self.caph = Big::new(if on { 36 * NUM_SQUARES } else { 0 });
        self.ch = Big::new(if on { PSQ * PSQ + PSQ } else { 0 });          // (the last row stays zero: "no such move")
    }
    /// A new move is being thought about: old experience counts less.
    fn age_hist2(&mut self) {
        if !self.hist2 { return; }
        for x in self.h2.iter_mut() { *x /= 4; }
        for x in self.caph.iter_mut() { *x /= 4; }
        for x in self.ch.iter_mut() { *x /= 4; }
        for x in self.cur_pc.iter_mut() { *x = NO_PC; }
    }
    /// The rows of the follow-up table for the moves 1, 2, 3, 4 and 6 plies back.
    #[inline]
    fn ch_rows(&self, ply: usize) -> [usize; 5] {
        let mut r = [PSQ * PSQ; 5];
        for (k, back) in [0usize, 1, 2, 3, 5].iter().enumerate() {
            if ply >= *back { let c = self.cur_pc[(ply - back).min(MAX_PLY + 63)]; if c != NO_PC { r[k] = c as usize * PSQ; } }
        }
        r
    }
    #[inline]
    fn quiet_score(&self, rows: &[usize; 5], pt: usize, fr: usize, to: usize) -> i32 {
        let mut h = self.h2[(pt * NUM_SQUARES + fr) * NUM_SQUARES + to] / 2;
        let c = pt * NUM_SQUARES + to;
        for (k, r) in rows.iter().enumerate() { h += self.ch[r + c] as i32 / if k == 0 { 2 } else { 4 }; }
        h
    }
    /// Facts 64..72 of adv.rs, from the search: for the moves in their usual order (the first one already tried). over = standing score minus what is needed, first = the first move's result minus that (pawns).
    #[allow(clippy::too_many_arguments)]
    fn late_facts(&self, b: &Board, turn: i8, moves: &[Mv], depth: i32, ply: usize, over: f32, first: f32, refuted: Option<Mv>, fx: &mut Vec<[f32; crate::adv::LF]>) {
        let reply = refuted.map(|q| (Board::idx(q.fr, q.fc), Board::idx(q.tr, q.tc))).filter(|q| b.sq[q.0 * 2] != EMPTY && b.sq[q.0 * 2 + 1] & 1 != turn & 1);
        let free = [!0u64; 4];
        let kl = if ply < MAX_PLY { self.killers[ply] } else { [None, None] };
        let rows = self.ch_rows(ply);
        let counter = if ply < self.cur_move.len() { self.cur_move[ply] } else { None }.and_then(|p| code_mv(self.counter[Searcher::hist_idx(&p)]));
        let trend = if ply >= 2 && ply < self.evals.len() && self.evals[ply].is_finite() && self.evals[ply - 2].is_finite() { ((self.evals[ply] - self.evals[ply - 2]) * if team_of(turn) == TEAM_RY { 0.25 } else { -0.25 }).clamp(-1.5, 1.5) } else { 0.0 };
        let (over, first) = ((over / 3.0).clamp(-4.0, 4.0), (first / 3.0).clamp(-4.0, 4.0));
        for (k, m) in moves.iter().enumerate() {
            let (fr, to) = (Board::idx(m.fr, m.fc), Board::idx(m.tr, m.tc));
            let pt = (b.sq[fr * 2] as usize).clamp(1, 6) - 1;
            let cap = is_capture(b, m);
            let h = if cap { self.caph[(pt * 6 + (b.sq[to * 2] as usize).clamp(1, 6) - 1) * NUM_SQUARES + to] } else { self.quiet_score(&rows, pt, fr, to) } as f32;
            let f = &mut fx[k];
            f[64] = depth.min(8) as f32 / 8.0;
            f[65] = over;
            f[66] = first;
            f[67] = (1.0 + k as f32).ln() / 3.0;
            f[68] = h.signum() * (1.0 + h.abs() / 16.0).ln() / 6.0;
            f[69] = (Some(*m) == kl[0] || Some(*m) == kl[1] || Some(*m) == counter) as i32 as f32;
            f[70] = !cap as i32 as f32;
            f[71] = trend;
            if let Some((a, v)) = reply {
                // the reply that refuted the first move: does this move answer it?
                f[77] = 1.0;
                f[78] = (v == Board::idx(moves[0].tr, moves[0].tc)) as i32 as f32;
                let (vt, vo) = (b.sq[v * 2], b.sq[v * 2 + 1]);
                let victim = vt != EMPTY && vo & 1 == turn & 1 && v != Board::idx(moves[0].fr, moves[0].fc);
                if victim { f[76] = if vt == KING { 2.0 } else { piece_value(vt) / 9.0 }; f[72] = (fr == v) as i32 as f32; }
                f[73] = (to == a) as i32 as f32;
                let at = b.sq[a * 2];
                if matches!(at, BISHOP | ROOK | QUEEN) && geo().line_dir[a * NUM_SQUARES + v] != 255 { f[74] = bb_hit(&geo().between(a, v, &free), to) as i32 as f32; }
                if victim && fr != v { f[75] = crate::adv::hits(b, to, if m.promo != EMPTY { m.promo } else { (pt + 1) as i8 }, turn as usize & 3, v, fr) as i32 as f32; }
            }
        }
    }

    /// Every move of this node gets its full search (depth - 1, against the same bound): what the net should have known. Nothing is written when the first move is good enough already.
    #[allow(clippy::too_many_arguments)]
    fn label_node(&mut self, b: &mut Board, turn: i8, halfmoves: i32, depth: i32, alpha: f32, beta: f32, ply: usize, moves: &[Mv]) {
        let maximizing = team_of(turn) == TEAM_RY;
        let sign = if maximizing { 1.0f32 } else { -1.0 };
        let lin = self.eval.pst_linear;
        let need = pawns(if maximizing { alpha } else { -beta }, lin);
        let over = pawns(sign * self.eval_at(b, turn, ply), lin) - need;
        self.rec_busy = true;
        let mut fx: Vec<[f32; crate::adv::LF]> = Vec::with_capacity(moves.len());
        crate::adv::facts(b, turn, moves, &self.eval, &mut fx);
        let (used, lim) = (self.ext_used.get(ply).copied().unwrap_or(0), self.node_limit);
        let mut res: Vec<f32> = Vec::with_capacity(moves.len());
        let mut ans: Vec<(u8, [u32; 6])> = Vec::with_capacity(moves.len());
        for (k, m) in moves.iter().enumerate() {
            self.nnue_ensure(ply, b);
            let cap = is_capture(b, m);
            let u = b.make(m, turn);
            self.nnue_push(ply, b, &u);
            let nt = next_turn(b, turn);
            let ck = b.hash ^ zobrist().turn[nt as usize] ^ self.tt_salt;
            if ply + 1 < self.ext_used.len() { self.ext_used[ply + 1] = used; }
            if ply + 1 < self.prev_cap.len() { self.prev_cap[ply + 1] = if cap { (m.tr * BOARD_SIZE + m.tc) as i16 } else { -1 }; }
            if ply + 1 < self.cur_move.len() { self.cur_move[ply + 1] = Some(*m); }
            if ply + 1 < self.cur_pc.len() { self.cur_pc[ply + 1] = ((Board::undo_parts(&u).2.0 as usize).clamp(1, 6) - 1) as u16 * NUM_SQUARES as u16 + (m.tr * BOARD_SIZE + m.tc) as u16; }
            let (mut bits, mut cost, mut s) = (0u8, [0u32; 6], 0.0f32);
            for less in (0..if k == 0 { 1 } else { 6 }).rev() {
                if depth - 1 - less < 0 { continue; }
                let n0 = self.nodes;
                if ply + 1 < self.cur_move.len() { self.cur_move[ply + 1] = Some(*m); }
                s = self.alphabeta(b, nt, halfmoves + 1, depth - 1 - less, alpha, beta, ply + 1, true);
                cost[less as usize] = (self.nodes - n0).clamp(1, u32::MAX as u64) as u32;
                if if maximizing { s > alpha } else { s < beta } { bits |= 1 << less; }
            }
            b.unmake(u);
            let v = if s.abs() >= MATE_THRESHOLD { 30.0 * sign * s.signum() } else { pawns(sign * s, lin) } - need;
            if k == 0 {
                if if maximizing { s > alpha } else { s < beta } { break; }
                let refuted = self.tt.probe(ck).and_then(|e| e.best);
                self.late_facts(b, turn, moves, depth, ply, over, v, refuted, &mut fx);       // (before the other searches change the experience)
            }
            res.push(v);
            ans.push((bits, cost));
        }
        if res.len() == moves.len() && !self.aborted() {
            self.rec_node += 1;
            for k in 1..moves.len() { self.rec_x.extend_from_slice(&fx[k]); self.rec_y.push((self.rec_node, depth as u8, ans[k].0, res[k])); self.rec_c.push(ans[k].1); }
        }
        self.node_limit = lim;
        self.rec_busy = false;
    }

    /// Which captures lose material, move by move (empty = nobody asks): for cap_red, for red_mode.
    fn bad_caps(&self, b: &mut Board, moves: &[Mv], turn: i8, depth: i32, ply: usize, in_check: bool) -> (Vec<bool>, Vec<bool>) {
        let x = if self.cap_red > 0 && depth >= 3 && ply > 0 && !in_check { moves.iter().enumerate().map(|(i, m)| i >= 2 && is_capture(b, m) && see_mut(b, m, turn) < 0.0).collect() } else { Vec::new() };
        let y = if self.red_mode > 0 && depth >= 2 { moves.iter().enumerate().map(|(i, m)| i >= 1 && is_capture(b, m) && see_mut(b, m, turn) <= 0.0).collect() } else { Vec::new() };
        (x, y)
    }
    /// table move, captures that win or trade evenly, promotions, killers, losing captures, then quiet moves by experience
    fn order2(&mut self, b: &mut Board, moves: &mut Vec<Mv>, ply: usize, tt_move: Option<Mv>, turn: i8) {
        let killers = if ply < MAX_PLY { self.killers[ply] } else { [None, None] };
        let rows = self.ch_rows(ply);
        let hint = if self.hints.is_empty() { None } else { self.hints.get(&(b.hash ^ zobrist().turn[turn as usize])).copied() };
        let prev = if ply < self.cur_move.len() { self.cur_move[ply] } else { None };
        let counter = prev.map_or(0, |p| self.counter[Searcher::hist_idx(&p)]);
        let of = |m: Option<Mv>| m.map_or(0, |m| mv_code(&m));
        let (tt, k0, k1, hint) = (of(tt_move), of(killers[0]), of(killers[1]), of(hint));
        let (mut keys, mut old) = (std::mem::take(&mut self.ord_keys), std::mem::take(&mut self.ord_old));
        keys.clear();
        for (at, m) in moves.iter().enumerate() {
            let c = mv_code(m);
            let (fr, to) = ((c & 255) as usize, (c >> 8 & 255) as usize);
            let key: i32 = if c == tt { i32::MIN } else {
                let pt = (b.sq[fr * 2] as usize).clamp(1, 6) - 1;
                if b.sq[to * 2] != EMPTY {
                    let vt = (b.sq[to * 2] as usize).clamp(1, 6) - 1;
                    let (v, a) = (trade_value((vt + 1) as i8), trade_value((pt + 1) as i8));
                    let sc = (v * 100.0) as i32 - a as i32 + (self.caph[(pt * 6 + vt) * NUM_SQUARES + to] / 8).clamp(-400, 400);
                    let good = a <= v || see_mut(b, m, turn) >= 0.0;
                    if good { -1_500_000_000 - sc } else { -1_000_000_000 - sc }
                }
                else if m.promo != EMPTY { -1_400_000_000 - m.promo as i32 }
                else if c == k0 { -1_300_000_001 }
                else if c == k1 { -1_300_000_000 }
                else if c == hint { -1_200_000_000 }
                else {
                    let mut h = self.quiet_score(&rows, pt, fr, to);
                    if c == counter { h += 50; }
                    -h.clamp(-900_000_000, 900_000_000)
                }
            };
            keys.push(((key as u32 ^ 0x8000_0000) as u64) << 32 | at as u64);
        }
        keys.sort_unstable();                    // (the place in the list is part of the number: equal keys keep their order)
        old.clear();
        old.extend_from_slice(moves);
        for (x, k) in moves.iter_mut().zip(keys.iter()) { *x = old[(*k & 0xffff_ffff) as usize]; }
        self.ord_keys = keys;
        self.ord_old = old;
    }
    /// Which quiet move first (smaller = earlier): what order2 gives a quiet move that is no killer.
    #[inline(always)]
    fn quiet_key(&self, rows: &[usize; 5], b: &Board, m: &Mv, counter: u32) -> i32 {
        let c = mv_code(m);
        let (fr, to) = ((c & 255) as usize, (c >> 8 & 255) as usize);
        let mut h = self.quiet_score(rows, (b.sq[fr * 2] as usize).clamp(1, 6) - 1, fr, to);
        if c == counter { h += 50; }
        -h.clamp(-900_000_000, 900_000_000)
    }
    /// 16: order2 for everything but the plain quiet moves; those stay behind the others, as they were listed. Answers how many moves are in front.
    fn order_front(&mut self, b: &mut Board, moves: &mut Vec<Mv>, ply: usize, tt_move: Option<Mv>, turn: i8) -> usize {
        let killers = if ply < MAX_PLY { self.killers[ply] } else { [None, None] };
        let hint = if self.hints.is_empty() { None } else { self.hints.get(&(b.hash ^ zobrist().turn[turn as usize])).copied() };
        let of = |m: Option<Mv>| m.map_or(0, |m| mv_code(&m));
        let (tt, k0, k1, hint) = (of(tt_move), of(killers[0]), of(killers[1]), of(hint));
        let (mut keys, mut old, mut quiet) = (std::mem::take(&mut self.ord_keys), std::mem::take(&mut self.ord_old), std::mem::take(&mut self.ord_q));
        keys.clear();
        old.clear();
        quiet.clear();
        for m in moves.iter() {
            let c = mv_code(m);
            let (fr, to) = ((c & 255) as usize, (c >> 8 & 255) as usize);
            let key: i32 = if c == tt { i32::MIN }
                else if b.sq[to * 2] != EMPTY {
                    let pt = (b.sq[fr * 2] as usize).clamp(1, 6) - 1;
                    let vt = (b.sq[to * 2] as usize).clamp(1, 6) - 1;
                    let (v, a) = (trade_value((vt + 1) as i8), trade_value((pt + 1) as i8));
                    let sc = (v * 100.0) as i32 - a as i32 + (self.caph[(pt * 6 + vt) * NUM_SQUARES + to] / 8).clamp(-400, 400);
                    let good = a <= v || see_mut(b, m, turn) >= 0.0;
                    if good { -1_500_000_000 - sc } else { -1_000_000_000 - sc }
                }
                else if m.promo != EMPTY { -1_400_000_000 - m.promo as i32 }
                else if c == k0 { -1_300_000_001 }
                else if c == k1 { -1_300_000_000 }
                else if c == hint { -1_200_000_000 }
                else { quiet.push(*m); continue; };
            keys.push(((key as u32 ^ 0x8000_0000) as u64) << 32 | old.len() as u64);
            old.push(*m);
        }
        keys.sort_unstable();
        let n = keys.len();
        for (x, k) in moves.iter_mut().zip(keys.iter()) { *x = old[(*k & 0xffff_ffff) as usize]; }
        moves[n..].copy_from_slice(&quiet);
        if self.staged == 1 {
            // (test: the experience as it is now)
            let rows = self.ch_rows(ply);
            let counter = if ply < self.cur_move.len() { self.cur_move[ply] } else { None }.map_or(0, |p| self.counter[Searcher::hist_idx(&p)]);
            let mut v = self.qk_buf.get_mut(ply).map_or_else(Vec::new, std::mem::take);
            v.clear();
            for (k, m) in quiet.iter().enumerate() { v.push(((self.quiet_key(&rows, b, m, counter) as u32 ^ 0x8000_0000) as u64) << 32 | k as u64); }
            if let Some(x) = self.qk_buf.get_mut(ply) { *x = v; }
        }
        self.ord_keys = keys;
        self.ord_old = old;
        self.ord_q = quiet;
        n
    }
    /// 16: a quiet move the rules must not skip: it attacks a king, makes a threat, or cannot be judged without playing it.
    #[inline(always)]
    fn forcing(&self, b: &Board, cs: &CheckSquares, m: &Mv, turn: i8) -> bool {
        b.moves_two(m) || b.gives_check(cs, m)
            || ((self.ext_mode & 4) != 0 && { let f = Board::idx(m.fr, m.fc); attacks_bigger_from(b, Board::idx(m.tr, m.tc), turn, b.sq[f * 2], f) })
    }
    /// 16: the turn of the quiet moves, moves[from..], still as they were listed. left = how many plain ones the rules will still let through
    /// (None: all); the others are taken out, except forcing ones. ranks: the places the remaining ones had in the full order.
    fn order_quiets(&mut self, b: &Board, moves: &mut Vec<Mv>, from: usize, ply: usize, turn: i8, cs: &CheckSquares, left: Option<usize>, ranks: &mut Vec<u16>) {
        let mut all = if self.staged == 1 { self.qk_buf.get_mut(ply).map_or_else(Vec::new, std::mem::take) } else { std::mem::take(&mut self.ord_keys) };
        if self.staged != 1 {
            let rows = self.ch_rows(ply);
            let counter = if ply < self.cur_move.len() { self.cur_move[ply] } else { None }.map_or(0, |p| self.counter[Searcher::hist_idx(&p)]);
            all.clear();
            if self.esc > 0.0 {
                let dang = in_danger(b, turn);
                for (k, m) in moves[from..].iter().enumerate() {
                    let mut key = self.quiet_key(&rows, b, m, counter);
                    let f = Board::idx(m.fr, m.fc);
                    if bb_hit(&dang, f) { key -= (self.esc * piece_value(b.sq[f * 2])) as i32; }
                    all.push(((key as u32 ^ 0x8000_0000) as u64) << 32 | k as u64);
                }
            } else {
            for (k, m) in moves[from..].iter().enumerate() { all.push(((self.quiet_key(&rows, b, m, counter) as u32 ^ 0x8000_0000) as u64) << 32 | k as u64); }
            }
        }
        let mut quiet = std::mem::take(&mut self.ord_q);
        quiet.clear();
        quiet.extend_from_slice(&moves[from..]);
        ranks.clear();
        match left {
            Some(n) if n < all.len() => {
                let (mut keep, mut plain) = (Vec::with_capacity(16), Vec::with_capacity(all.len()));
                for k in all.iter() { if self.forcing(b, cs, &quiet[(*k & 0xffff_ffff) as usize], turn) { keep.push(*k); } else { plain.push(*k); } }
                if n < plain.len() {
                    if n > 0 { plain.select_nth_unstable(n - 1); }
                    plain.truncate(n);
                }
                keep.extend_from_slice(&plain);
                keep.sort_unstable();
                moves.truncate(from);
                for k in keep.iter() {
                    moves.push(quiet[(*k & 0xffff_ffff) as usize]);
                    ranks.push((from + all.iter().filter(|x| **x < *k).count()) as u16);
                }
            }
            _ => {
                all.sort_unstable();
                for (x, k) in moves[from..].iter_mut().zip(all.iter()) { *x = quiet[(*k & 0xffff_ffff) as usize]; }
            }
        }
        self.ord_q = quiet;
        if self.staged == 1 { if let Some(x) = self.qk_buf.get_mut(ply) { *x = all; } } else { self.ord_keys = all; }
    }
    /// `best` was good enough (cut = it ended the node); the moves in `tried` were not.
    fn learn2(&mut self, b: &Board, best: &Mv, tried: &[Mv], costs: &[u32], ply: usize, depth: i32, cut: bool, in_check: bool) {
        let d1 = depth + cut as i32;
        let bonus = match self.hist_mode {                 // 16: 0 = doubles with every ply, 1 = with the square, 2 = in between (grows by half with every ply)
            1 => (d1 * d1 * 4).clamp(1, 4096),
            2 => (4.0 * 1.5f32.powi(d1.clamp(0, 18))) as i32,
            3 => (2.0 * self.hist_base.powi(d1.clamp(0, 18) - 1)).clamp(1.0, 1.0e6) as i32,
            _ => 1i32 << d1.clamp(0, 16),
        };
        // least work: what did every move cost against the mean of this node?
        let mean = if self.lw > 0.0 && !costs.is_empty() { costs.iter().map(|x| *x as f32 + 1.0).sum::<f32>() / costs.len() as f32 } else { 0.0 };
        let (lw, top) = (self.lw, self.lw_max);
        let share = |k: usize, up: bool| -> f32 { if mean <= 0.0 || k >= costs.len() || costs.len() < 2 { return 1.0; } let q = (costs[k] as f32 + 1.0) / mean; (if up { q } else { 1.0 / q }).powf(lw).clamp(1.0 / top, top) };
        let full = bonus;
        let bonus = if mean > 0.0 { tried.iter().position(|m| m == best).map_or(full, |k| ((full as f32 * share(k, false)) as i32).max(1)) } else { full };
        let rows = self.ch_rows(ply);
        let pts = |m: &Mv| ((b.sq[Board::idx(m.fr, m.fc) * 2] as usize).clamp(1, 6) - 1, Board::idx(m.fr, m.fc), Board::idx(m.tr, m.tc));
        let (pt, fr, to) = pts(best);
        if is_capture(b, best) {
            let vt = (b.sq[to * 2] as usize).clamp(1, 6) - 1;
            let x = &mut self.caph[(pt * 6 + vt) * NUM_SQUARES + to]; *x = (*x + bonus).min(1 << 24);
        } else {
            let x = &mut self.h2[(pt * NUM_SQUARES + fr) * NUM_SQUARES + to]; *x = (*x + bonus).min(1 << 24);
            for (k, row) in rows.iter().enumerate() {
                if *row == PSQ * PSQ || (in_check && k > 1) { continue; }
                let e = &mut self.ch[row + pt * NUM_SQUARES + to]; *e = (*e as i32 + bonus).min(30_000) as i16;
            }
        }
        for (k, m) in tried.iter().enumerate() {
            if m == best { continue; }
            let bonus = if mean > 0.0 { ((full as f32 * share(k, true)) as i32).max(1) } else { full };
            let (pt, fr, to) = pts(m);
            if is_capture(b, m) {
                let vt = (b.sq[to * 2] as usize).clamp(1, 6) - 1;
                let x = &mut self.caph[(pt * 6 + vt) * NUM_SQUARES + to]; *x = (*x - bonus).max(-(1 << 24));
            } else {
                let x = &mut self.h2[(pt * NUM_SQUARES + fr) * NUM_SQUARES + to]; *x = (*x - bonus).max(-(1 << 24));
                if self.hist_mal {
                    for (k, row) in rows.iter().enumerate() {
                        if *row == PSQ * PSQ || (in_check && k > 1) { continue; }
                        let e = &mut self.ch[row + pt * NUM_SQUARES + to]; *e = (*e as i32 - bonus).max(-30_000) as i16;
                    }
                }
            }
        }
    }

    fn record_killer(&mut self, m: Mv, ply: usize) {
        if ply >= MAX_PLY { return; }
        if self.killers[ply][0] != Some(m) {
            self.killers[ply][1] = self.killers[ply][0];
            self.killers[ply][0] = Some(m);
        }
    }

    fn bump_history(&mut self, m: &Mv, depth: i32) {
        let i = Searcher::hist_idx(m);
        self.history[i] += depth * depth;
        if self.history[i] > 1_000_000 {
            for h in self.history.iter_mut() { *h /= 2; }
        }
    }

    #[inline]
    /// HALO is the only judge
    #[inline(always)]
    pub fn halo_alone(&self) -> bool { self.halo_mix == 0.0 && (self.h2o.is_some() || self.halo8.is_some() || self.halo.is_some()) }
    /// HALO's score at this ply of the search: by changes where possible
    #[inline(always)]
    fn halo_ply(&mut self, b: &Board, turn: i8, ply: usize) -> f32 {
        if let (Some(x), Some(w), Some(h)) = (&mut self.lx, &self.ln, &self.h2o) { if let Some(e) = x.eval(w, h, b, turn, ply) { return e; } }
        if let (Some(x), Some(h)) = (&mut self.h2x, &self.h2o) { if let Some(e) = x.eval(h, b, turn, ply) { return e; } }
        if let (Some(x), Some(h)) = (&mut self.hx, &self.halo8) { if let Some(e) = x.eval(h, b, turn, ply) { return e; } }
        self.halo_look(b, turn)
    }
    /// HALO's score (hundredths of a pawn, the mover's view)
    #[inline(always)]
    pub fn halo_look(&self, b: &Board, turn: i8) -> f32 { if let Some(h) = &self.h2o { crate::halo2::slow(h, b, turn) } else if let Some(h) = &self.halo8 { h.eval(b, turn) } else if let Some(h) = &self.halo { h.eval(b, turn) } else { 0.0 } }
    pub fn halo_ply0(&mut self, b: &Board, turn: i8) -> f32 { self.halo_ply(b, turn, 0) }
    /// one glance after a move from the root page (for lessons)
    pub fn leap_look(&mut self, b: &Board, u: &Undo, nt: i8) -> f32 { self.nnue_push(0, b, u); self.halo_ply(b, nt, 1) }
    fn nnue_active(&self) -> bool {
        !self.halo_alone() && self.nnue_inc && self.eval.nnue_residual && self.eval.nnue.loaded
    }

    /// After a move: the position's entries in the big tables will be asked for in a moment.
    #[inline(always)]
    fn fetch_soon(&self, b: &Board, nt: i8) {
        let key = b.hash ^ zobrist().turn[nt as usize] ^ self.tt_salt;
        if self.use_tt { self.tt.fetch(key); }
        if !self.eval_cache.is_empty() { fetch_early(&self.eval_cache[key as usize & (self.eval_cache.len() - 1)]); }
    }

    /// The running table sum of this board (counted anew only when the path to it is not known).
    #[inline]
    fn ps_ensure(&mut self, ply: usize, b: &Board) -> (i32, i32) {
        let p = ply.min(NNUE_STACK - 1);
        if self.ps[p].0 != b.hash || b.hash == 0 {
            let s = self.eval.sum_i(b);
            self.ps[p] = (b.hash, s.0, s.1);
            if self.kings { for k in 0..4 { self.zk[p][k] = self.eval.zone_key(b, k); } }
            if self.cor_on & 6 != 0 {
                let (z, mut pk) = (zobrist(), [0u64; 8]);
                for o in 0..4usize { for w in 0..4usize { let mut x = b.occ[o][w]; while x != 0 { let i = w * 64 + x.trailing_zeros() as usize; x &= x - 1; let t = b.sq[i * 2]; pk[if t == PAWN { o } else { 4 + o }] ^= z.piece_key(i, t, o as i8); } } }
                self.pk[p] = pk;
            }
        }
        (self.ps[p].1, self.ps[p].2)
    }
    /// The two terms of every king of this board (after ps_ensure).
    #[inline]
    fn king_look(&mut self, ply: usize, b: &Board) -> [(f32, f32); 4] {
        let zk = self.zk[ply.min(NNUE_STACK - 1)];
        let mut out = [(0f32, 0f32); 4];
        let kc: &mut [(u64, f32, f32); 4 << KC_BITS] = match self.kc.as_mut_slice().try_into() { Ok(x) => x, Err(_) => return out };
        for k in 0..4usize {
            let x = &mut kc[(k << KC_BITS | (zk[k] >> 20) as usize & ((1 << KC_BITS) - 1)) & ((4 << KC_BITS) - 1)];
            if x.0 != zk[k] {
                let t = self.eval.king_terms(b, k);
                *x = (zk[k], t.0, t.1);
                self.kc_stat[1] += 1;
            }
            out[k] = (x.1, x.2);
        }
        self.kc_stat[0] += 4;
        out
    }
    /// Where the corrections of this position stand in the table (a group that is off points to an empty place, so nothing has to be asked).
    #[inline(always)]
    fn cor_places(&self, b: &Board, turn: i8, ply: usize, v: f32) -> [usize; COR_N] {
        let p = ply.min(NNUE_STACK - 1);
        let t = zobrist().turn[turn as usize & 3];
        let (z, q, on) = (&self.zk[p], &self.pk[p], &self.cor_mask);
        let mut out = [0usize; COR_N];
        for k in 0..4usize { out[k] = (k << COR_BITS | ((z[k] ^ t) >> 24) as usize & ((1 << COR_BITS) - 1)) & on[0]; }
        for k in 0..8usize { out[4 + k] = ((4 + k) << COR_BITS | ((q[k] ^ t) >> 24) as usize & ((1 << COR_BITS) - 1)) & on[1 + (k >> 2)]; }
        // group 8: who is to move, how many pieces are left, how good the quick score is (is it too rosy when it is high?)
        let tu = turn as usize & 3;
        out[12] = (12 << COR_BITS | tu) & on[3];
        out[13] = (13 << COR_BITS | tu << 6 | (b.all[0].count_ones() + b.all[1].count_ones() + b.all[2].count_ones() + b.all[3].count_ones()) as usize >> 2 & 63) & on[3];
        out[14] = (14 << COR_BITS | tu << 6 | ((v + 16.0) * 2.0).clamp(0.0, 63.0) as usize) & on[3];
        out
    }
    /// What the quick score of this position is usually wrong by (score units, Red+Yellow's view). Needs ps_ensure.
    #[inline]
    fn correction(&mut self, b: &Board, turn: i8, ply: usize, v: f32) -> f32 {
        self.ps_ensure(ply, b);
        let at = self.cor_places(b, turn, ply, v);
        let cor: &[i16; COR_N << COR_BITS] = match self.cor.as_slice().try_into() { Ok(x) => x, Err(_) => return 0.0 };
        let mut c = 0i32;
        for i in at { c += cor[i & ((COR_N << COR_BITS) - 1)] as i32; }
        (c as f32 / COR_ONE).clamp(-self.cor_max, self.cor_max)
    }
    /// A search of `depth` found the position to be worth `d` more (Red+Yellow's view) than the corrected quick score said.
    fn learn_cor(&mut self, b: &Board, turn: i8, ply: usize, d: f32, depth: i32, se: f32) {
        self.ps_ensure(ply, b);
        let c = self.correction(b, turn, ply, se);
        let at = self.cor_places(b, turn, ply, se - c);
        let step = self.cor_lr * depth.clamp(1, 8) as f32 / 8.0;
        let d = d.clamp(-2.5, 2.5);
        for i in at { let e = self.cor[i] as f32; self.cor[i] = (e + (d * COR_ONE - e * 0.1) * step).clamp(-32000.0, 32000.0) as i16; }
        self.cor[0] = 0;                 // (the empty place)
        self.cor_stat[0] += 1.0; self.cor_stat[1] += d.abs() as f64; self.cor_stat[2] += if team_of(turn) == TEAM_RY { d } else { -d } as f64; self.cor_stat[3] += (d * d) as f64;
    }
    /// 16: switch the corrections on (see cor_on).
    pub fn set_cor(&mut self, on: u32, lr: f32, max: f32, w: [f32; 4]) {
        self.cor_on = on; self.cor_lr = lr; self.cor_max = max; self.cor_w = w;
        self.cor_mask = [0, 1, 2, 3].map(|g| if on >> g & 1 != 0 { usize::MAX } else { 0 });
        self.cor = if on != 0 { vec![0; COR_N << COR_BITS] } else { Vec::new() };
    }
    /// A new search: are the running sums and the kings' memory usable with the weights as they are now?
    fn start_sums(&mut self) {
        self.sums = self.eval.sums_ok();
        self.kings = self.sums && self.eval.kings_ok();
        self.plain = self.kings && self.eval.plain_ok();
        self.kc.clear();
        if self.kings { self.kc.resize(4 << KC_BITS, (0, 0.0, 0.0)); }
        for x in self.ps.iter_mut() { x.0 = 0; }
    }
    /// After b.make(m) at `ply`: the child's sum from the parent's.
    #[inline]
    fn ps_push(&mut self, ply: usize, b: &Board, u: &Undo) {
        let c = ply + 1;
        if c >= NNUE_STACK { return; }
        let (fi, ti, fs, ts, parent) = Board::undo_parts(u);
        if self.ps[ply].0 != parent || !self.sums { self.ps[c].0 = 0; return; }
        let (_, mut e, mut m) = self.ps[ply];
        let ev = &self.eval;
        let x = ev.piece_i(fs.0, fs.1, fi); e -= x.0; m -= x.1;
        if ts.0 != EMPTY { let x = ev.piece_i(ts.0, ts.1, ti); e -= x.0; m -= x.1; }
        if let Some((ci, cs)) = Board::undo_ep(u) { let x = ev.piece_i(cs.0, cs.1, ci); e -= x.0; m -= x.1; }
        if let Some((rf, rt)) = Board::undo_castle(u) { let x = ev.piece_i(ROOK, fs.1, rf); e -= x.0; let y = ev.piece_i(ROOK, fs.1, rt); e += y.0; }
        let x = ev.piece_i(b.sq[ti * 2], fs.1, ti); e += x.0; m += x.1;
        self.ps[c] = (b.hash, e, m);
        if self.cor_on & 6 != 0 {
            let z = zobrist();
            let at = |t: i8, o: i8| -> usize { (if t == PAWN { 0 } else { 4 }) + (o as usize & 3) };
            let mut pk = self.pk[ply];
            pk[at(fs.0, fs.1)] ^= z.piece_key(fi, fs.0, fs.1);
            pk[at(b.sq[ti * 2], fs.1)] ^= z.piece_key(ti, b.sq[ti * 2], fs.1);
            if ts.0 != EMPTY { pk[at(ts.0, ts.1)] ^= z.piece_key(ti, ts.0, ts.1); }
            if let Some((ci, cs)) = Board::undo_ep(u) { pk[at(cs.0, cs.1)] ^= z.piece_key(ci, cs.0, cs.1); }
            if let Some((rf, rt)) = Board::undo_castle(u) { pk[at(ROOK, fs.1)] ^= z.piece_key(rf, ROOK, fs.1) ^ z.piece_key(rt, ROOK, fs.1); }
            self.pk[c] = pk;
        }
        if self.kings {
            // what stands around each king: only pieces that leave or enter its zone change the number
            let z = zobrist();
            let (out, inn) = (z.piece_key(fi, fs.0, fs.1), z.piece_key(ti, ts.0, ts.1) ^ z.piece_key(ti, b.sq[ti * 2], fs.1));
            let mut zk = self.zk[ply];
            #[inline(always)]
            fn on(zn: &[u64; 4], i: usize) -> u64 { 0u64.wrapping_sub(zn[(i >> 6) & 3] >> (i & 63) & 1) }
            let zones = &ev.kd_zone[..NUM_SQUARES];
            for k in 0..4usize {
                let kp = b.king_pos[k] as usize;
                if kp >= NUM_SQUARES { zk[k] = 0; continue; }
                zk[k] ^= (out & on(&zones[kp], fi)) ^ (inn & on(&zones[kp], ti));
            }
            let (ep, ca) = (Board::undo_ep(u), Board::undo_castle(u));
            if ep.is_some() || ca.is_some() {
                for k in 0..4usize {
                    let kp = b.king_pos[k] as usize;
                    if kp >= NUM_SQUARES { continue; }
                    if let Some((ci, cs)) = ep { zk[k] ^= z.piece_key(ci, cs.0, cs.1) & on(&zones[kp], ci); }
                    if let Some((rf, rt)) = ca { zk[k] ^= (z.piece_key(rf, ROOK, fs.1) & on(&zones[kp], rf)) ^ (z.piece_key(rt, ROOK, fs.1) & on(&zones[kp], rt)); }
                }
            }
            if fs.0 == KING { let k = fs.1 as usize & 3; zk[k] = ev.zone_key(b, k); }          // a king with a new zone: counted anew
            self.zk[c] = zk;
            for k in 0..4usize { fetch_early(&self.kc[(k << KC_BITS | (zk[k] >> 20) as usize & ((1 << KC_BITS) - 1)) & (self.kc.len() - 1)]); }
        }
    }

    /// Is the big net all there is to the quick score? Then the table, the kings and the small net are not kept up to date.
    #[inline(always)]
    fn net_only(&self) -> bool { self.tn_mix[0] == 0.0 && !self.tn_small && self.tn_lazy == 0.0 && self.tn.is_some() && !self.tn_check && self.tn_rec == 0 && self.cor_on == 0 }
    /// 16: switch the big net on (None: off).
    pub fn set_tn(&mut self, net: Option<Arc<crate::tnet::TetNet>>, mix: [f32; 3]) {
        let n = if net.is_some() { NNUE_STACK } else { 0 };
        self.tn = net; self.tn_mix = mix; self.tp = vec![TnPly::default(); n]; self.tacc = vec![[crate::tnet::Acc([0; crate::tnet::H]); 4]; n];
        self.tcache = vec![0; if n > 0 { 1 << TN_CACHE } else { 0 }];
        self.tn_full = vec![(0, 0.0, 0.0); n];
    }
    /// 18: the big net from all four chairs. s = its answer from the mover's chair, v = the rest of the score (Red's view).
    fn all_chairs(&mut self, ply: usize, b: &Board, turn: i8, s: f32, v: f32, lo: f32, hi: f32) -> f32 {
        let k = self.tn_mix[2] / 100.0;
        let first = v + if turn & 1 == 0 { s * k } else { -s * k };
        if self.chair_lazy > 0.0 && (first + self.chair_lazy <= lo || first - self.chair_lazy >= hi) { self.chair_stat[0] += 1; return s * k; }
        self.chair_stat[1] += 1;
        let w = self.chair_w;
        let mut x = w[0] * s + w[4] * 100.0;
        if w[2] != 0.0 { x += w[2] * self.tn_score(ply, b, (turn + 2) & 3) as f32; }
        if w[1] != 0.0 { x -= w[1] * self.tn_score(ply, b, (turn + 1) & 3) as f32; }
        if w[3] != 0.0 { x -= w[3] * self.tn_score(ply, b, (turn + 3) & 3) as f32; }
        x * k
    }
    /// The big net's score of this board (hundredths of a pawn, view of the player to move).
    fn tn_score(&mut self, ply: usize, b: &Board, turn: i8) -> i32 {
        let net = match &self.tn { Some(n) => n.clone(), None => return 0 };
        let (p, t) = (ply.min(NNUE_STACK - 1), turn as usize & 3);
        let key = b.hash ^ zobrist().turn[t];
        let at = key as usize & ((1 << TN_CACHE) - 1);
        let known = self.tcache[at];
        if (known ^ key) >> 16 == 0 && !self.tn_check { return known as u16 as i16 as i32; }
        if self.tp[p].hash != b.hash || b.hash == 0 { self.tp[p] = TnPly { hash: b.hash, ..Default::default() }; }
        if self.tp[p].ready >> t & 1 == 0 {
            let mut k = p;
            while self.tp[k].ready >> t & 1 == 0 && self.tp[k].link && k > 0 && p - k < 6 { k -= 1; }
            if self.tp[k].ready >> t & 1 == 0 { self.tn_stat[2] += 1; let mut a = self.tacc[p][t]; net.fresh(b, t, &mut a); self.tacc[p][t] = a;
                // the plies before it, by taking the moves back: the other moves there need them too
                let mut q = p;
                while q > 0 && self.tp[q].link && p - q < 8 && self.tp[q - 1].ready >> t & 1 == 0 {
                    let x = self.tp[q];
                    let mut ch = x.ch;
                    for c in ch.iter_mut() { c.add = !c.add; }
                    let (lo, hi) = self.tacc.split_at_mut(q);
                    net.after(t, &hi[0][t], &ch[..x.n as usize], &mut lo[q - 1][t]);
                    q -= 1;
                    self.tp[q].ready |= 1 << t;
                }
            }
            else {
                // first the ply before (its other moves need it too), then this one
                for to in [p - 1, p] {
                    if to <= k { continue; }
                    let (mut ch, mut n) = ([crate::tnet::Change::default(); 36], 0usize);
                    for q in k + 1..=to { let x = &self.tp[q]; for c in &x.ch[..x.n as usize] { ch[n] = *c; n += 1; } }
                    let (lo, hi) = self.tacc.split_at_mut(to);
                    net.after(t, &lo[k][t], &ch[..n], &mut hi[0][t]);
                    self.tp[to].ready |= 1 << t;
                    k = to;
                }
            }
            self.tp[p].ready |= 1 << t;
        }
        self.tn_stat[0] += 1;
        if self.tn_check { let mut a = crate::tnet::Acc([0; crate::tnet::H]); net.fresh(b, t, &mut a); if a.0 != self.tacc[p][t].0 { self.tn_stat[1] += 1; } }
        let v = net.score(&self.tacc[p][t]).clamp(-30_000, 30_000);
        self.tcache[at] = key & !0xffff | (v as i16 as u16) as u64;
        v
    }
    fn tn_push(&mut self, ply: usize, b: &Board, u: &Undo) {
        use crate::tnet::Change;
        let c = ply + 1;
        if c >= NNUE_STACK || self.tp.is_empty() { return; }
        let (fi, ti, fs, ts, parent) = Board::undo_parts(u);
        let mut x = TnPly { hash: b.hash, from: parent, ready: 0, link: self.tp[ply].hash == parent, n: 0, ch: Default::default() };
        let mut put = |sq: usize, t: i8, o: i8, add: bool| { x.ch[x.n as usize] = Change { sq: sq as u8, t, o, add }; x.n += 1; };
        put(fi, fs.0, fs.1, false);
        if ts.0 != EMPTY { put(ti, ts.0, ts.1, false); }
        if let Some((ci, cs)) = Board::undo_ep(u) { put(ci, cs.0, cs.1, false); }
        if let Some((rf, rt)) = Board::undo_castle(u) { put(rf, ROOK, fs.1, false); put(rt, ROOK, fs.1, true); }
        put(ti, b.sq[ti * 2], fs.1, true);
        self.tp[c] = x;
    }

    /// Make sure the accumulators of `ply` belong to this board.
    #[inline]
    fn nnue_ensure(&mut self, ply: usize, b: &Board) {
        if !self.nnue_active() || self.net_only() { return; }
        let p = ply.min(NNUE_STACK - 1);
        if self.nnue_key[p] != b.hash && !(self.pend[p].0 == b.hash && self.nnue_fill(p)) {
            crate::nnue::refresh4(b, &self.eval.nnue, &mut self.nnue_acc[p]);
            self.nnue_key[p] = b.hash;
        }
    }
    /// 16: the sums of ply p from those of the ply before and the move in between (false: not possible, count anew).
    fn nnue_fill(&mut self, p: usize) -> bool {
        if p == 0 { return false; }
        let (hash, nt, u) = self.pend[p];
        let (fi, ti, fs, ts, parent) = Board::undo_parts(&u);
        if self.nnue_key[p - 1] != parent && !(self.pend[p - 1].0 == parent && self.nnue_fill(p - 1)) { return false; }
        let (lo, hi) = self.nnue_acc.split_at_mut(p);
        let acc = &mut hi[0];
        *acc = lo[p - 1];
        let w = &self.eval.nnue;
        crate::nnue::update4(acc, w, fi, fs.0, fs.1, false);
        if ts.0 != EMPTY { crate::nnue::update4(acc, w, ti, ts.0, ts.1, false); }
        if let Some((ci, cs)) = Board::undo_ep(&u) { crate::nnue::update4(acc, w, ci, cs.0, cs.1, false); }
        if let Some((rf, rt)) = Board::undo_castle(&u) {             // castling: the rook moved too
            crate::nnue::update4(acc, w, rf, ROOK, fs.1, false);
            crate::nnue::update4(acc, w, rt, ROOK, fs.1, true);
        }
        crate::nnue::update4(acc, w, ti, nt, fs.1, true);
        self.nnue_key[p] = hash;
        true
    }

    /// After b.make(m) at `ply`: the child's accumulators from the parent's.
    #[inline]
    fn nnue_push(&mut self, ply: usize, b: &Board, u: &Undo) {
        if let Some(x) = &mut self.hx { x.push(ply, b, u); }
        if let Some(x) = &mut self.lx { x.push(ply, self.ln.as_deref(), b, u); }
        if let Some(x) = &mut self.h2x { x.push(ply, b, u); }
        if ply < NNUE_STACK {
            if !self.tp.is_empty() { self.tn_push(ply, b, u); if self.net_only() { return; } }
            self.ps_push(ply, b, u);
        }
        if !self.nnue_active() { return; }
        let c = ply + 1;
        if c >= NNUE_STACK { return; }
        self.pend[c] = (b.hash, b.sq[Board::undo_parts(u).1 * 2], *u);
    }

    /// A pass (null move, or no legal move): same pieces one ply deeper.
    #[inline]
    fn nnue_pass(&mut self, ply: usize, b: &Board) {
        if let Some(x) = &mut self.hx { x.pass(ply, b); }
        if let Some(x) = &mut self.lx { x.pass(ply, b); }
        if let Some(x) = &mut self.h2x { x.pass(ply, b); }
        if ply + 1 < self.tp.len() { let ok = self.tp[ply].hash == b.hash; self.tp[ply + 1] = TnPly { hash: b.hash, from: b.hash, ready: 0, link: ok, n: 0, ch: Default::default() }; }
        if ply + 1 < NNUE_STACK { self.ps[ply + 1] = if self.ps[ply].0 == b.hash { self.ps[ply] } else { (0, 0, 0) }; self.zk[ply + 1] = self.zk[ply]; self.pk[ply + 1] = self.pk[ply]; }
        if !self.nnue_active() { return; }
        let c = ply + 1;
        if c >= NNUE_STACK { return; }
        self.nnue_ensure(ply, b);
        if self.nnue_key[ply] == b.hash {
            let (lo, hi) = self.nnue_acc.split_at_mut(c);
            hi[0] = lo[ply];
            self.nnue_key[c] = b.hash;
        }
    }

    /// The evaluation inside the search: the NNUE part comes from the
    /// incremental accumulators of `ply`.
    #[inline]
    /// must_respond, unless the move before has written it down.
    #[inline]
    fn attacked_now(&self, b: &Board, turn: i8, ply: usize) -> bool {
        if self.qs_threats { if let Some(k) = self.known.get(ply) { if k.0 == b.hash ^ zobrist().turn[turn as usize] && k.0 != 0 { return k.1; } } }
        b.is_in_check(turn) || (self.qs_threats && partner_threatened(b, turn))
    }
    #[inline]
    fn note_attack(&mut self, b: &Board, nt: i8, ply: usize, yes: bool) { if let Some(k) = self.known.get_mut(ply) { *k = (b.hash ^ zobrist().turn[nt as usize], yes); } }
    /// The standing score of a position as the search sees it at its root, in the mover's view.
    pub fn static_now(&mut self, b: &Board, turn: i8) -> f32 {
        self.start_sums();
        self.set_root(b, turn);
        if let Some(x) = &mut self.hx { x.root(b); }
        if let (Some(x), Some(h)) = (&mut self.h2x, &self.h2o) { x.root(h, b); }
        if let (Some(x), Some(w)) = (&mut self.lx, &self.ln) { x.root(w, b); }
        self.nnue_ensure(0, b);
        self.eval_at(b, turn, 0) * if team_of(turn) == TEAM_RY { 1.0 } else { -1.0 }
    }
    fn eval_at(&mut self, b: &Board, turn: i8, ply: usize) -> f32 { self.eval_lazy(b, turn, ply, f32::NEG_INFINITY, f32::INFINITY) }

    /// The score, for a search that only asks how it compares with lo and hi: when the quick part (table, net) is already far
    /// outside, the slow terms of rich.rs are skipped (lazy_margin; they rarely add up to that much).
    fn eval_lazy(&mut self, b: &Board, turn: i8, ply: usize, lo: f32, hi: f32) -> f32 {
        if self.halo_alone() {
            let key = if self.eval_cache.is_empty() { 0 } else { b.hash ^ zobrist().turn[turn as usize] ^ self.tt_salt };
            let at = key as usize & (self.eval_cache.len().max(1) - 1);
            if key != 0 { let e = self.eval_cache[at]; if e.0 == key { self.ecache_hits += 1; return self.eval.snap(e.1); } }
            // the shortcut: the board before is known, and what has been taken since. When that is already far outside the window, the energy is not needed
            if self.halo_skip > 0.0 && ply > 0 && lo > f32::NEG_INFINITY && hi < f32::INFINITY {
                let Searcher { h2o, h2x, .. } = self;
                if let (Some(h), Some(x)) = (h2o, h2x) { if let Some((e, cap, gain)) = x.before(h, b.hash, turn, ply) {
                    let side = if turn & 1 == 0 { 1.0 } else { -1.0 };
                    let est = gain + side * (self.halo_bias[cap as usize & 7] - e / 100.0 * self.halo_k);
                    if est + self.halo_skip <= lo || est - self.halo_skip >= hi { self.skips += 1; return self.eval.snap(est); }
                } }
            }
            let x = self.halo_ply(b, turn, ply) / 100.0 * self.halo_k;
            let v = if turn & 1 == 0 { x } else { -x };
            if key != 0 { self.eval_cache[at] = (key, v); }
            return self.eval.snap(v);
        }
        let rich = self.eval.rich_on();
        if !rich && !self.nnue_active() {
            return self.eval.evaluate_turn(b, turn, self.fast_features);
        }
        // 15: a position that was scored a moment ago (another move order) is not scored again
        let key = if self.eval_cache.is_empty() { 0 } else { b.hash ^ zobrist().turn[turn as usize] ^ self.tt_salt };
        if key != 0 {
            let e = self.eval_cache[key as usize & (self.eval_cache.len() - 1)];
            if e.0 == key { self.ecache_hits += 1; let v = if self.cor_on != 0 { e.1 + self.correction(b, turn, ply, e.1) } else { e.1 }; return self.eval.snap(v); }
        }
        let mut v = if self.net_only() { 0.0 } else if self.sums { let s = self.ps_ensure(ply, b); if self.plain { let t = self.king_look(ply, b); self.eval.evaluate_plain(s, &t) } else if self.kings { let t = self.king_look(ply, b); self.eval.evaluate_turn_sum(b, turn, self.fast_features, s, Some(&t)) } else { self.eval.evaluate_turn_sum(b, turn, self.fast_features, s, None) } } else { self.eval.evaluate_turn_raw(b, turn, self.fast_features) };
        let table = v;
        if self.tn_lazy > 0.0 && self.tn.is_some() && !self.tn_check && ply > 0 && ply < NNUE_STACK && (lo > f32::NEG_INFINITY || hi < f32::INFINITY) {
            // the ply before is known: its score and what the table says the move changed
            let q = self.tn_full[ply - 1];
            if q.0 != 0 && q.0 == self.tp[ply].from && self.tp[ply].hash == b.hash {
                let g = if self.eval.grain > 0.0 { self.eval.grain } else { 1e-6 };
                let est = q.1 + (table - q.2);
                if est + self.tn_lazy <= lo { self.tn_stat[2] += 0; return (((est + self.tn_lazy) / g).round() * g).min(lo); }
                if est - self.tn_lazy >= hi { return (((est - self.tn_lazy) / g).round() * g).max(hi); }
            }
        }
        if self.nnue_active() && (self.tn_small || self.tn.is_none()) {
            if self.lazy_nn > 0.0 && !rich && key == 0 && self.cor_on == 0 {
                // (whatever the net says, the answer is "at most this" or "at least this", and that is already outside the window)
                let g = if self.eval.grain > 0.0 { self.eval.grain } else { 1e-6 };
                if v + self.lazy_nn <= lo { return (((v + self.lazy_nn) / g).round() * g).min(lo); }
                if v - self.lazy_nn >= hi { return (((v - self.lazy_nn) / g).round() * g).max(hi); }
            }
            self.nnue_ensure(ply, b);
            let p = ply.min(NNUE_STACK - 1);
            v += crate::nnue::head4(&self.eval.nnue, &self.nnue_acc[p], turn, crate::nnue::count_pieces(b)) * 10.0;
        }
        if let Some(t) = &self.thr { let c = t.eval(b, turn) * self.tn_mix[1]; v = v * self.tn_mix[0] + if turn & 1 == 0 { c } else { -c }; }
        if self.tn.is_some() {
            if self.thr.is_none() { v *= self.tn_mix[0]; }
            let s = self.tn_score(ply, b, turn) as f32;
            let c = if self.chairs { self.all_chairs(ply, b, turn, s, v, lo, hi) } else { s / 100.0 * self.tn_mix[2] };
            v += if turn & 1 == 0 { c } else { -c };
            if let Some(f) = &self.field {
                if self.field_lazy > 0.0 && (v + self.field_lazy <= lo || v - self.field_lazy >= hi) { self.field_stat[0] += 1; }
                else { self.field_stat[1] += 1; let x = f.eval(b, turn) / 100.0 * self.tn_mix[2]; v += if turn & 1 == 0 { x } else { -x }; }
            }
            if self.halo_mix > 0.0 {
                if self.halo_lazy > 0.0 && (v + self.halo_lazy <= lo || v - self.halo_lazy >= hi) { self.halo_stat[0] += 1; if ply < NNUE_STACK { self.tn_full[ply] = (b.hash, v, table); } return self.eval.snap(v); }
                self.halo_stat[1] += 1;
                { let x = self.halo_ply(b, turn, ply) / 100.0 * self.halo_k; v += self.halo_mix * (if turn & 1 == 0 { x } else { -x } - v); }
            }
            if self.tn_rec > 0 {
                self.tn_recn += 1;
                if self.tn_recn >= self.tn_rec {
                    self.tn_recn = 0;
                    if let Some(net) = &self.tn {
                        let at = self.tn_book.len();
                        self.tn_book.resize(at + 64, 3840);
                        let mut n = 0usize;
                        for o in 0..4usize { for w in 0..4usize { let mut x = b.occ[o][w]; while x != 0 { let i = w * 64 + x.trailing_zeros() as usize; x &= x - 1; if n < 64 { self.tn_book[at + n] = net.input(turn as usize & 3, b.sq[i * 2], o as i8, i) as u16; n += 1; } } } }
                        self.tn_books.push(if turn & 1 == 0 { table } else { -table });
                    }
                }
            }
            if self.tl_on {
                let sg = if turn & 1 == 0 { 1.0f32 } else { -1.0 };
                // (the window as the player to move sees it)
                let (my, need) = if sg > 0.0 { (v, hi) } else { (-v, -lo) };
                let low = if sg > 0.0 { lo } else { -hi };
                if self.tl_mode == 2 {
                    if my > low && my - self.tl_lazy < need {
                        let f = crate::thr::line_facts_of(b, turn, &[1, 3]);
                        let mut c = self.tl[crate::thr::NL];
                        for i in [0usize, 1, 2, 3, 8, 9, 10, 11] { c += self.tl[i] * f[i] as f32; }
                        v += sg * c.clamp(-4.0, 0.0);
                    }
                }
                else if !(self.tl_lazy > 0.0 && (v + self.tl_lazy <= lo || v - self.tl_lazy >= hi)) {
                    let f = crate::thr::line_facts(b, turn);
                    let mut c = self.tl[crate::thr::NL];
                    for i in 0..crate::thr::NL { c += self.tl[i] * f[i] as f32; }
                    v += sg * c.clamp(-4.0, 4.0);
                }
            }
            if ply < NNUE_STACK {
                if self.tn_check {
                    let from = |k: usize| -> Option<f32> { if ply < k { return None; } let mut h = b.hash; for j in 0..k { let x = &self.tp[ply - j]; if x.hash != h { return None; } h = x.from; } let q = self.tn_full[ply - k]; if q.0 != 0 && q.0 == h { Some(q.1 + table - q.2) } else { None } };
                    for (i, e) in [from(1), from(2), Some(table)].iter().enumerate() { if let Some(e) = e { self.tn_hist[i][(((v - e).abs() * 4.0) as usize).min(63)] += 1; } }
                }
                self.tn_full[ply] = (b.hash, v, table);
            }
        }
        if rich {
            self.lazy_all += 1;
            if self.lazy_margin > 0.0 && (v + self.lazy_margin <= lo || v - self.lazy_margin >= hi) {
                self.lazy_skipped += 1;
                return self.eval.snap(v);
            }
            v += self.eval.rich_sum(b) * if self.eval.pst_linear { 1.25 } else { 1.0 };
        }
        // 18, "finish him": a won position gets an objective (eval.rs finish)
        if self.eval.finish > 0.0 && v.abs() > self.eval.finish {
            let us = (v < 0.0) as usize;
            let w = ((v.abs() - self.eval.finish) * 0.5).min(1.0);
            let x = w * crate::eval::finish(b, us);
            v += if us == 0 { x } else { -x };
        }
        if key != 0 { let n = self.eval_cache.len() - 1; self.eval_cache[key as usize & n] = (key, v); }
        if self.cor_on != 0 { v += self.correction(b, turn, ply, v); }
        self.eval.snap(v)
    }

    fn leaf_eval(&mut self, b: &Board, turn: i8, halfmoves: i32, ply: usize, lo: f32, hi: f32) -> f32 {
        self.nodes += 1;
        match position_result(b, halfmoves, self.max_halfmoves) {
            DRAW => 0.0,
            RY_WIN => MATE,
            BG_WIN => -MATE,
            _ => self.eval_lazy(b, turn, ply, lo, hi),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn quiesce(&mut self, b: &mut Board, turn: i8, halfmoves: i32,
               alpha: f32, beta: f32, depth: i32, ply: usize) -> f32 {
        if ply > self.seldepth { self.seldepth = ply; }
        // Game already over (a king was captured): score it exactly like the
        // main search, with mate distance.
        let r = position_result(b, halfmoves, self.max_halfmoves);
        if r != ONGOING {
            self.nodes += 1;
            let p = ply as f32;
            return match r { DRAW => 0.0, RY_WIN => MATE - p, _ => -(MATE - p) };
        }
        // 15: the same position at the end of another line: its result is remembered
        let (a0, b0) = (alpha, beta);
        let qkey = if self.qs_tt && self.use_tt { b.hash ^ zobrist().turn[turn as usize] ^ self.tt_salt } else { 0 };
        if qkey != 0 {
            if let Some(e) = self.tt.probe(qkey) {
                let s = score_from_tt(e.score, ply);
                let ok = match e.bound { Bound::Exact => true, Bound::Lower => s >= beta, Bound::Upper => s <= alpha };
                if ok && e.depth >= 0 && (beta - alpha) <= 2.0 * PVS_EPS { self.nodes += 1; self.qtt_hits += 1; return s; }
            }
        }
        let v = self.quiesce_in(b, turn, halfmoves, alpha, beta, depth, ply);
        if qkey != 0 && !self.aborted() {
            let bound = if v <= a0 { Bound::Upper } else if v >= b0 { Bound::Lower } else { Bound::Exact };
            self.tt.store(qkey, 0, score_to_tt(v, ply), bound, None);
        }
        v
    }

    #[allow(clippy::too_many_arguments)]
    fn quiesce_in(&mut self, b: &mut Board, turn: i8, halfmoves: i32,
               mut alpha: f32, mut beta: f32, depth: i32, ply: usize) -> f32 {
        let maximizing = team_of(turn) == TEAM_RY;
        let (a0, b0) = (alpha, beta);
        let stand = self.leaf_eval(b, turn, halfmoves, ply, alpha, beta);
        if depth <= 0 || self.out_of_time() {
            return stand;
        }
        // 15: so far behind that not even a queen would help
        if self.qs_max > 0 && (if maximizing { alpha - stand } else { stand - beta }) > 13.0 && !(self.qs_threats && self.attacked_now(b, turn, ply)) { return stand; }

        let maximizing = team_of(turn) == TEAM_RY;
        // 4-player rule of thumb: "standing pat" assumes the side to move could
        // just pass. That is false when its own king is attacked, or when its
        // partner's king hangs to the very next player. Then every move is
        // searched instead (these nodes are rare, so the cost is small).
        let urgent = self.qs_threats && self.attacked_now(b, turn, ply);
        if !urgent {
            if maximizing {
                if stand >= beta { return stand; }
                if stand > alpha { alpha = stand; }
            } else {
                if stand <= alpha { return stand; }
                if stand < beta { beta = stand; }
            }
        }

        // Beyond the check plies a normal node only looks at captures, so only
        // captures are generated (same moves, same order, less work).
        let gap = if maximizing { alpha - stand } else { stand - beta };
        let qp = (self.quiesce_depth - depth).clamp(0, 7) as usize;
        let checks_ply = (self.quiesce_depth - depth) < self.qs_checks && gap <= self.q_lim[0][qp];
        // 15: at the check plies only captures and checks are generated too, unless a king is attacked already
        let mut full = urgent || checks_ply;
        let mut cs0: Option<CheckSquares> = None;
        let mut cs1: Option<CheckSquares> = None;
        let calm = self.qs_threats && !urgent;          // (known: the own king is not attacked)
        let mut all = self.qs_buf.get_mut(ply).map_or_else(Vec::new, std::mem::take);
        if urgent { b.legal_moves_into(turn, false, &mut all); } else if checks_ply {
            let nt0 = next_turn(b, turn);
            let cs = b.check_squares(turn, nt0, second_attacker(b, nt0, self.qs_threats));
            if cs.ok {
                b.legal_tactical_into(turn, &cs, self.qs_promo, calm, &mut all);
                full = all.is_empty() && !b.has_legal_move(turn);
                cs0 = Some(cs);
            } else { b.legal_moves_into(turn, calm, &mut all); }
        } else { b.legal_captures_into(turn, calm, &mut all); }
        if self.qs_threats {
            // A king we can take ends the game right now, whatever SEE says
            // (a king is worth 0 in SEE, so the filter below would drop it).
            if all.iter().any(|m| b.get(m.tr, m.tc).0 == KING) {
                self.nodes += 1;
                let p = (ply + 1) as f32;
                return if maximizing { MATE - p } else { -(MATE - p) };
            }
        }
        if full && all.is_empty() {
            // No legal move at all: checkmate or stalemate (no_move_score).
            self.nodes += 1;
            return no_move_score(b, turn, ply);
        }

        // Piece-grabbing filter: keep captures that win material (SEE >= 0),
        // drop losing ones. SEE is computed ONCE per capture here (cached in
        // the pair), never inside a sort comparison -- that was the mistake
        // that tanked the main search, so we don't repeat it in quiescence.
        // In an urgent node every move is kept: captures first, then the rest.
        if urgent {
            let mut scored = std::mem::take(&mut self.sc_buf);
            scored.clear();
            for m in all.iter() { scored.push((*m, if is_capture(b, m) { 100.0 + see_mut(b, m, turn) } else { 0.0 })); }
            scored.sort_by(|a, c| c.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal));
            for (x, q) in all.iter_mut().zip(scored.iter()) { *x = q.0; }
            self.sc_buf = scored;
        } else {
            let need = if self.delta > 0.0 { (if maximizing { alpha - stand } else { stand - beta }) - self.delta } else { 0.0 };
            self.qs_moves(b, turn, &mut all, depth, cs0.as_ref(), need, checks_ply, gap);
            cs1 = cs0;
            if all.is_empty() {
                if let Some(x) = self.qs_buf.get_mut(ply) { *x = all; }
                return stand;
            }
        }
        let moves = all;

        let (mut n_calm, mut n_evade, mut safe) = (0usize, 0usize, !urgent);
        for m in moves.iter() {
            if self.out_of_time() { break; }
            // 15: only the best few captures (checks don't count), and when a king is attacked only a few quiet answers, once one of them holds
            if self.qs_max > 0 && safe {
                if urgent {
                    if !is_capture(b, m) { if n_evade >= self.qs_quiet { continue; } n_evade += 1; } else if n_calm >= self.qs_max + 1 { continue; } else { n_calm += 1; }
                } else if matches!(&cs1, Some(c) if c.ok && m.promo == EMPTY && !b.moves_two(m) && b.gives_check(c, m)) {
                } else if n_calm >= self.qs_max { continue; } else { n_calm += 1; }
            }
            let gives = match &cs1 { Some(c) if c.ok && m.promo == EMPTY && !b.moves_two(m) => Some(b.gives_check(c, m)), _ => None };
            let slot = if self.q_rec && !urgent && (b0 - a0) <= 2.0 * PVS_EPS && a0.abs() < MATE_THRESHOLD && b0.abs() < MATE_THRESHOLD {
                let cap = is_capture(b, m);
                let see = if cap { see_mut(b, m, turn) } else { 0.0 };
                let chk = match &cs1 { Some(c) if c.ok && m.promo == EMPTY && !b.moves_two(m) => b.gives_check(c, m), _ => false };
                let kind = if m.promo != EMPTY { 3 } else if cap { chk as usize } else { 2 };
                let behind = if maximizing { a0 - stand } else { stand - b0 } - see;
                Some(((kind * 8 + ((self.quiesce_depth - depth).clamp(0, 7)) as usize) * 40 + ((behind + 6.0) * 2.0).clamp(0.0, 39.0) as usize, self.nodes))
            } else { None };
            let u = b.make(m, turn);
            let nt = next_turn(b, turn);
            self.fetch_soon(b, nt);
            self.nnue_push(ply, b, &u);
            if let Some(f) = gives { self.note_attack(b, nt, ply + 1, f); }
            let s = self.quiesce(b, nt, halfmoves + 1, alpha, beta, depth - 1, ply + 1);
            b.unmake(u);
            if let Some((k, n0)) = slot { let x = &mut self.q_stat[k]; x[0] += 1; x[1] += if maximizing { s > a0 } else { s < b0 } as u64; x[2] += self.nodes - n0; }
            if urgent && !(if maximizing { s <= -MATE_THRESHOLD } else { s >= MATE_THRESHOLD }) { safe = true; }
            if maximizing {
                if s > alpha { alpha = s; }
                if alpha >= beta { break; }
            } else {
                if s < beta { beta = s; }
                if beta <= alpha { break; }
            }
        }
        if let Some(x) = self.qs_buf.get_mut(ply) { *x = moves; }
        if maximizing { alpha } else { beta }
    }

    /// Moves searched at a normal (non-urgent) quiescence node: captures that
    /// don't lose material (SEE >= 0), best first; and in the first
    /// `qs_checks` quiescence plies also quiet moves that give check or make
    /// the next player's partner's king hang (forcing: they must be answered).
    /// `given`: check_squares when the caller has them already. `need`: a capture must win at least this much (delta pruning).
    #[allow(clippy::too_many_arguments)]
    /// (all = every candidate; afterwards the moves to search, in order)
    fn qs_moves(&mut self, b: &mut Board, turn: i8, all: &mut Vec<Mv>, depth: i32, given: Option<&CheckSquares>, need: f32, checks: bool, gap: f32) {
        let qp = (self.quiesce_depth - depth).clamp(0, 7) as usize;
        let (lim_c, lim_cc) = (self.q_lim[1][qp], self.q_lim[2][qp]);
        let mut late_cs: Option<CheckSquares> = None;
        let mut scored = std::mem::take(&mut self.sc_buf);
        scored.clear();
        // 15: the squares that attack a king are worked out once, instead of playing every quiet move to see
        let own = if given.is_none() && checks { let nt0 = next_turn(b, turn); Some(b.check_squares(turn, nt0, second_attacker(b, nt0, self.qs_threats))) } else { None };
        let cs = if given.is_some() { given } else { own.as_ref() };
        for m in all.iter().copied() {
            if is_capture(b, &m) {
                // (an exchange never brings more than the piece taken: when even that is too little, it is not counted at all)
                if b.see2 {
                    let most = trade_value(b.sq[Board::idx(m.tr, m.tc) * 2]);
                    if gap - most > lim_c.max(lim_cc) || (most < need && !checks) { continue; }
                }
                let s = see_mut(b, &m, turn);
                if s >= 0.0 {
                    // 15: too far behind even after this exchange: not worth its boards (measured: q_stat); a check may be a little further behind
                    if gap - s > lim_c {
                        if gap - s > lim_cc || m.promo != EMPTY { continue; }
                        let c = match &cs { Some(c) => c, None => { if late_cs.is_none() { let nt0 = next_turn(b, turn); late_cs = Some(b.check_squares(turn, nt0, second_attacker(b, nt0, self.qs_threats))); } late_cs.as_ref().unwrap() } };
                        if !(c.ok && !b.moves_two(&m) && b.gives_check(c, &m)) { continue; }
                    }
                    // 15, delta pruning: far behind, a capture that wins too little cannot save the line (a check still may)
                    if s < need && !(checks && matches!(&cs, Some(c) if c.ok && m.promo == EMPTY && b.gives_check(c, &m))) { continue; }
                    scored.push((m, 100.0 + s));
                }
            } else if checks && m.promo == QUEEN && self.qs_promo {
                // 15: a quiet promotion is as good as a capture, if the queen survives
                let u = b.make_lite(&m);
                let lost = b.attacked_by_set(Board::idx(m.tr, m.tc), Board::enemies_of(turn));
                b.unmake_lite(u);
                if !lost { scored.push((m, 108.5)); }
            } else if checks && m.promo == EMPTY {
                let quick = match &cs { Some(c) if c.ok && !b.moves_two(&m) => Some(b.gives_check(c, &m)), _ => None };
                let forcing = match quick {
                    Some(f) => f,
                    None => {
                        let u = b.make_lite(&m);
                        let nt = next_turn(b, turn);
                        let f = b.is_in_check(nt)
                            || (self.qs_threats && partner_threatened(b, nt));
                        b.unmake_lite(u);
                        f
                    }
                };
                if forcing { scored.push((m, 50.0)); }
            }
        }
        scored.sort_by(|a, c| c.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        all.clear();
        all.extend(scored.iter().map(|x| x.0));
        self.sc_buf = scored;
    }

    /// Same as quiesce, but also returns the position at the end of the
    /// principal variation (the quiet "leaf" whose static eval is the score).
    /// Used only to build tuning data (Deep Thought-style comparison training).
    #[allow(clippy::too_many_arguments)]
    pub fn qsearch_leaf(&mut self, b: &mut Board, turn: i8, halfmoves: i32,
                        mut alpha: f32, mut beta: f32, depth: i32, ply: usize) -> (f32, Board) {
        let r = position_result(b, halfmoves, self.max_halfmoves);
        if r != ONGOING {
            let p = ply as f32;
            return (match r { DRAW => 0.0, RY_WIN => MATE - p, _ => -(MATE - p) }, b.clone());
        }
        let stand = self.eval.evaluate_turn(b, turn, self.fast_features);
        if depth <= 0 { return (stand, b.clone()); }
        let maximizing = team_of(turn) == TEAM_RY;
        let urgent = self.qs_threats && must_respond(b, turn);
        let mut best_leaf: Option<Board> = None;
        if !urgent {
            if maximizing {
                if stand >= beta { return (stand, b.clone()); }
                if stand > alpha { alpha = stand; }
            } else {
                if stand <= alpha { return (stand, b.clone()); }
                if stand < beta { beta = stand; }
            }
            best_leaf = Some(b.clone());
        }
        let all = b.legal_moves(turn);
        if self.qs_threats {
            if let Some(m) = all.iter().find(|m| b.get(m.tr, m.tc).0 == KING) {
                let m = *m;
                let u = b.make(&m, turn);
                let leaf = b.clone();
                b.unmake(u);
                let p = (ply + 1) as f32;
                return (if maximizing { MATE - p } else { -(MATE - p) }, leaf);
            }
        }
        if all.is_empty() {
            // No legal move: checkmate or stalemate (no_move_score).
            return (no_move_score(b, turn, ply), b.clone());
        }
        let moves: Vec<Mv> = if urgent {
            let mut scored: Vec<(Mv, f32)> = all.into_iter()
                .map(|m| { let s = if is_capture(b, &m) { 100.0 + see_mut(b, &m, turn) } else { 0.0 }; (m, s) })
                .collect();
            scored.sort_by(|a, c| c.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            scored.into_iter().map(|(m, _)| m).collect()
        } else {
            let mut all = all;
            self.qs_moves(b, turn, &mut all, depth, None, 0.0, (self.quiesce_depth - depth) < self.qs_checks, -99.0);
            all
        };
        for m in moves.iter() {
            let u = b.make(m, turn);
            let nt = next_turn(b, turn);
            let (s, leaf) = self.qsearch_leaf(b, nt, halfmoves + 1, alpha, beta, depth - 1, ply + 1);
            b.unmake(u);
            if maximizing {
                if s > alpha { alpha = s; best_leaf = Some(leaf); }
                if alpha >= beta { break; }
            } else {
                if s < beta { beta = s; best_leaf = Some(leaf); }
                if beta <= alpha { break; }
            }
        }
        let v = if maximizing { alpha } else { beta };
        (v, best_leaf.unwrap_or_else(|| b.clone()))
    }

    /// Quiescence score of a position (RY-relative), no clock.
    pub fn qscore(&mut self, b: &Board, turn: i8, halfmoves: i32) -> f32 {
        self.deadline = None;
        let mut bb = b.clone();
        let qd = self.quiesce_depth;
        self.quiesce(&mut bb, turn, halfmoves, -INF, INF, qd, 0)
    }

    /// For every legal move of `turn`: the quiescence score after it and the
    /// quiet leaf position its score comes from.
    pub fn move_leaves(&mut self, b: &Board, turn: i8, halfmoves: i32, qdepth: i32)
        -> Vec<(Mv, f32, Board)>
    {
        self.deadline = None;
        let mut board = b.clone();
        let moves = board.legal_moves(turn);
        let mut out = Vec::with_capacity(moves.len());
        for m in moves.iter() {
            let u = board.make(m, turn);
            let nt = next_turn(&board, turn);
            let (s, leaf) = self.qsearch_leaf(&mut board, nt, halfmoves + 1, -INF, INF, qdepth, 1);
            board.unmake(u);
            out.push((*m, s, leaf));
        }
        out
    }
    /// are the two kings of this side (true: Red and Yellow) out of the fire?
    #[inline(always)]
    fn cool(&mut self, b: &Board, turn: i8, ry: bool, ply: usize) -> bool {
        if self.bold_t[1] < 1e8 {
            let [lo, hi] = self.bold_t;
            let Searcher { h2o, h2x, .. } = self;
            if let (Some(w), Some(x)) = (h2o, h2x) { if let Some(t) = x.temperature(w, b, turn, ply) { if t < lo || t > hi { self.bold_n[2] += 1; return false; } } }
        }
        if self.bold_heat >= 99 { return true; }
        let k = if ry { 0 } else { 1 };
        let Searcher { h2o, h2x, .. } = self;
        let ok = match (h2o, h2x) { (Some(w), Some(x)) => { let a = x.heat(w, b, ply); a[k].max(a[k + 2]) <= self.bold_heat } _ => true };
        if !ok { self.bold_n[2] += 1; }
        ok
    }

    #[allow(clippy::too_many_arguments)]
    fn alphabeta(&mut self, b: &mut Board, turn: i8, halfmoves: i32,
                 depth: i32, mut alpha: f32, mut beta: f32,
                 ply: usize, allow_null: bool) -> f32 {
        if ply > self.seldepth { self.seldepth = ply; }
        let r = position_result(b, halfmoves, self.max_halfmoves);
        if r != ONGOING {
            self.nodes += 1;
            // Mate-distance: closer mates score higher (subtract ply from the
            // magnitude) so the engine prefers the FASTEST checkmate and, when
            // losing, delays being mated as long as possible.
            let p = ply as f32;
            return match r {
                DRAW => 0.0,
                RY_WIN => MATE - p,
                _ => -(MATE - p),
            };
        }

        if depth <= 0 {
            return self.quiesce(b, turn, halfmoves, alpha, beta, self.quiesce_depth, ply);
        }
        if self.out_of_time() {
            return self.leaf_eval(b, turn, halfmoves, ply, alpha, beta);
        }

        let maximizing = team_of(turn) == TEAM_RY;
        let alpha_orig = alpha;
        let beta_orig = beta;

        // Board keeps its own incremental hash, so this is O(1) now.
        let key = if self.use_tt {
            b.hash ^ zobrist().turn[turn as usize] ^ self.tt_salt
        } else { 0 };

        let excluded = if ply < self.excluded.len() { self.excluded[ply] } else { None };
        let mut tt_move: Option<Mv> = None;
        let mut tt_hit: Option<(i32, f32, Bound)> = None;
        if self.use_tt && excluded.is_none() {
            if let Some(e) = self.tt.probe(key) {
                tt_move = e.best;
                tt_hit = Some((e.depth, score_from_tt(e.score, ply), e.bound));
                if e.depth >= depth {
                    let sc = score_from_tt(e.score, ply);
                    match e.bound {
                        Bound::Exact => return sc,
                        Bound::Lower => { if sc > alpha { alpha = sc; } }
                        Bound::Upper => { if sc < beta { beta = sc; } }
                    }
                    if alpha >= beta { return sc; }
                } else if self.tt_less > 0 && ply > 0 && e.depth + self.tt_less >= depth && e.depth > 0 && (beta - alpha) <= 2.0 * PVS_EPS && alpha.abs() < MATE_THRESHOLD && beta.abs() < MATE_THRESHOLD {
                    // bold: a look that was a little too shallow, but the case is clear
                    let sc = score_from_tt(e.score, ply);
                    let m = self.tt_m * (depth - e.depth) as f32;
                    if sc.abs() < MATE_THRESHOLD && (e.bound != Bound::Upper && sc - m >= beta || e.bound != Bound::Lower && sc + m <= alpha) { let up = sc - m >= beta; if self.cool(b, turn, up, ply) { self.bold_n[1] += 1; return sc; } }
                }
            }
        }

        // "In check" for 4 players: our own king is attacked, or our partner's
        // king hangs to the next player. Either way passing (null move) or
        // reducing moves here would be a blunder.
        let in_check = self.attacked_now(b, turn, ply);

        // Reverse futility: the side to move is so far past the bound that
        // a shallow search would not bring the score back (not in check, not
        // in a full-window node, not near mate scores).
        let null_window = (beta - alpha) <= 2.0 * PVS_EPS || alpha <= -INF * 0.5 || beta >= INF * 0.5;
        if self.rfp_margin > 0.0 && depth <= self.rfp_depth && !in_check && ply > 0 && excluded.is_none()
            && (beta - alpha) <= 2.0 * PVS_EPS
            && alpha.abs() < MATE_THRESHOLD && beta.abs() < MATE_THRESHOLD {
            let se = self.eval_at(b, turn, ply);
            let m = self.rfp_margin * depth as f32;
            if maximizing {
                if se - m >= beta && self.cool(b, turn, true, ply) { self.bold_n[0] += 1; return se - m; }
            } else if se + m <= alpha && self.cool(b, turn, false, ply) {
                self.bold_n[0] += 1;
                return se + m;
            }
        }
        let _ = null_window;

        // Razoring: far below the bound near the leaves -> quiescence decides.
        if self.razor_margin > 0.0 && depth <= 2 && !in_check && ply > 0 && excluded.is_none()
            && alpha.abs() < MATE_THRESHOLD && beta.abs() < MATE_THRESHOLD {
            let se = self.eval_at(b, turn, ply);
            let m = self.razor_margin * depth as f32;
            let qd = self.quiesce_depth;
            if maximizing && se + m <= alpha {
                let v = self.quiesce(b, turn, halfmoves, alpha - PVS_EPS, alpha, qd, ply);
                if v < alpha { return v; }
            } else if !maximizing && se - m >= beta {
                let v = self.quiesce(b, turn, halfmoves, beta, beta + PVS_EPS, qd, ply);
                if v > beta { return v; }
            }
        }

        // Internal iterative reduction: without a table move this node's move
        // ordering is poor; search it one ply shallower.
        let cuts = self.cn_red > 0 || self.cn_iir > 0 || self.lmr_cut != 0.0;
        let cut_here = cuts && self.cut.get(ply).copied().unwrap_or(false) && (beta_orig - alpha_orig) <= 2.0 * PVS_EPS;
        let depth = if self.iir && depth >= self.iir_min && tt_move.is_none() { depth - 1 - if cut_here && depth > self.iir_min { self.cn_iir } else { 0 } } else { depth };

        // Null move: hand the opponents a free turn; if we're still winning,
        // this branch can be cut.
        let node_eval = if (self.nm_eval < 900.0 || self.cap_fut > 0.0 || self.red_mode > 0 || self.adv_yes || self.rec_rate > 0 || self.hr_on & 2 != 0) && !in_check && ply > 0 && alpha.abs() < MATE_THRESHOLD && beta.abs() < MATE_THRESHOLD {
            let se = self.eval_at(b, turn, ply);
            Some(match tt_hit { Some((_, ts, tb)) if self.tt_eval && ts.abs() < MATE_THRESHOLD && (tb == Bound::Exact || (tb == Bound::Lower && ts > se) || (tb == Bound::Upper && ts < se)) => ts, _ => se })
        } else { None };
        // is the score of the side to move better or worse than at its team's last turn, two plies ago?
        let mut trend = 0i32;
        let mut better = f32::NAN;                      // (how much better for the side to move than at its team's last turn, score units)
        if (self.red_mode > 0 || self.adv_yes || self.rec_rate > 0 || self.hr_on & 2 != 0 || self.lmp_imp != 0.0 || self.lmr_imp != 0.0 || self.cliff[3] > 0.0) && ply < self.evals.len() {
            self.evals[ply] = node_eval.unwrap_or(f32::NAN);
            if ply >= 2 {
                let d = (self.evals[ply] - self.evals[ply - 2]) * if maximizing { 1.0 } else { -1.0 };
                if d > 1.9 { trend = 1; } else if d < -1.9 { trend = -1; }
                better = d;
            }
        }
        let up = if better.is_nan() { 0.0 } else { (better / 3.0).clamp(-1.0, 1.0) };
        let wild = if self.cliff[3] > 0.0 && ply < self.evals.len() {
            let e = |k: usize| -> f32 { if ply >= k { self.evals[ply - k] } else { f32::NAN } };
            let mut j = -1.0f32;
            for x in [(e(0) - e(1)).abs(), (e(0) - e(2)).abs(), (e(1) - e(3)).abs()] { if x.is_finite() && x > j { j = x; } }
            if j >= 0.0 { ((j + 0.4) / (self.cliff[3] + 0.4)).log2().clamp(-1.5, 1.5) } else { 0.0 }
        } else { 0.0 };
        let nm_ok = self.nm_eval >= 900.0 || match node_eval {
            Some(se) => (beta - alpha) <= 2.0 * PVS_EPS && if maximizing { se >= beta - self.nm_eval } else { se <= alpha + self.nm_eval },
            None => (beta - alpha) <= 2.0 * PVS_EPS,
        };
        if self.use_null_move && allow_null && depth >= 3 && !in_check && nm_ok {
            if ply + 1 < self.ext_used.len() { self.ext_used[ply + 1] = self.ext_used[ply]; }
            let r_red = self.null_base + depth / self.null_div + if self.nm_ev > 0.0 { node_eval.map_or(0, |se| (self.nm_ev * if maximizing { se - beta } else { alpha - se }).clamp(0.0, 3.0) as i32) } else { 0 };
            let nt = next_turn(b, turn);
            if ply + 1 < self.prev_cap.len() { self.prev_cap[ply + 1] = -1; }
            if ply + 1 < self.cur_move.len() { self.cur_move[ply + 1] = None; }
            if ply + 1 < self.cur_pc.len() { self.cur_pc[ply + 1] = NO_PC; }
            self.nnue_pass(ply, b);
            if let Some(x) = self.cut.get_mut(ply + 1) { *x = false; }
            let score = self.alphabeta(b, nt, halfmoves + 1,
                                       depth - 1 - r_red, alpha, beta,
                                       ply + 1, false);
            if maximizing {
                if score >= beta { return score; }
            } else if score <= alpha {
                return score;
            }
        }

        // ProbCut: a good capture that beats the bound by a margin in a
        // shallower search makes this node a cut (checked on quiescence first).
        if self.probcut_margin > 0.0 && depth >= 5 && !in_check && ply > 0 && excluded.is_none()
            && alpha.abs() < MATE_THRESHOLD && beta.abs() < MATE_THRESHOLD {
            let rb = if maximizing { beta + self.probcut_margin } else { alpha - self.probcut_margin };
            let mut caps = b.legal_captures_calm(turn, true);
            caps.sort_by_cached_key(|m| -mvv_lva(b, m));
            let qd = self.quiesce_depth;
            self.nnue_ensure(ply, b);
            for cm in caps.iter().take(4) {
                if see_mut(b, cm, turn) < 0.0 { continue; }
                let u = b.make(cm, turn);
                self.nnue_push(ply, b, &u);
                if ply + 1 < self.cur_move.len() { self.cur_move[ply + 1] = Some(*cm); }
                let nt = next_turn(b, turn);
                let (wa, wb) = if maximizing { (rb - PVS_EPS, rb) } else { (rb, rb + PVS_EPS) };
                let q = self.quiesce(b, nt, halfmoves + 1, wa, wb, qd, ply + 1);
                let pass = if maximizing { q >= rb } else { q <= rb };
                let v = if pass { self.alphabeta(b, nt, halfmoves + 1, depth - 4, wa, wb, ply + 1, true) } else { q };
                b.unmake(u);
                if maximizing && v >= rb { return v; }
                if !maximizing && v <= rb { return v; }
            }
        }

        let mut moves = self.mv_buf.get_mut(ply).map_or_else(Vec::new, std::mem::take);
        b.legal_moves_into(turn, !in_check, &mut moves);

        if moves.is_empty() {
            // Chess.com Teams rules: no legal move on your turn is checkmate
            // (in check: your team loses now) or stalemate (a draw).
            self.nodes += 1;
            return no_move_score(b, turn, ply);
        }
        // extra extensions (ext_mode): only one legal move; recapture square
        let single_reply = (self.ext_mode & 1) != 0 && moves.len() == 1;
        let recap_sq: i16 = if (self.ext_mode & 2) != 0 && ply < self.prev_cap.len() {
            self.prev_cap[ply]
        } else { -1 };

        let look = self.adv_depth > 0 && depth >= self.adv_depth && depth <= self.adv_top && excluded.is_none() && moves.len() > 1 && self.adv.is_some();
        let late = look && self.adv_late && moves.len() > 3 && (!self.adv_yes || !in_check) && self.pol_depth == 0 && !self.fcm.on;
        let look = look && !self.adv_late;
        let feel_node = self.feel_in > 0 && depth >= self.feel_in && ply > 0 && excluded.is_none() && moves.len() > 1 && self.feel.is_some() && alpha.abs() < MATE_THRESHOLD && beta.abs() < MATE_THRESHOLD;
        let plain = self.staged > 0 && !feel_node && self.hist2 && !look && (!late || !self.adv_yes || self.adv_mix > 100.0) && excluded.is_none() && ply > 0 && self.pol_depth == 0 && !self.fcm.on && self.rec_rate == 0 && self.m_lim.is_none() && !self.q_rec && self.beam_k == 0;
        let mut quiet_from = usize::MAX;                // (staged) from this place on: the quiet moves, not looked at yet
        if plain { quiet_from = self.order_front(b, &mut moves, ply, tt_move, turn); }
        else if look && self.adv_order == 1 { } else if self.hist2 { self.order2(b, &mut moves, ply, tt_move, turn); } else { self.order(b, &mut moves, ply, tt_move, turn); }
        self.nodes += 1;

        // 18: the feelings of this node's moves (search units, the mover's view), in the order in which they are tried
        let mut reward: Vec<f32> = Vec::new();
        if feel_node {
            if let Some((net, _, clip)) = self.feel.clone() {
                let (mut fx, mut sc) = (std::mem::take(&mut self.adv_fx), std::mem::take(&mut self.adv_sc));
                crate::adv::facts(b, turn, &moves, &self.eval, &mut fx);
                net.scores(b, turn, &moves, &fx, &mut sc);
                let mut o = sc.clone();
                o.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
                let mid = (o[(o.len() - 1) / 2] + o[o.len() / 2]) * 0.5;
                let k = self.feel_in_k * 1.25;
                reward = sc.iter().map(|x| ((x - mid) * net.scale).clamp(-clip, clip) * k).collect();
                self.adv_fx = fx;
                self.adv_sc = sc;
                self.feel_in_n += 1;
            }
        }

        // 12.8: the NNUE-style diffuser orders this node's moves; pol_lp = ln(probability) of each
        let mut pol_lp: Vec<f32> = Vec::new();
        if self.pol_depth > 0 && depth >= self.pol_depth && excluded.is_none() && moves.len() > 1 && self.policy.is_some() {
            let net = self.policy.clone().unwrap();
            let with = depth >= self.pol_facts && net.fh > 0;
            let mut sc: Vec<f32> = Vec::with_capacity(moves.len());
            if with {
                let f = self.move_features(b, turn, &moves);
                net.scores(b, turn, &moves, Some(&f), &mut sc);
            } else {
                net.scores(b, turn, &moves, None, &mut sc);
            }
            self.pol_calls[with as usize] += 1;
            if self.node_limit > 0 { self.nodes += self.pol_cost[with as usize]; }
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let z: f32 = sc.iter().map(|s| (s - mx).exp()).sum::<f32>().ln() + mx;
            let kl = if ply < MAX_PLY { self.killers[ply] } else { [None, None] };
            let mut v: Vec<(f32, Mv, f32)> = moves.iter().enumerate().map(|(i, m)| {
                let lp = sc[i] - z;
                let cap = is_capture(b, m);
                let key = if self.pol_mode == 0 { i as f32 }
                    else if Some(*m) == tt_move { -1.0e9 }
                    else if self.pol_mode == 3 && (cap || m.promo != EMPTY || Some(*m) == kl[0] || Some(*m) == kl[1]
                        || self.history[Searcher::hist_idx(m)] > 0) { -1.0e6 + i as f32 }
                    else if self.pol_mode == 2 && (cap || m.promo != EMPTY) { -1.0e6 + i as f32 }   // as before: captures first
                    else { -lp - if Some(*m) == kl[0] { 1.5 } else if Some(*m) == kl[1] { 1.0 } else { 0.0 } };
                (key, *m, lp)
            }).collect();
            v.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));       // stable
            moves = v.iter().map(|x| x.1).collect();
            pol_lp = v.iter().map(|x| x.2).collect();
        }

        // 15: the light net says what each move brings compared to the position as it stands (pawns, mover's view). It orders the moves; the shortcut: is the
        // node decided already (best number far above or far below what is needed)? And below: which moves can't reach what is needed?
        let mut adv_loss: Vec<f32> = Vec::new();
        let mut adv_need = f32::NEG_INFINITY;           // a move whose loss against the best one is over this can't reach the bound
        let mut adv_floor = f32::NEG_INFINITY;          // what the skipped moves could have brought at most (mover's view)
        let mut adv_base = 0.0f32;
        if look {
            if let Some(net) = self.adv.clone() {
                let (mut fx, mut sc) = (std::mem::take(&mut self.adv_fx), std::mem::take(&mut self.adv_sc));
                crate::adv::facts(b, turn, &moves, &self.eval, &mut fx);
                net.scores(b, turn, &moves, &fx, &mut sc);
                self.adv_calls += 1;
                if self.node_limit > 0 { self.nodes += self.adv_cost; }
                let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                if depth <= self.adv_max && !in_check && ply > 0 && (beta - alpha) <= 2.0 * PVS_EPS && alpha.abs() < MATE_THRESHOLD && beta.abs() < MATE_THRESHOLD {
                    let sign = if maximizing { 1.0f32 } else { -1.0 };
                    let (lo, hi) = if maximizing { (alpha, beta) } else { (-beta, -alpha) };
                    let d1 = (depth - 1) as f32;
                    // (all of it in pawns on the straight scale: the squeezed scale 10 * tanh(e / 8) is undone first)
                    let lin = self.eval.pst_linear;
                    let (lo, hi) = (pawns(lo, lin), pawns(hi, lin));
                    let top = pawns(sign * self.eval_at(b, turn, ply), lin) + mx * net.scale;
                    let v = top - (self.adv_stop[0] + self.adv_stop[1] * d1);
                    if v >= hi { self.adv_stat[0] += 1; self.adv_fx = fx; self.adv_sc = sc; return sign * unpawns(v, lin); }
                    let v = top + (self.adv_low[0] + self.adv_low[1] * d1);
                    if v <= lo { self.adv_stat[1] += 1; self.adv_fx = fx; self.adv_sc = sc; return sign * unpawns(v, lin); }
                    adv_base = top + (self.adv_fut[0] + self.adv_fut[1] * d1);
                    adv_need = lo;
                }
                let kl = if ply < MAX_PLY { self.killers[ply] } else { [None, None] };
                let mut v: Vec<(f32, Mv, f32)> = moves.iter().enumerate().map(|(i, m)| {
                    let l = (mx - sc[i]) * net.scale;
                    let key = if self.adv_order == 0 { i as f32 } else if Some(*m) == tt_move { -1.0e9 }
                        else { l - if Some(*m) == kl[0] { 0.8 } else if Some(*m) == kl[1] { 0.6 } else { 0.0 } - ((1.0 + self.history[Searcher::hist_idx(m)].max(0) as f32).ln() * 0.06).min(0.6) };
                    (key, *m, l)
                }).collect();
                v.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));       // stable
                moves = v.iter().map(|x| x.1).collect();
                adv_loss = v.iter().map(|x| x.2).collect();
                self.adv_fx = fx;
                self.adv_sc = sc;
            }
        }

        // FCM-AB: every move's concepts are the map's A0; its settled outputs
        // re-order the moves and decide extension, reduction and pruning below.
        let fcm_on = self.fcm.on && depth >= self.fcm.min_depth && excluded.is_none() && moves.len() > 1;
        let mut fcm_out: Vec<[f32; fcm::FCM_OUT]> = Vec::new();
        if fcm_on {
            let node = fcm::node_concepts(b, turn, depth, in_check);
            let qs = self.qs_threats;
            let n = moves.len() as f32;
            let mut a0s: Vec<[f32; fcm::FCM_IN]> = moves.iter().map(|m| fcm::move_concepts(b, turn, m, &node, qs)).collect();
            if self.fcm.use_q {
                let q = self.fcm_qafter(b, turn, halfmoves, &moves, ply);
                for (a, r) in a0s.iter_mut().zip(fcm::qrel_from(&q)) { a[fcm::QREL] = r; }
            }
            let mut scored: Vec<(f32, Mv, [f32; fcm::FCM_OUT])> = Vec::with_capacity(moves.len());
            for (rank, m) in moves.iter().enumerate() {
                let a0 = a0s[rank];
                let out = self.fcm.run(&a0);
                let key = if Some(*m) == tt_move { -1e9 }
                          else { rank as f32 - self.fcm.k_prio * n * (out[fcm::OUT_PRIO] - 0.5) };
                scored.push((key, *m, out));
            }
            scored.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));   // stable
            moves = scored.iter().map(|x| x.1).collect();
            fcm_out = scored.iter().map(|x| x.2).collect();
        }

        // Singular extension: is the table move clearly the only good move?
        // Search every other move at half depth against a bound just below the
        // table score; if none reaches it, the table move gets one ply more.
        let mut singular = false;
        if self.se_depth > 0 && depth >= self.se_depth && excluded.is_none() && ply > 0
            && ply + 1 < self.excluded.len() && moves.len() > 1 {
            if let (Some(tm), Some((td, ts, tb))) = (tt_move, tt_hit) {
                let usable = td >= depth - 3 && ts.abs() < MATE_THRESHOLD
                    && match tb { Bound::Exact => true, Bound::Lower => maximizing, Bound::Upper => !maximizing };
                if usable && moves.contains(&tm) {
                    let sdepth = (depth - 1) / 2;
                    self.excluded[ply] = Some(tm);
                    let s = if maximizing {
                        let sb = ts - self.se_margin;
                        self.alphabeta(b, turn, halfmoves, sdepth, sb - PVS_EPS, sb, ply, false)
                    } else {
                        let sb = ts + self.se_margin;
                        self.alphabeta(b, turn, halfmoves, sdepth, sb, sb + PVS_EPS, ply, false)
                    };
                    self.excluded[ply] = None;
                    singular = if maximizing { s < ts - self.se_margin } else { s > ts + self.se_margin };
                }
            }
        }

        // Near the leaves, the static eval tells which quiet moves are hopeless.
        let static_eval = if self.pruning > 0 && depth <= self.fut_depth && !in_check {
            if self.tt_eval { node_eval.unwrap_or_else(|| self.eval_at(b, turn, ply)) } else { self.eval_at(b, turn, ply) }
        } else { 0.0 };

        // 15: which captures lose material (exchange value below zero), before any move is made
        let (mut cap_bad, mut cap_bad2) = self.bad_caps(b, &moves, turn, depth, ply, in_check);

        let mut best_move: Option<Mv> = None;
        let mut best = if maximizing { -INF } else { INF };

        // reduction polynomial: values that are the same for every move here
        let poly = self.lmr_poly_on && self.use_lmr && self.pruning > 0 && depth >= 3 && !in_check;
        let poly_danger = if poly && self.lmr_poly[10] != 0.0 { fcm::king_danger(b, turn, in_check) } else { 0.0 };
        let poly_sharp = if poly && self.lmr_poly[12] != 0.0 && self.nnue_active() {
            self.nnue_ensure(ply, b);
            crate::nnue::sharp4(&self.eval.nnue, &self.nnue_acc[ply.min(NNUE_STACK - 1)], turn)
        } else { 0.0 };
        let poly_pv = (beta_orig - alpha_orig) > 2.0 * PVS_EPS;
        let poly_killers = if ply < MAX_PLY { self.killers[ply] } else { [None, None] };
        let poly_counter = if poly {
            self.cur_move.get(ply).copied().flatten().and_then(|p| code_mv(self.counter[Searcher::hist_idx(&p)]))
        } else { None };

        self.nnue_ensure(ply, b);
        let mut n_quiet = 0usize;
        let mut tried: Vec<Mv> = self.tr_buf.get_mut(ply).map_or_else(Vec::new, std::mem::take);
        tried.clear();
        let mut costs: Vec<u32> = self.tn_buf.get_mut(ply).map_or_else(Vec::new, std::mem::take);
        costs.clear();
                let nt0 = next_turn(b, turn);
        let cs = b.check_squares(turn, nt0, second_attacker(b, nt0, self.qs_threats));      // 15: see qs_moves
        // 15: one node in many teaches the net: every move gets its full search, and the net later sees which ones were good enough
        if self.rec_rate > 0 && !self.rec_busy && depth >= 2 && depth <= 8 && ply > 0 && !in_check && excluded.is_none() && moves.len() > 3 && (beta - alpha) <= 2.0 * PVS_EPS
            && alpha.abs() < MATE_THRESHOLD && beta.abs() < MATE_THRESHOLD && self.rec_y.len() < self.rec_cap {
            self.rec_rng ^= self.rec_rng << 13; self.rec_rng ^= self.rec_rng >> 7; self.rec_rng ^= self.rec_rng << 17;
            if (self.rec_rng >> 20) % (self.rec_rate >> (depth - 2)).max(1) as u64 == 0 { self.label_node(b, turn, halfmoves, depth, alpha, beta, ply, &moves); }
        }
        let mut late_num: Vec<f32> = Vec::new();        // the late look: what each move should bring (standing score + number, corrected; pawns, mover's view)
        let mut late_need = 0.0f32;
        let mut abd_tips = 0usize;                      // (ABD only adds) the moves 1 to this one are its favourites
        let mut first_child = 0u64;                     // the position after the first move: its table entry knows the reply that refuted it
        let mut late_skip = false;
        let mut ranks: Vec<u16> = Vec::new();           // (staged) the places the quiet moves have in the full order, once some have been taken out ...
        let mut ranks_from = usize::MAX;                // ... from this place on
        // so many quiet moves are looked at here
        let lmp_q = (if (beta_orig - alpha_orig) > 2.0 * PVS_EPS { self.lmp_pv + (depth * depth) as f32 } else { self.lmp_base + (depth * depth) as f32 / self.lmp_div }) * (1.0 + self.lmp_imp * up + self.cliff[1] * wild);
        let mut floor = f32::NEG_INFINITY;              // (16, mover's view) what the skipped moves could still bring
        let (sg, low) = if maximizing { (1.0f32, alpha_orig) } else { (-1.0, -beta_orig) };
        let mut at = 0usize;
        let mut quiets = 0u8;                           // ... 0 = not looked at yet, 1 = in order, 2 = in order and the hopeless ones are out
        while at < moves.len() {
            // 18: ABD's late look needs every move in the usual order, but only now that the first move did not end the node
            if late && plain && at == 1 && quiets < 2 {
                if quiets == 0 && quiet_from < moves.len() { self.order_quiets(b, &mut moves, quiet_from.max(1), ply, turn, &cs, None, &mut ranks); }
                ranks.clear();
                ranks_from = usize::MAX;
                quiets = 2;
            }
            if quiets < 2 && at >= quiet_from {
                // how many plain quiet moves will the rules below still let through? (none before the first move, in check, or while everything gets mated)
                let mated = self.mate_guard && if maximizing { best <= -MATE_THRESHOLD } else { best >= MATE_THRESHOLD };
                let mut left = None;
                let had = moves.len();
                let mut hope = low;                     // what the moves taken out here could bring
                if at > 0 && !in_check && self.pruning > 0 && cs.ok && !mated {
                    let margin = self.fut_margin * depth as f32 * (1.0 + self.cliff[0] * wild);
                    if depth <= self.fut_depth { hope = sg * static_eval + margin; }
                    let hopeless = depth <= self.fut_depth && if maximizing { static_eval + margin <= alpha } else { static_eval - margin >= beta };
                    if hopeless { left = Some(0); } else { hope = low; }
                    if hopeless && self.floor & 1 == 0 || !hopeless && self.floor & 2 == 0 { hope = f32::NEG_INFINITY; }
                    if hopeless { }
                    else if self.lmp_div > 0.0 && self.lmp_on {
                        let q = lmp_q;
                        let n = (q - n_quiet as f32).ceil().max(0.0) as usize;
                        left = Some(if self.qsee > 0 && n > 0 { 2 * n + 2 } else { n });
                    }
                }
                if quiets == 0 {
                    self.order_quiets(b, &mut moves, at, ply, turn, &cs, left, &mut ranks);
                    if !ranks.is_empty() { ranks_from = at; }
                    quiets = if left.is_some() { 2 } else { 1 };
                }
                else if let Some(n) = left {
                    // (they are in order already)
                    let mut seen = 0usize;
                    let mut k = at;
                    ranks.clear();
                    for j in at..moves.len() {
                        let m = moves[j];
                        if self.forcing(b, &cs, &m, turn) || { seen += 1; seen <= n } { moves[k] = m; k += 1; ranks.push(j as u16); }
                    }
                    moves.truncate(k);
                    ranks_from = at;
                    quiets = 2;
                }
                if moves.len() < had && self.floor > 0 { floor = floor.max(hope); }
                if at >= moves.len() { break; }
            }
            let i = if at >= ranks_from { ranks[at - ranks_from] as usize } else { at };
            at += 1;
            if late && i == 1 {
                if let Some(net) = self.adv.clone() {
                    let (mut fx, mut sc) = (std::mem::take(&mut self.adv_fx), std::mem::take(&mut self.adv_sc));
                    crate::adv::facts(b, turn, &moves, &self.eval, &mut fx);
                    if !self.adv_yes { net.scores(b, turn, &moves, &fx, &mut sc); }
                    self.adv_calls += 1;
                    if self.node_limit > 0 { self.nodes += self.adv_cost; }
                    let sign = if maximizing { 1.0f32 } else { -1.0 };
                    let lin = self.eval.pst_linear;
                    let mut base = pawns(sign * self.eval_at(b, turn, ply), lin);
                    late_need = pawns(if maximizing { alpha } else { -beta }, lin);
                    late_skip = depth <= self.adv_max && !in_check && ply > 0 && (beta_orig - alpha_orig) <= 2.0 * PVS_EPS && alpha.abs() < MATE_THRESHOLD && beta.abs() < MATE_THRESHOLD;
                    if self.adv_yes {
                        let refuted = if first_child != 0 { self.tt.probe(first_child).and_then(|e| e.best) } else { None };
                        self.late_facts(b, turn, &moves, depth, ply, base - late_need, pawns(sign * best, lin) - late_need, refuted, &mut fx);
                        net.scores(b, turn, &moves, &fx, &mut sc);
                        base = 0.0;
                        late_need = 0.0;
                    } else if best.abs() < MATE_THRESHOLD { base += self.adv_rho * (pawns(sign * best, lin) - base - sc[0]).clamp(-5.0, 5.0); }
                    let mix = if self.adv_yes && self.adv_mix <= 100.0 { 0.0 } else { self.adv_mix };
                    let mut v: Vec<(f32, Mv, f32, usize)> = (1..moves.len()).map(|k| (mix * (1.0 + k as f32).ln() - sc[k], moves[k], base + sc[k], k)).collect();
                    // 18: ABD only adds (mix 100 + n): its n favourite moves come first and lose one ply less; all others keep their order and their depth
                    if mix > 100.0 && v.len() > 1 {
                        let n = ((mix - 100.0) as usize).min(v.len());
                        let mut w: Vec<f32> = sc[1..moves.len()].to_vec();
                        w.sort_by(|x, y| y.partial_cmp(x).unwrap_or(std::cmp::Ordering::Equal));
                        let least = w[n - 1];
                        for x in v.iter_mut() { x.0 = if sc[x.3] >= least { -1.0e6 + x.3 as f32 } else { x.3 as f32 }; }
                        abd_tips = n;
                    }
                    v.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));       // stable
                    late_num.clear();
                    late_num.push(base + sc[0]);
                    for (k, x) in v.iter().enumerate() { moves[k + 1] = x.1; late_num.push(x.2); }
                    for c in [&mut cap_bad, &mut cap_bad2] { if !c.is_empty() { let old = c.clone(); for (k, x) in v.iter().enumerate() { c[k + 1] = old[x.3]; } } }
                    self.adv_fx = fx;
                    self.adv_sc = sc;
                }
            }
            let mv_i = moves[at - 1];
            let m = &mv_i;
            if excluded == Some(*m) { continue; }
            let cap = is_capture(b, m);
            let fcm_good_cap = fcm_on && cap && see_mut(b, m, turn) >= 0.0;
            let poly_escape = poly && self.lmr_poly[1] != 0.0 && fcm::attacked_by_enemy(b, Board::idx(m.fr, m.fc), team_of(turn));
            let quick = if cs.ok && m.promo == EMPTY && b.get(m.tr, m.tc).0 != KING && !b.moves_two(m) { Some(b.gives_check(&cs, m)) } else { None };
            // 15: the light net expects this move to lose too much: not worth a look (never checks, answers to a check, promotions, or while everything so far gets mated)
            if !adv_loss.is_empty() && i >= 2 && !in_check && quick == Some(false) && m.promo == EMPTY && ply > 0 && (beta_orig - alpha_orig) <= 2.0 * PVS_EPS
                && adv_loss[i] > self.adv_cut[0] + self.adv_cut[1] * depth as f32 && !(if maximizing { best <= -MATE_THRESHOLD } else { best >= MATE_THRESHOLD }) { continue; }
            // 15: ... or it can't reach what is needed, even with some luck
            if adv_need > f32::NEG_INFINITY && i >= 1 && quick == Some(false) && m.promo == EMPTY && adv_base - adv_loss[i] <= adv_need && !(if maximizing { best <= -MATE_THRESHOLD } else { best >= MATE_THRESHOLD }) {
                self.adv_stat[2] += 1;
                adv_floor = adv_floor.max(adv_base - adv_loss[i]);
                continue;
            }
            let mut plan: Option<(i8, i8)> = None;
            if late_skip && self.adv_yes && !late_num.is_empty() && i >= 1 && !self.adv_plans.is_empty() && !(self.mate_guard && if maximizing { best <= -MATE_THRESHOLD } else { best >= MATE_THRESHOLD }) {
                let nb = self.adv_edges.len() + 1;
                let k = self.adv_edges.iter().take_while(|e| late_num[i] > **e).count();
                let row = ((depth - 2) as usize).min(self.adv_plans.len() / nb - 1);
                let mut q = self.adv_plans[row * nb + k];
                if q.0 < 0 {
                    if quick == Some(false) && m.promo == EMPTY { self.adv_stat[2] += 1; if self.adv_order == 1 { adv_floor = f32::INFINITY; } continue; }          // (order 2: like the old rules, the score is not raised to the bound)
                    q = ((depth - 1).min(5) as i8, 0);          // (checks and promotions are never skipped)
                }
                plan = Some(q);
            }
            if plan.is_none() && late_skip && !late_num.is_empty() && i >= 1 && quick == Some(false) && m.promo == EMPTY && !(if maximizing { best <= -MATE_THRESHOLD } else { best >= MATE_THRESHOLD }) {
                let v = late_num[i] + self.adv_fut[0] + self.adv_fut[1] * (depth - 1) as f32;
                if v <= late_need { self.adv_stat[2] += 1; adv_floor = if self.adv_yes { f32::INFINITY } else { adv_floor.max(v) }; continue; }
            }
            // 15: the diffuser calls this move a mistake (its share is below pol_skip): not worth a look. Never checks, answers to a check,
            // promotions, winning captures, the first pol_keep moves, or while everything so far gets mated.
            if self.pol_skip > 0.0 && !pol_lp.is_empty() && i >= self.pol_keep && !in_check && quick == Some(false) && m.promo == EMPTY && ply > 0
                && (beta_orig - alpha_orig) <= 2.0 * PVS_EPS && pol_lp[i] < self.pol_skip_ln - 0.35 * (depth - 3).max(0) as f32
                && !(if maximizing { best <= -MATE_THRESHOLD } else { best >= MATE_THRESHOLD }) && (!cap || see_mut(b, m, turn) < 0.0) {
                self.pol_skipped += 1;
                continue;
            }
            // (where the net has answered for this node, its answer replaces the rule "after so many quiet moves: stop")
            let mut count_rule = !(late_skip && self.adv_yes && !late_num.is_empty());
            // 15: is this move worth its boards, this far behind and this late in the list? (measured limits)
            if let (Some(l), Some(se), 1..=3) = (&self.m_lim, node_eval, depth) {
                if i > 0 && plan.is_none() && (beta_orig - alpha_orig) <= 2.0 * PVS_EPS && !(self.mate_guard && if maximizing { best <= -MATE_THRESHOLD } else { best >= MATE_THRESHOLD }) {
                    let kind = if quick != Some(false) && m.promo == EMPTY { 2 } else if cap || m.promo != EMPTY { 1 } else { 0 };
                    let gain = if cap { 1.25 * match b.sq[Board::idx(m.tr, m.tc) * 2] { PAWN => 1.0, KNIGHT => 3.0, BISHOP => 3.0, ROOK => 5.0, QUEEN => 9.0, KING => 99.0, _ => 1.0 } } else { 0.0 };
                    let behind = if maximizing { alpha - se } else { se - beta } - gain;
                    let place = match i { 1 => 0, 2 => 1, 3 | 4 => 2, 5..=8 => 3, 9..=16 => 4, _ => 5 };
                    if behind > l[(depth - 1) as usize][kind][place] && m.promo == EMPTY { continue; }
                    count_rule = false;
                }
            }
            let fut_rule = count_rule || self.m_lim.is_none() || depth > 3;
            // 15: a move that will be skipped anyway is not even made (same rules as below, asked before the move)
            if let Some(chk) = quick {
                if i > 0 && plan.is_none() && !cap && !chk && !in_check && !fcm_on && self.pruning > 0 && m.promo == EMPTY {
                    let mated = self.mate_guard && if maximizing { best <= -MATE_THRESHOLD } else { best >= MATE_THRESHOLD };
                    if !mated {
                        let mut skip = count_rule && i >= match depth { 1 => 10, 2 => 16, 3 => 24, _ => usize::MAX };
                        if !skip && count_rule && self.lmp_div > 0.0 && self.lmp_on && ply > 0 {
                            skip = n_quiet as f32 >= lmp_q;
                        }
                        let counted = skip;
                        if !skip && fut_rule && depth <= self.fut_depth {
                            let margin = self.fut_margin * depth as f32 * (1.0 + self.cliff[0] * wild);
                            skip = if maximizing { static_eval + margin <= alpha } else { static_eval - margin >= beta };
                        }
                        if skip {
                            if counted { if self.floor & 2 != 0 { floor = low; } } else if self.floor & 1 != 0 { floor = floor.max(sg * static_eval + self.fut_margin * depth as f32 * (1.0 + self.cliff[0] * wild)); }
                            let threat = (self.ext_mode & 4) != 0
                                && attacks_bigger_from(b, Board::idx(m.tr, m.tc), turn, b.sq[Board::idx(m.fr, m.fc) * 2], Board::idx(m.fr, m.fc));
                            if !threat { continue; }
                        }
                    }
                }
            }
            // 16: a quiet move without any good experience, late in the list and near the end: not worth a look
            let mut hist_of: Option<i32> = None;
            if self.hr_on & 4 != 0 && self.hist2 && i as f32 >= self.hr[5] && depth as f32 <= self.hr[4] && quick == Some(false) && !cap && !in_check && ply > 0 && m.promo == EMPTY && (beta_orig - alpha_orig) <= 2.0 * PVS_EPS
                && !(self.mate_guard && if maximizing { best <= -MATE_THRESHOLD } else { best >= MATE_THRESHOLD }) {
                let (fr, to) = (Board::idx(m.fr, m.fc), Board::idx(m.tr, m.tc));
                let pt = (b.sq[fr * 2] as usize).clamp(1, 6) - 1;
                let rows = self.ch_rows(ply);
                let h = self.quiet_score(&rows, pt, fr, to);
                if h <= 0 && !((self.ext_mode & 4) != 0 && attacks_bigger_from(b, to, turn, b.sq[fr * 2], fr)) { if self.floor & 2 != 0 { floor = low; } continue; }
                hist_of = Some(h);
            }
            let mut hangs = false;
            if self.qsee > 0 && i > 0 && !cap && quick == Some(false) && m.promo == EMPTY && !in_check && ply > 0 && plan.is_none() && !(self.mate_guard && if maximizing { best <= -MATE_THRESHOLD } else { best >= MATE_THRESHOLD }) {
                let v = see_at(b, m, turn);
                if v < 0.0 {
                    if depth <= self.qsee && v <= -self.qsee_m * depth as f32 { if self.floor & 2 != 0 { floor = low; } continue; }
                    hangs = true;
                }
            }
            let u = b.make(m, turn);
            let nt = next_turn(b, turn);
            self.fetch_soon(b, nt);
            self.nnue_push(ply, b, &u);
            if i == 0 && late && self.adv_yes { first_child = b.hash ^ zobrist().turn[nt as usize] ^ self.tt_salt; }

            // Forcing move: the next player is in check, or (4-player) our
            // partner now threatens the next player's partner's king, which
            // the next player must answer at once.
            let is_check = match quick {
                Some(f) => f,
                None => b.is_in_check(nt) || (self.qs_threats && partner_threatened(b, nt)),
            };

            if self.qs_threats { self.note_attack(b, nt, ply + 1, is_check); }

            // ── AGGRESSIVE EXTENSIONS ──────────────────────────────────
            // Extend forcing / tactical moves so the engine follows threats
            // deep. Capped by ply vs depth so a single line can't explode the
            // tree (extensions only fire while ply hasn't run far past depth).
            // Only extend the genuinely forcing, RARE moves — over-extending
            // in a 4-king game explodes the tree and COSTS depth (measured:
            // aggressive version stalled at depth 8 vs 12 before). Check-giving
            // and promotions are rare enough to extend safely; escaping-check
            // and captures are NOT (they fire constantly) and are left to
            // quiescence + LMR instead.
            let mut ext = 0i32;
            let used = self.ext_used.get(ply).copied().unwrap_or(0);
            let allow_ext = (ply as i32) < depth * 2 && (self.ext_max == 0 || used < self.ext_max);
            if allow_ext {
                if is_check && (self.ext_first == 0 || i < self.ext_first) { ext += 1; }   // giving check (forcing, rare)
                if m.promo != EMPTY { ext += 1; }   // promotion (rare)
                if single_reply     { ext += 1; }   // the only legal move
                if singular && tt_move == Some(*m) { ext += 1; }   // singular: clearly the best move
                if recap_sq >= 0 && cap && (m.tr * BOARD_SIZE + m.tc) as i16 == recap_sq {
                    ext += 1;                       // recapture
                }
                if fcm_on && fcm_out[i][fcm::OUT_EXT] > self.fcm.ext_thr { ext += 1; }   // the map says: deeper
                if ext > 1 { ext = 1; }             // at most one ply per node
                // 12.8 mating nets: a check against a king with at most one safe
                // square left: one more ply, so the search sees whether it is mate
                if self.net_ext && is_check {
                    let us = team_of(turn);
                    let net = (0..4i8).any(|q| team_of(q) != us && !b.eliminated[q as usize]
                        && b.is_in_check(q) && king_safe_squares(b, q) <= 1);
                    if net { ext = 2; }
                }
            }
            if ply + 1 < self.ext_used.len() { self.ext_used[ply + 1] = used + ext; }
            if ply + 1 < self.prev_cap.len() {
                self.prev_cap[ply + 1] = if cap { (m.tr * BOARD_SIZE + m.tc) as i16 } else { -1 };
            }
            if ply + 1 < self.cur_move.len() { self.cur_move[ply + 1] = Some(*m); }
            if ply + 1 < self.cur_pc.len() { self.cur_pc[ply + 1] = ((Board::undo_parts(&u).2.0 as usize).clamp(1, 6) - 1) as u16 * NUM_SQUARES as u16 + (m.tr * BOARD_SIZE + m.tc) as u16; }

            // ext_mode bit 4: a quiet move that attacks a bigger enemy piece (a
            // threat) is searched like a capture: not reduced, not pruned
            let threat = (self.ext_mode & 4) != 0 && i > 0 && !cap && m.promo == EMPTY && !is_check && !hangs
                && attacks_bigger(b, (m.tr * BOARD_SIZE + m.tc) as usize, turn);
            let quiet = !cap && m.promo == EMPTY && !is_check && !threat;
            // 12.5: while every move tried so far loses to a mate, nothing is cut:
            // the defence may be a quiet move further down the list (a block on
            // the mating line, as in your game: Yellow's queen to the g-file).
            // Cutting it made the engine believe in mates that were not there.
            let mated_so_far = self.mate_guard && i > 0 && if maximizing { best <= -MATE_THRESHOLD } else { best >= MATE_THRESHOLD };

            // Prune hopeless quiet moves near the leaves (never the first move,
            // never when in check, never captures/promotions/checks):
            //  * late-move pruning: at depth 1-3 only the first few quiet moves
            //    (best-ordered) are searched;
            //  * futility: at depth 1-2, if even a generous positional gain
            //    can't lift the static eval past the bound, skip the move.
            if self.pruning > 0 && i > 0 && plan.is_none() && quiet && !in_check && !mated_so_far {
                let lmp = match depth { 1 => 10, 2 => 16, 3 => 24, _ => usize::MAX };
                let mut skip = count_rule && i >= lmp;
                if !skip && count_rule && self.lmp_div > 0.0 && self.lmp_on && ply > 0 {
                    skip = n_quiet as f32 >= lmp_q;
                }
                if !skip && fut_rule && depth <= self.fut_depth {
                    let margin = self.fut_margin * depth as f32 * (1.0 + self.cliff[0] * wild);
                    skip = if maximizing { static_eval + margin <= alpha }
                           else { static_eval - margin >= beta };
                }
                if skip {
                    if self.floor > 0 { floor = low; }
                    b.unmake(u);
                    continue;
                }
            }

            if self.beam_k > 0 && ply > 0 && !in_check && !mated_so_far
                && ((self.beam_strict && i >= self.beam_k) || (!self.beam_strict && quiet && n_quiet >= self.beam_k)) {
                b.unmake(u);
                continue;                           // beam: depth instead of breadth
            }
            if quiet { n_quiet += 1; }

            if fcm_on && i >= self.fcm.min_keep && !in_check && !is_check && m.promo == EMPTY && !mated_so_far
                && !fcm_good_cap && Some(*m) != tt_move && fcm_out[i][fcm::OUT_PRUNE] > self.fcm.prune_thr {
                b.unmake(u);
                continue;                           // the map says: not worth a look
            }

            // 15: a capture that cannot lift the score to the bound, even with some luck, is not worth a look
            if self.cap_fut > 0.0 && fut_rule && plan.is_none() && cap && i >= 2 && !is_check && m.promo == EMPTY && !mated_so_far && depth <= 9 && (beta_orig - alpha_orig) <= 2.0 * PVS_EPS {
                if let Some(se) = node_eval {
                    let won = 1.25 * match Board::undo_parts(&u).3.0 { PAWN => 1.0, KNIGHT => 3.0, BISHOP => 3.5, ROOK => 5.0, QUEEN => 9.5, _ => 99.0 } + self.cap_fut * (1.0 + 0.75 * (depth - 1).max(0) as f32);
                    if if maximizing { se + won < alpha } else { se - won > beta } { b.unmake(u); if self.floor & 1 != 0 { floor = floor.max(sg * se + won); } continue; }
                }
            }

            let mut red = 0i32;
            if self.use_lmr && depth >= self.lmr_depth && quiet && !in_check {
                if self.pruning > 0 {
                    // logarithmic reductions: late quiet moves get searched
                    // much shallower (re-searched at full depth if they surprise)
                    if poly {
                        // the polynomial moves the reduction up or down, move by move
                        let rb = if i >= 3 { (depth as f32).ln() * ((i + 1) as f32).ln() / 2.0 + 0.5 } else { 0.0 };
                        let to = Board::idx(m.tr, m.tc);
                        let team = team_of(turn);
                        let w = self.lmr_poly;
                        let mut adj = 0.0f32;
                        // only the terms with a weight are computed
                        for k in 0..LMR_TERMS {
                            if w[k] == 0.0 { continue; }
                            let t = match k {
                                0 => (1.0 + self.history[Searcher::hist_idx(m)].max(0) as f32).ln() / 13.8,
                                1 => poly_escape as i32 as f32,
                                2 => fcm::attacked_by_enemy(b, to, team) as i32 as f32,
                                3 => fcm::attacked_by_enemy(b, to, 1 - team) as i32 as f32,
                                4 => attacks_bigger(b, to, turn) as i32 as f32,
                                5 => (fcm::valuable_targets(b, to, turn) >= 2) as i32 as f32,
                                6 => fcm::near_enemy_king(b, turn, m.tr, m.tc),
                                7 => { let mv = b.sq[to * 2]; if mv == KING { 0.3 } else { piece_value(mv) / 9.0 } }
                                8 => (Some(*m) == poly_killers[0] || Some(*m) == poly_killers[1] || Some(*m) == poly_counter) as i32 as f32,
                                9 => poly_pv as i32 as f32,
                                10 => poly_danger,
                                11 => 1.0,
                                _ => poly_sharp,
                            };
                            adj += w[k] * t;
                        }
                        let hi = (depth - 2).max(if i >= 3 { 1 } else { 0 });
                        red = ((rb + adj).floor() as i32).clamp(0, hi);
                    } else if i >= self.lmr_from {
                        let mut r = (depth as f32).ln() * ((i + 1) as f32).ln() / self.lmr_div + self.lmr_off;
                        if depth > self.deep_from { r += self.deep_q * (depth - self.deep_from) as f32; }
                        r -= self.lmr_imp * up + self.cliff[2] * wild;
                        if (beta_orig - alpha_orig) > 2.0 * PVS_EPS { r -= self.lmr_pv; }
                        if cut_here { r += self.lmr_cut; }
                        if self.la[0] != 0.0 {
                            let after = sg * self.eval_at(b, nt, ply + 1);
                            let need = if maximizing { alpha } else { -beta };
                            let d = (self.la[0] * (need - after) / self.la[1]).clamp(-self.la[2], self.la[3]);
                            self.la_n[0] += 1; if d <= -0.5 { self.la_n[1] += 1; } else if d >= 0.5 { self.la_n[2] += 1; }
                            r += d;
                        }
                        if self.lmr_hist != 0.0 && self.hist2 {
                            let rows = self.ch_rows(ply);
                            let h = self.quiet_score(&rows, (Board::undo_parts(&u).2.0 as usize).clamp(1, 6) - 1, Board::idx(m.fr, m.fc), Board::idx(m.tr, m.tc)) as f32;
                            r -= self.lmr_hist * if h > 0.0 { ((1.0 + h).ln() / 6.0).min(1.5) } else { -0.5 };
                        }
                        red = if r < 0.25 { 0 } else { (r as i32).clamp(1, (depth - 2).max(1)) };
                        if self.hr_on & 1 != 0 && self.hist2 {
                            let h = hist_of.unwrap_or_else(|| { let rows = self.ch_rows(ply); self.quiet_score(&rows, (Board::undo_parts(&u).2.0 as usize).clamp(1, 6) - 1, Board::idx(m.fr, m.fc), Board::idx(m.tr, m.tc)) }) as f32;
                            if h >= self.hr[0] { red -= 1; } else if h <= 0.0 && i as f32 >= self.hr[1] { red += 1; }
                        }
                        if self.hr_on & 2 != 0 { if better <= self.hr[2] { red += 1; } else if better >= self.hr[3] { red -= 1; } }
                        if cut_here { red += self.cn_red; }
                        if hangs { red += self.qsee_r; }
                        if self.lmr_depth < 3 { red = red.min(depth - 1); } else { red = red.min((depth - 2).max(1)); }
                        red = red.max(0);
                    }
                } else if i >= 4 {
                    red = 1 + (i / 12).min(2) as i32;
                }
                if self.pol_red > 0.0 && !pol_lp.is_empty() {
                    // 1 ply less for moves the net finds likely, more for the ones it finds unlikely
                    let d = (-(pol_lp[i] + 3.9) * self.pol_red).clamp(-1.5, 2.0).round() as i32;      // -3.9: ln(2%)
                    red = (red + d).clamp(0, (depth - 2).max(0));
                }
                if fcm_on && self.fcm.k_red != 0.0 {
                    let d = (self.fcm.k_red * (fcm_out[i][fcm::OUT_RED] - 0.5)).round() as i32;
                    red = (red + d).clamp(0, (depth - 2).max(0));
                }
            }

            if !adv_loss.is_empty() && depth >= 3 && i > 0 && !in_check && !is_check && m.promo == EMPTY && !mated_so_far {
                let l = adv_loss[i];
                red = (red + (l > self.adv_red[0]) as i32 + (l > self.adv_red[1]) as i32 - (l < self.adv_red[2]) as i32).clamp(0, (depth - 2).max(0));
            }
            // 15: bad captures (they lose material) and late captures get less depth
            if self.cap_red > 0 && cap && i >= 2 && depth >= 3 && ply > 0 && !in_check && !is_check && m.promo == EMPTY && !mated_so_far && ext == 0
                && (cap_bad.get(i).copied().unwrap_or(false) || i >= 12) {
                red = self.cap_red.min((depth - 2).max(0));
                if depth > self.deep_from { red = (red + (self.deep_b * (depth - self.deep_from) as f32) as i32).min((depth - 2).max(0)); }
            } else if self.deep_g > 0.0 && depth > self.deep_from && i >= 4 && ply > 0 && (cap || is_check) && !in_check && m.promo == EMPTY && !mated_so_far {
                red = ((self.deep_g * (depth - self.deep_from) as f32) as i32).min((depth - 2).max(0));
            }

            if self.red_mode > 0 && i > (ply == 0) as usize && depth >= 2 && !mated_so_far && m.promo == EMPTY {
                let wide = (beta_orig - alpha_orig) > 2.0 * PVS_EPS;
                let good_cap = cap && !cap_bad2.get(i).copied().unwrap_or(false);
                let mut q = 1 + ((depth - 5) / 3).max(0) + (i as i32) / 30;
                if quiet { q += 1 + depth / 8; }
                q -= trend + (in_check as i32) + (is_check as i32) + (wide as i32) + (good_cap as i32);
                if self.hist2 {
                    let (fr, to) = (Board::idx(m.fr, m.fc), Board::idx(m.tr, m.tc));
                    let (_, _, fs, ts, _) = Board::undo_parts(&u);
                    let pt = (fs.0 as usize).clamp(1, 6) - 1;
                    let h = if cap { self.caph[(pt * 6 + (ts.0 as usize).clamp(1, 6) - 1) * NUM_SQUARES + to] } else { self.h2[(pt * NUM_SQUARES + fr) * NUM_SQUARES + to] };
                    q -= ((h - 4000) / 10_000).clamp(-3, 3);
                } else if !cap && self.killers.get(ply).map_or(false, |k| k[0] == Some(*m) || k[1] == Some(*m)) { q -= 1; }
                red = q.clamp(0, depth - 1);
            }

            if !late_num.is_empty() && depth >= 2 && i > 0 && !in_check && !is_check && m.promo == EMPTY && !mated_so_far {
                let l = late_need - late_num[i];         // how far below what is needed this move should end
                if abd_tips > 0 { if i <= abd_tips { red = (red - 1).max(0); } } else { red = (red + (l > self.adv_red[0]) as i32 + (l > self.adv_red[1]) as i32 - (l < self.adv_red[2]) as i32).clamp(0, (depth - 1).max(0)); }
            }
            if self.hist2 { tried.push(*m); }
            let slot = if self.q_rec && depth <= 3 && i > 0 && !in_check && (beta_orig - alpha_orig) <= 2.0 * PVS_EPS && alpha.abs() < MATE_THRESHOLD && beta.abs() < MATE_THRESHOLD {
                node_eval.map(|se| {
                    let kind = if is_check { 2 } else if cap || m.promo != EMPTY { 1 } else { 0 };
                    let gain = if cap { 1.25 * match Board::undo_parts(&u).3.0 { PAWN => 1.0, KNIGHT => 3.0, BISHOP => 3.0, ROOK => 5.0, QUEEN => 9.0, _ => 0.0 } } else { 0.0 };
                    let behind = if maximizing { alpha - se } else { se - beta } - gain;
                    let place = match i { 1 => 0, 2 => 1, 3 | 4 => 2, 5..=8 => 3, 9..=16 => 4, _ => 5 };
                    ((((depth - 1) as usize * 3 + kind) * 6 + place) * 40 + ((behind + 10.0) * 2.0).clamp(0.0, 39.0) as usize, self.nodes)
                })
            } else { None };
            let full = depth - 1 + ext;
            let n0p = self.nodes;
            // 18: the window moves by the reward, so that (reward + value after the move) is what is compared
            let extra = if reward.is_empty() { 0.0 } else if maximizing { reward[i] } else { -reward[i] };
            let (alpha0, beta0) = (alpha, beta);
            if extra != 0.0 { if alpha > -INF * 0.5 { alpha -= extra; } if beta < INF * 0.5 { beta -= extra; } }
            let open = if maximizing { alpha <= -INF * 0.5 } else { beta >= INF * 0.5 };
            // A null window must be representable: near mate scores (~1e6) an
            // f32 cannot hold alpha + 0.001, the window collapses to zero width
            // and "fail high" becomes indistinguishable from "fail low". That
            // produced FALSE MATE scores. Use a full window there instead.
            let narrow_ok = if maximizing { alpha + PVS_EPS > alpha } else { beta - PVS_EPS < beta };
            let mut s;
            let wide_here = (beta_orig - alpha_orig) > 2.0 * PVS_EPS;
            macro_rules! kind { ($x:expr) => { if cuts { if let Some(x) = self.cut.get_mut(ply + 1) { *x = $x; } } } }
            if i == 0 || !self.use_pvs || open || !narrow_ok {
                kind!(!wide_here && !cut_here);
                s = self.alphabeta(b, nt, halfmoves + 1, full - red,
                                   alpha, beta, ply + 1, true);
                if red > 0 {
                    let need = if maximizing { s > alpha } else { s < beta };
                    if need {
                        s = self.alphabeta(b, nt, halfmoves + 1, full, alpha, beta,
                                           ply + 1, true);
                    }
                }
            } else if let Some((r1, r2)) = plan {
                // ABD's plan: shallow first, the full search only when every step says good
                let (na, nb) = if maximizing { (alpha, alpha + PVS_EPS) } else { (beta - PVS_EPS, beta) };
                let mut ok = true;
                s = 0.0;
                for less in [r1 as i32, r2 as i32] {
                    if less <= 0 { continue; }
                    s = self.alphabeta(b, nt, halfmoves + 1, (full - less).max(0), na, nb, ply + 1, true);
                    ok = if maximizing { s > alpha } else { s < beta };
                    if !ok { break; }
                }
                if ok { s = self.alphabeta(b, nt, halfmoves + 1, full, na, nb, ply + 1, true); }
            } else {
                // PVS: prove with a null window that this move is no better
                // than the best so far; only if that fails, search it fully.
                let (na, nb) = if maximizing { (alpha, alpha + PVS_EPS) } else { (beta - PVS_EPS, beta) };
                kind!(true);
                s = self.alphabeta(b, nt, halfmoves + 1, full - red, na, nb, ply + 1, true);
                let better = if maximizing { s > alpha } else { s < beta };
                if red > 0 && better {
                    kind!(!cut_here);
                    s = self.alphabeta(b, nt, halfmoves + 1, full, na, nb, ply + 1, true);
                }
                let inside = if maximizing { s > alpha && s < beta } else { s < beta && s > alpha };
                if inside {
                    kind!(false);
                    s = self.alphabeta(b, nt, halfmoves + 1, full, alpha, beta, ply + 1, true);
                }
            }

            if extra != 0.0 {
                // (a bound that comes back must not become better than the bound by rounding)
                let (low, high) = if maximizing { (s <= alpha, s >= beta) } else { (s >= beta, s <= alpha) };
                alpha = alpha0; beta = beta0;
                if s.abs() < MATE_THRESHOLD { s += extra; }
                if low { s = if maximizing { s.min(alpha0) } else { s.max(beta0) }; }
                else if high { s = if maximizing { s.max(beta0) } else { s.min(alpha0) }; }
            }
            b.unmake(u);
            if self.lw > 0.0 { while costs.len() + 1 < tried.len() { costs.push(0); } costs.push((self.nodes - n0p).min(u32::MAX as u64) as u32); }
            if !self.prof.is_empty() && (beta_orig - alpha_orig) <= 2.0 * PVS_EPS {
                let k = if i == 0 { 0 } else if m.promo != EMPTY { 5 } else if is_check { 4 } else if cap { if see_mut(b, m, turn) < 0.0 { 3 } else { 2 } } else { 1 };
                let x = &mut self.prof[depth.clamp(0, 24) as usize * 6 + k]; x[0] += 1; x[1] += self.nodes - n0p; x[2] += red.max(0) as u64; x[3] += ext.max(0) as u64;
            }
            if let Some((k, n0)) = slot { let x = &mut self.m_stat[k]; x[0] += 1; x[1] += if maximizing { s > alpha } else { s < beta } as u64; x[2] += self.nodes - n0; }

            if maximizing {
                if s > best { best = s; best_move = Some(*m); }
                if best > alpha { alpha = best; }
            } else {
                if s < best { best = s; best_move = Some(*m); }
                if best < beta { beta = best; }
            }

            if alpha >= beta {
                if self.hist2 { self.learn2(b, m, &tried, &costs, ply, depth, true, in_check); }
                if !cap {
                    let mv = *m;
                    if self.hist2 { if let Some(p) = self.cur_move.get(ply).copied().flatten() { self.counter[Searcher::hist_idx(&p)] = mv_code(&mv); } }
                    self.record_killer(mv, ply);
                    self.bump_history(&mv, depth);
                    if self.ord_mode & 5 != 0 {
                        if let Some(p) = self.cur_move.get(ply).copied().flatten() {
                            if self.ord_mode & 1 != 0 { self.counter[Searcher::hist_idx(&p)] = mv_code(&mv); }
                            if self.ord_mode & 4 != 0 && !self.hist2 && !self.followup.is_empty() {
                                let pt = (b.get(mv.fr, mv.fc).0 as usize).clamp(1, 6) - 1;
                                let i = Board::idx(p.tr, p.tc) * 6 * NUM_SQUARES + pt * NUM_SQUARES + Board::idx(mv.tr, mv.tc);
                                self.followup[i] += depth * depth;
                                if self.followup[i] > 1_000_000 {
                                    for h in self.followup.iter_mut() { *h /= 2; }
                                }
                            }
                        }
                    }
                }
                break;
            }
        }

        if floor > f32::NEG_INFINITY { let f = floor.min(low); if maximizing { if best < f { best = f; } } else if best > -f { best = -f; } }
        // (the skipped moves could have brought up to adv_floor: the table must not remember less than that)
        if adv_floor > f32::NEG_INFINITY { adv_floor = unpawns(adv_floor, self.eval.pst_linear); if maximizing { if best < adv_floor { best = adv_floor.min(alpha_orig); } } else if best > -adv_floor { best = (-adv_floor).max(beta_orig); } }
        if self.hist2 && best > alpha_orig && best < beta_orig && !self.aborted() { if let Some(m) = best_move { self.learn2(b, &m, &tried, &costs, ply, depth, false, in_check); } }
        if self.cor_on != 0 && !in_check && excluded.is_none() && best.abs() < MATE_THRESHOLD && !self.aborted() {
            if let Some(se) = node_eval {
                // only what is certain: "at least this much" says something when it is more than the quick score, "at most" when it is less;
                // and a score that comes from winning a piece says nothing about the quick score
                let (up, down) = if maximizing { (best >= beta_orig, best <= alpha_orig) } else { (best <= alpha_orig, best >= beta_orig) };
                let d = if maximizing { best - se } else { se - best };
                let calm = down || best_move.map_or(true, |m| !is_capture(b, &m) && m.promo == EMPTY);
                if calm && !(up && d <= 0.0) && !(down && d >= 0.0) { self.learn_cor(b, turn, ply, best - se, depth, se); }
            }
        }
        if self.use_tt && excluded.is_none() && !(self.tt_guard && self.aborted()) {
            let bound = if best <= alpha_orig {
                Bound::Upper
            } else if best >= beta_orig {
                Bound::Lower
            } else {
                Bound::Exact
            };
            self.tt.store(key, depth, score_to_tt(best, ply), bound, best_move);
        }
        if let Some(x) = self.mv_buf.get_mut(ply) { *x = moves; }          // (the lists' memory is used again)
        if let Some(x) = self.tr_buf.get_mut(ply) { *x = tried; }
        if let Some(x) = self.tn_buf.get_mut(ply) { *x = costs; }

        best
    }

    /// Single-threaded iterative deepening with aspiration windows.
    /// Dedicated forced-mate search. Looks for a forced checkmate for `turn`'s
    /// team within `max_plies`. Much faster than full search because the
    /// attacker only tries CHECKING moves (a forced mate is a sequence of
    /// checks), while the defender must try everything. Returns the mating
    /// move and its ply-distance if found.
    ///
    /// This makes "find mate-in-N" explicit rather than a side effect of the
    /// general search depth: it is called first, and if it finds a mate the
    /// engine plays it immediately.
    pub fn mate_search(&mut self, b: &Board, turn: i8, halfmoves: i32,
                       max_plies: i32) -> Option<(Mv, i32)> {
        let mut board = b.clone();
        let moves = board.legal_moves(turn);
        let team = team_of(turn);

        let mut best: Option<(Mv, i32)> = None;
        for m in moves.iter() {
            if self.mate_timed_out { break; }
            if let Some(d) = self.mate_deadline {
                if self.ext_stop.load(Ordering::Relaxed) || Instant::now() >= d { break; }
            }
            let u = board.make(m, turn);
            let nt = next_turn(&board, turn);
            // Does this move deliver mate within max_plies?
            if let Some(dist) = self.is_forced_mate(&mut board, nt, halfmoves + 1,
                                                    team, max_plies - 1, 1) {
                // prefer the shortest mate
                let total = dist;                    // (24 Dec: counted from the root like in the big search; it was one too many)
                if best.is_none() || total < best.unwrap().1 {
                    best = Some((*m, total));
                }
            }
            board.unmake(u);
        }
        best
    }

    /// Is `attacker_team` forced-mating from this position within `plies`?
    /// Returns the ply-distance to mate if so. Attacker plays only checks;
    /// defender must have NO escape (all replies still lead to mate).
    fn is_forced_mate(&mut self, b: &mut Board, turn: i8, halfmoves: i32,
                      attacker_team: i8, plies: i32, depth_from_root: i32)
        -> Option<i32>
    {
        self.nodes += 1;
        // Time-bounded: once the mate budget is spent every call returns None
        // ("no forced mate proven"). A timeout can only cause a missed mate,
        // never a false one, because Some(...) needs every defence refuted.
        if let Some(d) = self.mate_deadline {
            if self.mate_timed_out { return None; }
            if (self.nodes & 255) == 0 && (self.ext_stop.load(Ordering::Relaxed) || Instant::now() >= d) {
                self.mate_timed_out = true;
                return None;
            }
        }
        // Terminal: is a king already captured (mate delivered)?
        let r = position_result(b, halfmoves, self.max_halfmoves);
        if r != ONGOING {
            let attacker_won = (r == RY_WIN && attacker_team == TEAM_RY)
                            || (r == BG_WIN && attacker_team == TEAM_BG);
            return if attacker_won { Some(depth_from_root) } else { None };
        }
        if plies <= 0 { return None; }

        let moving_team = team_of(turn);
        let moves = b.legal_moves(turn);
        if moves.is_empty() {
            // No legal move: checkmate if in check (Chess.com Teams rules),
            // else stalemate, a draw. Only the defender being mated counts.
            if moving_team != attacker_team && b.is_in_check(turn) {
                return Some(depth_from_root);
            }
            return None;
        }

        if moving_team == attacker_team {
            // Attacker: needs ONE move that forces mate. Try only checks (a
            // forced mate is a sequence of checks) for speed.
            let mut best: Option<i32> = None;
            for m in moves.iter() {
                let takes_king = b.get(m.tr, m.tc).0 == KING;
                let u = b.make(m, turn);
                let nt = next_turn(b, turn);
                let gives_chk = takes_king || {
                    let mut chk = false;
                    for p in 0..4 {
                        if team_of(p as i8) != attacker_team && !b.eliminated[p] {
                            if b.is_in_check(p as i8) { chk = true; break; }
                        }
                    }
                    chk
                };
                if gives_chk {
                    if let Some(d) = self.is_forced_mate(b, nt, halfmoves + 1,
                                        attacker_team, plies - 1, depth_from_root + 1) {
                        if best.is_none() || d < best.unwrap() { best = Some(d); }
                    }
                }
                b.unmake(u);
            }
            best
        } else {
            // Defender: EVERY reply must still lead to mate, else no forced mate.
            let mut worst: i32 = 0;
            for m in moves.iter() {
                let u = b.make(m, turn);
                let nt = next_turn(b, turn);
                let res = self.is_forced_mate(b, nt, halfmoves + 1,
                                    attacker_team, plies - 1, depth_from_root + 1);
                b.unmake(u);
                match res {
                    None => return None,        // defender escapes -> not forced
                    Some(d) => { if d > worst { worst = d; } }
                }
            }
            Some(worst)
        }
    }

    pub fn best_move(&mut self, b: &Board, turn: i8, halfmoves: i32,
                     max_depth: i32, time_budget: f64)
        -> (Option<Mv>, f32, i32, u64)
    {
        let mut own = b.clone();
        own.see2 = self.see2;
        let b = &own;
        self.start_sums();
        self.set_root(b, turn);
        self.tt.new_search();
        self.age_hist2();
        if self.mcts.on {
            return self.mcts_search(b, turn, halfmoves, max_depth, time_budget);
        }
        if let Some((net, k, clip)) = self.feel.clone() {
            let mut bb = b.clone();
            let mv = bb.legal_moves(turn);
            let (mut f, mut s) = (Vec::new(), Vec::new());
            crate::adv::facts(&bb, turn, &mv, &self.eval, &mut f);
            net.scores(&bb, turn, &mv, &f, &mut s);
            let mut o = s.clone();
            o.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
            let mid = if o.is_empty() { 0.0 } else { (o[(o.len() - 1) / 2] + o[o.len() / 2]) * 0.5 };
            self.feel_base = mv.iter().zip(s.iter()).map(|(m, x)| (*m, ((x - mid) * net.scale).clamp(-clip, clip) * 1.25)).collect();
            self.feel_was = self.feel_prev.as_ref().and_then(|(bd, t, p)| {
                let d = bd.iter().zip(b.sq.iter()).step_by(2).filter(|(x, y)| x != y).count() + bd.iter().zip(b.sq.iter()).skip(1).step_by(2).filter(|(x, y)| x != y).count();
                let gap = (turn - *t) & 3;
                if (gap == 2 && d <= 16) || (gap == 0 && d > 0 && d <= 30) { Some(*p) } else { None }
            });
            self.feel_k = match self.feel_sw { Some((k0, k1, km)) => (k0 + k1 * 0.05).min(km), None => k };
            self.root_bonus = self.feel_sum(1, self.feel_k);
            let r = self.best_move_inner(b, turn, halfmoves, max_depth, time_budget);
            let sg = if team_of(turn) == TEAM_RY { 1.0f32 } else { -1.0 };
            let ex = r.0.and_then(|m| self.root_bonus.iter().find(|(x, _)| *x == m).map(|e| e.1)).unwrap_or(0.0);
            let pure = if r.1.abs() < MATE_THRESHOLD { r.1 - sg * ex } else { r.1 };
            self.feel_prev = Some((b.sq.to_vec(), turn, chance(sg * pure)));
            return (r.0, pure, r.2, r.3);
        }
        self.best_move_inner(b, turn, halfmoves, max_depth, time_budget)
    }

    /// both voices of ABCD at this depth of the look (search units)
    fn feel_sum(&self, depth: i32, k: f32) -> Vec<(Mv, f32)> {
        let k2 = if self.feel2.is_empty() { 0.0 } else { self.feel2_dep[if depth <= 7 { 0 } else if depth <= 9 { 1 } else { 2 }] };
        self.feel_base.iter().map(|(m, x)| (*m, *x * k + if k2 != 0.0 { k2 * 1.25 * self.feel2.iter().find(|(y, _)| y == m).map_or(0.0, |e| e.1.clamp(-1.5, 1.5)) } else { 0.0 })).collect()
    }

    fn best_move_inner(&mut self, b: &Board, turn: i8, halfmoves: i32, max_depth: i32, time_budget: f64) -> (Option<Mv>, f32, i32, u64) {
        // FORCED-MATE PROBE FIRST, bounded to 20% of the move's time (1 s if
        // unlimited). In check-heavy positions the mate tree is exponential,
        // so without this bound a single move could hang for minutes.
        let start = Instant::now();
        let tm = self.tm_on && time_budget > 0.0;
        self.tm_start = Some(start);
        self.tm_target = if tm { time_budget } else { 0.0 };
        let mut hard = if tm { (time_budget * TM_HARD).min(self.tm_max).max(0.05) } else { time_budget };
        if let Some(ad) = self.abs_deadline {            // the GUI's deadline: never past it
            let left = ad.saturating_duration_since(start).as_secs_f64().max(0.02);
            hard = if hard > 0.0 { hard.min(left) } else { left };
        }
        self.tm_hard_end = if hard > 0.0 { Some(start + Duration::from_secs_f64(hard)) } else { None };
        self.last_tm_alarm = false;
        self.tm_alarm_end = if tm && self.tm_alarm_cap > hard {
            let mut ah = (time_budget * TM_HARD_ALARM).min(self.tm_alarm_cap);
            if let Some(ad) = self.abs_deadline {
                ah = ah.min(ad.saturating_duration_since(start).as_secs_f64());
            }
            if ah > hard { Some(start + Duration::from_secs_f64(ah)) } else { None }
        } else { None };
        let mate_budget = if time_budget > 0.0 {
            if tm { (time_budget * 0.2).min(1.5) } else { (time_budget * 0.2).min(3.0) }
        } else { 1.0 };
        self.nodes = 0;
        if self.mate_plies > 0 {
            self.mate_deadline = self.cap_deadline(Some(start + Duration::from_secs_f64(mate_budget)));
            self.mate_timed_out = false;
            let found = self.mate_search(b, turn, halfmoves, self.mate_plies);
            self.mate_deadline = None;
            if let Some((mv, dist)) = found {
                let maximizing = team_of(turn) == TEAM_RY;
                let score = if maximizing { MATE - dist as f32 } else { -(MATE - dist as f32) };
                return (Some(mv), score, dist, self.nodes);
            }
        }
        // From here on time_budget is the HARD time left for this move.
        let time_budget = if hard > 0.0 {
            (hard - start.elapsed().as_secs_f64()).max(0.01)
        } else { 0.0 };

        if self.threads > 1 {
            return if self.lazy_smp {
                self.best_move_lazy(b, turn, halfmoves, max_depth, time_budget, self.threads)
            } else {
                self.best_move_parallel(b, turn, halfmoves, max_depth, time_budget, self.threads)
            };
        }
        if let Some(f) = &mut self.four { f.heads = false; }
        self.search_root(b, turn, halfmoves, max_depth, time_budget, None)
    }

    /// Lazy SMP: every thread searches the whole position; they share one
    /// transposition table, so each thread's work becomes cutoffs and good
    /// move orderings for the others. The main thread's result is played.
    /// Helpers start one ply deeper on odd threads so they don't all search
    /// the same thing at the same time.
    pub fn best_move_lazy(&mut self, b: &Board, turn: i8, halfmoves: i32,
                          max_depth: i32, time_budget: f64, threads: usize)
        -> (Option<Mv>, f32, i32, u64)
    {
        let stop = Arc::new(AtomicBool::new(false));
        self.stop = Some(stop.clone());
        // (a head that decides himself how long he thinks may need more than the usual time: the others stay with him)
        let span = time_budget * self.four.as_ref().map_or(1.0, |f| if f.k.tm > 0.0 { f.k.tmx as f64 } else { 1.0 });
        self.deadline = if time_budget > 0.0 {
            Some(Instant::now() + Duration::from_secs_f64(span))
        } else { None };
        let key = (threads, self.four.as_ref().map_or(0, |f| Arc::as_ptr(&f.tt) as usize), self.ln.as_ref().map_or(0, |x| Arc::as_ptr(x) as *const u8 as usize) ^ self.lx.as_ref().and_then(|x| x.fe.as_ref()).map_or(0, |x| Arc::as_ptr(x) as *const u8 as usize).rotate_left(1));
        let keep = self.four.is_some() && self.halo_alone() && self.mates_key == key && self.mates.len() == threads - 1;
        let mut helpers: Vec<Searcher> = if keep { std::mem::take(&mut self.mates) } else { self.mates.clear(); (1..threads).map(|_| self.helper()).collect() };
        if keep { for h in helpers.iter_mut() { h.stop = self.stop.clone(); h.deadline = self.deadline; h.abs_deadline = self.abs_deadline; h.node_limit = self.node_limit; h.max_halfmoves = self.max_halfmoves; h.qs_threats = self.qs_threats; h.tt_salt = self.tt_salt; h.ext_stop = self.ext_stop.clone(); } }
        if let Some(f) = &self.four { for h in helpers.iter_mut() { h.four = Some(match self.twins.pop() { Some(mut t) if Arc::ptr_eq(&t.tt, &f.tt) => { t.k = f.k; t.tune(); t } _ => Box::new(f.twin()) }); } }
        if let Some(f) = &mut self.four { f.heads = threads > 1; f.tt.all_done(); } for h in helpers.iter_mut() { if let Some(f) = &mut h.four { f.heads = true; } }
        if !self.crew.is_empty() { for (i, h) in helpers.iter_mut().enumerate() { if let Some(f) = &mut h.four { for (n, v) in &self.crew[i % self.crew.len()] { f.k.set(n, *v); } f.tune(); } } }
        if let Some(ae) = self.tm_alarm_end {
            for h in helpers.iter_mut() { h.deadline = Some(ae); }
        }
        if self.lockstep > 0 { let t = Arc::new(Baton::new(threads, self.lockstep)); self.baton = Some(t.clone()); self.head = 0; for (i, h) in helpers.iter_mut().enumerate() { h.baton = Some(t.clone()); h.head = i + 1; } } else { self.baton = None; for h in helpers.iter_mut() { h.baton = None; } }
        let board = b.clone();
        let (res, helper_nodes) = std::thread::scope(|scope| {
            let handles: Vec<_> = helpers.iter_mut().enumerate().map(|(i, h)| {
                let bref = &board;
                scope.spawn(move || {
                    if let Some(t) = &h.baton { t.enter(h.head); }
                    let r = h.search_root(bref, turn, halfmoves, max_depth, time_budget, Some(i + 1));
                    if let Some(t) = &h.baton { t.leave(h.head); }
                    (r, h.nodes)
                })
            }).collect();
            if let Some(t) = &self.baton { t.enter(0); }
            let r = self.search_root(b, turn, halfmoves, max_depth, time_budget, None);
            stop.store(true, Ordering::Relaxed);
            if let Some(t) = &self.baton { t.end(); }
            let hs: Vec<((Option<Mv>, f32, i32, u64), u64)> = handles.into_iter()
                .map(|h| h.join().unwrap_or(((None, 0.0, 0, 0), 0))).collect();
            (r, hs)
        });
        self.baton = None;
        self.stop = None;
        for h in helpers.iter_mut().rev() { if let Some(t) = h.four.take() { self.twins.push(t); } }      // (backwards: pop() gives every helper his own experience back)
        if self.four.is_some() && self.halo_alone() { self.mates = helpers; self.mates_key = key; }
        let hs = helper_nodes;
        let hn: u64 = hs.iter().map(|x| x.1).sum::<u64>();
        let (mut mv, mut sc, mut d, n) = res;
        if self.smp_vote && mv.is_some() && sc.abs() < MATE_THRESHOLD {
            // play a helper's result if it completed a deeper iteration
            let mut pick: Option<(Mv, f32, i32)> = None;
            for ((hm, hsc, hd, _), _) in hs.iter() {
                if let Some(m) = hm {
                    if *hd > d && hsc.abs() < MATE_THRESHOLD && pick.map_or(true, |p| *hd > p.2) {
                        pick = Some((*m, *hsc, *hd));
                    }
                }
            }
            if let Some((m, s2, d2)) = pick {
                mv = Some(m); sc = s2; d = d2;
                if (self.sac_margin > 0.0 || self.cct_check) && d2 >= 2 {
                    if let Some((m3, s3)) = self.sacrifice_filter(b, turn, halfmoves, m, s2, d2, time_budget) {
                        mv = Some(m3); sc = s3;
                    }
                }
            }
        }
        (mv, sc, d, n + hn)
    }

    /// Iterative deepening at the root (one thread). `helper` = Some(i) for a
    /// Lazy SMP helper: it keeps the deadline it was given, skips the root
    /// presort, and starts at depth 1 + i % 2.
    /// Turn the search extras on or off (see the fields).
    pub fn set_extras(&mut self, ord_mode: u8, razor: f32, probcut: f32, mtdf: bool, smp_skip: bool) {
        self.ord_mode = ord_mode;
        if ord_mode & 4 != 0 && self.followup.is_empty() { self.followup = vec![0; FOLLOWUP_SIZE]; }
        self.razor_margin = razor;
        self.probcut_margin = probcut;
        self.mtdf = mtdf;
        self.smp_skip = smp_skip;
    }

    /// FCM-AB: each move's quiescence score (mover's team, clipped to +-20),
    /// with the NNUE accumulators of `ply` as the parent.
    pub fn fcm_qafter(&mut self, b: &mut Board, turn: i8, halfmoves: i32, moves: &[Mv], ply: usize) -> Vec<f32> {
        let sign = if team_of(turn) == TEAM_RY { 1.0 } else { -1.0 };
        let qd = self.fcm.q_depth.min(self.quiesce_depth);
        self.nnue_ensure(ply, b);
        let mut out = Vec::with_capacity(moves.len());
        for m in moves.iter() {
            let u = b.make(m, turn);
            self.nnue_push(ply, b, &u);
            let nt = next_turn(b, turn);
            let q = self.quiesce(b, nt, halfmoves + 1, -INF, INF, qd, ply + 1);
            b.unmake(u);
            out.push((sign * q).clamp(-20.0, 20.0));
        }
        out
    }

    /// The FCM concepts of every legal move, as the search computes them at a
    /// node with `depth` plies left (for training data).
    pub fn fcm_concepts_all(&mut self, b: &Board, turn: i8, halfmoves: i32, depth: i32)
        -> Vec<(Mv, [f32; fcm::FCM_IN])> {
        self.deadline = None;
        let mut bb = b.clone();
        let qs = self.qs_threats;
        let in_check = fcm::in_check_4p(&bb, turn, qs);
        let node = fcm::node_concepts(&bb, turn, depth, in_check);
        let moves = bb.legal_moves(turn);
        let mut a0s: Vec<[f32; fcm::FCM_IN]> = moves.iter().map(|m| fcm::move_concepts(&mut bb, turn, m, &node, qs)).collect();
        if !moves.is_empty() {
            let q = self.fcm_qafter(&mut bb, turn, halfmoves, &moves, 0);
            for (a, r) in a0s.iter_mut().zip(fcm::qrel_from(&q)) { a[fcm::QREL] = r; }
        }
        moves.into_iter().zip(a0s).collect()
    }

    /// One null-window pass over the root moves (MTD(f)): returns the
    /// fail-soft value, the move that crossed the window (if any), timed out.
    #[allow(clippy::too_many_arguments)]
    fn root_pass(&mut self, board: &mut Board, moves: &[Mv], turn: i8, halfmoves: i32, depth: i32,
                 lo: f32, hi: f32, maximizing: bool) -> (f32, Option<Mv>, bool) {
        let mut best = if maximizing { -INF } else { INF };
        self.nnue_ensure(0, board);
        for m in moves.iter() {
            if self.out_of_time_now() { return (best, None, true); }
            let root_cap = is_capture(board, m);
            let u = board.make(m, turn);
            self.nnue_push(0, board, &u);
            let nt = next_turn(board, turn);
            self.prev_cap[1] = if root_cap { (m.tr * BOARD_SIZE + m.tc) as i16 } else { -1 };
            if 1 < self.cur_move.len() { self.cur_move[1] = Some(*m); }
            let s = self.alphabeta(board, nt, halfmoves + 1, depth - 1, lo, hi, 1, true);
            board.unmake(u);
            if self.out_of_time_now() { return (best, None, true); }
            if maximizing {
                if s > best { best = s; }
                if s >= hi { return (s, Some(*m), false); }
            } else {
                if s < best { best = s; }
                if s <= lo { return (s, Some(*m), false); }
            }
        }
        (best, None, false)
    }

    fn search_root(&mut self, b: &Board, turn: i8, halfmoves: i32,
                   max_depth: i32, time_budget: f64, helper: Option<usize>)
        -> (Option<Mv>, f32, i32, u64)
    {
        if self.four.is_some() { return self.think4(b, turn, halfmoves, max_depth, time_budget, helper); }
        if helper.is_some() { if let Some(x) = &mut self.hx { x.root(b); } if let (Some(x), Some(h)) = (&mut self.h2x, &self.h2o) { x.root(h, b); } }
        if let (Some(x), Some(w)) = (&mut self.lx, &self.ln) { x.root(w, b); }
        self.nodes = 0;
        self.seldepth = 0;
        self.pol_calls = [0; 2];
        if helper.is_none() {
            self.deadline = if time_budget > 0.0 {
                Some(Instant::now() + Duration::from_secs_f64(time_budget))
            } else { None };
        }
        for k in self.killers.iter_mut() { *k = [None, None]; }

        let mut board = b.clone();
        let mut moves = board.legal_moves(turn);
        if moves.is_empty() {
            // checkmated or stalemated: the game is over (no_move_score)
            return (None, no_move_score(b, turn, 0), 0, 0);
        }
        let presorted = helper.is_none() && self.root_presort && moves.len() > 1;
        if presorted {
            let t0 = Instant::now();
            let budget = if time_budget > 0.0 { (time_budget * 0.1).min(0.3) } else { 0.0 };
            moves = self.presort_root(b, turn, halfmoves, budget);
            if time_budget > 0.0 {
                let left = (time_budget - t0.elapsed().as_secs_f64()).max(0.01);
                self.deadline = Some(Instant::now() + Duration::from_secs_f64(left));
            }
        }

        self.apply_root_props(&mut moves);
        let maximizing = team_of(turn) == TEAM_RY;
        let mut best_move = moves[0];
        let mut best_score = if maximizing { -INF } else { INF };
        let mut depth_reached = 0;
        let start_depth = match helper { Some(i) => 1 + (i % 2) as i32, None => 1 };
        // time management state (main thread only)
        let tm = helper.is_none() && self.tm_target > 0.0;
        for x in self.prev_cap.iter_mut() { *x = -1; }
        // sharp: we must respond (check / partner's king) or the next player
        // wins material with a capture (a piece of ours hangs)
        let sharp = tm && self.tm_sharp && {
            let nt = next_turn(&board, turn);
            must_respond(&board, turn)
                || board.legal_captures(nt).iter().any(|cm| see_mut(&mut board, cm, nt) >= 2.0)
        };
        let mut changes = 0.0f64;      // recent best-move changes, decaying
        let mut stable_iters = 0;
        let mut prev_best: Option<Mv> = None;
        let mut prev_score = 0.0f32;

        if self.lmp_when > 0 {
            let sc = self.eval_at(b, turn, 0); let mine = if maximizing { sc } else { -sc };
            self.lmp_on = (mine >= self.lmp_thr) == (self.lmp_when == 1);
        } else { self.lmp_on = true; }
        for depth in start_depth..=max_depth {
            if let Some(id) = helper {
                if self.smp_skip && depth > 1 {
                    let k = (id.max(1) - 1) % 20;
                    if ((depth + SKIP_PHASE[k]) / SKIP_SIZE[k]) % 2 == 1 { continue; }
                }
            }
            let iter_start = Instant::now();
            let bm = best_move;
            if let (Some(kd), false) = (self.feel_dep, self.feel_base.is_empty()) {
                let k = if depth <= 7 { kd[0] } else if depth <= 9 { kd[1] } else { kd[2] };
                if k != self.feel_k { self.feel_k = k; self.root_bonus = self.feel_sum(depth, k); }
            }
            if !self.feel2.is_empty() && !self.feel_base.is_empty() && (depth == 8 || depth == 10) { self.root_bonus = self.feel_sum(depth, self.feel_k); }
            if let (Some((k0, k1, km)), true) = (self.feel_sw, !self.feel_base.is_empty() && depth_reached >= 4 && best_score.abs() < MATE_THRESHOLD) {
                let sg = if maximizing { 1.0f32 } else { -1.0 };
                let ex = self.root_bonus.iter().find(|(x, _)| *x == best_move).map_or(0.0, |e| e.1);
                let swing = self.feel_was.map_or(0.05, |q| (chance(sg * best_score - ex) - q).abs());
                self.feel_k = (k0 + k1 * swing).min(km);
                let k = self.feel_k;
                self.root_bonus = self.feel_sum(depth, k);
            }
            self.eval.goff = if self.moving_grid > 0 && depth >= self.moving_grid as i32 { self.eval.grain * [0.0, 0.5, 0.25, 0.75][depth as usize & 3] } else { 0.0 };
            if !presorted {
                self.order(&mut board, &mut moves, 0, Some(bm), turn);
            }

            let (mut lo, mut hi) = if depth_reached >= 3 && best_score.abs() < MATE_THRESHOLD {
                (best_score - 0.5, best_score + 0.5)
            } else {
                (-INF, INF)
            };

            let mut local_best: Option<Mv>;
            let mut local_score;
            let mut timed_out = false;

            let use_mtd = self.mtdf && helper.is_none() && depth_reached >= 2
                && best_score.abs() < MATE_THRESHOLD && self.eval.grain >= 0.25;
            if use_mtd {
                // MTD(f): null-window passes that close in on the root value;
                // every score lies on the evaluation's grain, so the window
                // (gamma - grain, gamma) asks "is the value at least gamma?"
                let step = self.eval.grain;
                let mut g = best_score;
                let (mut lower, mut upper) = (-INF, INF);
                local_best = None;
                let mut iters = 0;
                while lower < upper && iters < 60 {
                    iters += 1;
                    let gamma = if g <= lower { g + step } else { g };
                    let (v, mv, to) = self.root_pass(&mut board, &moves, turn, halfmoves, depth,
                                                     gamma - step, gamma, maximizing);
                    if to { timed_out = true; break; }
                    if v < gamma {
                        upper = v;
                        if !maximizing && mv.is_some() { local_best = mv; }
                    } else {
                        lower = v;
                        if maximizing && mv.is_some() { local_best = mv; }
                    }
                    g = v;
                }
                local_score = g;
                if !timed_out && local_best.is_none() { local_best = Some(best_move); }
            } else {
            loop {
                let mut alpha = lo;
                let mut beta = hi;
                local_best = None;
                local_score = if maximizing { -INF } else { INF };

                self.nnue_ensure(0, &board);
                for (mi, m) in moves.iter().enumerate() {
                    if self.out_of_time_now() { timed_out = true; break; }
                    let root_cap = is_capture(&board, m);
                    let u = board.make(m, turn);
                    self.nnue_push(0, &board, &u);
                    let nt = next_turn(&board, turn);
                    self.prev_cap[1] = if root_cap { (m.tr * BOARD_SIZE + m.tc) as i16 } else { -1 };
                    if 1 < self.cur_move.len() { self.cur_move[1] = Some(*m); }
                    let open = if maximizing { alpha <= -INF * 0.5 } else { beta >= INF * 0.5 };
                    let narrow_ok = if maximizing { alpha + PVS_EPS > alpha } else { beta - PVS_EPS < beta };
                    // move proposer (11): proposed moves are searched deeper
                    let dd = depth - 1 + if self.root_prop_plies > 0 && self.root_props.contains(m) { self.root_prop_plies } else { 0 }
                        + self.root_ext.iter().find(|(x, _)| x == m).map_or(0, |e| e.1);   // threat alarm
                    // 18: the window moves by the bonus, so that (score + bonus) is what is compared
                    let extra = if self.root_bonus.is_empty() { 0.0 } else { self.root_bonus.iter().find(|(x, _)| x == m).map_or(0.0, |e| if maximizing { e.1 } else { -e.1 }) };
                    let (alpha0, beta0) = (alpha, beta);
                    if extra != 0.0 { if alpha > -INF * 0.5 { alpha -= extra; } if beta < INF * 0.5 { beta -= extra; } }
                    let mut s = if mi == 0 || !self.use_pvs || open || !narrow_ok {
                        self.alphabeta(&mut board, nt, halfmoves + 1, dd, alpha, beta, 1, true)
                    } else {
                        let (na, nb) = if maximizing { (alpha, alpha + PVS_EPS) } else { (beta - PVS_EPS, beta) };
                        let s0 = self.alphabeta(&mut board, nt, halfmoves + 1, dd, na, nb, 1, true);
                        let inside = if maximizing { s0 > alpha && s0 < beta } else { s0 < beta && s0 > alpha };
                        if inside {
                            self.alphabeta(&mut board, nt, halfmoves + 1, dd, alpha, beta, 1, true)
                        } else { s0 }
                    };
                    if extra != 0.0 {
                        // a move that failed low comes back as exactly the shifted bound: adding the bonus again could land one
                        // rounding step above the best score and make a losing move the best one (18, found 23 Dec)
                        let low = if maximizing { s <= alpha } else { s >= beta };
                        alpha = alpha0; beta = beta0;
                        if s.abs() < MATE_THRESHOLD { s += extra; }
                        if low { s = if maximizing { s.min(alpha0) } else { s.max(beta0) }; }
                    }
                    board.unmake(u);
                    if maximizing {
                        if s > local_score { local_score = s; local_best = Some(*m); }
                        if s > alpha { alpha = s; }
                    } else {
                        if s < local_score { local_score = s; local_best = Some(*m); }
                        if s < beta { beta = s; }
                    }
                    // (24 Dec, found by the first Claude) better than the whole window: look again with an open one. Going on would give the other
                    // moves an inverted window (near a mate f32 cannot hold beta - eps): every board stops after its first answer, false mates
                    if alpha >= beta { break; }
                }

                // a search that ran out of time mid-move is not trustworthy
                if !timed_out && self.out_of_time_now() { timed_out = true; }
                if timed_out { break; }
                let again = local_score <= lo && lo > -INF || local_score >= hi && hi < INF;
                if local_score <= lo && lo > -INF { lo = -INF; } else if local_score >= hi && hi < INF { hi = INF; }
                if again {
                    // the move that broke the window goes first
                    if if maximizing { hi >= INF } else { lo <= -INF } { if let Some(p) = local_best.and_then(|x| moves.iter().position(|y| *y == x)) { let mv = moves.remove(p); moves.insert(0, mv); } }
                    continue;
                }
                break;
            }
            }

            if !timed_out {
                if let Some(lb) = local_best {
                    best_move = lb;
                    best_score = local_score;
                    depth_reached = depth;
                    if let Some(pos) = moves.iter().position(|x| *x == lb) {
                        let mv = moves.remove(pos);
                        moves.insert(0, mv);
                    }
                }
            }

            if timed_out { break; }
            if self.lmp_when > 0 {
                let mine = if maximizing { best_score } else { -best_score };
                self.lmp_on = (mine >= self.lmp_thr) == (self.lmp_when == 1);
            }
            let we_mate = if maximizing { best_score >= MATE_THRESHOLD } else { best_score <= -MATE_THRESHOLD };
            if we_mate { break; }

            if tm {
                // Only one legal move: nothing to think about.
                if moves.len() == 1 { break; }
                if let Some(pb) = prev_best {
                    if pb != best_move { changes = changes * 0.5 + 1.0; stable_iters = 0; }
                    else { changes *= 0.5; stable_iters += 1; }
                }
                // how much worse the position got for the side to move
                let drop = if prev_best.is_none() { 0.0 }
                           else if maximizing { prev_score - best_score } else { best_score - prev_score };
                prev_best = Some(best_move);
                prev_score = best_score;
                if depth >= 4 {
                    let mut f = 1.0 + changes;
                    if drop > 0.3 && best_score.abs() < MATE_THRESHOLD {
                        f *= 1.0 + (drop as f64).min(2.0) * 0.5;
                    }
                    if stable_iters >= 4 { f *= 0.7; }
                    if sharp { f *= 1.3; }
                    if self.tm_sharp && best_score.abs() > 6.0 && best_score.abs() < MATE_THRESHOLD {
                        f *= 0.75;                  // decided: no need to think long
                    }
                    // 12.7 alarm: the search is unsure (its move just changed or its
                    // score dropped) or the network expects our move to lose a piece
                    // or let a king be checked: it may think past the normal cap
                    let net_alarm = self.root_ext.iter().any(|(m, _)| *m == best_move);
                    if net_alarm && self.tm_alarm_end.is_some() { f *= 1.3; }
                    let alarm = self.tm_alarm_end.is_some() && depth >= 6
                        && (changes >= 0.9 || (drop > 0.5 && best_score.abs() < MATE_THRESHOLD) || net_alarm);
                    if alarm && !self.last_tm_alarm && f > 3.0 {
                        self.last_tm_alarm = true;
                        self.tm_hard_end = self.tm_alarm_end;
                        self.deadline = self.cap_deadline(self.tm_alarm_end);
                    }
                    let f = f.clamp(0.5, if self.last_tm_alarm { 5.0 } else { 3.0 });
                    let elapsed = self.tm_start.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
                    let soft = self.tm_target * TM_SOFT * f;
                    if elapsed >= soft { break; }
                    // the next iteration takes longer than this one: don't
                    // start one that would surely be cut off by the hard limit
                    if let Some(he) = self.tm_hard_end {
                        let left = he.saturating_duration_since(Instant::now()).as_secs_f64();
                        if iter_start.elapsed().as_secs_f64() * 1.5 > left { break; }
                    }
                }
            }
        }

        if helper.is_none() && (self.sac_margin > 0.0 || self.cct_check) && depth_reached >= 2
            && best_score.abs() < MATE_THRESHOLD
        {
            if let Some((m, sc)) = self.sacrifice_filter(b, turn, halfmoves, best_move,
                                                         best_score, depth_reached, time_budget) {
                best_move = m;
                best_score = sc;
            }
        }

        (Some(best_move), best_score, depth_reached, self.nodes)
    }

    /// No pointless sacrifices: if the chosen move loses material once the
    /// forced captures are played out (its quiescence leaf), keep it only if
    /// it beats the best material-keeping move by `sac_margin`. Otherwise play
    /// that safe move. The safe candidates (best 3 by their quiescence score)
    /// are checked with a null-window search at the same depth, using up to
    /// 15% extra time. Forced mates are never filtered.
    #[allow(clippy::too_many_arguments)]
    /// Proposed root moves first, in the proposer's order (11).
    fn apply_root_props(&self, moves: &mut Vec<Mv>) {
        if self.root_props.is_empty() { return; }
        let mut out: Vec<Mv> = self.root_props.iter().filter(|p| moves.contains(p)).cloned().collect();
        if self.root_prop_only && !out.is_empty() { *moves = out; return; }
        for m in moves.iter() { if !out.contains(m) { out.push(*m); } }
        *moves = out;
    }

    fn sacrifice_filter(&mut self, b: &Board, turn: i8, halfmoves: i32, best: Mv,
                        best_score: f32, depth: i32, time_budget: f64) -> Option<(Mv, f32)> {
        let maximizing = team_of(turn) == TEAM_RY;
        let sign = if maximizing { 1.0 } else { -1.0 };
        let saved_deadline = self.deadline;
        let leaves = self.move_leaves(b, turn, halfmoves, self.quiesce_depth);
        let root_mat = sign * b.material();
        let loss_of = |l: &Board| root_mat - sign * l.material();
        let best_loss = leaves.iter().find(|(m, _, _)| *m == best)
            .map(|(_, _, l)| loss_of(l)).unwrap_or(0.0);
        if best_loss < 1.0 {
            self.deadline = saved_deadline;
            return None;
        }
        let mut safe: Vec<(Mv, f32)> = leaves.iter()
            .filter(|(m, q, l)| *m != best && loss_of(l) < 0.5 && q.abs() < MATE_THRESHOLD)
            .map(|(m, q, _)| (*m, *q)).collect();
        safe.sort_by(|a, c| {
            let o = a.1.partial_cmp(&c.1).unwrap_or(std::cmp::Ordering::Equal);
            if maximizing { o.reverse() } else { o }
        });
        let base = if self.tm_target > 0.0 { self.tm_target } else { time_budget };
        let mut extra = if base > 0.0 { (base * 0.15).max(0.05) } else { 0.0 };
        if self.tm_target > 0.0 {
            // with time management: at most 2 s past the hard limit (tm_max)
            if let Some(t0) = self.tm_start {
                let left = self.tm_max + 2.0 - t0.elapsed().as_secs_f64();
                extra = extra.min(left.max(0.05));
            }
        }
        self.deadline = self.cap_deadline(if extra > 0.0 {
            Some(Instant::now() + Duration::from_secs_f64(extra))
        } else { None });
        let mut board = b.clone();
        // CCT check: is the sacrifice real? Search it again, deeper, with
        // checks, captures and threats followed further for both sides; the
        // safe moves are then measured against what it is really worth.
        let mut best_score = best_score;
        if self.cct_check {
            let saved = (self.ext_mode, self.qs_checks, self.deadline);
            let mut t = if base > 0.0 { (base * self.cct_share as f64).max(0.05) } else { 0.0 };
            if self.tm_target > 0.0 {
                if let Some(t0) = self.tm_start {
                    t = t.min((self.tm_max + 2.0 - t0.elapsed().as_secs_f64()).max(0.05));
                }
            }
            self.deadline = self.cap_deadline(if t > 0.0 { Some(Instant::now() + Duration::from_secs_f64(t)) } else { None });
            self.ext_mode |= 4;                       // threat moves searched like captures
            self.qs_checks = (self.qs_checks + 2).min(6); // two more plies of quiet checks
            let before = best_score;
            let mut done_depth = 0;
            let u = board.make(&best, turn);
            let nt = next_turn(&board, turn);
            for dd in (depth - 1).max(1)..=(depth + 1) {
                let s = self.alphabeta(&mut board, nt, halfmoves + 1, dd, -INF, INF, 1, true);
                if self.out_of_time_now() { break; }  // cut short: keep the last full depth
                best_score = s;
                done_depth = dd;
            }
            board.unmake(u);
            if done_depth > 0 {
                self.last_cct = Some((best, before, best_score, done_depth + 1));
                // The alternatives get the same deeper look (even when every
                // move loses material): the best of them replaces the
                // sacrifice when it is worth more than the margin.
                let mut alts: Vec<(Mv, f32)> = leaves.iter()
                    .filter(|(m, q, _)| *m != best && q.abs() < MATE_THRESHOLD)
                    .map(|(m, q, _)| (*m, *q)).collect();
                alts.sort_by(|a, c| {
                    let o = a.1.partial_cmp(&c.1).unwrap_or(std::cmp::Ordering::Equal);
                    if maximizing { o.reverse() } else { o }
                });
                self.deadline = self.cap_deadline(if t > 0.0 { Some(Instant::now() + Duration::from_secs_f64(t)) } else { None });
                let mut best_alt: Option<(Mv, f32)> = None;
                for (m, _) in alts.iter().take(3) {
                    let u = board.make(m, turn);
                    let nt = next_turn(&board, turn);
                    let s = self.alphabeta(&mut board, nt, halfmoves + 1, done_depth, -INF, INF, 1, true);
                    board.unmake(u);
                    if self.out_of_time_now() { break; }
                    if best_alt.map_or(true, |(_, bs)| sign * s > sign * bs) { best_alt = Some((*m, s)); }
                }
                self.ext_mode = saved.0;
                self.qs_checks = saved.1;
                if let Some((m, s)) = best_alt {
                    if sign * s > sign * best_score + self.sac_margin.max(0.25) {
                        self.deadline = saved_deadline;
                        return Some((m, s));
                    }
                }
            }
            self.ext_mode = saved.0;
            self.qs_checks = saved.1;
            self.deadline = saved.2;
        }
        self.deadline = self.cap_deadline(if extra > 0.0 {
            Some(Instant::now() + Duration::from_secs_f64(extra))
        } else { None });
        let thr = best_score - sign * self.sac_margin;
        let mut found = None;
        for (m, _) in safe.iter().take(3) {
            if self.out_of_time() { break; }
            let u = board.make(m, turn);
            let nt = next_turn(&board, turn);
            let s = if maximizing {
                self.alphabeta(&mut board, nt, halfmoves + 1, depth - 1, thr - PVS_EPS, thr, 1, true)
            } else {
                self.alphabeta(&mut board, nt, halfmoves + 1, depth - 1, thr, thr + PVS_EPS, 1, true)
            };
            board.unmake(u);
            if self.out_of_time_now() { break; }               // cut short: not trustworthy
            let ok = if maximizing { s >= thr } else { s <= thr };
            if ok { found = Some((*m, s)); break; }
        }
        self.deadline = saved_deadline;
        found
    }

    /// Parallel root search: root moves are split across threads, each with
    /// its own transposition table. Simpler and safer than shared-TT Lazy SMP,
    /// and it still turns idle cores into extra depth.
    pub fn best_move_parallel(&mut self, b: &Board, turn: i8, halfmoves: i32,
                              max_depth: i32, time_budget: f64, threads: usize)
        -> (Option<Mv>, f32, i32, u64)
    {
        let mut probe = b.clone();
        let root_moves = probe.legal_moves(turn);
        if root_moves.is_empty() {
            return (None, no_move_score(b, turn, 0), 0, 0);
        }
        let nthreads = threads.min(root_moves.len()).max(1);
        let t_start = Instant::now();
        if nthreads == 1 {
            let saved = self.threads;
            self.threads = 1;
            let r = self.best_move(b, turn, halfmoves, max_depth, time_budget);
            self.threads = saved;
            return r;
        }

        // Order the root moves best-first with a quick shallow search (up to
        // 10% of the time, max 0.3 s). Each thread then starts with its most
        // promising move, and when groups TIE at the end the move the shallow
        // search liked best wins. Without this, ties (common with a rounded
        // eval) went to whichever move the generator produced first -- e.g. an
        // edge pawn push -- whatever the eval weights said.
        let pre_budget = if time_budget > 0.0 { (time_budget * 0.1).min(0.3) } else { 0.0 };
        let root_moves: Vec<Mv> = self.presort_root(b, turn, halfmoves, pre_budget);
        let rank_of = |m: &Mv| root_moves.iter().position(|x| x == m).unwrap_or(usize::MAX);
        let time_budget = if time_budget > 0.0 {
            (time_budget - t_start.elapsed().as_secs_f64()).max(0.01)
        } else { 0.0 };

        let deadline = if time_budget > 0.0 {
            Some(Instant::now() + Duration::from_secs_f64(time_budget))
        } else { None };
        let maximizing = team_of(turn) == TEAM_RY;

        // Round-robin split keeps strong (well-ordered) moves spread out.
        let chunks: Vec<Vec<Mv>> = (0..nthreads)
            .map(|i| root_moves.iter().enumerate()
                 .filter(|(j, _)| j % nthreads == i)
                 .map(|(_, m)| *m)
                 .collect())
            .collect();

        // Per-thread TT is smaller so total memory stays sane.
        let per_bits = if self.tt_bits > 4 { self.tt_bits - 3 } else { self.tt_bits };
        let fast = self.fast_features;
        let mh = self.max_halfmoves;
        let qd = self.quiesce_depth;
        let use_tt = self.use_tt;
        let use_nm = self.use_null_move;
        let use_lmr = self.use_lmr;
        let qs_threats = self.qs_threats;
        // Clone the evaluator once up front; the thread closures must not
        // borrow `self`.
        let base_eval = self.eval.clone();

        // Each thread returns its result after EVERY completed depth, so the
        // threads can be compared at a depth they all finished. (Comparing a
        // depth-9 result from one group of moves with a depth-8 result from
        // another -- or simply ignoring the slower groups -- can throw away
        // the best move.)
        type Hist = Vec<(i32, Mv, f32)>;
        let results: Vec<(Hist, bool, u64)> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(nthreads);
            for chunk in chunks.into_iter() {
                let eval = base_eval.clone();
                let start_board = b.clone();
                handles.push(scope.spawn(move || {
                    let mut sr = Searcher::with_tt_bits(eval, per_bits);
                    sr.fast_features = fast;
                    sr.max_halfmoves = mh;
                    sr.quiesce_depth = qd;
                    sr.use_tt = use_tt;
                    sr.use_null_move = use_nm;
                    sr.use_lmr = use_lmr;
                    sr.qs_threats = qs_threats;
                    sr.deadline = deadline;

                    let mut board = start_board;
                    let mut my_moves = chunk;
                    let mut best: Option<Mv> = None;
                    let mut best_score = if maximizing { -INF } else { INF };
                    let mut hist: Hist = Vec::new();
                    let mut mate_stop = false;

                    for depth in 1..=max_depth {
                        if sr.out_of_time() { break; }
                        if let Some(bm) = best {
                            sr.order(&mut board, &mut my_moves, 0, Some(bm), turn);
                        }
                        let mut lb: Option<Mv> = None;
                        let mut ls = if maximizing { -INF } else { INF };
                        let mut alpha = -INF;
                        let mut beta = INF;
                        let mut timed = false;

                        for m in my_moves.iter() {
                            if sr.out_of_time() { timed = true; break; }
                            let u = board.make(m, turn);
                            let nt = next_turn(&board, turn);
                            let s = sr.alphabeta(&mut board, nt, halfmoves + 1,
                                                 depth - 1, alpha, beta, 1, true);
                            board.unmake(u);
                            if maximizing {
                                if s > ls { ls = s; lb = Some(*m); }
                                if s > alpha { alpha = s; }
                            } else {
                                if s < ls { ls = s; lb = Some(*m); }
                                if s < beta { beta = s; }
                            }
                        }

                        if !timed {
                            if let Some(x) = lb {
                                best = Some(x);
                                best_score = ls;
                                hist.push((depth, x, ls));
                            }
                        } else {
                            break;
                        }
                        if best_score.abs() >= MATE_THRESHOLD { mate_stop = true; break; }
                    }

                    (hist, mate_stop, sr.nodes)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        // Combine at the deepest depth EVERY thread completed (a thread that
        // stopped early because it found a mate keeps that result for any
        // deeper depth). Pick the best score there; then play that group's
        // deepest move, since its own deeper search refines the same group.
        let mut total_nodes = 0u64;
        let mut common = i32::MAX;
        let mut any = false;
        for (h, mate_stop, n) in results.iter() {
            total_nodes += *n;
            if let Some(last) = h.last() {
                any = true;
                if !*mate_stop && last.0 < common { common = last.0; }
            }
        }
        self.nodes = total_nodes;
        if !any {
            return (Some(root_moves[0]), 0.0, 0, total_nodes);
        }
        if common == i32::MAX {
            // every thread stopped on a mate score
            common = results.iter().filter_map(|(h, _, _)| h.last().map(|x| x.0)).max().unwrap_or(1);
        }

        // Each group's result at the common depth (or its last one, if it
        // stopped earlier on a mate). Rank the groups by it.
        let mut ranked: Vec<(usize, f32, usize)> = results.iter().enumerate()
            .filter_map(|(i, (h, _, _))| h.iter().rev().find(|x| x.0 <= common)
                .map(|x| (i, x.2, rank_of(&x.1))))
            .collect();
        if ranked.is_empty() {
            return (Some(root_moves[0]), 0.0, 0, total_nodes);
        }
        // best score first; on a tie, the move the shallow search ranked higher
        ranked.sort_by(|a, c| {
            let o = a.1.partial_cmp(&c.1).unwrap_or(std::cmp::Ordering::Equal);
            let o = if maximizing { o.reverse() } else { o };
            o.then(a.2.cmp(&c.2))
        });
        let (gi, _, _) = ranked[0];
        let &(gd, gmv, gsc) = results[gi].0.last().unwrap();
        // Play the best group's deepest move -- unless that deeper search now
        // scores it below the runner-up group, in which case the runner-up's
        // own deepest move is the safer choice.
        if ranked.len() > 1 {
            let rs = ranked[1].1;
            let worse = if maximizing { gsc < rs } else { gsc > rs };
            if gd > common && worse {
                let &(rd, rmv, rsc) = results[ranked[1].0].0.last().unwrap();
                return (Some(rmv), rsc, common.min(rd), total_nodes);
            }
        }
        (Some(gmv), gsc, common.min(gd), total_nodes)
    }

    /// Root moves best-first by a shallow search with the eval NOT rounded.
    /// Used to break ties: with a rounded eval many root moves score exactly
    /// the same, and the choice would otherwise fall to move-generation order
    /// (e.g. an edge pawn) instead of the eval's own preference.
    pub fn presort_root(&mut self, b: &Board, turn: i8, halfmoves: i32, budget: f64) -> Vec<Mv> {
        let grain = self.eval.grain;
        self.eval.grain = 0.0;
        let nodes = self.nodes;
        let ranked = self.rank_moves(b, turn, halfmoves, 2, budget);
        self.nodes += nodes;
        self.eval.grain = grain;
        self.deadline = None;
        ranked.into_iter().map(|(m, _)| m).collect()
    }

    /// Score every legal move at the root ("suggest moves for the pieces").
    /// 15: a short calculation for EVERY legal move, for the diffuser: its score (mover's view) after a search of each of `depths` plies.
    /// Moves more than `margin` behind the best only get "at most this". Stops after `limit` positions (the scores so far stand in for the rest).
    pub fn move_scores(&mut self, b: &Board, turn: i8, halfmoves: i32, depths: &[i32], margin: f32, limit: u64) -> Vec<(Mv, Vec<f32>)> {
        let mut own = b.clone();
        own.see2 = self.see2;
        self.start_sums();
        self.set_root(b, turn);
        self.tt.new_search();
        self.age_hist2();
        self.deadline = None;
        self.nodes = 0;
        for k in self.killers.iter_mut() { *k = [None, None]; }
        let keep = self.node_limit;
        self.node_limit = limit;
        let moves = own.legal_moves(turn);
        let maximizing = team_of(turn) == TEAM_RY;
        let sign = if maximizing { 1.0f32 } else { -1.0 };
        let nt = next_turn(b, turn);
        let mut out: Vec<Vec<f32>> = vec![vec![0.0; depths.len()]; moves.len()];
        let mut order: Vec<usize> = (0..moves.len()).collect();
        for (k, d) in depths.iter().enumerate() {
            let mut best = f32::NEG_INFINITY;
            for &i in order.iter() {
                if self.aborted() { out[i][k] = if k > 0 { out[i][k - 1] } else { 0.0 }; continue; }
                let m = moves[i];
                self.nnue_ensure(0, &own);
                self.ps_ensure(0, &own);
                let u = own.make(&m, turn);
                self.nnue_push(0, &own, &u);
                if 1 < self.ext_used.len() { self.ext_used[1] = 0; }
                if 1 < self.cur_move.len() { self.cur_move[1] = Some(m); }
                if 1 < self.cur_pc.len() { self.cur_pc[1] = NO_PC; }
                if 1 < self.prev_cap.len() { self.prev_cap[1] = -1; }
                let (a, z) = if best == f32::NEG_INFINITY || best < -MATE_THRESHOLD { (-INF, INF) } else if maximizing { (best - margin, INF) } else { (-INF, -(best - margin)) };
                let s = if *d <= 1 { let q = self.quiesce_depth; self.quiesce(&mut own, nt, halfmoves + 1, a, z, q, 1) } else { self.alphabeta(&mut own, nt, halfmoves + 1, d - 1, a, z, 1, true) };
                own.unmake(u);
                let v = sign * s;
                out[i][k] = if self.aborted() && k > 0 { out[i][k - 1] } else { v };
                if v > best && !self.aborted() { best = v; }
            }
            order.sort_by(|x, y| out[*y][k].partial_cmp(&out[*x][k]).unwrap_or(std::cmp::Ordering::Equal));
        }
        self.node_limit = keep;
        moves.into_iter().zip(out).collect()
    }

    pub fn rank_moves(&mut self, b: &Board, turn: i8, halfmoves: i32,
                      depth: i32, time_budget: f64) -> Vec<(Mv, f32)> {
        self.set_root(b, turn);
        self.tt.new_search();
        self.nodes = 0;
        self.deadline = if time_budget > 0.0 {
            Some(Instant::now() + Duration::from_secs_f64(time_budget))
        } else { None };

        let mut board = b.clone();
        let mut moves = board.legal_moves(turn);
        self.order(&mut board, &mut moves, 0, None, turn);

        let maximizing = team_of(turn) == TEAM_RY;
        let mut scored: Vec<(Mv, f32)> = Vec::with_capacity(moves.len());

        for m in moves.iter() {
            let u = board.make(m, turn);
            let nt = next_turn(&board, turn);
            let s = self.alphabeta(&mut board, nt, halfmoves + 1,
                                   (depth - 1).max(0), -INF, INF, 1, true);
            board.unmake(u);
            scored.push((*m, s));
        }

        if maximizing {
            scored.sort_by(|a, c| c.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        } else {
            scored.sort_by(|a, c| a.1.partial_cmp(&c.1).unwrap_or(std::cmp::Ordering::Equal));
        }
        scored
    }
}
