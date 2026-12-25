// board.rs — 14x14 four-player team chess board + move generation.
//
// Layout (Chess.com FEN4):
//   RED    bottom : pieces row13, pawns row12
//   YELLOW top    : pieces row0,  pawns row1
//   BLUE   left   : pieces col0,  pawns col1
//   GREEN  right  : pieces col13, pawns col12
// Teams: RED+YELLOW (team 0) vs BLUE+GREEN (team 1)
// Turn order R -> B -> Y -> G, so teams alternate every ply.

pub const BOARD_SIZE: i32 = 14;
pub const NUM_SQUARES: usize = 196;

pub const RED: i8 = 0;
pub const BLUE: i8 = 1;
pub const YELLOW: i8 = 2;
pub const GREEN: i8 = 3;
pub const NONE_P: i8 = 4;

pub const EMPTY: i8 = 0;
pub const PAWN: i8 = 1;
pub const KNIGHT: i8 = 2;
pub const BISHOP: i8 = 3;
pub const ROOK: i8 = 4;
pub const QUEEN: i8 = 5;
pub const KING: i8 = 6;

pub const TEAM_RY: i8 = 0;
pub const TEAM_BG: i8 = 1;

#[inline(always)]
pub fn team_of(p: i8) -> i8 {
    if p == RED || p == YELLOW { TEAM_RY } else { TEAM_BG }
}

#[inline(always)]
pub fn is_dead(r: i32, c: i32) -> bool {
    (r < 3 && c < 3) || (r < 3 && c > 10) || (r > 10 && c < 3) || (r > 10 && c > 10)
}

#[inline(always)]
pub fn in_bounds(r: i32, c: i32) -> bool {
    r >= 0 && r < BOARD_SIZE && c >= 0 && c < BOARD_SIZE && !is_dead(r, c)
}

pub const KNIGHT_MOVES: [(i32, i32); 8] = [
    (2, 1), (2, -1), (-2, 1), (-2, -1), (1, 2), (1, -2), (-1, 2), (-1, -2),
];
pub const ROOK_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
pub const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
pub const QUEEN_DIRS: [(i32, i32); 8] = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)];

/// 18: what a piece is worth in an exchange (pawn .. queen). Set from the engine at the start of every search; at first the prices of normal chess, as in piece_value().
pub static mut TRADE: [f32; 8] = [0.0, 1.0, 3.0, 3.0, 5.0, 9.0, 0.0, 0.0];
#[inline(always)]
pub fn trade_value(t: i8) -> f32 { unsafe { *(std::ptr::addr_of!(TRADE) as *const f32).add(t as usize & 7) } }

#[inline(always)]
pub fn piece_value(t: i8) -> f32 {
    match t {
        PAWN => 1.0, KNIGHT => 3.0, BISHOP => 3.0,
        ROOK => 5.0, QUEEN => 9.0, KING => 0.0,
        _ => 0.0,
    }
}

// ── Castling (Chess.com 4-player setup; queen on each player's left) ──────
/// One castling side: the rook's first square, where king and rook go, the
/// squares that must be empty between them, and the square the king passes.
pub struct CastleSide {
    pub rook: (i32, i32),
    pub king_to: (i32, i32),
    pub rook_to: (i32, i32),
    pub empty: &'static [(i32, i32)],
    pub pass: (i32, i32),
}
/// Kings' first squares: Red h1, Blue a7, Yellow g14, Green n8 (row, col).
pub const KING_START: [(i32, i32); 4] = [(13, 7), (7, 0), (0, 6), (6, 13)];
/// [player][0 = kingside, 1 = queenside]. Right bit = player * 2 + side.
pub const CASTLE: [[CastleSide; 2]; 4] = [
    [CastleSide { rook: (13, 10), king_to: (13, 9), rook_to: (13, 8), empty: &[(13, 8), (13, 9)], pass: (13, 8) },
     CastleSide { rook: (13, 3), king_to: (13, 5), rook_to: (13, 6), empty: &[(13, 4), (13, 5), (13, 6)], pass: (13, 6) }],
    [CastleSide { rook: (10, 0), king_to: (9, 0), rook_to: (8, 0), empty: &[(8, 0), (9, 0)], pass: (8, 0) },
     CastleSide { rook: (3, 0), king_to: (5, 0), rook_to: (6, 0), empty: &[(4, 0), (5, 0), (6, 0)], pass: (6, 0) }],
    [CastleSide { rook: (0, 3), king_to: (0, 4), rook_to: (0, 5), empty: &[(0, 4), (0, 5)], pass: (0, 5) },
     CastleSide { rook: (0, 10), king_to: (0, 8), rook_to: (0, 7), empty: &[(0, 7), (0, 8), (0, 9)], pass: (0, 7) }],
    [CastleSide { rook: (3, 13), king_to: (4, 13), rook_to: (5, 13), empty: &[(4, 13), (5, 13)], pass: (5, 13) },
     CastleSide { rook: (10, 13), king_to: (8, 13), rook_to: (7, 13), empty: &[(7, 13), (8, 13), (9, 13)], pass: (7, 13) }],
];

// ── Zobrist tables (built once, shared) ─────────────────────────────────
use std::sync::OnceLock;

pub struct ZobristTables {
    piece: Box<[u64; 8192]>, // [square * 32 + type * 4 + owner] (type 0 = empty: 0)
    pub turn: [u64; 4],
    pub ep: Vec<u64>,    // [square]: an en passant capture onto this square is possible
    pub castle: [u64; 8], // [player * 2 + side]: that castling right is still there
}

impl ZobristTables {
    #[inline(always)]
    pub fn piece_key(&self, sq: usize, t: i8, o: i8) -> u64 {
        if o < 0 { return 0; }
        self.piece[(sq << 5 | (t as usize & 7) << 2 | (o as usize & 3)) & 8191]
    }
}

struct SplitMix64(u64);
impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

static ZOBRIST: OnceLock<ZobristTables> = OnceLock::new();

pub fn zobrist() -> &'static ZobristTables {
    ZOBRIST.get_or_init(|| {
        let mut rng = SplitMix64(0x1234_5678_9ABC_DEF0);
        let mut piece = vec![0u64; NUM_SQUARES * 6 * 4];
        for v in piece.iter_mut() { *v = rng.next(); }
        let mut quick = Box::new([0u64; 8192]);
        for sq in 0..NUM_SQUARES { for t in 0..6usize { for o in 0..4usize { quick[sq << 5 | (t + 1) << 2 | o] = piece[(sq * 6 + t) * 4 + o]; } } }
        let mut turn = [0u64; 4];
        for v in turn.iter_mut() { *v = rng.next(); }
        let mut ep = vec![0u64; NUM_SQUARES];       // drawn after the others: their keys stay the same
        for v in ep.iter_mut() { *v = rng.next(); }
        let mut castle = [0u64; 8];
        for v in castle.iter_mut() { *v = rng.next(); }
        ZobristTables { piece: quick, turn, ep, castle }
    })
}

// ── Board geometry (built once): rays and knight jumps per square ───────
// Walking a precomputed list replaces per-step bounds and corner checks.
// Directions are QUEEN_DIRS: 0..3 orthogonal, 4..7 diagonal.

/// 15: which squares attack the next player's king (see Board::check_squares).
/// What is known about the own king while moves are listed: which pieces need a second look (pinned ones, and all
/// pawns when an en passant capture is possible), the players that attack, the board without the king.
/// must: in check, where a piece other than the king has to go.
struct Safety { k: usize, in_check: bool, ep_on: bool, foes: u8, watched: [u64; 4], open: [u64; 4], must: [u64; 4] }
impl Safety { #[inline(always)] fn watch(&self, i: usize) -> bool { bb_hit(&self.watched, i) } }

/// No en passant chance; and from the square a double step passed to the pawn, for each player.
pub const NO_EP: [u8; 4] = [255; 4];
const EP_STEP: [i32; 4] = [-14, 1, 14, -1];

#[derive(Clone)]
pub struct CheckSquares {
    pub ok: bool,
    kn: [u64; 4], adj: [u64; 4], pawn: [u64; 4], orth: [u64; 4], diag: [u64; 4],
    disc: [(u16, u16); 16],      // (a piece of the mover that hides a slider from a king, that line: king's square * 16 + direction)
    n: usize,
}

pub struct Geometry {
    pub walk: Vec<([[u8; 13]; 8], [u8; 8])>, // [sq].0[dir] -> squares outward, [sq].1[dir] -> how many
    pub kn: Vec<[u8; 8]>,        // [sq] -> knight targets
    pub kn_n: Vec<u8>,
    // 256-bit masks (bit i = square i): the same squares as the lists above
    pub info: Vec<SqInfo>,       // [sq]: all of a square's masks side by side in memory (15)
    pub line_dir: Vec<u8>,       // [a * 196 + b] -> d if b is on ray d from a, else 255
    // 15: for listing moves without counting rows and columns again
    pub rc: Vec<[i32; 2]>,       // [sq] -> row, column
    kn_in: Vec<([u8; 8], u8)>,   // [sq] -> knight targets on the board, how many
    near: Vec<([u8; 8], u8)>,    // [sq] -> the squares next to it on the board, how many
    pawn_go: Vec<PawnGo>,        // [player * 196 + sq]
    pawn_reach: Vec<[u64; 4]>,   // [player * 196 + sq] -> every square a pawn could go to from there
    promo_bb: [[u64; 4]; 4],     // [player] -> where its pawns become queens
}

/// Where a pawn can go from one square (255 = nowhere): one step, two steps, its two captures; promo: bit 0 = the
/// step makes a queen, bits 1 and 2 = the captures do.
#[derive(Clone, Copy)]
struct PawnGo { one: u8, two: u8, cap: [u8; 2], promo: u8 }

/// The masks of one square: 0..7 = its rays (QUEEN_DIRS), 8 = all straight rays, 9 = all diagonal rays, 10 = knight squares,
/// 11 = the first square of each ray (neighbours), 12..15 = where a pawn of player 0..3 hits it from.
#[repr(align(64))]
pub struct SqInfo(pub [[u64; 4]; 16]);

impl Geometry {
    /// The pieces of `occ` strictly between two squares that stand on one line.
    #[inline(always)]
    pub fn between(&self, a: usize, b: usize, occ: &[u64; 4]) -> [u64; 4] {
        let r = &self.info[a].0[self.line_dir[a * NUM_SQUARES + b] as usize & 15];
        let q = &self.info[b].0[self.line_dir[b * NUM_SQUARES + a] as usize & 15];
        [r[0] & q[0] & occ[0], r[1] & q[1] & occ[1], r[2] & q[2] & occ[2], r[3] & q[3] & occ[3]]
    }
}

impl Geometry {
    /// Nothing of `occ` strictly between two squares that stand on one line?
    #[inline(always)]
    pub fn clear_between(&self, a: usize, b: usize, occ: &[u64; 4]) -> bool {
        let r = &self.info[a].0[self.line_dir[a * NUM_SQUARES + b] as usize & 15];
        let q = &self.info[b].0[self.line_dir[b * NUM_SQUARES + a] as usize & 15];
        let x = [r[0] & q[0], r[1] & q[1], r[2] & q[2], r[3] & q[3]];
        !bb_any_and(&x, occ)
    }
}

/// Rays whose squares come in increasing index order (the nearest piece on
/// the ray is then the lowest set bit; on the others the highest).
pub const RAY_INC: [bool; 8] = [true, false, true, false, true, true, false, false];

#[inline(always)]
pub fn bb_hit(m: &[u64; 4], i: usize) -> bool { (m[(i >> 6) & 3] >> (i & 63)) & 1 != 0 }

#[inline(always)]
pub fn bb_any_and(a: &[u64; 4], b: &[u64; 4]) -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx"))]
    unsafe {
        use std::arch::x86_64::*;
        return _mm256_testz_si256(_mm256_loadu_si256(a.as_ptr() as *const __m256i), _mm256_loadu_si256(b.as_ptr() as *const __m256i)) == 0;
    }
    #[allow(unreachable_code)]
    { ((a[0] & b[0]) | (a[1] & b[1]) | (a[2] & b[2]) | (a[3] & b[3])) != 0 }
}
#[inline(always)]
pub fn bb_any(a: &[u64; 4]) -> bool { (a[0] | a[1] | a[2] | a[3]) != 0 }

/// The nearest piece of `occ` on ray `d` from `sq` (square index), if any.
#[inline(always)]
pub fn first_on_ray(g: &Geometry, d: usize, sq: usize, occ: &[u64; 4]) -> Option<usize> {
    let r = &g.info[sq].0[d];
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        // (the four words at once: which of them have a piece, then the first or the last of those)
        use std::arch::x86_64::*;
        let x = _mm256_and_si256(_mm256_loadu_si256(r.as_ptr() as *const __m256i), _mm256_loadu_si256(occ.as_ptr() as *const __m256i));
        let nz = !(_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(x, _mm256_setzero_si256()))) as u32) & 15;
        if nz == 0 { return None; }
        let mut m = [0u64; 4];
        _mm256_storeu_si256(m.as_mut_ptr() as *mut __m256i, x);
        return Some(if RAY_INC[d] { let w = nz.trailing_zeros() as usize; w * 64 + m[w & 3].trailing_zeros() as usize } else { let w = 31 - nz.leading_zeros() as usize; w * 64 + 63 - m[w & 3].leading_zeros() as usize });
    }
    #[allow(unreachable_code)]
    {
        if RAY_INC[d] {
            for w in 0..4 {
                let m = r[w] & occ[w];
                if m != 0 { return Some(w * 64 + m.trailing_zeros() as usize); }
            }
        } else {
            for w in (0..4).rev() {
                let m = r[w] & occ[w];
                if m != 0 { return Some(w * 64 + 63 - m.leading_zeros() as usize); }
            }
        }
        None
    }
}

static GEOMETRY: OnceLock<Geometry> = OnceLock::new();

#[inline(always)]
pub fn geo() -> &'static Geometry {
    GEOMETRY.get_or_init(|| {
        let mut ray = vec![[0u8; 13]; 8 * NUM_SQUARES];
        let mut ray_n = vec![0u8; 8 * NUM_SQUARES];
        let mut kn = vec![[0u8; 8]; NUM_SQUARES];
        let mut kn_n = vec![0u8; NUM_SQUARES];
        for sq in 0..NUM_SQUARES {
            let (r0, c0) = ((sq as i32) / BOARD_SIZE, (sq as i32) % BOARD_SIZE);
            for (d, (dr, dc)) in QUEEN_DIRS.iter().enumerate() {
                let (mut r, mut c) = (r0 + dr, c0 + dc);
                let mut n = 0usize;
                while in_bounds(r, c) {
                    ray[d * NUM_SQUARES + sq][n] = (r * BOARD_SIZE + c) as u8;
                    n += 1;
                    r += dr; c += dc;
                }
                ray_n[d * NUM_SQUARES + sq] = n as u8;
            }
            let mut n = 0usize;
            for (dr, dc) in KNIGHT_MOVES.iter() {
                let (r, c) = (r0 + dr, c0 + dc);
                // same test as the knight loops in is_in_check (board edges only)
                if r >= 0 && r < BOARD_SIZE && c >= 0 && c < BOARD_SIZE {
                    kn[sq][n] = (r * BOARD_SIZE + c) as u8;
                    n += 1;
                }
            }
            kn_n[sq] = n as u8;
        }
        let set = |m: &mut [u64; 4], i: usize| m[i >> 6] |= 1u64 << (i & 63);
        let mut ray_bb = vec![[0u64; 4]; 8 * NUM_SQUARES];
        let mut kn_bb = vec![[0u64; 4]; NUM_SQUARES];
        let mut adj_bb = vec![[0u64; 4]; NUM_SQUARES];
        let mut pawn_from_bb = vec![[0u64; 4]; 4 * NUM_SQUARES];
        let mut line_dir = vec![255u8; NUM_SQUARES * NUM_SQUARES];
        for sq in 0..NUM_SQUARES {
            for d in 0..8usize {
                let n = ray_n[d * NUM_SQUARES + sq] as usize;
                for j in 0..n {
                    let t = ray[d * NUM_SQUARES + sq][j] as usize;
                    set(&mut ray_bb[d * NUM_SQUARES + sq], t);
                    line_dir[sq * NUM_SQUARES + t] = d as u8;
                }
                if n > 0 {
                    let t = ray[d * NUM_SQUARES + sq][0] as usize;
                    set(&mut adj_bb[sq], t);
                    if d >= 4 {
                        for o in 0..4i8 {
                            if pawn_hits_from(d, o) { set(&mut pawn_from_bb[o as usize * NUM_SQUARES + sq], t); }
                        }
                    }
                }
            }
            for j in 0..kn_n[sq] as usize { set(&mut kn_bb[sq], kn[sq][j] as usize); }
        }
        let mut star_bb = vec![[0u64; 4]; 2 * NUM_SQUARES];
        for sq in 0..NUM_SQUARES { for d in 0..8usize { for w in 0..4 { star_bb[(d >= 4) as usize * NUM_SQUARES + sq][w] |= ray_bb[d * NUM_SQUARES + sq][w]; } } }
        let rc: Vec<[i32; 2]> = (0..NUM_SQUARES as i32).map(|i| [i / BOARD_SIZE, i % BOARD_SIZE]).collect();
        let sq_of = |r: i32, c: i32| -> u8 { if in_bounds(r, c) { (r * BOARD_SIZE + c) as u8 } else { 255 } };
        let list = |sq: usize, steps: &[(i32, i32)]| -> ([u8; 8], u8) {
            let (mut v, mut n) = ([255u8; 8], 0usize);
            for (dr, dc) in steps { let q = sq_of(rc[sq][0] + dr, rc[sq][1] + dc); if q != 255 { v[n] = q; n += 1; } }
            (v, n as u8)
        };
        let kn_in = (0..NUM_SQUARES).map(|i| list(i, &KNIGHT_MOVES)).collect();
        let near = (0..NUM_SQUARES).map(|i| list(i, &QUEEN_DIRS)).collect();
        let (mut pawn_go, mut pawn_reach, mut promo_bb) = (Vec::with_capacity(4 * NUM_SQUARES), vec![[0u64; 4]; 4 * NUM_SQUARES], [[0u64; 4]; 4]);
        for pl in 0..4i8 {
            let (dr, dc) = match pl { RED => (-1, 0), YELLOW => (1, 0), BLUE => (0, 1), _ => (0, -1) };
            for i in 0..NUM_SQUARES {
                let (fr, fc) = (rc[i][0], rc[i][1]);
                if in_bounds(fr, fc) && Board::is_promo_rank(pl, fr, fc) { set(&mut promo_bb[pl as usize], i); }
                let start = match pl { RED => fr == 12, YELLOW => fr == 1, BLUE => fc == 1, _ => fc == 12 };
                let one = sq_of(fr + dr, fc + dc);
                let two = if start && one != 255 { sq_of(fr + 2 * dr, fc + 2 * dc) } else { 255 };
                let cap = if pl == RED || pl == YELLOW { [sq_of(fr + dr, fc + 1), sq_of(fr + dr, fc - 1)] } else { [sq_of(fr + 1, fc + dc), sq_of(fr - 1, fc + dc)] };
                let mut promo = 0u8;
                for (k, q) in [one, cap[0], cap[1]].iter().enumerate() { if *q != 255 && Board::is_promo_rank(pl, rc[*q as usize][0], rc[*q as usize][1]) { promo |= 1 << k; } }
                for q in [one, two, cap[0], cap[1]] { if q != 255 { set(&mut pawn_reach[pl as usize * NUM_SQUARES + i], q as usize); } }
                pawn_go.push(PawnGo { one, two, cap, promo });
            }
        }
        let info = (0..NUM_SQUARES).map(|s| {
            let mut m = [[0u64; 4]; 16];
            for d in 0..8usize { m[d] = ray_bb[d * NUM_SQUARES + s]; }
            m[8] = star_bb[s]; m[9] = star_bb[NUM_SQUARES + s]; m[10] = kn_bb[s]; m[11] = adj_bb[s];
            for p in 0..4usize { m[12 + p] = pawn_from_bb[p * NUM_SQUARES + s]; }
            SqInfo(m)
        }).collect();
        let walk = (0..NUM_SQUARES).map(|s| { let (mut q, mut n) = ([[0u8; 13]; 8], [0u8; 8]); for d in 0..8usize { q[d] = ray[d * NUM_SQUARES + s]; n[d] = ray_n[d * NUM_SQUARES + s]; } (q, n) }).collect();
        Geometry { walk, kn, kn_n, info, line_dir, rc, kn_in, near, pawn_go, pawn_reach, promo_bb }
    })
}

/// For a diagonal direction d (4..7) from a king: would a pawn of `owner`
/// standing one step away along d attack that king?
#[inline(always)]
pub fn pawn_hits_from(d: usize, owner: i8) -> bool {
    let (dr, dc) = QUEEN_DIRS[d];
    match owner {
        RED => dr == 1,
        YELLOW => dr == -1,
        BLUE => dc == -1,
        GREEN => dc == 1,
        _ => false,
    }
}

/// What make_lite() changed, for unmake_lite().
#[derive(Clone, Copy)]
pub struct LiteUndo {
    fi: usize,
    ti: usize,
    fs: (i8, i8),
    ts: (i8, i8),
    king_saved: i32,       // -2 = the king did not move
    cap_king_saved: i32,   // -2 = no king taken
    elim: i8,              // player eliminated by this move, or NONE_P
    ep_ci: i16,            // en passant: square of the pawn taken, or -1
    ep_cs: (i8, i8),       // ... and that pawn
    cr: (i16, i16),        // castling: the rook's from and to squares, or (-1, -1)
}

/// Everything needed to undo a make() -- lets the search mutate one board
/// in place instead of cloning ~400 bytes per move.
#[derive(Clone, Copy)]
pub struct Undo {
    from_sq: usize,
    to_sq: usize,
    from_piece: (i8, i8),
    to_piece: (i8, i8),
    hash: u64,
    king_saved: (i8, i32),
    cap_king_saved: (i8, i32),
    points_delta: i32,
    mover: i8,
    elim: i8,
    ep_saved: [u8; 4],          // en passant state before the move
    ep_cap: i16,                // en passant: square of the pawn taken, or -1
    ep_cap_piece: (i8, i8),
    castle_saved: u8,           // castling rights before the move
    castle_rook: (i16, i16),    // castling: the rook's from and to squares, or (-1, -1)
}

impl Undo {
    pub fn nothing() -> Undo { Undo { from_sq: 0, to_sq: 0, from_piece: (EMPTY, NONE_P), to_piece: (EMPTY, NONE_P), hash: 0, king_saved: (NONE_P, 0), cap_king_saved: (NONE_P, 0), points_delta: 0, mover: 0, elim: NONE_P, ep_saved: NO_EP, ep_cap: -1, ep_cap_piece: (EMPTY, NONE_P), castle_saved: 0, castle_rook: (-1, -1) } }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Mv {
    pub fr: i32,
    pub fc: i32,
    pub tr: i32,
    pub tc: i32,
    pub promo: i8,
}

impl Mv {
    #[inline(always)]
    pub fn new(fr: i32, fc: i32, tr: i32, tc: i32) -> Self {
        Mv { fr, fc, tr, tc, promo: EMPTY }
    }
}

#[derive(Clone)]
pub struct Board {
    // sq[i*2] = piece type, sq[i*2+1] = owner
    pub sq: [i8; NUM_SQUARES * 2],
    pub eliminated: [bool; 4],
    pub points: [i32; 4],
    /// Cached king square index per player (-1 = none). Avoids a 196-square
    /// scan on every is_in_check, which was the dominant search cost.
    pub king_pos: [i32; 4],
    /// Incrementally maintained Zobrist hash of the piece placement.
    pub hash: u64,
    /// Occupancy per owner: bit i set <=> square i holds a piece of that
    /// player. Iterating set bits visits squares in row-major order, the
    /// same order as a 14x14 scan, so results do not change.
    pub occ: [[u64; 4]; 4],
    /// Every occupied square, whoever owns it (the ray walks stop at any piece).
    pub all: [u64; 4],
    /// Squares per piece type (index = type, 0 unused), all owners together.
    pub tbb: [[u64; 4]; 7],
    /// En passant (Chess.com Teams; both opponents since release 17.1): after a pawn's double step each opponent may
    /// take it on their next turn, by moving a pawn to the square it passed. [the player who made the double step] ->
    /// that square, 255 = none. Kept (and hashed) only while an opponent who still has that turn has a pawn that can.
    pub ep: [u8; 4],
    /// 15: exchanges are counted with the right to stop (search.rs see_stop)
    pub see2: bool,
    /// Castling rights still there: bit player * 2 + side (0 kingside, 1 queenside).
    pub castle: u8,
}

#[inline(always)]
fn occ_set(m: &mut [u64; 4], i: usize) { m[(i >> 6) & 3] |= 1u64 << (i & 63); }
#[inline(always)]
fn occ_clear(m: &mut [u64; 4], i: usize) { m[(i >> 6) & 3] &= !(1u64 << (i & 63)); }

impl Board {
    pub fn new() -> Self {
        let mut b = Board {
            sq: [0; NUM_SQUARES * 2],
            eliminated: [false; 4],
            points: [0; 4],
            king_pos: [-1; 4],
            hash: 0,
            occ: [[0; 4]; 4],
            all: [0; 4],
            tbb: [[0; 4]; 7],
            ep: NO_EP,
            see2: false,
            castle: 0,
        };
        for i in 0..NUM_SQUARES {
            b.sq[i * 2 + 1] = NONE_P;
        }
        b.reset();
        b
    }

    pub fn empty() -> Self {
        let mut b = Board {
            sq: [0; NUM_SQUARES * 2],
            eliminated: [false; 4],
            points: [0; 4],
            king_pos: [-1; 4],
            hash: 0,
            occ: [[0; 4]; 4],
            all: [0; 4],
            tbb: [[0; 4]; 7],
            ep: NO_EP,
            see2: false,
            castle: 0,
        };
        for i in 0..NUM_SQUARES {
            b.sq[i * 2 + 1] = NONE_P;
        }
        b
    }

    /// Wipe every square, resetting hash and king cache with it.
    pub fn clear(&mut self) {
        for i in 0..NUM_SQUARES {
            self.sq[i * 2] = EMPTY;
            self.sq[i * 2 + 1] = NONE_P;
        }
        self.eliminated = [false; 4];
        self.points = [0; 4];
        self.king_pos = [-1; 4];
        self.hash = 0;
        self.occ = [[0; 4]; 4];
        self.all = [0; 4];
        self.tbb = [[0; 4]; 7];
        self.ep = NO_EP;
        self.castle = 0;
    }

    #[inline(always)]
    pub fn idx(r: i32, c: i32) -> usize {
        (r * BOARD_SIZE + c) as usize
    }

    #[inline(always)]
    pub fn get(&self, r: i32, c: i32) -> (i8, i8) {
        let i = Board::idx(r, c);
        (self.sq[i * 2], self.sq[i * 2 + 1])
    }

    #[inline(always)]
    pub fn set(&mut self, r: i32, c: i32, t: i8, o: i8) {
        let i = Board::idx(r, c);
        let z = zobrist();
        let (ot, oo) = (self.sq[i * 2], self.sq[i * 2 + 1]);
        if ot != EMPTY {
            self.hash ^= z.piece_key(i, ot, oo);
            if ot == KING && oo != NONE_P {
                self.king_pos[oo as usize] = -1;
            }
            if (oo as usize) < 4 { occ_clear(&mut self.occ[oo as usize], i); }
            occ_clear(&mut self.all, i);
            occ_clear(&mut self.tbb[ot as usize], i);
        }
        self.sq[i * 2] = t;
        self.sq[i * 2 + 1] = o;
        if t != EMPTY {
            self.hash ^= z.piece_key(i, t, o);
            if t == KING && o != NONE_P {
                self.king_pos[o as usize] = i as i32;
            }
            if (o as usize) < 4 { occ_set(&mut self.occ[o as usize], i); }
            occ_set(&mut self.all, i);
            occ_set(&mut self.tbb[t as usize], i);
        }
    }

    pub fn reset(&mut self) {
        self.clear();

        for c in 3..11 { self.set(12, c, PAWN, RED); }
        let rb = [ROOK, KNIGHT, BISHOP, QUEEN, KING, BISHOP, KNIGHT, ROOK];
        for (i, &t) in rb.iter().enumerate() { self.set(13, 3 + i as i32, t, RED); }

        for c in 3..11 { self.set(1, c, PAWN, YELLOW); }
        let yb = [ROOK, KNIGHT, BISHOP, KING, QUEEN, BISHOP, KNIGHT, ROOK];
        for (i, &t) in yb.iter().enumerate() { self.set(0, 3 + i as i32, t, YELLOW); }

        for r in 3..11 { self.set(r, 1, PAWN, BLUE); }
        let bb = [ROOK, KNIGHT, BISHOP, QUEEN, KING, BISHOP, KNIGHT, ROOK];
        for (i, &t) in bb.iter().enumerate() { self.set(3 + i as i32, 0, t, BLUE); }

        for r in 3..11 { self.set(r, 12, PAWN, GREEN); }
        let gb = [ROOK, KNIGHT, BISHOP, KING, QUEEN, BISHOP, KNIGHT, ROOK];
        for (i, &t) in gb.iter().enumerate() { self.set(3 + i as i32, 13, t, GREEN); }
        self.set_castling(0xFF);
    }

    /// Set the castling rights (bit player * 2 + side), keeping only those whose
    /// king and rook stand on their first squares; the hash follows.
    pub fn set_castling(&mut self, bits: u8) {
        let z = zobrist();
        for bit in 0..8 { if self.castle & (1 << bit) != 0 { self.hash ^= z.castle[bit]; } }
        let mut c = 0u8;
        for p in 0..4usize {
            let (kr, kc) = KING_START[p];
            if self.get(kr, kc) != (KING, p as i8) { continue; }
            for sd in 0..2usize {
                let bit = p * 2 + sd;
                let (rr, rc) = CASTLE[p][sd].rook;
                if bits & (1 << bit) != 0 && self.get(rr, rc) == (ROOK, p as i8) { c |= 1 << bit; }
            }
        }
        self.castle = c;
        for bit in 0..8 { if c & (1 << bit) != 0 { self.hash ^= z.castle[bit]; } }
    }

    /// The castling side (0 kingside, 1 queenside) if `m` is `player`'s
    /// castling move: the king from its first square to its castling square.
    #[inline(always)]
    pub fn castle_side_of(m: &Mv, player: i8) -> Option<usize> {
        if player < 0 || player > 3 { return None; }
        let p = player as usize;
        if (m.fr, m.fc) != KING_START[p] { return None; }
        if (m.tr, m.tc) == CASTLE[p][0].king_to { return Some(0); }
        if (m.tr, m.tc) == CASTLE[p][1].king_to { return Some(1); }
        None
    }

    /// The rook a castling moved, for undo records: (from square, to square).
    #[inline(always)]
    pub fn undo_castle(u: &Undo) -> Option<(usize, usize)> {
        if u.castle_rook.0 >= 0 { Some((u.castle_rook.0 as usize, u.castle_rook.1 as usize)) } else { None }
    }

    /// O(1) via the cached king index (was a 196-square scan).
    #[inline(always)]
    pub fn king_square(&self, player: i8) -> Option<(i32, i32)> {
        let kp = self.king_pos[player as usize];
        if kp < 0 { return None; }
        Some((kp / BOARD_SIZE, kp % BOARD_SIZE))
    }

    /// Recompute king cache and hash from scratch (after raw square edits).
    pub fn refresh(&mut self) {
        let z = zobrist();
        self.king_pos = [-1; 4];
        self.hash = 0;
        self.occ = [[0; 4]; 4];
        self.all = [0; 4];
        self.tbb = [[0; 4]; 7];
        for r in 0..BOARD_SIZE {
            for c in 0..BOARD_SIZE {
                if is_dead(r, c) { continue; }
                let (t, o) = self.get(r, c);
                if t == EMPTY { continue; }
                let i = Board::idx(r, c);
                self.hash ^= z.piece_key(i, t, o);
                if t == KING && o != NONE_P {
                    self.king_pos[o as usize] = i as i32;
                }
                if (o as usize) < 4 { occ_set(&mut self.occ[o as usize], i); }
                occ_set(&mut self.all, i);
                occ_set(&mut self.tbb[t as usize], i);
            }
        }
        for x in 0..4 { if self.ep[x] != 255 { self.hash ^= z.ep[self.ep[x] as usize]; } }
        for bit in 0..8 { if self.castle & (1 << bit) != 0 { self.hash ^= z.castle[bit]; } }
    }

    /// Make a move in place, returning the information needed to undo it.
    /// The search uses this instead of cloning the board per move.
    pub fn make(&mut self, m: &Mv, mover: i8) -> Undo {
        let fi = Board::idx(m.fr, m.fc);
        let ti = Board::idx(m.tr, m.tc);
        let fs = (self.sq[fi * 2], self.sq[fi * 2 + 1]);
        let ts = (self.sq[ti * 2], self.sq[ti * 2 + 1]);
        let z = zobrist();

        let mut u = Undo {
            from_sq: fi,
            to_sq: ti,
            from_piece: fs,
            to_piece: ts,
            hash: self.hash,
            king_saved: (NONE_P, 0),
            cap_king_saved: (NONE_P, 0),
            points_delta: 0,
            mover,
            elim: NONE_P,
            ep_saved: self.ep,
            ep_cap: -1,
            ep_cap_piece: (EMPTY, NONE_P),
            castle_saved: self.castle,
            castle_rook: (-1, -1),
        };

        // En passant: a pawn moving diagonally onto the square an opponent's double step passed takes that pawn.
        // (A piece that stands on that square by now is taken too, as the other 4-player engines do it.)
        if self.is_ep_capture(m, fi, ti) {
            let ci = self.ep_victim(fs.1, ti) as usize;
            let cs = (self.sq[ci * 2], self.sq[ci * 2 + 1]);
            self.hash ^= z.piece_key(ci, cs.0, cs.1);
            if (cs.1 as usize) < 4 { occ_clear(&mut self.occ[cs.1 as usize], ci); }
            occ_clear(&mut self.tbb[cs.0 as usize], ci);
            occ_clear(&mut self.all, ci);
            self.sq[ci * 2] = EMPTY;
            self.sq[ci * 2 + 1] = NONE_P;
            let v = piece_value(cs.0) as i32;
            self.points[mover as usize] += v;
            u.points_delta += v;
            u.ep_cap = ci as i16;
            u.ep_cap_piece = cs;
        }
        if ts.0 != EMPTY {
            self.hash ^= z.piece_key(ti, ts.0, ts.1);
            if (ts.1 as usize) < 4 { occ_clear(&mut self.occ[ts.1 as usize], ti); }
            occ_clear(&mut self.tbb[ts.0 as usize], ti);
            let v = piece_value(ts.0) as i32;
            self.points[mover as usize] += v;
            u.points_delta += v;
            if ts.0 == KING && ts.1 != NONE_P {
                u.cap_king_saved = (ts.1, self.king_pos[ts.1 as usize]);
                self.king_pos[ts.1 as usize] = -1;
                if !self.eliminated[ts.1 as usize] {
                    self.eliminated[ts.1 as usize] = true;
                    u.elim = ts.1;
                }
            }
        }

        let nt = if m.promo != EMPTY { m.promo } else { fs.0 };
        self.hash ^= z.piece_key(fi, fs.0, fs.1);
        self.hash ^= z.piece_key(ti, nt, fs.1);

        self.sq[ti * 2] = nt;
        self.sq[ti * 2 + 1] = fs.1;
        self.sq[fi * 2] = EMPTY;
        self.sq[fi * 2 + 1] = NONE_P;
        if (fs.1 as usize) < 4 {
            occ_clear(&mut self.occ[fs.1 as usize], fi);
            occ_set(&mut self.occ[fs.1 as usize], ti);
        }
        occ_clear(&mut self.all, fi);
        occ_set(&mut self.all, ti);
        occ_clear(&mut self.tbb[fs.0 as usize], fi);
        occ_set(&mut self.tbb[nt as usize], ti);

        if fs.0 == KING && fs.1 != NONE_P {
            u.king_saved = (fs.1, self.king_pos[fs.1 as usize]);
            self.king_pos[fs.1 as usize] = ti as i32;
        }

        // Castling: the rook jumps to the other side of the king.
        if fs.0 == KING {
            if let Some(sd) = Board::castle_side_of(m, fs.1) {
                let cs = &CASTLE[fs.1 as usize][sd];
                let (rf, rt) = (Board::idx(cs.rook.0, cs.rook.1), Board::idx(cs.rook_to.0, cs.rook_to.1));
                let rp = (self.sq[rf * 2], self.sq[rf * 2 + 1]);
                if rp.0 == ROOK && rp.1 == fs.1 && self.sq[rt * 2] == EMPTY {
                    self.hash ^= z.piece_key(rf, ROOK, rp.1) ^ z.piece_key(rt, ROOK, rp.1);
                    self.sq[rt * 2] = ROOK;
                    self.sq[rt * 2 + 1] = rp.1;
                    self.sq[rf * 2] = EMPTY;
                    self.sq[rf * 2 + 1] = NONE_P;
                    occ_clear(&mut self.occ[rp.1 as usize], rf);
                    occ_set(&mut self.occ[rp.1 as usize], rt);
                    occ_clear(&mut self.all, rf);
                    occ_set(&mut self.all, rt);
                    occ_clear(&mut self.tbb[ROOK as usize], rf);
                    occ_set(&mut self.tbb[ROOK as usize], rt);
                    u.castle_rook = (rf as i16, rt as i16);
                }
            }
        }
        // Castling rights: lost when the king moves, or a rook leaves (or is
        // taken on) its first square.
        if self.castle != 0 {
            let old = self.castle;
            let mut c = old;
            if fs.0 == KING && (fs.1 as usize) < 4 { c &= !(3u8 << (fs.1 as u8 * 2)); }
            for p in 0..4usize {
                for sd in 0..2usize {
                    let ri = Board::idx(CASTLE[p][sd].rook.0, CASTLE[p][sd].rook.1);
                    if ri == fi || ri == ti { c &= !(1u8 << (p * 2 + sd)); }
                }
            }
            if c != old {
                for bit in 0..8 { if (old ^ c) & (1 << bit) != 0 { self.hash ^= z.castle[bit]; } }
                self.castle = c;
            }
        }

        // En passant chances end when nobody can use them any more: checked after every move, there are hardly any.
        if self.ep != NO_EP { self.ep_after(mover); }
        // A pawn's double step: each opponent may take it en passant on the next turn. Kept (and hashed) only when one of
        // their pawns can, so every other position keeps the same hash as before (the hash table hits as before).
        if fs.0 == PAWN && (0..4).contains(&mover) && ((m.fc == m.tc && (m.tr - m.fr).abs() == 2) || (m.fr == m.tr && (m.tc - m.fc).abs() == 2)) {
            let mid = Board::idx((m.fr + m.tr) / 2, (m.fc + m.tc) / 2);
            if self.pawn_attacks(mid, (mover + 1) & 3) || self.pawn_attacks(mid, (mover + 3) & 3) {
                self.ep[mover as usize] = mid as u8;
                self.hash ^= z.ep[mid];
            }
        }

        u
    }

    /// The pawn (its square) that player `p` takes en passant by moving a pawn onto square `q`, or -1.
    #[inline(always)]
    pub fn ep_victim(&self, p: i8, q: usize) -> i32 {
        for x in [(p as usize + 1) & 3, (p as usize + 3) & 3] {
            if self.ep[x] as usize == q {
                let v = (q as i32 + EP_STEP[x]) as usize;
                if self.sq[v * 2] == PAWN && self.sq[v * 2 + 1] == x as i8 { return v as i32; }
            }
        }
        -1
    }

    /// May player `p` take some pawn en passant now?
    #[inline(always)]
    pub fn ep_open(&self, p: i8) -> bool { self.ep != NO_EP && (0..4).contains(&p) && (self.ep[(p as usize + 1) & 3] != 255 || self.ep[(p as usize + 3) & 3] != 255) }

    /// After a move of `mover`: ends the en passant chances that no opponent can use any more.
    #[cold]
    fn ep_after(&mut self, mover: i8) {
        for x in 0..4usize {
            if self.ep[x] == 255 { continue; }
            let (q, gone) = (self.ep[x] as usize, (mover as usize + 4 - x) & 3);     // gone: how many players have moved since the double step (0: its own player again)
            let v = (q as i32 + EP_STEP[x]) as usize;
            let there = self.sq[v * 2] == PAWN && self.sq[v * 2 + 1] == x as i8;
            let last = ((x + 3) & 3) as i8;                                         // the opponent whose turn is still to come
            let keep = there && (gone == 1 || gone == 2) && (self.sq[q * 2] == EMPTY || team_of(self.sq[q * 2 + 1]) != team_of(last)) && self.pawn_attacks(q, last);
            if !keep { self.hash ^= zobrist().ep[q]; self.ep[x] = 255; }
        }
    }

    /// Is `m` (from square fi to ti) an en passant capture in this position?
    #[inline(always)]
    pub fn is_ep_capture(&self, m: &Mv, fi: usize, ti: usize) -> bool {
        self.ep != NO_EP && self.sq[fi * 2] == PAWN && m.fr != m.tr && m.fc != m.tc
            && (0..4).contains(&self.sq[fi * 2 + 1]) && self.ep_victim(self.sq[fi * 2 + 1], ti) >= 0
    }

    /// Does a pawn of player `p` attack square `k`?
    #[inline(always)]
    pub fn pawn_attacks(&self, k: usize, p: i8) -> bool {
        if p < 0 || p > 3 { return false; }
        let pf = &geo().info[k].0[12 + p as usize];
        let mut m = 0u64;
        for w in 0..4 { m |= pf[w] & self.tbb[PAWN as usize][w] & self.occ[p as usize][w]; }
        m != 0
    }

    /// The player who moves after `p` (eliminated players are skipped).
    #[inline(always)]
    pub fn next_alive(&self, p: i8) -> i8 {
        let mut t = p;
        for _ in 0..4 {
            t = (t + 1) % 4;
            if !self.eliminated[t as usize] { break; }
        }
        t
    }

    /// A pass of `mover` counts as a move: its own chance to take en passant is over.
    pub fn ep_pass(&mut self, mover: i8) { if self.ep != NO_EP && (0..4).contains(&mover) { self.ep_after(mover); } }

    /// No en passant capture possible any more.
    pub fn clear_ep(&mut self) {
        for x in 0..4 { if self.ep[x] != 255 { self.hash ^= zobrist().ep[self.ep[x] as usize]; } }
        self.ep = NO_EP;
    }

    /// `turn` moves next, and an opponent may still take the pawn that passed square `target` en passant. Adds to the
    /// chances that are there. False (nothing added) when no such pawn is there or nobody can take it.
    pub fn add_ep(&mut self, target: usize, turn: i8) -> bool {
        if !(0..4).contains(&turn) { return false; }
        for x in 0..4usize {
            let v = target as i32 + EP_STEP[x];
            if !(0..NUM_SQUARES as i32).contains(&v) { continue; }
            let v = v as usize;
            // a double step of player x: from the square behind `target` to the one after it
            let start = match x { 0 => target / 14 == 11, 1 => target % 14 == 2, 2 => target / 14 == 2, _ => target % 14 == 11 };
            if !start || self.sq[v * 2] != PAWN || self.sq[v * 2 + 1] != x as i8 || self.ep[x] != 255 { continue; }
            let mut can = false;
            for k in 0..3usize {                       // who moves before player x does again
                let p = (turn as usize + k) & 3;
                if p == x { break; }
                if p != (x + 2) & 3 && self.pawn_attacks(target, p as i8) && (self.sq[target * 2] == EMPTY || team_of(self.sq[target * 2 + 1]) != team_of(p as i8)) { can = true; }
            }
            if can { self.ep[x] = target as u8; self.hash ^= zobrist().ep[target]; return true; }
        }
        false
    }

    /// The en passant squares of now, "f3" or "f3,c7" ("-" = none).
    pub fn ep_text(&self) -> String {
        let v: Vec<String> = (0..4).filter(|&x| self.ep[x] != 255).map(|x| { let t = self.ep[x] as usize; format!("{}{}", (b'a' + (t % 14) as u8) as char, 14 - t / 14) }).collect();
        if v.is_empty() { "-".to_string() } else { v.join(",") }
    }

    /// The pawn an en passant capture took, for undo records: (square, piece).
    #[inline(always)]
    pub fn undo_ep(u: &Undo) -> Option<(usize, (i8, i8))> {
        if u.ep_cap >= 0 { Some((u.ep_cap as usize, u.ep_cap_piece)) } else { None }
    }

    /// make() without the hash and points: for exchange counting and legality
    /// tests, which only look at where the pieces are (squares, masks, kings,
    /// who is eliminated). Undo with unmake_lite().
    #[inline]
    pub fn make_lite(&mut self, m: &Mv) -> LiteUndo {
        let fi = Board::idx(m.fr, m.fc);
        let ti = Board::idx(m.tr, m.tc);
        let fs = (self.sq[fi * 2], self.sq[fi * 2 + 1]);
        let ts = (self.sq[ti * 2], self.sq[ti * 2 + 1]);
        let nt = if m.promo != EMPTY { m.promo } else { fs.0 };
        let mut u = LiteUndo { fi, ti, fs, ts, king_saved: -2, cap_king_saved: -2, elim: NONE_P,
                               ep_ci: -1, ep_cs: (EMPTY, NONE_P), cr: (-1, -1) };
        if self.is_ep_capture(m, fi, ti) {
            let ci = self.ep_victim(fs.1, ti) as usize;
            u.ep_ci = ci as i16;
            u.ep_cs = (self.sq[ci * 2], self.sq[ci * 2 + 1]);
            if (u.ep_cs.1 as usize) < 4 { occ_clear(&mut self.occ[u.ep_cs.1 as usize], ci); }
            occ_clear(&mut self.tbb[u.ep_cs.0 as usize], ci);
            occ_clear(&mut self.all, ci);
            self.sq[ci * 2] = EMPTY;
            self.sq[ci * 2 + 1] = NONE_P;
        }
        if ts.0 != EMPTY {
            if (ts.1 as usize) < 4 { occ_clear(&mut self.occ[ts.1 as usize], ti); }
            occ_clear(&mut self.tbb[ts.0 as usize], ti);
            if ts.0 == KING && ts.1 != NONE_P {
                u.cap_king_saved = self.king_pos[ts.1 as usize];
                self.king_pos[ts.1 as usize] = -1;
                if !self.eliminated[ts.1 as usize] {
                    self.eliminated[ts.1 as usize] = true;
                    u.elim = ts.1;
                }
            }
        }
        self.sq[ti * 2] = nt;
        self.sq[ti * 2 + 1] = fs.1;
        self.sq[fi * 2] = EMPTY;
        self.sq[fi * 2 + 1] = NONE_P;
        if (fs.1 as usize) < 4 {
            occ_clear(&mut self.occ[fs.1 as usize], fi);
            occ_set(&mut self.occ[fs.1 as usize], ti);
        }
        occ_clear(&mut self.all, fi);
        occ_set(&mut self.all, ti);
        occ_clear(&mut self.tbb[fs.0 as usize], fi);
        occ_set(&mut self.tbb[nt as usize], ti);
        if fs.0 == KING && fs.1 != NONE_P {
            u.king_saved = self.king_pos[fs.1 as usize];
            self.king_pos[fs.1 as usize] = ti as i32;
            if let Some(sd) = Board::castle_side_of(m, fs.1) {        // castling: the rook too
                let cs = &CASTLE[fs.1 as usize][sd];
                let (rf, rt) = (Board::idx(cs.rook.0, cs.rook.1), Board::idx(cs.rook_to.0, cs.rook_to.1));
                if self.sq[rf * 2] == ROOK && self.sq[rf * 2 + 1] == fs.1 && self.sq[rt * 2] == EMPTY {
                    self.sq[rt * 2] = ROOK;
                    self.sq[rt * 2 + 1] = fs.1;
                    self.sq[rf * 2] = EMPTY;
                    self.sq[rf * 2 + 1] = NONE_P;
                    occ_clear(&mut self.occ[fs.1 as usize], rf);
                    occ_set(&mut self.occ[fs.1 as usize], rt);
                    occ_clear(&mut self.all, rf);
                    occ_set(&mut self.all, rt);
                    occ_clear(&mut self.tbb[ROOK as usize], rf);
                    occ_set(&mut self.tbb[ROOK as usize], rt);
                    u.cr = (rf as i16, rt as i16);
                }
            }
        }
        u
    }

    #[inline]
    pub fn unmake_lite(&mut self, u: LiteUndo) {
        let now = self.sq[u.ti * 2];
        occ_clear(&mut self.tbb[now as usize], u.ti);
        occ_set(&mut self.tbb[u.fs.0 as usize], u.fi);
        occ_set(&mut self.all, u.fi);
        if u.ts.0 != EMPTY {
            occ_set(&mut self.tbb[u.ts.0 as usize], u.ti);
            if (u.ts.1 as usize) < 4 { occ_set(&mut self.occ[u.ts.1 as usize], u.ti); }
        } else {
            occ_clear(&mut self.all, u.ti);
        }
        if (u.fs.1 as usize) < 4 {
            occ_clear(&mut self.occ[u.fs.1 as usize], u.ti);
            occ_set(&mut self.occ[u.fs.1 as usize], u.fi);
        }
        self.sq[u.fi * 2] = u.fs.0;
        self.sq[u.fi * 2 + 1] = u.fs.1;
        self.sq[u.ti * 2] = u.ts.0;
        self.sq[u.ti * 2 + 1] = u.ts.1;
        if u.king_saved != -2 { self.king_pos[u.fs.1 as usize] = u.king_saved; }
        if u.cap_king_saved != -2 { self.king_pos[u.ts.1 as usize] = u.cap_king_saved; }
        if u.elim != NONE_P { self.eliminated[u.elim as usize] = false; }
        if u.cr.0 >= 0 {
            let (rf, rt) = (u.cr.0 as usize, u.cr.1 as usize);
            let o = self.sq[rt * 2 + 1];
            self.sq[rf * 2] = ROOK;
            self.sq[rf * 2 + 1] = o;
            self.sq[rt * 2] = EMPTY;
            self.sq[rt * 2 + 1] = NONE_P;
            if (o as usize) < 4 {
                occ_clear(&mut self.occ[o as usize], rt);
                occ_set(&mut self.occ[o as usize], rf);
            }
            occ_clear(&mut self.all, rt);
            occ_set(&mut self.all, rf);
            occ_clear(&mut self.tbb[ROOK as usize], rt);
            occ_set(&mut self.tbb[ROOK as usize], rf);
        }
        if u.ep_ci >= 0 {
            let ci = u.ep_ci as usize;
            self.sq[ci * 2] = u.ep_cs.0;
            self.sq[ci * 2 + 1] = u.ep_cs.1;
            occ_set(&mut self.all, ci);
            occ_set(&mut self.tbb[u.ep_cs.0 as usize], ci);
            if (u.ep_cs.1 as usize) < 4 { occ_set(&mut self.occ[u.ep_cs.1 as usize], ci); }
        }
    }

    /// Undo a make().
    /// (from square, to square, piece that moved, piece that was captured,
    /// hash before the move) of a move this Undo belongs to.
    #[inline]
    pub fn undo_parts(u: &Undo) -> (usize, usize, (i8, i8), (i8, i8), u64) {
        (u.from_sq, u.to_sq, u.from_piece, u.to_piece, u.hash)
    }

    pub fn unmake(&mut self, u: Undo) {
        let now = self.sq[u.to_sq * 2];          // the piece that moved (maybe promoted)
        occ_clear(&mut self.tbb[now as usize], u.to_sq);
        occ_set(&mut self.tbb[u.from_piece.0 as usize], u.from_sq);
        occ_set(&mut self.all, u.from_sq);
        if u.to_piece.0 != EMPTY {
            occ_set(&mut self.tbb[u.to_piece.0 as usize], u.to_sq);
        } else {
            occ_clear(&mut self.all, u.to_sq);
        }
        self.sq[u.from_sq * 2] = u.from_piece.0;
        self.sq[u.from_sq * 2 + 1] = u.from_piece.1;
        self.sq[u.to_sq * 2] = u.to_piece.0;
        self.sq[u.to_sq * 2 + 1] = u.to_piece.1;
        let fo = u.from_piece.1 as usize;
        if fo < 4 {
            occ_clear(&mut self.occ[fo], u.to_sq);
            occ_set(&mut self.occ[fo], u.from_sq);
        }
        if u.to_piece.0 != EMPTY && (u.to_piece.1 as usize) < 4 {
            occ_set(&mut self.occ[u.to_piece.1 as usize], u.to_sq);
        }
        if u.king_saved.0 != NONE_P {
            self.king_pos[u.king_saved.0 as usize] = u.king_saved.1;
        }
        if u.cap_king_saved.0 != NONE_P {
            self.king_pos[u.cap_king_saved.0 as usize] = u.cap_king_saved.1;
        }
        if u.elim != NONE_P {
            self.eliminated[u.elim as usize] = false;
        }
        if u.ep_cap >= 0 {
            let ci = u.ep_cap as usize;
            let cs = u.ep_cap_piece;
            self.sq[ci * 2] = cs.0;
            self.sq[ci * 2 + 1] = cs.1;
            occ_set(&mut self.all, ci);
            occ_set(&mut self.tbb[cs.0 as usize], ci);
            if (cs.1 as usize) < 4 { occ_set(&mut self.occ[cs.1 as usize], ci); }
        }
        self.ep = u.ep_saved;
        if u.castle_rook.0 >= 0 {
            let (rf, rt) = (u.castle_rook.0 as usize, u.castle_rook.1 as usize);
            let o = self.sq[rt * 2 + 1];
            self.sq[rf * 2] = ROOK;
            self.sq[rf * 2 + 1] = o;
            self.sq[rt * 2] = EMPTY;
            self.sq[rt * 2 + 1] = NONE_P;
            if (o as usize) < 4 {
                occ_clear(&mut self.occ[o as usize], rt);
                occ_set(&mut self.occ[o as usize], rf);
            }
            occ_clear(&mut self.all, rt);
            occ_set(&mut self.all, rf);
            occ_clear(&mut self.tbb[ROOK as usize], rt);
            occ_set(&mut self.tbb[ROOK as usize], rf);
        }
        self.castle = u.castle_saved;
        self.points[u.mover as usize] -= u.points_delta;
        self.hash = u.hash;
    }

    /// Is square `k` attacked by a piece of any player in `att` (bit p = player
    /// p)? Knights, the first piece along each line (rook/queen straight,
    /// bishop/queen diagonal), a pawn or a king next to it: the same rules as
    /// the ray walks this replaces, with 256-bit masks instead of walking.
    #[inline]
    pub fn attacked_by_set(&self, k: usize, att: u8) -> bool { self.attacked_through(k, att, &self.all) }

    /// The same with `all` as the occupied squares (a king that steps away must not shield the square it steps to).
    pub fn attacked_through(&self, k: usize, att: u8, all: &[u64; 4]) -> bool {
        let g = geo();
        let (o, t) = (&self.occ, &self.tbb);
        let mut enemy = [0u64; 4];
        for p in 0..4usize {
            let on = 0u64.wrapping_sub((att >> p & 1) as u64);
            for w in 0..4 { enemy[w] |= o[p][w] & on; }
        }
        let (kn, adj, so, sd) = (&g.info[k].0[10], &g.info[k].0[11], &g.info[k].0[8], &g.info[k].0[9]);
        let (mut hit, mut pawns, mut far) = (0u64, 0u64, 0u64);
        let mut sl = [0u64; 4];              // rooks, bishops and queens that stand on a line with the square (each on its own kind of line)
        for w in 0..4 {
            let q = t[QUEEN as usize][w];
            hit |= ((kn[w] & t[KNIGHT as usize][w]) | (adj[w] & t[KING as usize][w])) & enemy[w];
            pawns |= adj[w] & t[PAWN as usize][w] & enemy[w];
            sl[w] = ((so[w] & (t[ROOK as usize][w] | q)) | (sd[w] & (t[BISHOP as usize][w] | q))) & enemy[w];
            far |= sl[w];
        }
        if hit != 0 { return true; }
        if pawns != 0 {
            for p in 0..4usize {
                if att & (1 << p) != 0 {
                    let pf = &g.info[k].0[12 + p];
                    let mut m = 0u64;
                    for w in 0..4 { m |= pf[w] & t[PAWN as usize][w] & o[p][w]; }
                    if m != 0 { return true; }
                }
            }
        }
        if far == 0 { return false; }
        for w in 0..4usize {
            let mut bits = sl[w];
            while bits != 0 {
                let q = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if g.clear_between(k, q, all) { return true; }
            }
        }
        false
    }

    /// 15: everything needed to say whether a move of `turn` attacks a king, without playing it. `nt` is the
    /// next player; `att2` is the player whose pieces could take the king of nt's partner before that partner
    /// moves (-1: do not look). The answers are the same as playing the move and asking attacked_by_set.
    pub fn check_squares(&self, turn: i8, nt: i8, att2: i8) -> CheckSquares {
        let g = geo();
        let mut c = CheckSquares { ok: false, kn: [0; 4], adj: [0; 4], pawn: [0; 4], orth: [0; 4], diag: [0; 4], disc: [(0, 0); 16], n: 0 };
        if att2 == turn { return c; }
        let me = turn as usize;
        let k1 = self.king_pos[nt as usize];
        let k2 = if att2 >= 0 { self.king_pos[((nt + 2) % 4) as usize] } else { -1 };
        let set1 = Board::enemies_of(nt);
        // attacked already (rare): then it depends on what the move blocks; the caller plays it
        if k2 >= 0 && self.attacked_by_set(k2 as usize, 1 << att2) { return c; }
        if k1 >= 0 {
            // (its lines are walked below anyway: a slider that comes first on one of them attacks it)
            let k = k1 as usize;
            let mut hit = 0u64;
            for w in 0..4 { hit |= ((g.info[k].0[10][w] & self.tbb[KNIGHT as usize][w]) | (g.info[k].0[11][w] & self.tbb[KING as usize][w])) & (self.occ[me][w] | self.occ[(me + 2) & 3][w]); }
            if hit != 0 || self.pawn_attacks(k, turn) || self.pawn_attacks(k, (turn + 2) & 3) { return c; }
        }
        for (which, k, set) in [(0, k1, set1), (1, k2, if att2 >= 0 { 1u8 << att2 } else { 0 })] {
            if k < 0 || set == 0 { continue; }
            let k = k as usize;
            let mut own = [0u64; 4];
            for p in 0..4usize { if set & (1 << p) != 0 { for w in 0..4 { own[w] |= self.occ[p][w]; } } }
            let t = &self.tbb;
            let (mut so, mut sd) = ([0u64; 4], [0u64; 4]);
            for w in 0..4 {
                let q = t[QUEEN as usize][w];
                so[w] = (t[ROOK as usize][w] | q) & own[w];
                sd[w] = (t[BISHOP as usize][w] | q) & own[w];
            }
            if which == 0 {
                c.kn = g.info[k].0[10];
                c.adj = g.info[k].0[11];
                c.pawn = g.info[k].0[12 + me];
            }
            for d in 0..8usize {
                let r = &g.info[k].0[d];
                let sl = if d < 4 { &so } else { &sd };
                // the second king only matters when a slider of att2 is on this line at all
                if which == 1 && !bb_any_and(r, sl) { continue; }
                let b1 = first_on_ray(g, d, k, &self.all);
                if which == 0 {
                    if let Some(b) = b1 { if bb_hit(sl, b) { return c; } }
                    let free = if d < 4 { &mut c.orth } else { &mut c.diag };
                    match b1 {
                        None => for w in 0..4 { free[w] |= r[w]; },
                        Some(b) => { let far = &g.info[b].0[d]; for w in 0..4 { free[w] |= r[w] & !far[w]; } }
                    }
                }
                if let Some(b) = b1 {
                    if bb_hit(&self.occ[me], b) && bb_any_and(&g.info[b].0[d], sl) {
                        if let Some(b2) = first_on_ray(g, d, b, &self.all) {
                            if bb_hit(sl, b2) && c.n < 16 { c.disc[c.n] = (b as u16, (k << 4 | d) as u16); c.n += 1; }
                        }
                    }
                }
            }
        }
        c.ok = true;
        c
    }

    /// With check_squares (ok): does this move (not en passant, not castling, not a promotion) attack one of those kings?
    #[inline]
    pub fn gives_check(&self, c: &CheckSquares, m: &Mv) -> bool {
        let (fi, ti) = (Board::idx(m.fr, m.fc), Board::idx(m.tr, m.tc));
        let direct = match self.sq[fi * 2] {
            PAWN => bb_hit(&c.pawn, ti),
            KNIGHT => bb_hit(&c.kn, ti),
            BISHOP => bb_hit(&c.diag, ti),
            ROOK => bb_hit(&c.orth, ti),
            QUEEN => bb_hit(&c.orth, ti) || bb_hit(&c.diag, ti),
            KING => bb_hit(&c.adj, ti),
            _ => false,
        };
        if direct { return true; }
        for &(b, r) in c.disc[..c.n].iter() {
            if b as usize == fi && !bb_hit(&geo().info[r as usize >> 4].0[r as usize & 15], ti) { return true; }
        }
        false
    }

    /// Moves gives_check cannot judge: en passant (a second piece leaves) and castling (a second piece moves).
    #[inline]
    pub fn moves_two(&self, m: &Mv) -> bool {
        let (fi, ti) = (Board::idx(m.fr, m.fc), Board::idx(m.tr, m.tc));
        match self.sq[fi * 2] {
            PAWN => self.is_ep_capture(m, fi, ti),
            KING => self.castle != 0 && Board::castle_side_of(m, self.sq[fi * 2 + 1]).is_some(),
            _ => false,
        }
    }

    /// Players on the other team than `player`, as a bit set.
    #[inline(always)]
    pub fn enemies_of(player: i8) -> u8 {
        if team_of(player) == TEAM_RY { (1 << BLUE) | (1 << GREEN) } else { (1 << RED) | (1 << YELLOW) }
    }

    /// Is `player`'s king attacked by any enemy piece?
    #[inline]
    pub fn is_in_check(&self, player: i8) -> bool {
        let kp = self.king_pos[player as usize];
        if kp < 0 { return false; }
        self.attacked_by_set(kp as usize, Board::enemies_of(player))
    }

    /// Is `player`'s king attacked by pieces of ONE specific player
    /// (`attacker`)? Used to spot "my partner's king hangs to the player who
    /// moves next".
    #[inline]
    pub fn king_attacked_by(&self, player: i8, attacker: i8) -> bool {
        if attacker < 0 || attacker > 3 || team_of(attacker) == team_of(player) { return false; }
        let kp = self.king_pos[player as usize];
        if kp < 0 { return false; }
        self.attacked_by_set(kp as usize, 1 << attacker)
    }

    /// Apply a move permanently (no undo). Routes through make() so the
    /// hash and king cache stay correct.
    pub fn apply(&mut self, m: &Mv, mover: i8) {
        let _ = self.make(m, mover);
    }

    /// Chess.com Teams: a pawn promotes on its player's 11th rank (free-for-all: the 8th).
    /// Up to 12.7 this was the far edge of the board (the 14th rank), which was wrong.
    pub fn is_promo_rank(player: i8, r: i32, c: i32) -> bool {
        match player {
            RED => r == 3,
            YELLOW => r == 10,
            BLUE => c == 10,
            GREEN => c == 3,
            _ => false,
        }
    }

    #[inline(always)]
    fn slide(&self, g: &Geometry, player: i8, i: usize, d: usize, out: &mut Vec<Mv>) {
        let [fr, fc] = g.rc[i];
        let n = g.walk[i].1[d] as usize;
        for &q in g.walk[i].0[d][..n].iter() {
            let q = q as usize;
            let t = self.sq[q * 2];
            let [tr, tc] = g.rc[q];
            if t != EMPTY {
                if team_of(self.sq[q * 2 + 1]) != team_of(player) { out.push(Mv::new(fr, fc, tr, tc)); }
                break;
            }
            out.push(Mv::new(fr, fc, tr, tc));
        }
    }

    #[inline(always)]
    fn put(g: &Geometry, i: usize, q: usize, promo: bool, out: &mut Vec<Mv>) {
        let ([fr, fc], [tr, tc]) = (g.rc[i], g.rc[q]);
        if promo { for pt in [QUEEN, ROOK, BISHOP, KNIGHT] { out.push(Mv { fr, fc, tr, tc, promo: pt }); } } else { out.push(Mv::new(fr, fc, tr, tc)); }
    }

    #[inline(always)]
    fn pawn_moves(&self, g: &Geometry, player: i8, i: usize, out: &mut Vec<Mv>) {
        let pg = &g.pawn_go[player as usize * NUM_SQUARES + i];
        if pg.one != 255 && self.sq[pg.one as usize * 2] == EMPTY {
            Board::put(g, i, pg.one as usize, pg.promo & 1 != 0, out);
            if pg.two != 255 && self.sq[pg.two as usize * 2] == EMPTY { Board::put(g, i, pg.two as usize, false, out); }
        }
        for j in 0..2usize {
            if pg.cap[j] == 255 { continue; }
            let q = pg.cap[j] as usize;
            let t = self.sq[q * 2];
            if t != EMPTY {
                if team_of(self.sq[q * 2 + 1]) != team_of(player) { Board::put(g, i, q, pg.promo >> (j + 1) & 1 != 0, out); }
            } else if self.ep != NO_EP && self.ep_victim(player, q) >= 0 {
                Board::put(g, i, q, pg.promo >> (j + 1) & 1 != 0, out);          // en passant (on the 11th rank with a new piece)
            }
        }
    }

    /// Every move before the king's safety is tested.
    pub fn pseudo_moves(&self, player: i8, out: &mut Vec<Mv>) {
        let occ = self.occ[player as usize];
        for w in 0..4usize {
            let mut bits = occ[w];
            while bits != 0 { let i = w * 64 + bits.trailing_zeros() as usize; bits &= bits - 1; self.pseudo_piece(geo(), player, i, self.sq[i * 2], out); }
        }
    }

    /// Every legal move.
    fn list_moves(&mut self, player: i8, safety: &Safety, out: &mut Vec<Mv>) {
        let g = geo();
        let occ = self.occ[player as usize];
        for w in 0..4usize {
            let mut bits = occ[w];
            while bits != 0 {
                let i = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let (t, n0) = (self.sq[i * 2], out.len());
                if safety.in_check && t != KING { self.answers(g, player, i, t, safety, out); } else { self.pseudo_piece(g, player, i, t, out); }
                if (t == KING || safety.watch(i)) && out.len() > n0 { self.keep_legal(player, i, safety, n0, out); }
            }
        }
    }

    /// The moves of one piece that go to one of the squares in `must`, in the order pseudo_piece lists them.
    fn answers(&self, g: &Geometry, player: i8, i: usize, t: i8, s: &Safety, out: &mut Vec<Mv>) {
        let (must, ep) = (&s.must, t == PAWN && s.ep_on);      // (an en passant capture may take the checker: keep_legal plays it)
        match t {
            BISHOP | ROOK | QUEEN => {
                let (d0, d1) = match t { BISHOP => (4, 8), ROOK => (0, 4), _ => (0, 8) };
                for d in d0..d1 {
                    if !bb_any_and(&g.info[i].0[d], must) { continue; }
                    let n = g.walk[i].1[d] as usize;
                    for &q in g.walk[i].0[d][..n].iter() {
                        let q = q as usize;
                        let x = self.sq[q * 2];
                        if bb_hit(must, q) && (x == EMPTY || team_of(self.sq[q * 2 + 1]) != team_of(player)) { Board::put(g, i, q, false, out); }
                        if x != EMPTY { break; }
                    }
                }
            }
            _ => {
                let reach = if t == PAWN { &g.pawn_reach[player as usize * NUM_SQUARES + i] } else { &g.info[i].0[10] };
                if !ep && !bb_any_and(reach, must) { return; }
                let n0 = out.len();
                self.pseudo_piece(g, player, i, t, out);
                let mut n = n0;
                for at in n0..out.len() { let m = out[at]; let q = Board::idx(m.tr, m.tc); if bb_hit(must, q) || (ep && self.is_ep_capture(&m, i, q)) { out[n] = m; n += 1; } }
                out.truncate(n);
            }
        }
    }

    /// Moves of one piece (type t, standing on square i), before the king's safety is tested.
    #[inline(always)]
    fn pseudo_piece(&self, g: &Geometry, player: i8, i: usize, t: i8, out: &mut Vec<Mv>) {
        match t {
            PAWN => self.pawn_moves(g, player, i, out),
            KNIGHT | KING => {
                let (v, n) = if t == KNIGHT { &g.kn_in[i] } else { &g.near[i] };
                for &q in v[..*n as usize].iter() {
                    let q = q as usize;
                    if self.sq[q * 2] == EMPTY || team_of(self.sq[q * 2 + 1]) != team_of(player) { Board::put(g, i, q, false, out); }
                }
                // castling (its check rules are tested in filter_legal)
                let p = player as usize;
                if t == KING && p < 4 && self.castle & (3u8 << (p * 2)) != 0 && (g.rc[i][0], g.rc[i][1]) == KING_START[p] {
                    for sd in 0..2usize {
                        if self.castle & (1u8 << (p * 2 + sd)) == 0 { continue; }
                        let cs = &CASTLE[p][sd];
                        if self.get(cs.rook.0, cs.rook.1) != (ROOK, player) { continue; }
                        if cs.empty.iter().all(|&(er, ec)| self.get(er, ec).0 == EMPTY) {
                            out.push(Mv::new(g.rc[i][0], g.rc[i][1], cs.king_to.0, cs.king_to.1));
                        }
                    }
                }
            }
            BISHOP => for d in 4..8usize { self.slide(g, player, i, d, out); },
            ROOK => for d in 0..4usize { self.slide(g, player, i, d, out); },
            QUEEN => for d in 0..8usize { self.slide(g, player, i, d, out); },
            _ => {}
        }
    }

    /// The occupied squares `player` may capture on (the same test as team_of(owner) != team_of(player)).
    #[inline(always)]
    fn targets(&self, player: i8) -> [u64; 4] {
        let mut m = [0u64; 4];
        for w in 0..4 {
            let ry = self.occ[RED as usize][w] | self.occ[YELLOW as usize][w];
            m[w] = if team_of(player) == TEAM_RY { self.all[w] & !ry } else { ry };
        }
        m
    }

    /// 15: captures, and quiet moves that attack a king (check_squares), in exactly the order pseudo_moves() lists
    /// them; en passant and castling are kept too (they have to be played to know).
    fn pseudo_tactical(&mut self, player: i8, c: &CheckSquares, promo: bool, safety: &Safety, out: &mut Vec<Mv>) {
        let g = geo();
        let p = player as usize;
        let enemy = self.targets(player);
        // for each kind of piece the squares worth going to: an enemy piece, or a check (most pieces have none in reach)
        let (mut w_orth, mut w_diag, mut w_kn, mut w_king, mut w_pawn) = (enemy, enemy, enemy, enemy, enemy);
        for w in 0..4 {
            w_orth[w] |= c.orth[w];
            w_diag[w] |= c.diag[w];
            w_kn[w] |= c.kn[w];
            w_king[w] |= c.adj[w];
            w_pawn[w] |= c.pawn[w];
            if promo { w_pawn[w] |= g.promo_bb[p][w]; }
        }
        if self.ep_open(player) { for x in [(p + 1) & 3, (p + 3) & 3] { if self.ep[x] != 255 { occ_set(&mut w_pawn, self.ep[x] as usize); } } }
        let mut hides = [0u64; 4];              // own pieces that hide a slider from a king: any move off that line is a check
        for &(b, _) in c.disc[..c.n].iter() { occ_set(&mut hides, b as usize); }
        let castles = self.castle & (3u8 << (p * 2)) != 0;
        let occ = self.occ[p];
        for w in 0..4usize {
            let mut bits = occ[w];
            while bits != 0 {
                let i = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let (t, n0) = (self.sq[i * 2], out.len());
                let hider = bb_hit(&hides, i);
                if t == BISHOP || t == ROOK || t == QUEEN {
                    let (mut wo, mut wd) = (&w_orth, &w_diag);
                    let (mut ho, mut hd) = ([0u64; 4], [0u64; 4]);
                    if t == QUEEN || hider {
                        for k in 0..4 { ho[k] = w_orth[k]; hd[k] = w_diag[k]; if t == QUEEN { ho[k] |= w_diag[k]; hd[k] |= w_orth[k]; } }
                        for &(b, ray) in c.disc[..c.n].iter() {
                            if b as usize == i { let l = &g.info[ray as usize >> 4].0[ray as usize & 15]; for k in 0..4 { ho[k] |= !l[k]; hd[k] |= !l[k]; } }
                        }
                        (wo, wd) = (&ho, &hd);
                    }
                    let (d0, d1) = match t { BISHOP => (4, 8), ROOK => (0, 4), _ => (0, 8) };
                    for d in d0..d1 {
                        let want = if d < 4 { wo } else { wd };
                        if !bb_any_and(&g.info[i].0[d], want) { continue; }
                        let n = g.walk[i].1[d] as usize;
                        for &q in g.walk[i].0[d][..n].iter() {
                            let q = q as usize;
                            if self.sq[q * 2] != EMPTY {
                                if bb_hit(&enemy, q) { Board::put(g, i, q, false, out); }
                                break;
                            }
                            if bb_hit(want, q) { Board::put(g, i, q, false, out); }
                        }
                    }
                } else {
                    if !hider {
                        let (reach, want) = match t { PAWN => (&g.pawn_reach[p * NUM_SQUARES + i], &w_pawn), KNIGHT => (&g.info[i].0[10], &w_kn), _ => (&g.info[i].0[11], &w_king) };
                        if !bb_any_and(reach, want) && !(t == KING && castles) { continue; }
                    }
                    self.pseudo_piece(g, player, i, t, out);
                    let mut k = n0;
                    for j in n0..out.len() {
                        let m = out[j];
                        let ti = Board::idx(m.tr, m.tc);
                        if self.sq[ti * 2] != EMPTY || (promo && m.promo == QUEEN) || (m.promo == EMPTY && (self.gives_check(c, &m) || self.moves_two(&m))) {
                            out[k] = m;
                            k += 1;
                        }
                    }
                    out.truncate(k);
                }
                if (t == KING || safety.watch(i)) && out.len() > n0 { self.keep_legal(player, i, safety, n0, out); }
            }
        }
    }

    /// The moves of legal_moves() that a quiescence node with checks can use (15), in the same order.
    /// `calm`: the caller knows that no king of its team is attacked now.
    pub fn legal_tactical_into(&mut self, player: i8, c: &CheckSquares, promo: bool, calm: bool, v: &mut Vec<Mv>) {
        v.clear();
        v.reserve(48);
        let safety = self.safety(player, calm);
        self.pseudo_tactical(player, c, promo, &safety, v);
        if safety.in_check { self.finish(&safety, v); }
    }

    /// Is there any legal move at all? (piece by piece, stops at the first one)
    pub fn has_legal_move(&mut self, player: i8) -> bool {
        let occ = self.occ[player as usize];
        let safety = self.safety(player, false);
        let mut v: Vec<Mv> = Vec::with_capacity(32);
        for w in 0..4usize {
            let mut bits = occ[w];
            while bits != 0 {
                let i = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let t = self.sq[i * 2];
                v.clear();
                self.pseudo_piece(geo(), player, i, t, &mut v);
                if (t == KING || safety.watch(i)) && !v.is_empty() { self.keep_legal(player, i, &safety, 0, &mut v); }
                if safety.in_check { self.finish(&safety, &mut v); }
                if !v.is_empty() { return true; }
            }
        }
        false
    }

    /// Captures only, in exactly the order pseudo_moves() would list them.
    fn pseudo_captures(&mut self, player: i8, safety: &Safety, out: &mut Vec<Mv>) {
        let g = geo();
        let enemy = self.targets(player);
        let occ = self.occ[player as usize];
        for w in 0..4usize {
            let mut bits = occ[w];
            while bits != 0 {
                let i = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let (t, n0) = (self.sq[i * 2], out.len());
                match t {
                    PAWN => {
                        let pg = &g.pawn_go[player as usize * NUM_SQUARES + i];
                        for j in 0..2usize { if pg.cap[j] != 255 && bb_hit(&enemy, pg.cap[j] as usize) { Board::put(g, i, pg.cap[j] as usize, pg.promo >> (j + 1) & 1 != 0, out); } }
                    }
                    KNIGHT | KING => {
                        if !bb_any_and(if t == KNIGHT { &g.info[i].0[10] } else { &g.info[i].0[11] }, &enemy) { continue; }
                        let (v, n) = if t == KNIGHT { &g.kn_in[i] } else { &g.near[i] };
                        for &q in v[..*n as usize].iter() { if bb_hit(&enemy, q as usize) { Board::put(g, i, q as usize, false, out); } }
                    }
                    _ => {
                        let (d0, d1) = match t { BISHOP => (4, 8), ROOK => (0, 4), _ => (0, 8) };
                        for d in d0..d1 {
                            if !bb_any_and(&g.info[i].0[d], &enemy) { continue; }
                            if let Some(q) = first_on_ray(g, d, i, &self.all) { if bb_hit(&enemy, q) { Board::put(g, i, q, false, out); } }
                        }
                    }
                }
                if (t == KING || safety.watch(i)) && out.len() > n0 { self.keep_legal(player, i, safety, n0, out); }
            }
        }
    }

    /// Own pieces pinned to `player`'s king by an enemy slider (196-bit mask).
    fn pinned_mask(&self, player: i8, k: usize) -> [u64; 4] {
        let mut mask = [0u64; 4];
        let g = geo();
        let foe = 1 - (player as usize & 1);
        for kind in 0..2usize {
            let star = &g.info[k].0[8 + kind];
            for w in 0..4usize {
                let sl = self.tbb[if kind == 0 { ROOK } else { BISHOP } as usize][w] | self.tbb[QUEEN as usize][w];
                let mut bits = sl & (self.occ[foe][w] | self.occ[foe + 2][w]) & star[w];
                while bits != 0 {
                    let q = w * 64 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let x = g.between(k, q, &self.all);
                    if x[0].count_ones() + x[1].count_ones() + x[2].count_ones() + x[3].count_ones() == 1 && bb_any_and(&x, &self.occ[player as usize]) {
                        for v in 0..4 { mask[v] |= x[v]; }
                    }
                }
            }
        }
        mask
    }

    /// `player` is in check: how many enemy pieces give check, and (for a
    /// single checker) the squares a non-king move must land on to have any
    /// chance -- the checker's square, or a square between it and the king.
    fn check_info(&self, player: i8, k: usize) -> (u32, [u64; 4]) {
        let my_team = team_of(player);
        let g = geo();
        let mut count = 0u32;
        let mut mask = [0u64; 4];
        let enemy = |o: i8| o != player && team_of(o) != my_team;
        for j in 0..g.kn_n[k] as usize {
            let s = g.kn[k][j] as usize;
            if self.sq[s * 2] == KNIGHT && enemy(self.sq[s * 2 + 1]) {
                count += 1;
                mask[s >> 6] |= 1u64 << (s & 63);
            }
        }
        for d in 0..8usize {
            let n = g.walk[k].1[d] as usize;
            let ray = &g.walk[k].0[d];
            for j in 0..n {
                let s = ray[j] as usize;
                let t = self.sq[s * 2];
                if t != EMPTY {
                    let o = self.sq[s * 2 + 1];
                    if enemy(o) {
                        let hits = if d < 4 { t == ROOK || t == QUEEN } else {
                            t == BISHOP || t == QUEEN || (j == 0 && t == PAWN && pawn_hits_from(d, o))
                        } || (j == 0 && t == KING);
                        if hits {
                            count += 1;
                            for &q in ray[..=j].iter() {
                                let q = q as usize;
                                mask[q >> 6] |= 1u64 << (q & 63);
                            }
                        }
                    }
                    break;
                }
            }
        }
        (count, mask)
    }

    pub fn legal_moves(&mut self, player: i8) -> Vec<Mv> { self.legal_moves_calm(player, false) }

    /// `calm`: the caller knows that no king of its team is attacked now.
    pub fn legal_moves_calm(&mut self, player: i8, calm: bool) -> Vec<Mv> {
        let mut v: Vec<Mv> = Vec::new();
        self.legal_moves_into(player, calm, &mut v);
        v
    }
    /// The same into a list that is used again and again (no memory to ask for).
    pub fn legal_moves_into(&mut self, player: i8, calm: bool, v: &mut Vec<Mv>) {
        v.clear();
        let safety = self.safety(player, calm);
        v.reserve(if safety.in_check { 24 } else { 96 });
        self.list_moves(player, &safety, v);
    }

    /// Legal captures only, in the same order as legal_moves() lists them.
    pub fn legal_captures(&mut self, player: i8) -> Vec<Mv> { self.legal_captures_calm(player, false) }
    pub fn legal_captures_calm(&mut self, player: i8, calm: bool) -> Vec<Mv> {
        let mut v: Vec<Mv> = Vec::new();
        self.legal_captures_into(player, calm, &mut v);
        v
    }
    pub fn legal_captures_into(&mut self, player: i8, calm: bool, v: &mut Vec<Mv>) {
        v.clear();
        v.reserve(24);
        let safety = self.safety(player, calm);
        self.pseudo_captures(player, &safety, v);
        if safety.in_check { self.finish(&safety, v); }
    }

    /// What has to be known about the king before moves are listed (see Safety).
    fn safety(&self, player: i8, calm: bool) -> Safety {
        let kp = self.king_pos[player as usize];
        // Without a king nothing is ever "in check": every move is legal.
        if kp < 0 { return Safety { k: usize::MAX, in_check: false, ep_on: false, foes: 0, watched: [0; 4], open: [0; 4], must: [!0; 4] }; }
        let k = kp as usize;
        let foes = Board::enemies_of(player);
        let ep_on = self.ep_open(player);
        let mut watched = self.pinned_mask(player, k);
        if ep_on { for w in 0..4 { watched[w] |= self.occ[player as usize][w] & self.tbb[PAWN as usize][w]; } }
        let mut open = self.all;                     // the king steps away: its square no longer shields anything
        occ_clear(&mut open, k);
        let in_check = !calm && self.attacked_by_set(k, foes);
        let mut must = [!0u64; 4];
        if in_check {
            // a piece can only help by taking the single checker or stepping between it and the king; against two only
            // the king can move. (Chess.com Teams: a king can always be taken, that ends the game first.)
            let (n, mask) = self.check_info(player, k);
            if n > 0 {
                let enemy = self.targets(player);
                for w in 0..4 { must[w] = (if n == 1 { mask[w] } else { 0 }) | (self.tbb[KING as usize][w] & enemy[w]); }
            }
        }
        Safety { k, in_check, ep_on, foes, watched, open, must }
    }

    /// The moves out[n0..] all start from square i: takes out those that leave the own king attacked. 15: nothing is
    /// played for it (only en passant and castling are): a pinned piece may move along its line, the king to squares
    /// nobody attacks. (What a check asks for on top is tested in `finish`.)
    fn keep_legal(&mut self, player: i8, i: usize, s: &Safety, n0: usize, out: &mut Vec<Mv>) {
        if s.k == usize::MAX { return; }
        let g = geo();
        let mut n = n0;
        for at in n0..out.len() {
            let m = out[at];
            let ti = Board::idx(m.tr, m.tc);
            let ok = if i == s.k {
                self.king_step_ok(&m, player, s.foes, s.in_check, &s.open)
            } else if self.sq[ti * 2] == KING {
                // Chess.com Teams: a king can always be taken, ignoring checks and pins (it ends the game first).
                true
            } else if s.ep_on && self.is_ep_capture(&m, i, ti) {
                // the pawn taken leaves its square too (it may have been blocking a line to the king, or be the checker)
                let u = self.make(&m, player); let safe = !self.is_in_check(player); self.unmake(u); safe
            } else {
                let d = g.line_dir[s.k * NUM_SQUARES + i];
                d == 255 || d == g.line_dir[s.k * NUM_SQUARES + ti] || !self.pinned(player, s.k, i, d as usize)
            };
            if ok { out[n] = m; n += 1; }
        }
        out.truncate(n);
    }

    /// Is the piece on square i (on ray d from the king on k) all that stands between the king and an enemy slider?
    fn pinned(&self, player: i8, k: usize, i: usize, d: usize) -> bool {
        let g = geo();
        if first_on_ray(g, d, k, &self.all) != Some(i) { return false; }
        match first_on_ray(g, d, i, &self.all) {
            Some(x) => { let (t, o) = (self.sq[x * 2], self.sq[x * 2 + 1]); (t == QUEEN || t == if d < 4 { ROOK } else { BISHOP }) && (0..4).contains(&o) && team_of(o) != team_of(player) }
            None => false,
        }
    }

    /// The same as `answers`, for a list that is there already: takes out what does not answer the check.
    fn finish(&self, s: &Safety, v: &mut Vec<Mv>) { v.retain(|m| { let (i, q) = (Board::idx(m.fr, m.fc), Board::idx(m.tr, m.tc)); i == s.k || bb_hit(&s.must, q) || (s.ep_on && self.is_ep_capture(m, i, q)) }); }

    #[inline]
    fn king_step_ok(&mut self, m: &Mv, player: i8, foes: u8, in_check: bool, open: &[u64; 4]) -> bool {
        let ti = Board::idx(m.tr, m.tc);
        if self.sq[ti * 2] == KING { return true; }
        if let Some(sd) = Board::castle_side_of(m, player) {
            // not out of check, not through an attacked square, not into check
            let pass = CASTLE[player as usize][sd].pass;
            return !in_check && !self.attacked_by_set(Board::idx(pass.0, pass.1), foes)
                && { let u = self.make(m, player); let safe = !self.is_in_check(player); self.unmake(u); safe };
        }
        !self.attacked_through(ti, foes, open)
    }

    // Plain material difference, team RY minus team BG.
    pub fn material(&self) -> f32 {
        let mut ry = 0.0f32;
        let mut bg = 0.0f32;
        for r in 0..BOARD_SIZE {
            for c in 0..BOARD_SIZE {
                if is_dead(r, c) { continue; }
                let (t, o) = self.get(r, c);
                if t == EMPTY { continue; }
                let v = piece_value(t);
                if team_of(o) == TEAM_RY { ry += v; } else { bg += v; }
            }
        }
        ry - bg
    }

    // Parse the board part of a FEN4 string.
    pub fn set_fen4(&mut self, fen4: &str) {
        self.clear();

        let board_str = fen4.split(' ').next().unwrap_or("");
        let chars: Vec<char> = board_str.chars().collect();
        let mut rank: i32 = 13;
        let mut file: i32 = 0;
        let mut i = 0usize;

        while i < chars.len() {
            let ch = chars[i];
            if ch == '/' {
                rank -= 1;
                file = 0;
                i += 1;
            } else if ch.is_ascii_digit() {
                let mut n = 0i32;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    n = n * 10 + (chars[i] as i32 - '0' as i32);
                    i += 1;
                }
                file += n;
            } else if matches!(ch, 'r' | 'b' | 'y' | 'g')
                && i + 1 < chars.len()
                && chars[i + 1].is_ascii_uppercase()
            {
                let owner = match ch {
                    'r' => RED, 'b' => BLUE, 'y' => YELLOW, 'g' => GREEN, _ => NONE_P,
                };
                let ptype = match chars[i + 1] {
                    'P' => PAWN, 'N' => KNIGHT, 'B' => BISHOP,
                    'R' => ROOK, 'Q' => QUEEN, 'K' => KING, _ => EMPTY,
                };
                if owner != NONE_P && ptype != EMPTY {
                    let row = 13 - rank;
                    let col = file;
                    if row >= 0 && row < BOARD_SIZE && col >= 0 && col < BOARD_SIZE
                        && !is_dead(row, col)
                    {
                        self.set(row, col, ptype, owner);
                    }
                }
                file += 1;
                i += 2;
            } else {
                i += 1;
            }
        }
        // "board turn castling en-passant ...": castling rights ("rKrQbK..",
        // "-" = none, "?" or no field = any king and rook still on their first
        // squares), and the side to move may take the pawn that passed the
        // en passant square (e.g. "f3"), if one did.
        let parts: Vec<&str> = fen4.split_whitespace().collect();
        let rights = match parts.get(2) {
            None | Some(&"?") => 0xFF,
            Some(&"-") => 0,
            Some(f) => {
                let mut b = 0u8;
                let ch: Vec<char> = f.chars().collect();
                for w in ch.chunks(2) {
                    if w.len() < 2 { break; }
                    let p = match w[0] { 'r' => 0, 'b' => 1, 'y' => 2, 'g' => 3, _ => 9 };
                    let sd = match w[1] { 'K' => 0, 'Q' => 1, _ => 9 };
                    if p < 4 && sd < 2 { b |= 1 << (p * 2 + sd); }
                }
                b
            }
        };
        self.set_castling(rights);
        if parts.len() >= 4 && parts[3] != "-" {
            let by = match parts[1] { "r" => RED, "b" => BLUE, "y" => YELLOW, "g" => GREEN, _ => NONE_P };
            self.clear_ep();
            for s in parts[3].split(',') { if let Some(t) = Board::parse_square(s) { self.add_ep(t, by); } }
        }
    }

    /// "f3" style square (files a-n, ranks 1-14) -> square index.
    pub fn parse_square(s: &str) -> Option<usize> {
        let mut ch = s.chars();
        let f = ch.next()?;
        if !('a'..='n').contains(&f) { return None; }
        let rank: i32 = ch.as_str().parse().ok()?;
        if !(1..=14).contains(&rank) { return None; }
        let (r, c) = (14 - rank, f as i32 - 'a' as i32);
        if is_dead(r, c) { return None; }
        Some(Board::idx(r, c))
    }
}
