//! four.rs: how HALO 6 walks through the boards, written for four players.
//! The glance is HALO's law. The walk is what chess programs have learned over the years (Stockfish, Ethereal and others; written anew for HALO with two players
//! by the other Claude, two.rs): experience that forgets, late moves less deep, skipping by the reduced depth, the only good move, a cheap look at captures first,
//! the pass. New for four players: the teams take turns (enemy, partner, enemy, myself), a king that can be taken ends the game, and a node is urgent when the own
//! king is attacked or when the next player could take the partner's king.
//! Every score is the mover's view, 100 = one HALO pawn. Less deep is counted in 1/1024 of a ply.
use super::*;

pub const FM: i32 = 32000;                  // mate
pub const FW: i32 = 31000;                  // from here on: a mate
const FI: i32 = 32500;
const LESS: i32 = -32501;                   // not known
const TOP: usize = 120;
const MAIN: i32 = 7183;                     // how far experience can grow: from-to, piece-square after piece-square, captures
const CONT: i32 = 29952;
const CAPT: i32 = 10692;
const NP: usize = 6 * NUM_SQUARES;          // a piece on a square
const NOPC: usize = 4 * NP;                 // no move (a pass)
const ORD: [i32; 8] = [0, 126, 781, 825, 1276, 2538, 30000, 0];              // order of captures (empty, pawn ... king)
const GET: [i32; 8] = [0, 100, 300, 350, 500, 950, 20000, 0];                // what a taken piece can change in the glance

macro_rules! knobs { ($($n:ident = $d:expr, $t:expr;)*) => {
    /// the knobs of the walk
    #[derive(Clone, Copy)] pub struct Knobs4 { $(pub $n: f32),* }
    impl Default for Knobs4 { fn default() -> Knobs4 { Knobs4 { $($n: $d),* } } }
    impl Knobs4 {
        pub fn set(&mut self, k: &str, v: f32) -> bool { match k { $(stringify!($n) => { self.$n = v; true })* _ => false } }
        pub fn list(&self) -> Vec<(&'static str, f32, &'static str)> { vec![$((stringify!($n), self.$n, $t)),*] }
    }
} }
knobs! {
    rfp = 100.0, "clearly ahead (so much a ply): he stops looking";
    rfpd = 10.0, "... below this depth";
    rfpr = 0.33, "... and says: what is needed + this part of what is above";
    ttl = 2.0, "a remembered look up to so many plies too shallow is believed ...";
    ttm = 100.0, "... when it is this much a missing ply better than needed";
    raz0 = 128.0, "hopeless: only the quiet search";
    raz = 95.0, "... so much times depth squared";
    nm = 73.0, "the pass: the glance has to be this much above what is needed";
    nmd = 5.5, "... minus this a ply";
    nmb = 4.0, "the pass is searched less deep: this";
    nmq = 3.0, "... + depth / this";
    nme = 54.0, "... + (how far ahead) / this";
    pc = 66.0, "probcut: a capture that is this much better than needed";
    pci = 17.0, "... less when things get better";
    iir = 2.0, "nothing remembered on the main line: so much less deep";
    lmp = 3.0, "late quiet moves are skipped after this + depth squared";
    lmpw = 0.5, "... times this when things get worse";
    cap0 = 66.0, "captures that cannot reach what is needed";
    cap = 74.0, "... a ply";
    csee = 85.0, "captures that lose more than this a ply";
    fut0 = 39.0, "quiet moves that cannot reach what is needed";
    fut = 53.0, "... a ply";
    fh = 141.0, "... experience divided by this";
    qs2 = 9.0, "quiet moves that lose material: this times depth squared";
    qs1 = 6.0, "... + this times depth";
    hp = 3875.0, "quiet moves with bad experience";
    se = 4.0, "the only good move: from this depth on";
    sem = 1.1, "... margin a ply";
    sed = 9.0, "... two plies when it is this much alone";
    r = 20.26, "late moves less deep: slope";
    r0 = 1372.0, "... start";
    ri = 1024.0, "... when things get worse";
    rh = 13628.0, "... experience";
    rh0 = 4433.0, "... experience that counts as nothing";
    pv = 2048.0, "... on lines that were a main line once";
    cut = 2048.0, "... where a stop is expected";
    qf = 44.0, "quiet search: captures have to reach what is needed with this much help";
    qchk = 1.0, "quiet search: checks in the first so many plies";
    qmax = 2.0, "quiet search: so many ordinary captures";
    qev = 2.0, "quiet search: so many quiet answers when a king is attacked";
    asp = 15.0, "window at the root";
    tx = 1.0, "a remembered look has to be one ply deeper (unless it is exact)";
    ev = 43.0, "a move that changes the glance leaves experience";
    chk = 9.0, "a check is searched one ply deeper from above this depth on";
    chkn = 99.0, "... only among the first so many moves";
    chkm = 99.0, "... at most so many times in one line";
    rfpi = 1.0, "clearly ahead: so many plies less margin when things get better";
    lchk = 0.0, "late moves: checks are so much less shallow (1024 = one ply)";
    lcap = 0.0, "late moves: captures that lose nothing are so much less shallow";
    lurg = 0.0, "late moves: when a king is attacked so much less shallow";
    lthr = 0.0, "late moves: a quiet move that attacks something bigger is so much less shallow (and it is not skipped)";
    one = 0.0, "the only legal move is searched one ply deeper";
    op = 0.0, "1: skipping as in HALO 5 (few quiet moves, narrow margins only near the end)";
    or = 0.0, "1: late moves as in HALO 5 (only plain quiet moves less deep, never more than two plies before the end)";
    on = 0.0, "1: the pass as in HALO 5";
    oi = 0.0, "1: nothing remembered: one ply less deep, everywhere, as in HALO 5";
    olmp = 3.0, "(op) so many quiet moves + depth squared / olmpd are looked at";
    olmpd = 3.0, "";
    olmpp = 5.0, "(op) on the main line so many + depth squared";
    db = 0.0, "his doubt (0: off): the safety margins grow with (expected miss / usual miss) to this power";
    dm = 0.0, "... the number of quiet moves he looks at";
    dr = 0.0, "... and late moves are searched less shallow (more shallow when he is sure)";
    dn = 0.0, "... and the pass";
    dlo = 0.0, "one ply shallower where he is sure: when ln(expected miss / usual miss) is below minus this (0: off)";
    dld = 3.0, "... from this depth on";
    dhi = 0.0, "one ply deeper where he is unsure: when it is above this (0: off)";
    dhm = 2.0, "... at most so many times in one line";
    gl = 0.0, "looks before he leaps: from this depth on he makes every quiet move in his head, takes one glance at the board after it and sorts the moves by that (0: off)";
    glw = 500.0, "... how much a hundredth of a pawn counts against experience (which is at most 60,000)";
    glf = 0.0, "... quiet moves whose glance + this a ply is not enough are skipped (0: off)";
    gld = 3.0, "... up to this depth";
    glc = 0.0, "... for matches with the same number of boards: such a glance counts as so many boards";
    fg = 0.0, "HALO 7: the finger (point.rs) sorts the quiet moves from this depth on (0: off)";
    fgw = 10000.0, "... how much one unit of it (a factor e in the chance) counts against experience";
    fgs = 0.0, "... quiet moves whose chance belongs to a place beyond this many times the number of quiet moves he looks at are not looked at (0: off)";
    fgp = 0.0, "... late moves: how much the chance counts instead of the place (0: only the place, 1: only the chance)";
    fk = 0.0, "the king of the second enemy (he moves after my partner): 1: a move that attacks him is never skipped and not searched less deep; a piece that lands next to him where only he himself can take it is not lost, my partner moves first";
    fkx = 0.0, "... 1: such a landing is searched one ply deeper";
    fkq = 0.0, "... quiet search: such landings are looked at in the first so many plies";
    fkd = 0.0, "mate check on (3 is best: the walk, and the first 3 plies of the quiet search)";
    fkm = 0.0, "moves that do not stop the mate are lost at once (2 is best: also when the partner is mated already)";
    fks = 0.0, "... quiet search: when my partner's piece has landed next to the next enemy's king, moves that guard it are looked at in the first so many plies";
    qsac = 0.0, "quiet search: checks that lose material are looked at in the first so many plies";
    stg = 1.0, "1: the remembered move alone first, the others are only listed when it is not enough (saves time)";
    shx = 1.0, "several heads share their experience with moves (0: each head has its own)";
    smp = 0.0, "several heads: from this depth on a move that another head is looking at right now is put aside until the end (0: off)";
    mid0 = 1.0, "(op) the excluded middle (Alexis): no capture that loses nothing, so the best move must be a quiet one: this many times as many quiet moves";
    mid1 = 1.0, "(op) ... and when there is such a capture";
    ofut = 120.0, "(op) quiet moves this much a ply below what is needed, in the last two plies";
    ocap = 240.0, "(op) captures this much below what is needed (+ 3/4 of it a ply)";
    odiv = 2.0, "(or) ln(depth) ln(place) / odiv + ooff plies less deep";
    ooff = 0.5, "";
    rfps = 1.0, "clearly ahead: experience of the last move counts";
    qh = 1.0, "quiet search: checks need good experience";
    qd = 99.0, "quiet search: so many plies at most";
    bl = 0.0, "he does not forget what he felt: so much of the first glance is mixed into what he finds (one ply before the end; 0: off)";
    blp = 1.0, "... deeper: divided by depth to this power";
    blt = 0.0, "... 1: what a shallower look found counts as his feeling, 0: only the glance";
    ring = 0.0, "(op) mate in the air: a quiet move that brings a piece to a square next to an enemy king where the own team stands guard already is never skipped and not searched less deep, from this depth on (0: off)";
    tm = 0.0, "he decides himself how long he thinks (Alexis: shallower when sure, deeper when unsure): the usual share of the time given (0: off, always all of it)";
    tmx = 4.0, "... at most so many times the time given";
    tmc = 1.6, "... longer by this for every change of mind (the last look counts most)";
    tms = 0.6, "... shorter by this factor when he stays with the same move for three looks";
    tmf = 0.012, "... longer by this for every hundredth of a pawn that things got worse in the last look";
    tme = 1.2, "... shorter when nearly all boards went into the best move: factor 1 + this (0.6 - share)";
    tmw = 0.0, "... when the game is decided (more than so many hundredths) only a third (0: off)";
    fin = 0.0, "far ahead (from so much on) he sees what brings the win closer: the other king without squares, fewer enemy pieces, own pawns near the end (0: off)";
}

#[derive(Clone, Copy)]
struct Hit { mv: Option<Mv>, score: i32, eval: i32, depth: i32, bound: u8, pv: bool }       // bound: 1 at least, 2 at most, 3 exact
/// what he remembers. One entry: from 8, to 8, new piece 3, score 16, glance 16, depth 6, bound 2, main line 1, age 4
pub struct Tt4 { s: Big<AtomicU64>, mask: usize, gen: AtomicU64,
    /// what the heads are looking at right now (board and move), so that two of them do not think about the same thing at the same time
    busy: Vec<AtomicU64> }
const BUSY: usize = 1 << 15;
impl Tt4 {
    pub fn new(bits: u32) -> Tt4 { let n = 1usize << bits.max(4); Tt4 { s: Big::new(2 * n), mask: n - 1, gen: AtomicU64::new(0), busy: (0..BUSY * 4).map(|_| AtomicU64::new(0)).collect() } }
    pub fn clear(&self) { for a in self.s.iter() { a.store(0, Ordering::Relaxed); } }
    pub fn age(&self) { self.gen.fetch_add(1, Ordering::Relaxed); }
    #[inline(always)] fn taken(&self, h: u64) -> bool { let b = (h as usize & (BUSY - 1)) * 4; (0..4).any(|i| self.busy[b + i].load(Ordering::Relaxed) == h) }
    #[inline(always)] fn begin(&self, h: u64) { let b = (h as usize & (BUSY - 1)) * 4; for i in 0..4 { let x = self.busy[b + i].load(Ordering::Relaxed); if x == 0 { self.busy[b + i].store(h, Ordering::Relaxed); return; } if x == h { return; } } self.busy[b].store(h, Ordering::Relaxed); }
    #[inline(always)] fn done(&self, h: u64) { let b = (h as usize & (BUSY - 1)) * 4; for i in 0..4 { if self.busy[b + i].load(Ordering::Relaxed) == h { self.busy[b + i].store(0, Ordering::Relaxed); } } }
    pub fn all_done(&self) { for x in &self.busy { x.store(0, Ordering::Relaxed); } }
    #[inline(always)] fn at(&self, k: u64) -> usize { ((k as usize & self.mask) << 1) & !7 }
    #[inline(always)] fn fetch(&self, k: u64) { fetch_early(&self.s[self.at(k)]); }
    #[inline(always)]
    fn look(&self, k: u64, ply: i32) -> Option<Hit> {
        let b = self.at(k);
        for j in [b, b + 2, b + 4, b + 6] {
            let d = self.s[j].load(Ordering::Relaxed);
            if d != 0 && self.s[j + 1].load(Ordering::Relaxed) ^ d == k {
                let sc = (d >> 19) as u16 as i16 as i32;
                let sc = if sc >= FW { sc - ply } else if sc <= -FW { sc + ply } else { sc };
                let c = (d & 0x7FFFF) as u32;
                return Some(Hit { mv: if c == 0 { None } else { code_mv(c | 1 << 24) }, score: sc, eval: (d >> 35) as u16 as i16 as i32, depth: (d >> 51 & 63) as i32, bound: (d >> 57 & 3) as u8, pv: d >> 59 & 1 != 0 });
            }
        }
        None
    }
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn keep(&self, k: u64, mv: Option<Mv>, score: i32, eval: i32, depth: i32, bound: u8, ply: i32, pv: bool) {
        let g = self.gen.load(Ordering::Relaxed) & 15;
        let b = self.at(k);
        let mut c = mv.map_or(0u64, |m| (mv_code(&m) & 0x7FFFF) as u64);
        let (mut w, mut least) = (b, i32::MAX);
        for j in [b, b + 2, b + 4, b + 6] {
            let d = self.s[j].load(Ordering::Relaxed);
            if d == 0 { w = j; break; }
            if self.s[j + 1].load(Ordering::Relaxed) ^ d == k {
                if c == 0 { c = d & 0x7FFFF; }
                if bound != 3 && (d >> 51 & 63) as i32 > depth + 3 && d >> 60 == g { return; }
                w = j; break;
            }
            let v = (d >> 51 & 63) as i32 - 8 * (g.wrapping_sub(d >> 60) & 15) as i32;
            if v < least { least = v; w = j; }
        }
        let sc = if score >= FW { score + ply } else if score <= -FW { score - ply } else { score };
        let d = c | (sc as i16 as u16 as u64) << 19 | (eval as i16 as u16 as u64) << 35 | (depth.clamp(0, 63) as u64) << 51 | (bound as u64) << 57 | (pv as u64) << 59 | g << 60;
        self.s[w].store(d, Ordering::Relaxed);
        self.s[w + 1].store(k ^ d, Ordering::Relaxed);
    }
}

/// the best of the moves z.. comes to place z (the first of equals), the others keep their places but for the swap
#[inline(always)]
fn pick(v: &mut [(i32, Mv)], z: usize) {
    let n = v.len();
    if n - z < 2 { return; }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    if n - z >= 8 {
        // (24 bytes a move: the weights of 8 moves are taken out of three registers)
        use std::arch::x86_64::*;
        const _: () = assert!(std::mem::size_of::<(i32, Mv)>() == 24);
        let off = std::mem::offset_of!((i32, Mv), 0) / 4;
        unsafe {
            let base = (v.as_ptr() as *const i32).add(off);
            let (mut best, mut j, mut q) = (*base.add(6 * z), z, z + 1);
            let (p1, p2) = (_mm512_setr_epi32(0, 6, 12, 18, 24, 30, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 20, 26, 0, 0, 0, 0, 0, 0, 0, 0));
            while q + 9 <= n {          // (one move more must be there: the registers may read a little further)
                let r = base.add(6 * q);
                let (a, b, c) = (_mm512_loadu_si512(r as *const _), _mm512_loadu_si512(r.add(16) as *const _), _mm512_loadu_si512(r.add(32) as *const _));
                let x = _mm512_castsi512_si256(_mm512_permutex2var_epi32(_mm512_permutex2var_epi32(a, p1, b), p2, c));
                let m = _mm256_cmpgt_epi32_mask(x, _mm256_set1_epi32(best));
                if m != 0 {
                    let mut w = [0i32; 8]; _mm256_storeu_si256(w.as_mut_ptr() as *mut __m256i, x);
                    for (k, y) in w.iter().enumerate() { if *y > best { best = *y; j = q + k; } }
                }
                q += 8;
            }
            while q < n { let y = *base.add(6 * q); if y > best { best = y; j = q; } q += 1; }
            v.swap(z, j);
        }
        return;
    }
    let mut j = z; for q in z + 1..n { if v[q].0 > v[j].0 { j = q; } } v.swap(z, j);
}
use std::sync::atomic::{AtomicI16, AtomicU32};
/// what he has learned about moves: from-to, captures, a move after a move, the answer to a move. Several heads can share it (HALO 7)
pub struct Know { bf: Big<AtomicI16>, cp: Big<AtomicI16>, ch: Big<AtomicI16>, counter: Big<AtomicU32> }
impl Know {
    fn new() -> Know { Know { bf: Big::new(4 * NUM_SQUARES * NUM_SQUARES), cp: Big::new(4 * 6 * 6 * NUM_SQUARES), ch: Big::new(16 * NP * NP), counter: Big::new(NOPC + 1) } }
    fn forget(&self) { for t in [&self.bf, &self.cp, &self.ch] { for x in t.iter() { x.store(0, Ordering::Relaxed); } } for x in self.counter.iter() { x.store(0, Ordering::Relaxed); } }
}
#[inline(always)] fn add(x: &AtomicI16, v: i32, top: i32) { let o = x.load(Ordering::Relaxed) as i32; let v = v.clamp(-top, top); x.store((o + v - o * v.abs() / top) as i16, Ordering::Relaxed); }
#[inline(always)] fn bonus(d: i32) -> i32 { ((12 * d + 282) * d - 300).clamp(20, 1594) }

/// what he knows about a ply of the line he is looking at. mv, pc, took: the move that led here
#[derive(Clone, Copy)]
struct Q { k: [Option<Mv>; 2], pc: usize, mv: Option<Mv>, eval: i32, skip: Option<Mv>, stat: i32, count: i32, cuts: i32, dbl: i32, chks: i32, pv: bool, check: bool, took: bool, un: f32, more: i32 }
const Q0: Q = Q { k: [None; 2], pc: NOPC, mv: None, eval: LESS, skip: None, stat: 0, count: 0, cuts: 0, dbl: 0, chks: 0, pv: false, check: false, took: false, un: 0.0, more: 0 };
pub struct Four {
    pub k: Knobs4, pub tt: Arc<Tt4>, pub bits: u32,
    q: Vec<Q>, x: Arc<Know>, lr: Vec<i32>, mv: Vec<Vec<Mv>>, od: Vec<Vec<(i32, Mv)>>, qs: Vec<Vec<Mv>>, cs: Vec<Vec<Mv>>,
    /// boards that every move of the root has cost so far; how often he changed his mind in this look
    rn: Vec<(u32, u64)>, rchg: u32,
    rdelta: i32, rdepth: i32, rb: Option<(Mv, i32)>, rb0: Option<Mv>, nmin: i32, nside: i8, half0: i32, pub looks: u64,
    /// for lessons: one in so many boards where he has to choose a move is written down (0: off): board 392, turn, depth, main line + 2 stop expected + 4 attacked, number of moves n, the last four moves (u16), glance, alpha, beta (i16), n times (move u32, weight i32), best first
    pub spy: u32, pub log: Vec<u8>,
    /// lessons for the finger from his own walk: one in `dig` nodes where a quiet move was enough after other quiet moves had failed (0: off): board 392, turn, depth, how many moves n, 0, the last four moves (u16, kind * 196 + own square, 1176: not known), the good move, the n - 1 that failed (u32 each)
    pub dig: u32, dleft: u32, pub dl: Vec<u8>,
    /// the finger, if he has one
    pub fi: Option<Arc<crate::point::Finger>>,
    /// what he said about the quiet moves of a ply: move code, ln of the place that belongs to the chance
    lp: Vec<Vec<(u32, f32)>>, sc: Vec<f32>,
    /// several heads at work (set by the lazy search)
    pub heads: bool,
    /// where the boards go (counted only when `cnt` is on): see walk_count
    pub cnt: bool, pub st: [u64; 64], debt: f32, pub leaps: u64,
    /// how unsure he was at boards whose glance he remembers: 24 bits of the key, 8 bits ln(ratio)
    un: Vec<u32>,
    /// for lessons (learning from the whole tree): one in about so many boards whose search has ended is written down (0: off): 196 feelings (lean.rs), score (pawns), bound (1 at least, 2 at most, 3 exact), depth, player to move (+ 10: the best move takes something)
    pub tree: u32, tleft: u32, tseed: u32, pub tl: Vec<f32>,
}
impl Four {
    pub fn new(bits: u32, k: Knobs4) -> Four { let mut f = Four::with(Arc::new(Tt4::new(bits)), Arc::new(Know::new()), bits, k); f.tune(); f }
    fn with(tt: Arc<Tt4>, x: Arc<Know>, bits: u32, k: Knobs4) -> Four { let n = TOP + 16; let mut f = Four { k, tt, bits, q: vec![Q0; n], x, lr: Vec::new(), mv: vec![Vec::new(); n], od: vec![Vec::new(); n], qs: vec![Vec::new(); n], cs: vec![Vec::new(); n], rn: Vec::new(), rchg: 0, rdelta: 1, rdepth: 1, rb: None, rb0: None, nmin: 0, nside: 0, half0: 0, looks: 0, spy: 0, log: Vec::new(), dig: 0, dleft: 0, dl: Vec::new(), fi: None, lp: vec![Vec::new(); n], sc: Vec::new(), heads: false, cnt: false, st: [0; 64], debt: 0.0, leaps: 0, un: vec![0; 1 << 17], tree: 0, tleft: 1, tseed: 0x1234_5671, tl: Vec::new() }; f.tune(); f }
    /// a second pair of eyes for the same search: the same memory, its own experience
    pub fn twin(&self) -> Four { let mut t = Four::with(self.tt.clone(), if self.k.shx > 0.0 { self.x.clone() } else { Arc::new(Know::new()) }, self.bits, self.k); t.fi = self.fi.clone(); t }
    pub fn tune(&mut self) { let z = self.k.r; self.lr = (0..256).map(|i| (z * (i.max(1) as f32).ln() * 32.0) as i32).collect(); }
    pub fn forget(&mut self) { self.tt.clear(); self.x.forget(); }
    /// the last moves (1, 2, 4 and 3 plies back: the enemy before me, my partner, myself, the other enemy) as rows of the table "what works after what"
    #[inline(always)] fn rows(&self, ply: usize, t: usize) -> [usize; 4] {
        let g = |back: usize| -> usize { if ply + 1 > back { let p = self.q[ply + 1 - back].pc; if p < NOPC { return (((p / NP) * 4 + t) * NP + p % NP) * NP; } } usize::MAX };
        [g(1), g(2), g(4), g(3)]
    }
    /// he points: the numbers of the finger are added to the experience of all quiet moves in v (those that take nothing and are not remembered ones). many: so many quiet moves he would look at here (0: no move is dropped)
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn finger(&mut self, b: &Board, turn: i8, ply: usize, cs: &CheckSquares, many: f32, v: &mut [(i32, Mv)]) {
        self.lp[ply].clear(); let w = match self.fi.clone() { Some(w) => w, None => return }; if v.len() < 2 { return; }
        let z = crate::point::maps(b, turn); let last: [usize; 4] = std::array::from_fn(|j| if ply >= j { let q = self.q[ply - j].pc; if q < NOPC { crate::point::Finger::made(q / NP, q % NP) } else { NP } } else { NP });
        let h = w.look(b, turn, &last); let mut sc = std::mem::take(&mut self.sc); sc.clear(); let (mut top, mut sum) = (f32::MIN, 0.0f32);
        for x in v.iter() { let e = if x.0.abs() < 500_000_000 && x.1.promo == EMPTY { let (e, loud) = w.point(b, &z, &h, &x.1); let e = e.clamp(-30.0, 30.0); top = top.max(e); (e, loud) } else { (f32::MIN, true) }; sc.push(e.0); sc.push(e.1 as u8 as f32); }
        let drop = if self.k.fgs > 0.0 && many > 0.0 { (many * self.k.fgs).max(1.0).ln() } else { f32::MAX };
        if drop < f32::MAX || self.k.fgp > 0.0 {
            for e in sc.iter().step_by(2) { if *e > f32::MIN { sum += (*e - top).exp(); } }
            let ls = sum.max(1e-9).ln() + top;
            for (i, x) in v.iter().enumerate() { let e = sc[2 * i]; if e > f32::MIN { let place = ((ls - e - 1.29) * (1.0 / 1.06)).max(0.0); if self.k.fgp > 0.0 { self.lp[ply].push((mv_code(&x.1), place)); } if place >= drop && e < top && sc[2 * i + 1] == 0.0 && gives(b, cs, &x.1) == Some(false) { sc[2 * i + 1] = -1.0; } } }
        }
        for (i, x) in v.iter_mut().enumerate() { let e = sc[2 * i]; if e > f32::MIN { x.0 = if sc[2 * i + 1] < 0.0 { -2_000_000_000 } else { x.0 + (self.k.fgw * e) as i32 }; } }
        self.sc = sc;
    }
    /// ln(place) of a move as the finger sees it (None: he was not asked)
    #[inline(always)] fn chance(&self, ply: usize, m: &Mv) -> Option<f32> { if self.k.fgp <= 0.0 { return None; } let c = mv_code(m); self.lp[ply].iter().find(|x| x.0 == c).map(|x| x.1) }
    #[inline(always)] fn ch(&self, r: usize, c: usize) -> i32 { if r == usize::MAX { 0 } else { self.x.ch[r + c].load(Ordering::Relaxed) as i32 } }
    #[inline(always)] fn cont(&mut self, at: usize, t: usize, c: usize, v: i32) { let r = self.rows(at, t); let n = if self.q[at].check { 2 } else { 4 }; for x in &r[..n] { if *x != usize::MAX { add(&self.x.ch[x + c], v, CONT); } } }
    #[inline(always)] fn main(t: usize, m: &Mv) -> usize { (t * NUM_SQUARES + Board::idx(m.fr, m.fc)) * NUM_SQUARES + Board::idx(m.tr, m.tc) }
    /// the moving piece on its new square
    #[inline(always)] fn pc(b: &Board, m: &Mv) -> usize { ((b.sq[Board::idx(m.fr, m.fc) * 2] as usize).clamp(1, 6) - 1) * NUM_SQUARES + Board::idx(m.tr, m.tc) }
    #[inline(always)] fn cx(b: &Board, t: usize, m: &Mv) -> usize { let to = Board::idx(m.tr, m.tc); ((t * 6 + (b.sq[Board::idx(m.fr, m.fc) * 2] as usize).clamp(1, 6) - 1) * 6 + (b.sq[to * 2] as usize).clamp(1, 6) - 1) * NUM_SQUARES + to }
    #[inline(always)] fn quiet(&mut self, b: &Board, t: usize, m: &Mv, v: i32, ply: usize) { let i = Self::main(t, m); add(&self.x.bf[i], v, MAIN); self.cont(ply, t, Self::pc(b, m), v); }
    #[inline(always)] fn less(&self, imp: bool, d: i32, n: i32, delta: i32) -> i32 { let r = self.lr[d.min(255) as usize] * self.lr[n.min(255) as usize] / 1024; r + self.k.r0 as i32 - delta * 1073 / self.rdelta.max(1) + if !imp && r > 936 { self.k.ri as i32 } else { 0 } }
}
/// does this move attack the next player's king, or the king of his partner whom we could then take? (None: only the board after the move can tell)
#[inline(always)] fn gives(b: &Board, cs: &CheckSquares, m: &Mv) -> Option<bool> { if cs.ok && m.promo == EMPTY && !b.moves_two(m) && b.sq[Board::idx(m.tr, m.tc) * 2] != KING { Some(b.gives_check(cs, m)) } else { None } }
/// the king of the second enemy: from which squares a piece of `turn` would attack him
struct Far { ok: bool, e1: usize, e2: usize, pawn: [u64; 4], kn: [u64; 4], orth: [u64; 4], diag: [u64; 4] }
#[inline(never)]
fn far_squares(b: &Board, turn: i8) -> Far {
    let g = geo(); let (me, e1, e2) = (turn as usize & 3, (turn as usize + 1) & 3, (turn as usize + 3) & 3); let mut f = Far { ok: false, e1, e2, pawn: [0; 4], kn: [0; 4], orth: [0; 4], diag: [0; 4] };
    let k = b.king_pos[e2]; if k < 0 || b.eliminated[e1] || b.eliminated[(me + 2) & 3] { return f; }
    let i = &g.info[k as usize].0; f.kn = i[10]; f.pawn = i[12 + me];
    for d in 0..8usize { let free = if d < 4 { &mut f.orth } else { &mut f.diag }; match first_on_ray(g, d, k as usize, &b.all) { None => for w in 0..4 { free[w] |= i[d][w]; }, Some(x) => { let z = &g.info[x].0[d]; for w in 0..4 { free[w] |= i[d][w] & !z[w]; } } } }
    f.ok = true; f
}
impl Far {
    /// does this move attack him?
    #[inline(always)] fn hit(&self, b: &Board, m: &Mv) -> bool { let to = Board::idx(m.tr, m.tc); self.ok && match b.sq[Board::idx(m.fr, m.fc) * 2] { PAWN => bb_hit(&self.pawn, to), KNIGHT => bb_hit(&self.kn, to), BISHOP => bb_hit(&self.diag, to), ROOK => bb_hit(&self.orth, to), QUEEN => bb_hit(&self.orth, to) || bb_hit(&self.diag, to), _ => false } }
    /// can only the king himself take on the square where the move goes (so that my partner moves before the piece is lost)?
    #[inline(never)] fn alone(&self, b: &Board, m: &Mv) -> bool {
        let (g, to, fr) = (geo(), Board::idx(m.tr, m.tc), Board::idx(m.fr, m.fc)); let i = &g.info[to].0; let t = &b.tbb; let (o1, o2) = (&b.occ[self.e1], &b.occ[self.e2]);
        for w in 0..4 { if i[10][w] & t[KNIGHT as usize][w] & (o1[w] | o2[w]) != 0 || i[12 + self.e1][w] & t[PAWN as usize][w] & o1[w] != 0 || i[12 + self.e2][w] & t[PAWN as usize][w] & o2[w] != 0 || i[11][w] & t[KING as usize][w] & o1[w] != 0 { return false; } }
        let mut all = b.all; all[fr >> 6] &= !(1u64 << (fr & 63));
        for d in 0..8usize { if let Some(s) = first_on_ray(g, d, to, &all) { let (p, o) = (b.sq[s * 2], b.sq[s * 2 + 1] as usize); if (o == self.e1 || o == self.e2) && (p == QUEEN || p == if d < 4 { ROOK } else { BISHOP }) { return false; } } }
        true
    }
}
/// my partner's piece stands next to the king of the next enemy and attacks him, but nobody of us guards it: its square, and from which squares I would guard it
struct Landed { pawn: [u64; 4], kn: [u64; 4], orth: [u64; 4], diag: [u64; 4] }
#[inline(never)]
fn landed(b: &Board, turn: i8, nt: i8) -> Option<Landed> {
    let g = geo(); let (me, pa) = (turn as usize & 3, (turn as usize + 2) & 3); let k = b.king_pos[nt as usize]; if k < 0 { return None; } let i = &g.info[k as usize].0;
    for w in 0..4usize { let mut x = i[11][w] & b.occ[pa][w]; while x != 0 {
        let s = w * 64 + x.trailing_zeros() as usize; x &= x - 1; let t = b.sq[s * 2]; let line = (0..4usize).any(|d| bb_hit(&i[d], s));
        if !(t == QUEEN || t == ROOK && line || t == BISHOP && !line || t == PAWN && bb_hit(&i[12 + pa], s)) || b.attacked_by_set(s, 1 << me | 1 << pa) { continue; }
        let j = &g.info[s].0; let mut l = Landed { pawn: j[12 + me], kn: j[10], orth: [0; 4], diag: [0; 4] };
        for d in 0..8usize { let free = if d < 4 { &mut l.orth } else { &mut l.diag }; match first_on_ray(g, d, s, &b.all) { None => for w in 0..4 { free[w] |= j[d][w]; }, Some(y) => { let z = &g.info[y].0[d]; for w in 0..4 { free[w] |= j[d][w] & !z[w]; } } } }
        return Some(l);
    } }
    None
}
impl Landed { #[inline(always)] fn guards(&self, b: &Board, m: &Mv) -> bool { let to = Board::idx(m.tr, m.tc); match b.sq[Board::idx(m.fr, m.fc) * 2] { PAWN => bb_hit(&self.pawn, to), KNIGHT => bb_hit(&self.kn, to), BISHOP => bb_hit(&self.diag, to), ROOK => bb_hit(&self.orth, to), QUEEN => bb_hit(&self.orth, to) || bb_hit(&self.diag, to), _ => false } } }
#[inline(never)]
fn doomed(b: &mut Board, turn: i8, dead: bool) -> Option<Mv> {
    let (y, g, r) = ((turn + 1) & 3, (turn + 2) & 3, (turn + 3) & 3); let k = b.king_pos[g as usize];
    if k < 0 || b.eliminated[y as usize] || !b.attacked_by_set(k as usize, 1 << r) { return None; }
    let mut l = Vec::with_capacity(96); b.legal_moves_into(g, false, &mut l); if l.is_empty() { return if dead { Some(Mv { fr: -1, fc: 0, tr: 0, tc: 0, promo: EMPTY }) } else { None }; } if l.len() > 10 { return None; }
    // every square to which the king could step must be hit by the mating move, or its piece must leave a line to it
    let mut to = [0usize; 10]; let mut n = 0; for m in l.iter() { if Board::idx(m.fr, m.fc) == k as usize { to[n] = Board::idx(m.tr, m.tc); n += 1; } }
    let kk = k as usize; let on = |a: usize, s: usize| { let (x, y) = ((a / 14) as i32 - (s / 14) as i32, (a % 14) as i32 - (s % 14) as i32); x == 0 || y == 0 || x.abs() == y.abs() };
    let (kr, kc) = (k as i32 / 14, k as i32 % 14); let mut h = Vec::with_capacity(96); let safe = !b.is_in_check(y); b.legal_moves_into(y, safe, &mut h);
    for m in h.iter() {
        let fi = Board::idx(m.fr, m.fc); let t = b.sq[fi * 2]; if !(t == QUEEN || t == ROOK || t == BISHOP) && (m.tr - kr).abs().max((m.tc - kc).abs()) > 3 { continue; }
        let ti = Board::idx(m.tr, m.tc); let line = on(fi, kk);
        if m.promo == EMPTY && !line && to[..n].iter().any(|&s| {
            if s == ti || on(fi, s) { return false; }
            if t == PAWN || t == KING { return ((s / 14) as i32 - m.tr).abs().max(((s % 14) as i32 - m.tc).abs()) > 1; }
            let mut d = [0u64; 4]; d[s >> 6] |= 1u64 << (s & 63); d[kk >> 6] |= 1u64 << (kk & 63); !reaches(b, ti, t, fi, &d) }) { continue; }
        let u = b.make(m, y); let mut mate = false; if b.is_in_check(g) { b.legal_moves_into(g, false, &mut l); mate = l.is_empty(); } b.unmake(u); if mate { return Some(*m); }
    }
    None
}
/// after my move m, does the mating move x of the next enemy still mate?
#[inline(never)]
fn still(b: &mut Board, m: &Mv, turn: i8, x: &Mv) -> bool {
    let (y, g) = ((turn + 1) & 3, (turn + 2) & 3);
    if x.fr < 0 { let u = b.make(m, turn); let mut ok = b.is_in_check(g) && !b.is_in_check(y); if ok { let mut l = Vec::with_capacity(96); b.legal_moves_into(g, false, &mut l); ok = l.is_empty(); } b.unmake(u); return ok; }
    let (xf, xt) = (Board::idx(x.fr, x.fc), Board::idx(x.tr, x.tc));
    if Board::idx(m.tr, m.tc) == xf { return false; }
    let (pc, was) = (b.sq[xf * 2], b.sq[xt * 2]); let u = b.make(m, turn);
    let mut ok = b.sq[xf * 2 + 1] == y && b.sq[xf * 2] == pc && (b.sq[xt * 2] == EMPTY || b.sq[xt * 2 + 1] != y);
    if ok && pc == PAWN { ok = (b.sq[xt * 2] == EMPTY) == (was == EMPTY); }
    if ok && pc != KNIGHT { let (dr, dc) = ((x.tr - x.fr).signum(), (x.tc - x.fc).signum()); let (mut r, mut c) = (x.fr + dr, x.fc + dc); while (r, c) != (x.tr, x.tc) { if b.sq[Board::idx(r, c) * 2] != EMPTY { ok = false; break; } r += dr; c += dc; } }
    if ok { let w = b.make(x, y); ok = !b.is_in_check(y) && b.is_in_check(g); if ok { let mut l = Vec::with_capacity(96); b.legal_moves_into(g, false, &mut l); ok = l.is_empty(); } b.unmake(w); }
    b.unmake(u); ok
}
/// the squares next to an enemy king that the own team hits: whoever comes there with a second piece may mate
#[inline(never)]
fn mate_squares(b: &Board, turn: i8) -> [u64; 4] {
    let g = geo(); let mut d = [0u64; 4]; let us = 1u8 << (turn & 3) | 1u8 << ((turn + 2) & 3); let o = (turn & 1) as usize;
    for e in [(turn + 1) & 3, (turn + 3) & 3] { if let Some((r, c)) = b.king_square(e) {
        let ring = &g.info[Board::idx(r, c)].0[11];
        for w in 0..4usize { let mut x = ring[w] & !(b.occ[o][w] | b.occ[o + 2][w]); while x != 0 { let s = w * 64 + x.trailing_zeros() as usize; x &= x - 1; if b.attacked_by_set(s, us) { d[w] |= 1u64 << (s & 63); } } }
    } }
    d
}
/// does the piece t, moved from `gone` to sq, hit one of the squares d there?
#[inline(always)]
fn reaches(b: &Board, sq: usize, t: i8, gone: usize, d: &[u64; 4]) -> bool {
    let g = geo();
    let (lo, hi) = match t { KNIGHT => return bb_any_and(&g.info[sq].0[10], d), BISHOP => (4usize, 8usize), ROOK => (0, 4), QUEEN => (0, 8), _ => return false };
    if !(lo == 4 && bb_any_and(&g.info[sq].0[9], d) || hi == 4 && bb_any_and(&g.info[sq].0[8], d) || hi - lo == 8 && (bb_any_and(&g.info[sq].0[8], d) || bb_any_and(&g.info[sq].0[9], d))) { return false; }
    let mut occ = b.all; occ[gone >> 6] &= !(1u64 << (gone & 63));
    for k in lo..hi { let r = &g.info[sq].0[k]; if !bb_any_and(r, d) { continue; } let mut m = *r; if let Some(q) = first_on_ray(g, k, sq, &occ) { let z = &g.info[q].0[k]; for w in 0..4 { m[w] &= !z[w]; } } if bb_any_and(&m, d) { return true; } }
    false
}
/// the exchange on the new square, in hundredths
#[inline(always)] fn trade(b: &Board, m: &Mv, turn: i8) -> i32 { (see_at(b, m, turn) * 100.0) as i32 }

impl Searcher {
    #[inline(always)] fn key4(&self, b: &Board, turn: i8) -> u64 { b.hash ^ zobrist().turn[turn as usize] ^ self.tt_salt }
    /// his glance, in hundredths of a pawn, the mover's view
    #[inline(always)] fn glance4(&mut self, f: &mut Four, b: &Board, turn: i8, ply: usize) -> i32 {
        f.looks += 1;
        // (any judge will do: without a law it is the net's turn, search units, Red's and Yellow's view)
        let mut v = if self.halo_alone() { self.halo_ply(b, turn, ply) } else { let x = self.eval_at(b, turn, ply) * 80.0; if turn & 1 == 0 { x } else { -x } }.clamp(-20000.0, 20000.0);
        // the law's score has a ceiling (about 10 pawns): above it all moves look the same, and won games never end
        if f.k.fin > 0.0 && v.abs() > f.k.fin { let us = if v > 0.0 { turn as usize & 1 } else { 1 - (turn as usize & 1) }; let x = ((v.abs() - f.k.fin) / 200.0).min(1.0) * 40.0 * crate::eval::finish(b, us); v += if v > 0.0 { x } else { -x }; }
        if let Some(x) = &self.lx { if x.dt.is_some() { let u = x.felt(ply); f.q[ply].un = u; let key = self.key4(b, turn); f.un[(key >> 8) as usize & ((1 << 17) - 1)] = ((key >> 40) as u32) << 8 | ((u + 3.0) * 40.0).clamp(1.0, 255.0) as u32; } }
        v.round() as i32
    }

    /// the moves of the quiet search with their weights. Some(LESS): there are none; Some(score): a king can be taken
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn listq(&mut self, f: &mut Four, b: &mut Board, turn: i8, ply: usize, check: bool, checks: bool, cs: &CheckSquares, hint: Option<Mv>, later: bool, lan: Option<&Landed>, v: &mut Vec<(i32, Mv)>) -> Option<i32> {
        let t = turn as usize;
        let mut l = std::mem::take(&mut f.mv[ply]);
        if check { b.legal_moves_into(turn, false, &mut l); } else if let Some(x) = lan { b.legal_moves_into(turn, true, &mut l); l.retain(|m| b.sq[Board::idx(m.tr, m.tc) * 2] != EMPTY || m.promo == QUEEN || (m.promo == EMPTY && x.guards(b, m))); } else if checks && cs.ok { b.legal_tactical_into(turn, cs, true, true, &mut l); } else { b.legal_captures_into(turn, true, &mut l); }
        if l.is_empty() { f.mv[ply] = l; return Some(LESS); }          // (attacked and no move: mate)
        let rows = f.rows(ply, t);
        for m in l.iter() {
            let taken = b.sq[Board::idx(m.tr, m.tc) * 2];
            if taken == KING { f.mv[ply] = l; return Some(FM - ply as i32 - 1); }
            let w = if hint == Some(*m) { if later { continue; } i32::MAX } else if taken != EMPTY { (1 << 28) + 6 * ORD[taken as usize & 7] + f.x.cp[Four::cx(b, t, m)].load(Ordering::Relaxed) as i32 + if m.promo == QUEEN { 15000 } else { 0 } }
                else if m.promo == QUEEN { (1 << 28) + 14000 } else { f.x.bf[Four::main(t, m)].load(Ordering::Relaxed) as i32 + f.ch(rows[0], Four::pc(b, m)) };
            v.push((w, *m));
        }
        f.mv[ply] = l;
        None
    }

    /// the quiet search: only captures (and checks at its beginning), all moves when a king is attacked
    #[allow(clippy::too_many_arguments)]
    fn calm4(&mut self, f: &mut Four, b: &mut Board, turn: i8, mut alpha: i32, beta: i32, qd: i32, ply: usize) -> i32 {
        let p = ply as i32;
        self.nodes += 1;
        if ply > self.seldepth { self.seldepth = ply; }
        let r = position_result(b, f.half0 + p, self.max_halfmoves);
        if r != ONGOING { return if r == DRAW { 0 } else if (r == RY_WIN) == (team_of(turn) == TEAM_RY) { FM - p } else { p - FM }; }
        let pv = beta - alpha > 1;
        let mut check = self.attacked_now(b, turn, ply);
        let k = f.k;
        if ply >= TOP || qd >= k.qd as i32 || self.out_of_time() { return if check && ply < TOP && qd < k.qd as i32 { 0 } else { self.glance4(f, b, turn, ply) }; }
        let key = self.key4(b, turn);
        let hit = f.tt.look(key, p);
        let (mut hint, mut raw, mut tpv) = (None, LESS, pv);
        if f.cnt { f.st[0] += 1; f.st[1 + qd.clamp(0, 8) as usize] += 1; if check { f.st[10] += 1; } }
        let q0 = self.nodes;
        if let Some(h) = hit { hint = h.mv; if !check { raw = h.eval; } tpv |= h.pv; if !pv && h.bound & (if h.score >= beta { 1 } else { 2 }) != 0 { if f.cnt { f.st[11] += 1; } return h.score; } }
        let mut best; let mut base = -FI;
        let mut dm = None; if k.fkd > 0.0 && qd < k.fkd as i32 { dm = doomed(b, turn, k.fkm > 1.0); if dm.is_some() { check = true; } }
        if check { best = p - FM; }
        else {
            if raw <= LESS { raw = self.glance4(f, b, turn, ply); }
            best = raw;
            if let Some(h) = hit { if h.score.abs() < FW && h.bound & (if h.score > raw { 1 } else { 2 }) != 0 { best = h.score; } }
            if best >= beta { if f.cnt { f.st[12] += 1; } if hit.is_none() { f.tt.keep(key, None, best, raw, 0, 1, p, tpv); } return best; }
            if best > alpha { alpha = best; }
            base = raw + k.qf as i32;
        }
        let checks = !check && qd < k.qchk as i32;
        let nt = next_turn(b, turn);
        let cs = b.check_squares(turn, nt, second_attacker(b, nt, self.qs_threats));
        let t = turn as usize;
        let lan = if !check && !cs.ok && qd < k.fks as i32 { landed(b, turn, nt) } else { None };
        let mut v = std::mem::take(&mut f.od[ply]); v.clear();
        // (the remembered capture alone first, the others are only listed when it is not enough)
        let mut listed = !(k.stg > 0.0 && !check && hint.is_some_and(|m| { let to = Board::idx(m.tr, m.tc) * 2; b.sq[to] != EMPTY && b.sq[to] != KING && b.sq[to + 1] != turn && b.sq[Board::idx(m.fr, m.fc) * 2 + 1] == turn && b.sq[Board::idx(m.fr, m.fc) * 2] != EMPTY }));
        if listed { if let Some(x) = self.listq(f, b, turn, ply, check, checks, &cs, hint, false, lan.as_ref(), &mut v) { f.od[ply] = v; return if x == LESS { best } else { x }; } } else { v.push((i32::MAX, hint.unwrap())); }
        let last = f.q[ply].mv.map_or(999, |m| Board::idx(m.tr, m.tc));
        let (mut bm, mut count, mut evade) = (None, 0, 0); let mut far: Option<Far> = None;
        let mut next = 0;
        while next < v.len() || !listed {
            if next >= v.len() {
                listed = true;
                if let Some(x) = self.listq(f, b, turn, ply, check, checks, &cs, hint, true, lan.as_ref(), &mut v) { if x != LESS { f.od[ply] = v; return x; } break; }
                if next >= v.len() { break; }
            }
            let z = next; next += 1;
            pick(&mut v, z);
            let m = v[z].1;
            if let (Some(x), true) = (&dm, k.fkm > 0.0) { if still(b, &m, turn, x) { best = best.max(p + 2 - FM); continue; } }
            let to = Board::idx(m.tr, m.tc);
            let taken = b.sq[to * 2];
            let g = gives(b, &cs, &m);
            count += 1;
            let c = Four::pc(b, &m);
            let land = !check && qd < k.fkq as i32 && taken != EMPTY && g == Some(false) && m.promo == EMPTY && { if far.is_none() { far = Some(far_squares(b, turn)); } let x = far.as_ref().unwrap(); x.hit(b, &m) && x.alone(b, &m) };
            if best > -FW && !land {
                if !check && g == Some(false) && to != last && m.promo == EMPTY {
                    if count > k.qmax as i32 { continue; }
                    let hope = base + GET[taken as usize & 7];
                    if hope <= alpha { best = best.max(hope); continue; }
                    if base <= alpha && trade(b, &m, turn) < 1 { best = best.max(base); continue; }
                }
                if !(g == Some(true) && !check && qd < k.qsac as i32) && trade(b, &m, turn) < 0 { continue; }
                if taken == EMPTY && m.promo == EMPTY { if k.qh > 0.0 { let rows = f.rows(ply, t); if f.ch(rows[0], c) < 0 && f.ch(rows[1], c) < 0 { continue; } } if check { if evade >= k.qev as i32 { break; } evade += 1; } }
            }
            let u = b.make(&m, turn);
            f.tt.fetch(self.key4(b, nt));
            self.nnue_push(ply, b, &u);
            if let Some(x) = g { self.note_attack(b, nt, ply + 1, x); }
            { let q = &mut f.q[ply + 1]; q.pc = t * NP + c; q.mv = Some(m); q.took = taken != EMPTY || m.promo != EMPTY; }
            let nn = next_turn(b, turn);
            let s = -self.calm4(f, b, nn, -beta, -alpha, qd + 1, ply + 1);
            b.unmake(u);
            if f.cnt { let i = if taken != EMPTY { taken as usize & 7 } else { 0 }; f.st[16 + i] += 1; if s > alpha && !check { f.st[24 + i] += 1; } if check { f.st[13] += 1; } }
            if self.aborted() { f.od[ply] = v; return best.max(-FW); }
            if s > best { best = s; if s > alpha { bm = Some(m); if s >= beta { break; } alpha = s; } }
        }
        if f.cnt && !check { f.st[14] += 1; if best >= beta { f.st[15] += 1; } let n = self.nodes - q0; if n == 0 { f.st[32] += 1; } if best < beta { f.st[33] += n; } }
        f.od[ply] = v;
        f.tt.keep(key, bm, best, if raw > LESS { raw } else { 0 }, 0, if best >= beta { 1 } else { 2 }, p, tpv);
        best
    }

    /// all moves with their weights for the order. later: the remembered move has been looked at already. Some(score): the case is closed (no move, or a king can be taken)
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn list4(&mut self, f: &mut Four, b: &mut Board, turn: i8, ply: usize, check: bool, skipping: bool, alpha: i32, first: Option<Mv>, later: bool, v: &mut Vec<(i32, Mv)>) -> Option<i32> {
        let (p, t) = (ply as i32, turn as usize);
        let mut l = std::mem::take(&mut f.mv[ply]);
        b.legal_moves_into(turn, !check, &mut l);
        if l.is_empty() { f.mv[ply] = l; return Some(if skipping { alpha } else if b.is_in_check(turn) { p - FM } else { 0 }); }
        let rows = f.rows(ply, t);
        let kl = f.q[ply].k;
        let counter = code_mv(f.x.counter[f.q[ply].pc].load(Ordering::Relaxed)); let mut far: Option<Far> = None;
        for m in l.iter() {
            let taken = b.sq[Board::idx(m.tr, m.tc) * 2] as usize & 7;
            let w = if taken == KING as usize { f.mv[ply] = l; return Some(FM - p - 1); } else if first == Some(*m) { if later { continue; } i32::MAX } else if taken != 0 || m.promo == QUEEN {
                let w = 6 * ORD[taken] + if taken != 0 { f.x.cp[Four::cx(b, t, m)].load(Ordering::Relaxed) as i32 } else { 0 } + if m.promo == QUEEN { 14000 } else { 0 };
                if trade(b, m, turn) >= -w / 40 { 1_000_000_000 + w } else if f.k.fk > 0.0 && { if far.is_none() { far = Some(far_squares(b, turn)); } let x = far.as_ref().unwrap(); x.hit(b, m) && x.alone(b, m) } { 950_000_000 + w } else { -1_000_000_000 + w }
            } else if kl[0] == Some(*m) { 900_000_002 } else if kl[1] == Some(*m) { 900_000_001 } else if counter == Some(*m) { 900_000_000 } else {
                let c = Four::pc(b, m);
                2 * f.x.bf[Four::main(t, m)].load(Ordering::Relaxed) as i32 + 2 * f.ch(rows[0], c) + f.ch(rows[1], c) + f.ch(rows[2], c) + f.ch(rows[3], c) - if m.promo != EMPTY { 100_000 } else { 0 }
            };
            v.push((w, *m));
        }
        f.mv[ply] = l;
        None
    }

    /// HALO 7: he trusts what he finds, but he does not forget what he felt: value = (1 - x) what he finds + x his first glance, x = bl / depth^blp.
    /// The best leaf brings its own mistake along; the glances on the way there have other mistakes, so the mix knows more than the leaf alone (measured in bits, 24 Dec).
    /// The window is folded in the same way, so that alpha-beta stays exact. What he remembers (tt) is what he found, without the mix
    #[allow(clippy::too_many_arguments)]
    fn deep4(&mut self, f: &mut Four, b: &mut Board, turn: i8, depth: i32, alpha: i32, beta: i32, ply: usize, cut: bool) -> i32 {
        if f.k.bl <= 0.0 || depth <= 0 || ply == 0 || ply >= TOP { return self.deep4x(f, b, turn, depth, alpha, beta, ply, cut); }
        let lam = (f.k.bl * (depth as f32).powf(-f.k.blp)).min(0.9);
        let w = 1024 - (lam * 1024.0) as i32;
        if w >= 1024 || self.attacked_now(b, turn, ply) || position_result(b, f.half0 + ply as i32, self.max_halfmoves) != ONGOING { return self.deep4x(f, b, turn, depth, alpha, beta, ply, cut); }
        let key = self.key4(b, turn);
        let hit = f.tt.look(key, ply as i32);
        let mut g = hit.map_or(LESS, |h| h.eval);
        if g <= LESS { g = self.glance4(f, b, turn, ply); }
        if f.k.blt > 0.0 { if let Some(h) = hit { if h.score.abs() < FW && h.depth > 0 && h.depth < depth && h.bound & (if h.score > g { 1 } else { 2 }) != 0 { g += ((h.score - g) as f32 * f.k.blt) as i32; } } }
        // folded(x) = g + floor((x - g) w / 1024): the smallest x whose folded value reaches v
        let reach = |v: i32| -> i32 { if v.abs() >= FW { v } else { let d = (v - g) * 1024; (g + d.div_euclid(w) + (d.rem_euclid(w) != 0) as i32).clamp(-FW + 1, FW) } };
        let (lo, hi) = (reach(alpha + 1) - 1, reach(beta));
        let x = self.deep4x(f, b, turn, depth, lo.min(hi - 1), hi, ply, cut);
        if x.abs() >= FW || self.aborted() { return x; }
        g + ((x - g) * w).div_euclid(1024)
    }
    #[allow(clippy::too_many_arguments)]
    fn deep4x(&mut self, f: &mut Four, b: &mut Board, turn: i8, mut depth: i32, mut alpha: i32, mut beta: i32, ply: usize, cut: bool) -> i32 {
        let pv = beta - alpha > 1;
        if depth <= 0 { return self.calm4(f, b, turn, alpha, beta, 0, ply); }
        let root = ply == 0;
        let p = ply as i32;
        let skip = f.q[ply].skip;
        if ply > self.seldepth { self.seldepth = ply; }
        let r = position_result(b, f.half0 + p, self.max_halfmoves);
        if r != ONGOING { self.nodes += 1; return if r == DRAW { 0 } else if (r == RY_WIN) == (team_of(turn) == TEAM_RY) { FM - p } else { p - FM }; }
        let mut check = self.attacked_now(b, turn, ply); let mut dm = None;
        if f.k.fkd > 0.0 { dm = doomed(b, turn, f.k.fkm > 1.0); if dm.is_some() { check = true; } }
        let check = check; if root || f.k.fkm <= 0.0 { dm = None; }
        if !root {
            if ply >= TOP || self.out_of_time() { self.nodes += 1; return if check { 0 } else { self.glance4(f, b, turn, ply) }; }
            alpha = alpha.max(p - FM); beta = beta.min(FM - p - 1);
            if alpha >= beta { return alpha; }
        }
        let k = f.k;
        let t = turn as usize;
        let a0 = alpha;
        f.q[ply].count = 0; f.q[ply].check = check; f.q[ply].stat = 0;
        f.q[ply + 1].skip = None; f.q[ply + 2].k = [None; 2]; f.q[ply + 2].cuts = 0;
        let (last, took) = (f.q[ply].mv, f.q[ply].took);
        let up = if ply > 0 { f.q[ply - 1] } else { Q0 };          // (the board before: whose move led here)
        let before = if ply > 0 && f.q[ply].pc < NOPC { Some((f.q[ply].pc / NP, f.q[ply].pc % NP)) } else { None };       // (who made it, and with what)
        let key = self.key4(b, turn);
        let hit = if skip.is_some() { None } else { f.tt.look(key, p) };
        let first = if root { f.rb0 } else { hit.and_then(|h| h.mv) };
        let mut tpv = if skip.is_some() { f.q[ply].pv } else { pv || hit.is_some_and(|h| h.pv) };
        let takes = |b: &Board, m: &Mv| b.sq[Board::idx(m.tr, m.tc) * 2] != EMPTY;
        let tcap = first.is_some_and(|m| takes(b, &m));
        if !pv { if let Some(h) = hit {
            if h.depth > depth - (h.bound == 3 || k.tx == 0.0) as i32 && h.bound & (if h.score >= beta { 1 } else { 2 }) != 0 {
                if let Some(m) = first { if !tcap && m.promo == EMPTY && b.sq[Board::idx(m.fr, m.fc) * 2] != EMPTY && b.sq[Board::idx(m.fr, m.fc) * 2 + 1] == turn {
                    let w = bonus(depth);
                    if h.score >= beta { f.quiet(b, t, &m, w, ply); if !took && up.count <= 2 { if let Some((o, c)) = before { f.cont(ply - 1, o, c, -bonus(depth + 1)); } } } else { f.quiet(b, t, &m, -w, ply); }
                } }
                return h.score;
            }
            // a look that was a little too shallow, but the case is clear
            if k.ttl > 0.0 && h.depth > 0 && h.depth + k.ttl as i32 >= depth && h.score.abs() < FW && alpha.abs() < FW {
                let m = k.ttm as i32 * (depth - h.depth).max(1);
                if h.bound & 1 != 0 && h.score - m >= beta || h.bound & 2 != 0 && h.score + m <= alpha { return h.score; }
            }
        } }
        self.nodes += 1;
        if f.cnt { f.st[40 + depth.clamp(1, 12) as usize] += 1; }
        // ---- his glance
        let (mut raw, mut se, mut ev) = (LESS, LESS, LESS);
        if !check {
            if skip.is_some() { se = f.q[ply].eval; ev = se; }
            else {
                if let Some(h) = hit { raw = h.eval; }
                if raw <= LESS { raw = self.glance4(f, b, turn, ply); if hit.is_none() { f.tt.keep(key, None, 0, raw, 0, 0, p, tpv); } }
                se = raw; ev = se;
                if let Some(h) = hit { if h.score.abs() < FW && h.bound & (if h.score > se { 1 } else { 2 }) != 0 { ev = h.score; } }
            }
        }
        f.q[ply].eval = se; f.q[ply].pv = tpv;
        // ---- his doubt: ln(how far he may be wrong / how far he is wrong usually)
        let feels = k.db != 0.0 || k.dm != 0.0 || k.dr != 0.0 || k.dn != 0.0 || k.dlo != 0.0 || k.dhi != 0.0;
        let mut un = 0.0f32;
        if feels && !check {
            if skip.is_some() { un = f.q[ply].un; }
            else { let x = f.un[(key >> 8) as usize & ((1 << 17) - 1)]; if x >> 8 == (key >> 40) as u32 & 0xFF_FFFF { un = (x & 255) as f32 / 40.0 - 3.0; } }
        }
        f.q[ply].un = un;
        let wide = if k.db != 0.0 { (k.db * un).clamp(-1.5, 1.5).exp() } else { 1.0 };
        let mut shift = 0;
        if feels && !root && !check && skip.is_none() {
            if k.dlo > 0.0 && un < -k.dlo && depth >= k.dld as i32 { shift = -1; }
            else if k.dhi > 0.0 && un > k.dhi && f.q[ply].more < k.dhm as i32 && p < f.rdepth * 2 { shift = 1; }
            depth += shift;
        }
        let more = f.q[ply].more + (shift > 0) as i32;
        let imp = if check { false } else { let g = |back: usize| if ply >= back { f.q[ply - back].eval } else { LESS }; let (e2, e4) = (g(2), g(4)); if e2 > LESS { se > e2 } else if e4 > LESS { se > e4 } else { true } };
        if !check && skip.is_none() && k.ev > 0.0 && !took && up.eval > LESS { if let (Some(m), Some((o, _))) = (last, before) { let v = (-(k.ev as i32) * (up.eval + se)).clamp(-2000, 2000); add(&f.x.bf[Four::main(o, &m)], v, MAIN); } }
        let officers = { let (o, y) = (&b.occ[t], &b.tbb); (0..4).any(|w| o[w] & (y[KNIGHT as usize][w] | y[BISHOP as usize][w] | y[ROOK as usize][w] | y[QUEEN as usize][w]) != 0) };
        let nt = next_turn(b, turn);
        if !check && !pv {
            // hopeless: only the quiet search
            if k.raz > 0.0 && depth <= 7 && ev < alpha - (k.raz0 + k.raz * (depth * depth) as f32) as i32 { let v = self.calm4(f, b, turn, alpha - 1, alpha, 0, ply); if v < alpha { return v; } if self.aborted() { return 0; } }
            // clearly ahead: he stops looking here
            if !tpv && skip.is_none() && depth < k.rfpd as i32 && ev >= beta && ev < FW && beta > -FW && ev - (wide * k.rfp * (depth as f32 - if imp { k.rfpi } else { 0.0 })) as i32 - if k.rfps > 0.0 { up.stat / 694 } else { 0 } >= beta { return beta + ((ev - beta) as f32 * k.rfpr) as i32; }
            // the pass: even if the next player moves right away, it is enough
            if skip.is_none() && last.is_some() && (if k.on > 0.0 { depth >= 3 && se >= beta - 40 } else { up.stat < 14695 && ev >= beta && ev >= se && se >= beta - (k.nmd * depth as f32 - k.nm) as i32 }) && officers && beta > -FW && (p >= f.nmin || turn & 1 != f.nside & 1) {
                let r = if k.on > 0.0 { (3 + depth / 4 - if k.dn != 0.0 { (k.dn * un).round() as i32 } else { 0 }).max(2) } else { ((ev - beta) as f32 / k.nme).min(5.0) as i32 + depth / k.nmq as i32 + k.nmb as i32 };
                self.nnue_pass(ply, b);
                { let q = &mut f.q[ply + 1]; q.pc = NOPC; q.mv = None; q.took = false; q.skip = None; q.more = more; }
                let s = -self.deep4(f, b, nt, depth - r, -beta, -beta + 1, ply + 1, !cut);
                if self.aborted() { return 0; }
                if s >= beta {
                    let s = if s >= FW { beta } else { s };
                    if f.nmin > 0 || (beta.abs() < FW && depth < 14) { return s; }
                    f.nmin = p + 3 * (depth - r) / 4; f.nside = turn;
                    let v = self.deep4x(f, b, turn, depth - r, beta - 1, beta, ply, false);
                    f.nmin = 0;
                    if self.aborted() { return 0; }
                    if v >= beta { return s; }
                }
            }
            // a capture that wins so much that a short look is enough
            let pb = beta + k.pc as i32 - if imp { k.pci as i32 } else { 0 };
            if k.pc > 0.0 && skip.is_none() && depth > 4 && beta.abs() < FW && !hit.is_some_and(|h| h.depth >= depth - 3 && h.bound > 0 && h.score < pb) {
                let mut l = std::mem::take(&mut f.mv[ply]); b.legal_captures_into(turn, true, &mut l);
                let mut v = std::mem::take(&mut f.od[ply]); v.clear();
                for m in l.iter() { if trade(b, m, turn) >= pb - se { v.push((if first == Some(*m) { i32::MAX } else { 6 * ORD[b.sq[Board::idx(m.tr, m.tc) * 2] as usize & 7] + f.x.cp[Four::cx(b, t, m)].load(Ordering::Relaxed) as i32 }, *m)); } }
                f.mv[ply] = l;
                let cs = b.check_squares(turn, nt, second_attacker(b, nt, self.qs_threats));
                for z in 0..v.len() {
                    pick(&mut v, z);
                    let m = v[z].1;
                    let g = gives(b, &cs, &m);
                    let c = Four::pc(b, &m);
                    let u = b.make(&m, turn);
                    let nn = next_turn(b, turn);
                    f.tt.fetch(self.key4(b, nn));
                    self.nnue_push(ply, b, &u);
                    if let Some(x) = g { self.note_attack(b, nn, ply + 1, x); }
                    { let q = &mut f.q[ply + 1]; q.pc = t * NP + c; q.mv = Some(m); q.took = true; q.skip = None; }
                    let mut s = -self.calm4(f, b, nn, -pb, -pb + 1, 0, ply + 1);
                    if s >= pb && !self.aborted() { s = -self.deep4(f, b, nn, depth - 4, -pb, -pb + 1, ply + 1, !cut); }
                    b.unmake(u);
                    if self.aborted() { f.od[ply] = v; return 0; }
                    if s >= pb { f.od[ply] = v; f.tt.keep(key, Some(m), s, raw, depth - 3, 1, p, tpv); return s; }
                }
                f.od[ply] = v;
            }
        }
        // nothing remembered: less deep (the next time he comes here he knows where to begin)
        if first.is_none() && skip.is_none() { if k.oi > 0.0 { if depth >= 4 && !root { depth -= 1; } } else if pv && !root { depth -= k.iir as i32; if depth <= 0 { return self.calm4(f, b, turn, alpha, beta, 0, ply); } } else if cut && depth >= 8 { depth -= 1; } }
        // ---- the moves
        let cs = b.check_squares(turn, nt, second_attacker(b, nt, self.qs_threats));
        let rows = f.rows(ply, t);
        let kl = f.q[ply].k;
        let mut v = std::mem::take(&mut f.od[ply]); v.clear();
        // the remembered move alone first: often it is enough, and he need not list the others
        let mut listed = !(k.stg > 0.0 && !root && !check && skip.is_none() && f.spy == 0 && k.gl == 0.0 && k.mid0 == 1.0 && k.mid1 == 1.0 && first.is_some_and(|m| b.sq[Board::idx(m.fr, m.fc) * 2] != EMPTY && b.sq[Board::idx(m.fr, m.fc) * 2 + 1] == turn && (b.sq[Board::idx(m.tr, m.tc) * 2] == EMPTY || b.sq[Board::idx(m.tr, m.tc) * 2 + 1] != turn)));
        if listed { if let Some(x) = self.list4(f, b, turn, ply, check, skip.is_some(), alpha, first, false, &mut v) { f.od[ply] = v; return x; } } else { v.push((i32::MAX, first.unwrap())); }
        // (the finger is asked when the first quiet move that nobody remembers comes up)
        let mut ask = k.fg > 0.0 && depth >= k.fg as i32 && !check && f.fi.is_some(); f.lp[ply].clear();
        // ---- he looks before he leaps: one glance at the board after every quiet move
        if k.gl > 0.0 && depth >= k.gl as i32 && !check && skip.is_none() && v.len() > 1 {
            let mut asked = 0;
            for x in v.iter_mut() {
                let m = x.1;
                if x.0 == i32::MAX || m.promo != EMPTY || takes(b, &m) { continue; }
                let g = gives(b, &cs, &m);
                let u = b.make(&m, turn);
                let nn = next_turn(b, turn);
                let to = self.key4(b, nn);
                let mut e = 0;
                if g != Some(true) { if let Some(h) = f.tt.look(to, p + 1) { e = h.eval; } }
                if e == 0 {
                    self.nnue_push(ply, b, &u);
                    if let Some(y) = g { self.note_attack(b, nn, ply + 1, y); }
                    e = self.glance4(f, b, nn, ply + 1);
                    asked += 1;
                    if g == Some(false) { f.tt.keep(to, None, 0, e, 0, 0, p + 1, false); }
                }
                b.unmake(u);
                x.0 = if k.glf > 0.0 && depth <= k.gld as i32 && g == Some(false) && -e + (k.glf * depth as f32) as i32 <= alpha { -2_000_000_000 } else { x.0.min(60_000) + (k.glw * (-e).clamp(-3000, 3000) as f32) as i32 };
            }
            f.leaps += asked as u64;
            f.debt += asked as f32 * k.glc; if f.debt >= 1.0 { self.nodes += f.debt as u64; f.debt -= f.debt.floor(); }
        }
        if f.spy > 0 && !root && skip.is_none() && depth >= 2 && (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as u32 % f.spy == 0 {
            let mut w = v.clone(); w.sort_by_key(|x| std::cmp::Reverse(x.0)); w.truncate(255);
            let last: [u16; 4] = std::array::from_fn(|i| if ply >= i { f.q[ply - i].pc as u16 } else { NOPC as u16 });
            let g = &mut f.log; g.extend(b.sq.iter().map(|x| *x as u8)); g.extend([turn as u8, depth.clamp(0, 255) as u8, pv as u8 | (cut as u8) << 1 | (check as u8) << 2, w.len() as u8]);
            for x in last { g.extend(x.to_le_bytes()); } for x in [se, alpha, beta] { g.extend((x.clamp(-32500, 32500) as i16).to_le_bytes()); } for (x, m) in &w { g.extend(mv_code(m).to_le_bytes()); g.extend(x.to_le_bytes()); }
        }
        // (a loud move that loses nothing stands at 1,000,000,000 and more, one that is remembered at the very top)
        let middle = if k.mid0 != 1.0 || k.mid1 != 1.0 { if tcap || v.iter().any(|x| x.0 > 950_000_000 && x.0 != i32::MAX) { k.mid1 } else { k.mid0 } } else { 1.0 };
        let low = pv && first.is_some() && hit.is_some_and(|h| h.bound & 2 != 0 && h.depth >= depth);
        let (mut best, mut bm, mut count, mut singq, mut quiets): (i32, Option<Mv>, i32, bool, bool) = (-FI, None, 0, false, true);
        let mut qs = std::mem::take(&mut f.qs[ply]); qs.clear();
        let mut cl = std::mem::take(&mut f.cs[ply]); cl.clear();
        let (dbl, chks) = (f.q[ply].dbl, f.q[ply].chks);
        macro_rules! leave { ($x:expr) => {{ f.od[ply] = v; f.qs[ply] = qs; f.cs[ply] = cl; return $x; }} }
        let (mut all, mut next, mut thin) = (if listed { v.len() } else { 99 }, 0, false);
        let share = f.heads && k.smp > 0.0 && depth >= k.smp as i32 && skip.is_none();
        let near = k.ring > 0.0 && depth >= k.ring as i32 && !check; let mut air: Option<[u64; 4]> = None; let mut far: Option<Far> = None;          // (mate in the air)
        let (mut aside, mut late, mut put): (Vec<(i32, Mv)>, bool, usize) = (Vec::new(), false, 0);       // (moves put aside, with their place in the order)
        while next < v.len() || !listed || !aside.is_empty() {
            if next >= v.len() && listed { late = true; v.clear(); next = 0; v.append(&mut aside); }
            if next >= v.len() {
                listed = true;
                if let Some(x) = self.list4(f, b, turn, ply, check, false, alpha, first, true, &mut v) { leave!(x); }
                all = v.len(); if next >= v.len() { break; }
            }
            let z = next; next += 1;
            if !late { pick(&mut v, z); }
            if ask && !late && v[z].0.abs() < 500_000_000 {
                ask = false; let many = if root { 0.0 } else if pv { k.olmpp + (depth * depth) as f32 } else { k.olmp + (depth * depth) as f32 / k.olmpd };
                f.finger(b, turn, ply, &cs, many, &mut v[z..]); pick(&mut v, z);
            }
            let m = v[z].1;
            if skip == Some(m) { continue; }
            let taken = b.sq[Board::idx(m.tr, m.tc) * 2] as usize & 7;
            if let Some(x) = &dm { if still(b, &m, turn, x) { best = best.max(p + 2 - FM); continue; } }
            let loud = taken != 0 || m.promo == QUEEN;
            let g = gives(b, &cs, &m);
            let mut threat = k.lthr > 0.0 && !loud && g == Some(false) && attacks_bigger_from(b, Board::idx(m.tr, m.tc), turn, b.sq[Board::idx(m.fr, m.fc) * 2], Board::idx(m.fr, m.fc));
            if near && !threat && !loud && count > 0 && g == Some(false) { let (fi, ti) = (Board::idx(m.fr, m.fc), Board::idx(m.tr, m.tc)); if air.is_none() { air = Some(mate_squares(b, turn)); } threat = reaches(b, ti, b.sq[fi * 2], fi, air.as_ref().unwrap()); }
            let mut land = false; if k.fk > 0.0 && !threat && g == Some(false) && m.promo == EMPTY { if far.is_none() { far = Some(far_squares(b, turn)); } let x = far.as_ref().unwrap(); if x.hit(b, &m) { threat = !loud; land = (loud || k.fkx > 0.0) && x.alone(b, &m); } }
            if !quiets && !loud && z > 0 && g == Some(false) && !threat { continue; }
            if v[z].0 == -2_000_000_000 && count > 0 && best > -FW { if !share && listed { v.truncate(z); next = z; } continue; }
            count += 1; f.q[ply].count = count;
            let place = if late { v[z].0 } else { count }; f.q[ply].count = place;          // (its place in the order, also when it was put aside)
            let c = Four::pc(b, &m);
            let mut nd = depth - 1;
            let delta = beta - alpha;
            let mut less = f.less(imp, depth, place, delta);
            let plainq = !loud && g == Some(false) && !threat;
            if late { } else if k.op > 0.0 {
                // as in HALO 5: only the best few quiet moves are looked at, at every depth
                if !root && !check && count > 1 && best > -FW {
                    if plainq {
                        let many = if k.dm != 0.0 { (k.dm * un).clamp(-1.0, 1.0).exp() } else { 1.0 } * middle * if pv { k.olmpp + (depth * depth) as f32 } else { k.olmp + (depth * depth) as f32 / k.olmpd };
                        if (qs.len() + put) as f32 >= many {
                            count -= 1; f.q[ply].count = count;
                            // from here on no plain quiet move will be looked at: take them all out at once (he used to sort and test them one by one)
                            if !thin { thin = true; let mut w = next; for q in next..v.len() { let x = v[q]; let to = Board::idx(x.1.tr, x.1.tc); let fr = Board::idx(x.1.fr, x.1.fc); let plain = b.sq[to * 2] == EMPTY && x.1.promo != QUEEN && gives(b, &cs, &x.1) == Some(false) && !(k.lthr > 0.0 && attacks_bigger_from(b, to, turn, b.sq[fr * 2], fr)) && !(k.fk > 0.0 && far.as_ref().is_some_and(|y| y.hit(b, &x.1))) && !(near && { if air.is_none() { air = Some(mate_squares(b, turn)); } reaches(b, to, b.sq[fr * 2], fr, air.as_ref().unwrap()) }); if !plain { v[w] = x; w += 1; } } v.truncate(w); }
                            continue;
                        }
                        if depth <= 2 && se + (wide * k.ofut * depth as f32) as i32 <= alpha { continue; }
                    } else if taken != 0 && !pv && !land && g == Some(false) && m.promo == EMPTY && count > 2 && depth <= 9 && se + GET[taken] + (wide * k.ocap * (0.25 + 0.75 * depth as f32)) as i32 <= alpha { continue; }
                }
            } else if !root && officers && best > -FW {
                let many = (k.lmp + (depth * depth) as f32) * if imp { 1.0 } else { k.lmpw };
                if count as f32 >= many { quiets = false; }
                let ld = (nd - less / 1024).max(0);
                if loud || g != Some(false) {
                    if g == Some(false) && !pv && ld < 7 && !check && m.promo == EMPTY && se + (k.cap0 + k.cap * ld as f32) as i32 + GET[taken] + f.x.cp[Four::cx(b, t, &m)].load(Ordering::Relaxed) as i32 / 16 < alpha { continue; }
                    if trade(b, &m, turn) < -(k.csee * depth as f32) as i32 { continue; }
                } else if !threat {
                    let h = f.ch(rows[0], c) + f.ch(rows[1], c) + f.ch(rows[2], c);
                    if ld < 5 && h < -(k.hp as i32) * (depth - 1) { continue; }
                    if !check && ld < 13 && se + (k.fut0 + k.fut * ld as f32) as i32 + (h + 2 * f.x.bf[Four::main(t, &m)].load(Ordering::Relaxed) as i32) / k.fh as i32 <= alpha { continue; }
                    if trade(b, &m, turn) < -((k.qs2 * ld as f32 + k.qs1) * ld as f32) as i32 { continue; }
                }
            }
            let mine = if share { key ^ (mv_code(&m) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1 } else { 0 };
            if share && !late && count > 1 && f.tt.taken(mine) { aside.push((count, m)); if !loud { put += 1; } continue; }
            // ---- deeper: the only good move, some checks
            let mut ext = 0;
            if !root && p < f.rdepth * 2 {
                if first == Some(m) && skip.is_none() && k.se > 0.0 && depth >= k.se as i32 + 2 * (pv && hit.is_some_and(|h| h.pv)) as i32 && hit.is_some_and(|h| h.score.abs() < FW && h.bound & 1 != 0 && h.depth >= depth - 3) {
                    let h = hit.unwrap();
                    let sb = h.score - (k.sem * if tpv && !pv { 1.33 } else { 1.0 } * depth as f32) as i32;
                    let keep = f.q[ply];
                    f.q[ply].skip = Some(m);
                    let s = self.deep4x(f, b, turn, (depth - 1) / 2, sb - 1, sb, ply, cut);
                    let kk = f.q[ply].k; f.q[ply] = keep; f.q[ply].k = kk;
                    if self.aborted() { leave!(0); }
                    if s < sb { ext = 1; singq = !tcap; if !pv && s < sb - k.sed as i32 && dbl <= 9 { ext = 2; } }
                    else if sb >= beta { leave!(sb); }
                    else if h.score >= beta { ext = -2; }
                    else if h.score <= alpha && h.score <= s { ext = -1; }
                } else if g == Some(true) && depth > k.chk as i32 && count <= k.chkn as i32 && chks < k.chkm as i32 { ext = 1; }
                else if k.one > 0.0 && all == 1 { ext = 1; }
                else if land && k.fkx > 0.0 && depth >= k.fkx as i32 && chks < k.chkm as i32 { ext = 1; }
                else if pv && first == Some(m) && kl[0] == Some(m) && f.ch(rows[0], c) >= 5177 { ext = 1; }
            }
            nd += ext;
            if share { f.tt.begin(mine); }
            let spent = self.nodes;
            let u = b.make(&m, turn);
            let nn = next_turn(b, turn);
            f.tt.fetch(self.key4(b, nn));
            self.nnue_push(ply, b, &u);
            if let Some(x) = g { self.note_attack(b, nn, ply + 1, x); }
            { let q = &mut f.q[ply + 1]; q.pc = t * NP + c; q.mv = Some(m); q.took = loud; q.skip = None; q.dbl = dbl + (ext == 2) as i32; q.more = more; q.chks = chks + (ext == 1 && (g == Some(true) || land)) as i32; }
            let mut s = -FI;
            if k.or > 0.0 {
                let mut red = 0;
                if plainq && !check && depth >= 2 && count > 1 { let lnp = match f.chance(ply, &m) { Some(x) => (1.0 - k.fgp) * (place as f32).ln() + k.fgp * x, None => (place as f32).ln() }; let r = ((depth as f32).ln() * lnp / k.odiv + k.ooff) * if k.dr != 0.0 { (-k.dr * un).clamp(-1.0, 1.0).exp() } else { 1.0 }; red = if r < 0.25 { 0 } else { (r as i32).clamp(1, (depth - 2).max(1)) }; }
                else if taken != 0 && !land && !check && depth >= 3 && count > 2 && !root && g == Some(false) && m.promo == EMPTY && ext == 0 && (v[z].0 < 0 || place > 12) { red = 1; }
                if !pv || count > 1 {
                    s = -self.deep4(f, b, nn, nd - red, -alpha - 1, -alpha, ply + 1, true);
                    if red > 0 && s > alpha && !self.aborted() { s = -self.deep4(f, b, nn, nd, -alpha - 1, -alpha, ply + 1, !cut); }
                }
            } else if depth >= 2 && count > 1 + (pv && ply <= 1) as i32 && (!tpv || !loud || (cut && up.count > 1)) {
                if tpv && !low { less -= k.pv as i32; }
                if up.count > 7 { less -= 1024; }
                if cut { less += k.cut as i32; }
                if tcap { less += 1024; }
                if pv { less -= 1024 + 11264 / (3 + depth); }
                if singq { less -= 1024; }
                if g == Some(true) { less -= k.lchk as i32; }
                if k.lcap > 0.0 && taken != 0 && v[z].0 > 0 { less -= k.lcap as i32; }
                if check { less -= k.lurg as i32; }
                if threat { less -= k.lthr as i32; }
                if f.q[ply + 1].cuts > 3 && !pv { less += 1024; }
                let stat = 2 * f.x.bf[Four::main(t, &m)].load(Ordering::Relaxed) as i32 + f.ch(rows[0], c) + f.ch(rows[1], c) + f.ch(rows[2], c) - k.rh0 as i32;
                f.q[ply].stat = stat;
                less -= (stat as f32 * 1024.0 / k.rh) as i32;
                let d = (nd - less.div_euclid(1024)).clamp(1, (nd + 1).max(1));
                s = -self.deep4(f, b, nn, d, -alpha - 1, -alpha, ply + 1, true);
                if s > alpha && d < nd && !self.aborted() {
                    let more = (s > alpha + 24 + 4 * (nd - d)) as i32;
                    s = -self.deep4(f, b, nn, nd + more, -alpha - 1, -alpha, ply + 1, !cut);
                    let w = if s > alpha { bonus(nd) } else { -bonus(nd) };
                    f.cont(ply, t, c, if loud { w / 6 } else { w });
                }
            } else if !pv || count > 1 { s = -self.deep4(f, b, nn, nd, -alpha - 1, -alpha, ply + 1, !cut); }
            if pv && !self.aborted() && (count == 1 || (s > alpha && (root || s < beta))) { s = -self.deep4(f, b, nn, nd, -beta, -alpha, ply + 1, false); }
            b.unmake(u);
            if share { f.tt.done(mine); }
            if root && k.tm > 0.0 { let (c, d) = (mv_code(&m), self.nodes - spent); if let Some(x) = f.rn.iter_mut().find(|x| x.0 == c) { x.1 += d; } else { f.rn.push((c, d)); } if count > 1 && s > alpha { f.rchg += 1; } }
            if self.aborted() { leave!(if best > -FI { best } else { 0 }); }
            if s > best { best = s; if s > alpha {
                bm = Some(m);
                if root { f.rb = Some((m, s)); }
                if s >= beta { f.q[ply].cuts += 1; break; }
                alpha = s;
                if depth > 1 && depth < 6 && beta < FW && alpha > -FW { depth -= 1; }
            } }
            if bm != Some(m) { if loud { if cl.len() < 32 { cl.push(m); } } else if qs.len() < 64 { qs.push(m); } }
        }
        if count == 0 { leave!(if skip.is_some() { alpha } else if best > -FI { best } else { a0 }); }
        if best <= -FI { best = a0; }
        // ---- what he learns from it
        if let Some(x) = bm {
            let b1 = bonus(depth + 1);
            if !takes(b, &x) && x.promo != QUEEN {
                let b2 = if best > beta + 50 { b1 } else { bonus(depth) };
                f.quiet(b, t, &x, b2, ply);
                for m in qs.iter() { f.quiet(b, t, m, -b2, ply); }
                if f.dig > 0 && best >= beta && best < FW && depth >= 2 && !qs.is_empty() && !check && skip.is_none() && !root {
                    if f.dleft > 0 { f.dleft -= 1; } else {
                        f.dleft = (key as u32).wrapping_mul(2654435769) % (2 * f.dig); let n = qs.len().min(60) as u8;
                        let last: [u16; 4] = std::array::from_fn(|j| if ply >= j { let q = f.q[ply - j].pc; if q < NOPC { crate::point::Finger::made(q / NP, q % NP) as u16 } else { NP as u16 } } else { NP as u16 });
                        let g = &mut f.dl; g.extend(b.sq.iter().map(|x| *x as u8)); g.extend([turn as u8, depth.clamp(0, 255) as u8, n + 1, 0]); for x in last { g.extend(x.to_le_bytes()); }
                        g.extend(mv_code(&x).to_le_bytes()); for m in qs.iter().take(n as usize) { g.extend(mv_code(m).to_le_bytes()); }
                    }
                }
                let q = &mut f.q[ply].k; if q[0] != Some(x) { q[1] = q[0]; q[0] = Some(x); }
                let o = f.q[ply].pc; f.x.counter[o].store(mv_code(&x), Ordering::Relaxed);
            } else if takes(b, &x) { let i = Four::cx(b, t, &x); add(&f.x.cp[i], b1, CAPT); }
            for m in cl.iter() { if takes(b, m) { let i = Four::cx(b, t, m); add(&f.x.cp[i], -b1, CAPT); } }
            if !took && (up.count == 1 || (last.is_some() && last == up.k[0])) { if let Some((o, c)) = before { f.cont(ply - 1, o, c, -b1); } }
        } else if (depth >= 3 || pv) && !took { if let Some((o, c)) = before { let more = (pv || cut) as i32; f.cont(ply - 1, o, c, bonus(depth) * (1 + more)); } }
        if best <= a0 && ply > 0 { tpv = tpv || (up.pv && depth > 3); f.q[ply].pv = tpv; }
        if f.tree > 0 && skip.is_none() && !check && depth - shift >= 2 && !self.aborted() {
            f.tleft = f.tleft.saturating_sub(1);
            if f.tleft == 0 {
                f.tseed ^= f.tseed << 13; f.tseed ^= f.tseed >> 17; f.tseed ^= f.tseed << 5; f.tleft = 1 + f.tseed % (2 * f.tree);
                if let Some(x) = self.lx.as_ref().and_then(|l| l.felt_all(ply, b.hash, turn)) { for q in &x[..12] { f.tl.extend_from_slice(&q.0); } f.tl.extend_from_slice(&x[12].0[..4]); f.tl.extend([(best as f32 / 100.0).clamp(-40.0, 40.0), if best >= beta { 1.0 } else if pv && bm.is_some() { 3.0 } else { 2.0 }, (depth - shift) as f32, turn as f32 + if bm.is_some_and(|m| takes(b, &m) || m.promo != EMPTY) { 10.0 } else { 0.0 }]); }
            }
        }
        if skip.is_none() { f.tt.keep(key, bm, best, if raw > LESS { raw } else { 0 }, depth - shift, if best >= beta { 1 } else if pv && bm.is_some() { 3 } else { 2 }, p, tpv); }
        leave!(best)
    }

    /// the whole search of one move. Score as everywhere in this file: search units, Red's and Yellow's view
    pub fn think4(&mut self, b: &Board, turn: i8, halfmoves: i32, max_depth: i32, time_budget: f64, helper: Option<usize>) -> (Option<Mv>, f32, i32, u64) {
        let mut f = match self.four.take() { Some(f) => f, None => return (None, 0.0, 0, 0) };
        if let (Some(x), Some(w)) = (&mut self.lx, &self.ln) { x.root(w, b); }
        self.nodes = 0; self.seldepth = 0;
        if !self.halo_alone() { self.nnue_ensure(0, b); }
        if helper.is_none() { self.deadline = if time_budget > 0.0 { Some(Instant::now() + Duration::from_secs_f64(time_budget)) } else { None }; f.tt.age(); }
        let mut b = b.clone();
        let l = b.legal_moves(turn);
        if l.is_empty() { self.four = Some(f); return (None, no_move_score(&b, turn, 0), 0, 0); }
        for q in f.q.iter_mut() { *q = Q0; }
        f.nmin = 0; f.half0 = halfmoves; f.looks = 0; f.leaps = 0;
        let sg = if team_of(turn) == TEAM_RY { 1.0f32 } else { -1.0 };
        let hint = f.tt.look(self.key4(&b, turn), 0).and_then(|h| h.mv).filter(|m| l.contains(m));
        f.rb0 = hint;
        let (mut mv, mut score, mut reached) = (hint.unwrap_or(l[0]), 0i32, 0);
        let start = helper.map_or(1, |i| 1 + (i % 2) as i32);
        // he decides himself how long he thinks: the limit is moved up, and after every look he asks whether it is enough
        let own = f.k.tm > 0.0 && helper.is_none();
        let (limit, began) = (self.node_limit, Instant::now());
        if own { if limit > 0 { self.node_limit = (limit as f32 * f.k.tmx) as u64; } if time_budget > 0.0 { self.deadline = Some(began + Duration::from_secs_f64(time_budget * f.k.tmx as f64)); } f.rn.clear(); f.rchg = 0; }
        let (mut mind, mut same, mut was, mut was_mv) = (0.0f32, 0, LESS, mv);
        for depth in start..=max_depth.min(60) {
            let mut w = f.k.asp as i32;
            let (mut lo, mut hi) = if depth >= 4 && score.abs() < FW { ((score - w).max(-FI), (score + w).min(FI)) } else { (-FI, FI) };
            let mut fails = 0;
            loop {
                f.rdelta = hi - lo; f.rdepth = depth; f.rb = None;
                let s = self.deep4(&mut f, &mut b, turn, (depth - fails).max(1), lo, hi, 0, false);
                if let Some((m, x)) = f.rb { mv = m; score = x; f.rb0 = Some(m); }
                if self.aborted() { break; }
                if s <= lo && lo > -FI { hi = (lo + hi) / 2; lo = if s <= -FW || w > 900 { -FI } else { (s - w).max(-FI) }; fails = 0; }
                else if s >= hi && hi < FI { hi = if s >= FW || w > 900 { FI } else { (s + w).min(FI) }; fails += 1; }
                else { score = s; reached = depth; break; }
                w += w / 3 + 5;
            }
            if self.aborted() { break; }
            if score.abs() >= FW && FM - score.abs() <= depth / 2 { break; }
            if l.len() == 1 && (time_budget > 0.0 || own) { break; }
            if own {
                let k = f.k;
                mind = mind * 0.5 + f.rchg as f32; f.rchg = 0;
                if mv == was_mv { same += 1; } else { same = 0; was_mv = mv; }
                let worse = if was > LESS { (was - score) as f32 } else { 0.0 }; was = score;
                let c = mv_code(&mv); let all: u64 = f.rn.iter().map(|x| x.1).sum(); let part = f.rn.iter().find(|x| x.0 == c).map_or(0.0, |x| x.1 as f32 / all.max(1) as f32);
                let need = k.tm * (1.0 + k.tmc * mind) * if same >= 3 { k.tms } else { 1.0 } * (1.0 + k.tmf * worse.clamp(-20.0, 80.0)) * (1.0 + k.tme * (0.6 - part)).max(0.2) * if k.tmw > 0.0 && score.abs() as f32 > k.tmw { 0.33 } else { 1.0 };
                let used = if limit > 0 { self.nodes as f32 / limit as f32 } else { (began.elapsed().as_secs_f64() / time_budget.max(1e-9)) as f32 };
                if used >= need { break; }
            }
            if self.out_of_time_now() { break; }
        }
        self.node_limit = limit;
        self.four = Some(f);
        let v = if score >= FW { MATE - (FM - score) as f32 } else if score <= -FW { -(MATE - (FM + score) as f32) } else { score as f32 / 100.0 * self.halo_k };
        (Some(mv), sg * v, reached, self.nodes)
    }
}
