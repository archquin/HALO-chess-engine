//! mate.rs: HALO's hunter (HALO 7). In four-player chess two players hunt one king: whoever gives check with every move leaves the enemies hardly any answers, so a forced mate can be seen much
//! deeper than the normal walk sees. Proof numbers (df-pn, as in the mate solvers of Japanese chess): the hunters only try moves after which a king has to be saved at once, the hunted try everything.
//! A mate that he reports is real: every answer has been refuted. That he finds none proves nothing.
use crate::board::*;
use crate::search::{next_turn, partner_threatened, second_attacker};

const INF: u32 = 1 << 28;
const DEEP: usize = 64;
#[derive(Clone, Copy)] struct Kid { m: Mv, key: u64, pn: u32, dn: u32 }
#[derive(Clone, Copy, Default)] struct Seen { key: u64, pn: u32, dn: u32 }
pub struct Hunter { t: Vec<Seen>, kids: Vec<Vec<Kid>>, mv: Vec<Mv>, path: Vec<u64>, team: i8, lim: u64, pub nodes: u64 }
impl Default for Hunter { fn default() -> Self { Hunter::new(16) } }
impl Hunter {
    pub fn new(bits: u32) -> Hunter { Hunter { t: vec![Seen::default(); 1 << bits], kids: (0..DEEP + 1).map(|_| Vec::new()).collect(), mv: Vec::new(), path: Vec::new(), team: 0, lim: 0, nodes: 0 } }
    pub fn forget(&mut self) { self.t.iter_mut().for_each(|x| *x = Seen::default()); }
    #[inline(always)] fn key(&self, b: &Board, turn: i8) -> u64 { b.hash ^ zobrist().turn[turn as usize] ^ if self.team == TEAM_RY { 0x51ED_270B_9F3C_D3A5 } else { 0 } }
    #[inline(always)] fn look(&self, key: u64) -> (u32, u32) { let i = key as usize & (self.t.len() - 1); for j in [i, i ^ 1] { let x = &self.t[j]; if x.key == key { return (x.pn, x.dn); } } (1, 1) }
    #[inline(always)] fn keep(&mut self, key: u64, pn: u32, dn: u32) {
        let i = key as usize & (self.t.len() - 1); let done = |x: &Seen| x.pn == 0 || x.dn == 0;
        let j = if self.t[i].key == key { i } else if self.t[i ^ 1].key == key { i ^ 1 } else if self.t[i].key == 0 || (!done(&self.t[i]) || done(&self.t[i ^ 1])) { i } else { i ^ 1 };
        self.t[j] = Seen { key, pn, dn };
    }
    /// can the player to move (with his partner) force mate by checks? At most `lim` boards. Some(move, plies until mate, roughly)
    pub fn hunt(&mut self, b: &mut Board, turn: i8, lim: u64) -> Option<(Mv, i32)> {
        self.team = team_of(turn); self.nodes = 0; self.lim = lim; self.path.clear();
        let (pn, _) = self.mid(b, turn, 0, INF, INF); if pn != 0 { return None; }
        let m = self.good(b, turn)?; let n = self.length(b, turn, 0); Some((m, n))
    }
    /// all moves of the hunters after which a king has to be saved, or all moves of the hunted. Err: the case is closed (pn, dn)
    fn list(&mut self, b: &mut Board, turn: i8, k: &mut Vec<Kid>) -> Result<(), (u32, u32)> {
        let or = team_of(turn) == self.team; let check = b.is_in_check(turn); let mut l = std::mem::take(&mut self.mv); b.legal_moves_into(turn, !check, &mut l); k.clear();
        let end = if l.is_empty() { Some(if !or && check { (0, INF) } else { (INF, 0) }) } else if l.iter().any(|m| b.sq[Board::idx(m.tr, m.tc) * 2] == KING) { Some(if or { (0, INF) } else { (INF, 0) }) } else { None };
        if let Some(e) = end { self.mv = l; return Err(e); }
        let nt = next_turn(b, turn); let cs = if or { Some(b.check_squares(turn, nt, second_attacker(b, nt, true))) } else { None };
        for m in l.iter() {
            let mut sure = true;
            if let Some(c) = &cs { sure = c.ok && m.promo == EMPTY && !b.moves_two(m); if sure && !b.gives_check(c, m) { continue; } }
            let u = b.make(m, turn);
            if or && !sure && !(b.is_in_check(nt) || partner_threatened(b, nt)) { b.unmake(u); continue; }
            let key = self.key(b, nt); b.unmake(u); let (pn, dn) = self.look(key); k.push(Kid { m: *m, key, pn, dn });
        }
        self.mv = l; if k.is_empty() { Err((INF, 0)) } else { Ok(()) }
    }
    fn mid(&mut self, b: &mut Board, turn: i8, ply: usize, tp: u32, td: u32) -> (u32, u32) {
        self.nodes += 1; let key = self.key(b, turn); if ply >= DEEP { return (INF, 0); }
        let or = team_of(turn) == self.team; let mut k = std::mem::take(&mut self.kids[ply]);
        if let Err((pn, dn)) = self.list(b, turn, &mut k) { self.kids[ply] = k; self.keep(key, pn, dn); return (pn, dn); }
        let nt = next_turn(b, turn);
        loop {
            // hunters need one good move, the hunted must have none
            let (mut lo, mut lo2, mut sum, mut at) = (u32::MAX, u32::MAX, 0u32, 0usize);
            for (i, x) in k.iter().enumerate() { let (a, c) = if or { (x.pn, x.dn) } else { (x.dn, x.pn) }; sum = (sum + c).min(INF); if a < lo { lo2 = lo; lo = a; at = i; } else if a < lo2 { lo2 = a; } }
            let (pn, dn) = if or { (lo, sum) } else { (sum, lo) };
            if pn >= tp || dn >= td || pn == 0 || dn == 0 || self.nodes >= self.lim { self.kids[ply] = k; self.keep(key, pn, dn); return (pn, dn); }
            let x = k[at]; let next = lo2.min(INF - 1); let near = next + 1 + next / 4;
            let (cp, cd) = if or { (tp.min(near), if td >= INF { INF } else { td - dn + x.dn }) } else { (if tp >= INF { INF } else { tp - pn + x.pn }, td.min(near)) };
            let r = if x.key == key || self.path.contains(&x.key) { (INF, 0) } else { let u = b.make(&x.m, turn); self.path.push(key); let r = self.mid(b, nt, ply + 1, cp, cd); self.path.pop(); b.unmake(u); r };
            k[at].pn = r.0; k[at].dn = r.1;
        }
    }
    /// the move that has been proven
    fn good(&mut self, b: &mut Board, turn: i8) -> Option<Mv> {
        let l = b.legal_moves(turn); if let Some(m) = l.iter().find(|m| b.sq[Board::idx(m.tr, m.tc) * 2] == KING) { return Some(*m); }
        let mut k = Vec::new(); if self.list(b, turn, &mut k).is_err() { return None; } k.iter().find(|x| x.pn == 0).map(|x| x.m)
    }
    /// how long it takes (the hunted choose the answer that the table knows to hold out longest, looked at along one line only)
    fn length(&mut self, b: &mut Board, turn: i8, ply: i32) -> i32 {
        if ply >= 60 { return ply; }
        let mut k = Vec::new(); let or = team_of(turn) == self.team; if self.list(b, turn, &mut k).is_err() { return ply + or as i32; }
        let nt = next_turn(b, turn); let mut best: Option<Mv> = None;
        if or { best = k.iter().find(|x| x.pn == 0).map(|x| x.m); } else { for x in k.iter() { let u = b.make(&x.m, turn); let mut q = Vec::new(); let long = self.list(b, nt, &mut q).is_ok(); b.unmake(u); if best.is_none() || long { best = Some(x.m); if long { break; } } } }
        match best { Some(m) => { let u = b.make(&m, turn); let n = self.length(b, nt, ply + 1); b.unmake(u); n } None => ply }
    }
}
