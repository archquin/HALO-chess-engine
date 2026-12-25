#!/usr/bin/env python3
"""halo_uci.py - HALO speaks UCI, so any 4-player match program can play against it.

Start it in this folder:   python3 halo_uci.py        (after ./setup.sh)

It understands what the 4-player team engines Titan and Enigma understand:
  uci | isready | ucinewgame | quit
  setoption name Hash value MB          (default 128)
  setoption name Threads value N        (default 1)
  setoption name MoveTime value MS      (default 1000: he never thinks longer than one second a move, whatever the clock or `go movetime` allows; 0 = no limit)
  setoption name OwnTime value true     (default false: he keeps to the time given. true: he decides himself, up to 4 times as long for one hard move, as in his test matches)
  position startpos [moves ...]
  position fen <FEN4> [moves ...]       (Chess.com style: R-0,0,0,0-1,1,1,1-1,1,1,1-0,0,0,0-0-x,x,x,yR,...)
  go movetime MS | go depth N | go nodes N | go rtime MS btime MS ytime MS gtime MS [rinc MS ...]   (the clock of the player to move)
  eval                                  (not UCI: HALO's energy of the position without any search)
Moves look like e1f3, g13g14q or e1-f3. Scores are hundredths of a pawn, seen by the player to move.
"""
import sys
import halo_engine
START = 'R-0,0,0,0-1,1,1,1-1,1,1,1-0,0,0,0-0-x,x,x,yR,yN,yB,yK,yQ,yB,yN,yR,x,x,x/x,x,x,yP,yP,yP,yP,yP,yP,yP,yP,x,x,x/x,x,x,8,x,x,x/bR,bP,10,gP,gR/bN,bP,10,gP,gN/bB,bP,10,gP,gB/bQ,bP,10,gP,gK/bK,bP,10,gP,gQ/bB,bP,10,gP,gB/bN,bP,10,gP,gN/bR,bP,10,gP,gR/x,x,x,8,x,x,x/x,x,x,rP,rP,rP,rP,rP,rP,rP,rP,x,x,x/x,x,x,rR,rN,rB,rQ,rK,rB,rN,rR,x,x,x'
LET = {1: 'P', 2: 'N', 3: 'B', 4: 'R', 5: 'Q', 6: 'K'}; COL = 'rbyg'; PROMO = {5: 'q', 4: 'r', 3: 'b', 2: 'n'}


def from_fen(f):
    """a Chess.com style FEN4 -> the engine's own position text and the player to move"""
    p = f.strip().split('-'); rows = []
    for row in p[-1].replace('\n', '').split('/'):
        out, gap = '', 0
        for t in row.split(','):
            t = t.strip()
            if t in ('x', 'X'): gap += 1
            elif t.isdigit(): gap += int(t)
            else: out += (str(gap) if gap else '') + t; gap = 0
        rows.append(out + (str(gap) if gap else ''))
    k, q = p[2].split(','), p[3].split(','); c = ''.join((s + 'K' if k[i] == '1' else '') + (s + 'Q' if q[i] == '1' else '') for i, s in enumerate(COL)); t = 'RBYG'.index(p[0].strip().upper()[0])
    return '/'.join(rows) + f' {COL[t]} {c or "-"} -', t


def text(m): return f'{chr(97 + m[1])}{14 - m[0]}{chr(97 + m[3])}{14 - m[2]}' + (PROMO.get(m[4], '') if len(m) > 4 else '')


def find(e, s):
    """the legal move that a move text means (None: there is none)"""
    s = s.strip().lower().replace('-', '').replace('=', '').rstrip('+#'); s2 = s if s[-1:] in 'qrbn' and s[-1:].isalpha() else s
    for m in e.legal_moves():
        t = text(m)
        if t == s2 or (t[-1] == 'q' and t[:-1] == s2): return m
    return None


class Halo:
    def __init__(s): s.e = None; s.threads, s.hash, s.most, s.own = 1, 128, 1.0, False; s.fen, s.moves = None, []

    def engine(s):
        if s.e is None: s.e = halo_engine.make(hash_mb=s.hash, threads=s.threads, own_time=s.own); s.fen = None
        return s.e

    def set(s, fen, moves):
        """the same game goes on: only the new moves are played, so everything remembered stays"""
        e = s.engine()
        if s.fen != fen or s.moves != moves[:len(s.moves)]:
            f, t = from_fen(fen); e.reset(); e.set_fen4(f); e.turn = t; s.fen, s.moves = fen, []
        for x in moves[len(s.moves):]:
            m = find(e, x)
            if m is None: print(f'info string invalid move {x}', flush=True); s.fen = None; return
            e.apply_move(m); s.moves.append(x)

    def go(s, seconds, depth=40, nodes=0):
        e = s.engine(); lm = e.legal_moves()
        if not lm: print('bestmove 0000', flush=True); return
        if s.most > 0 and depth == 40 and not nodes: seconds = min(seconds, s.most)          # (depth N and nodes N are done in full)
        e.set_node_limit(nodes, (1, 45)); side = 1 if e.turn % 2 == 0 else -1
        import time; t = time.time(); m, sc, d, n = e.best_move(depth, max(0.0, seconds)); t = time.time() - t; m = m or lm[0]; sc *= side; far = round(1e6 - abs(sc))          # (plies to the mate)
        print(f'info depth {d} score ' + (f'mate {(far + 1) // 2 if sc > 0 else -max(1, far // 2)}' if abs(sc) > 9e4 else f'cp {round(sc * 80)}') + f' nodes {n} time {int(t * 1000)} nps {int(n / max(t, 1e-3))} pv {text(m)}', flush=True); print('bestmove ' + text(m), flush=True)


def main():
    p = Halo()
    if sys.stdin.isatty(): print('HALO is listening. Other programs talk to him here; you can too. Try:\n  go\n  position startpos moves h2h3 b7c7\n  go\n  eval\n  quit', file=sys.stderr, flush=True)
    for line in sys.stdin:
        w = line.split()
        if not w: continue
        c = w[0].lower()
        if c == 'uci': print(f'id name {halo_engine.NAME}\nid author Alexis Kafantaris\noption name Hash type spin default 128 min 1 max 1024\noption name Threads type spin default 1 min 1 max 64\noption name MoveTime type spin default 1000 min 0 max 3600000\noption name OwnTime type check default false\nuciok', flush=True)
        elif c == 'quit': break
        elif c == 'isready': p.engine(); print('readyok', flush=True)
        elif c == 'ucinewgame': p.fen = None
        elif c == 'setoption' and len(w) >= 5:
            n, v = w[2].lower(), w[-1]
            if n == 'hash': p.hash = int(v); p.e and halo_engine.set_hash(p.e, p.hash)
            elif n == 'movetime': p.most = max(0, int(v)) / 1000
            elif n == 'owntime': p.own = v.lower() == 'true'; p.e and halo_engine.set_own_time(p.e, p.own)
            elif n == 'threads': p.threads = max(1, int(v)); p.e and p.e.set_threads(p.threads)
        elif c == 'position' and len(w) > 1:
            mv = w[w.index('moves') + 1:] if 'moves' in w else []; head = w[1:w.index('moves')] if 'moves' in w else w[1:]
            if head[0].lower() == 'startpos': p.set(START, mv)
            else: p.set(''.join(head[1:]) if head[0].lower() in ('fen', 'fen4') else ''.join(head), mv)
        elif c == 'eval': print(f'info string energy {p.engine().halo_now() / 100:+.2f} pawns for the player to move', flush=True)
        elif c == 'go':
            if p.fen is None: p.set(START, [])
            a = {w[i].lower(): w[i + 1] for i in range(1, len(w) - 1)}
            if 'movetime' in a: p.go(int(a['movetime']) / 1000)
            elif 'depth' in a: p.go(3600.0, int(a['depth']))
            elif 'nodes' in a: p.go(0.0, 40, int(a['nodes']))
            else:
                x = 'rbyg'[p.e.turn % 4]; left = a.get(x + 'time') or a.get('wtime' if p.e.turn % 2 == 0 else 'btime'); left = int(left) / 1000 if left else 300.0; inc = int(a.get(x + 'inc') or a.get('winc' if p.e.turn % 2 == 0 else 'binc') or 0) / 1000; p.go(max(0.05, min(left / 25 + 0.8 * inc, left - 0.2)))


if __name__ == '__main__': main()
