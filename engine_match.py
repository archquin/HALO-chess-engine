#!/usr/bin/env python3
"""engine_match.py - two UCI engines for 4-player team chess play a match, with an SPRT.

  python3 engine_match.py --a "python3 halo_uci.py" --b "/path/to/other_engine" --movetime 1000 --pairs 50

Every opening is played twice with the sides swapped, so the start position helps nobody. Each engine plays both players of
its team. The referee is HALO's own rule code. Results are saved after every game; the same command goes on where it stopped.
  --movetime MS      time per move for both (default 1000), or --depth N
  --pairs N          at most N openings, 2 games each (default 50)
  --elo1 E           SPRT: "a is better by at least E Elo" (default 30) against "a is not better"
  --no-sprt          play all games
  --hash MB --threads N   the same for both engines
"""
import sys, os, json, time, random, argparse, shlex, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import halo_engine, chess4mm, sprt
from halo_uci import from_fen, find, text, START
ap = argparse.ArgumentParser(); ap.add_argument('--a', required=True); ap.add_argument('--b', required=True); ap.add_argument('--name-a', default='A'); ap.add_argument('--name-b', default='B'); ap.add_argument('--movetime', type=int, default=1000); ap.add_argument('--depth', type=int, default=0); ap.add_argument('--pairs', type=int, default=50); ap.add_argument('--elo0', type=float, default=0.0); ap.add_argument('--elo1', type=float, default=30.0); ap.add_argument('--no-sprt', action='store_true'); ap.add_argument('--hash', type=int, default=128); ap.add_argument('--threads', type=int, default=1); ap.add_argument('--openings', default=os.path.join(HERE, 'openings_4pc.txt')); ap.add_argument('--out', default='engine_match.json'); ap.add_argument('--seed', type=int, default=1); ap.add_argument('--max-plies', type=int, default=300)


class Uci:
    def __init__(s, cmd, name, a):
        s.name = name; s.p = subprocess.Popen(shlex.split(cmd), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1); s.send('uci'); s.until('uciok'); s.send(f'setoption name Hash value {a.hash}'); s.send(f'setoption name Threads value {a.threads}'); s.send('isready'); s.until('readyok')

    def send(s, x): s.p.stdin.write(x + '\n'); s.p.stdin.flush()

    def until(s, w):
        out = []
        while True:
            l = s.p.stdout.readline()
            if not l: raise RuntimeError(f'{s.name} stopped: ' + ' | '.join(out[-3:]))
            out.append(l.rstrip())
            if l.startswith(w): return out

    def move(s, fen, moves, how):
        s.send(f'position fen {fen}' + (' moves ' + ' '.join(moves) if moves else '')); s.send('go ' + how); return s.until('bestmove')[-1].split()[1]

    def close(s):
        try: s.send('quit'); s.p.wait(3)
        except Exception: s.p.kill()


def play(A, B, fen, a_ry, how, limit):
    e = chess4mm.Engine(8); e.set_max_halfmoves(10 ** 6); f, t = from_fen(fen); e.reset(); e.set_fen4(f); e.turn = t; hist = []
    while not e.is_terminal() and len(hist) < limit:
        lm = e.legal_moves()
        if not lm: break
        x = A if (e.turn % 2 == 0) == a_ry else B; b = x.move(fen, hist, how); m = find(e, b)
        if m is None: return (0.0 if x is A else 1.0), f'{x.name} gave no legal move: {b}', hist
        hist.append(text(m)); e.apply_move(m)
    r = e.result(); how_ = 'checkmate'
    if r not in (1, 2): d = e.material(); r = 1 if d >= 3 else 2 if d <= -3 else 3; how_ = 'move limit' if len(hist) >= limit else 'draw'
    return (0.5 if r == 3 else float((r == 1) == a_ry)), how_, hist


def main():
    a = ap.parse_args(); fens = [l.strip() for l in open(a.openings) if l.strip()] if os.path.exists(a.openings) else [START]; op = random.Random(a.seed).sample(fens, min(a.pairs, len(fens))); how = f'depth {a.depth}' if a.depth else f'movetime {a.movetime}'
    G = json.load(open(a.out)) if os.path.exists(a.out) else []; done = {(g['opening'], g['a_ry']): g for g in G}; test = sprt.SPRT(a.elo0, a.elo1); A, B = Uci(a.a, a.name_a, a), Uci(a.b, a.name_b, a); t0 = time.time()
    for i, fen in enumerate(op):
        two = []
        for a_ry in (True, False):
            g = done.get((i, a_ry))
            if not g:
                s, how_, mv = play(A, B, fen, a_ry, how, a.max_plies); g = dict(opening=i, a_ry=a_ry, score=s, how=how_, plies=len(mv), fen=fen, moves=mv); G.append(g); json.dump(G, open(a.out, 'w'))
                w = sum(x['score'] for x in G); print(f"game {len(G):3d}: {a.name_a} plays {'Red+Yellow' if a_ry else 'Blue+Green'}: {'WIN' if s == 1 else 'loss' if s == 0 else 'draw'} in {len(mv)} moves ({how_})   {a.name_a} {w:g} : {len(G) - w:g} {a.name_b}   {time.time() - t0:.0f}s", flush=True)
            two.append(g['score'])
        test.add_pair(*two); print('  ' + test.line(), flush=True)
        if not a.no_sprt and test.decision(): break
    A.close(); B.close(); print(test.summary())


if __name__ == '__main__': main()
