"""halo_server.py - HALO awake: he answers the questions that halo_gui passes on (see there). He goes to sleep after 15 minutes without a question."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import halo_engine

ap = argparse.ArgumentParser(); A = ap.add_argument; A('command'); A('--fen4', required=True); A('--turn', type=int, default=0); A('--ep', default='-'); A('--castling', default='?'); A('--played', default=''); A('--sims', default='')
# castling: HALO moves the king two squares, the window moves the king onto its own rook
ROOK = {(13, 7, 13, 9): (13, 10), (13, 7, 13, 5): (13, 3), (7, 0, 9, 0): (10, 0), (7, 0, 5, 0): (3, 0), (0, 6, 0, 4): (0, 3), (0, 6, 0, 8): (0, 10), (6, 13, 4, 13): (3, 13), (6, 13, 8, 13): (10, 13)}
KING = {k[:2] + v: k for k, v in ROOK.items()}
END = {1: 'is checkmated: Red and Yellow win', 2: 'is checkmated: Blue and Green win', 3: 'has no legal move: stalemate, a draw'}
pawns = lambda s: (999999. if s > 0 else -999999.) if abs(s) > 9e5 else 0.8 * s      # one unit of his search is 0.8 pawns; + is good for Red and Yellow
text = lambda m: f'{m[0]},{m[1]}-{m[2]},{m[3]}'


def num(v, default):
    try: return float(v or default)
    except ValueError: return default


def answer(e, args, settings):
    """one question of the window: (exit code, text for stdout, text for stderr)"""
    a, _ = ap.parse_known_args(args); env = lambda k, d: num(settings.get(k), d); turn = a.turn % 4; own = 1 if turn % 2 == 0 else -1; NAME = ['Red', 'Blue', 'Yellow', 'Green'][turn]
    f = a.fen4.split(' ')[0]; e.set_fen4(f if a.castling == '?' and a.ep == '-' else f"{f} {'rbyg'[turn]} {a.castling} {a.ep}"); e.turn = turn; wait = env('MM_GUI_WAIT', 45) - 5      # (the window does not wait longer)
    gui = lambda m: tuple(m[:2]) + ROOK[tuple(m[:4])] if tuple(m[:4]) in ROOK and e.piece_at(m[0], m[1])[0] == 6 else tuple(m[:4]); moves = [tuple(m) for m in e.legal_moves()]
    if not moves: return (0 if a.command == 'check' else 1), '', f"[game over] {NAME} {END.get(e.result(), 'has no legal move')}\n"
    if a.command == 'move':
        # the button Deep think says how long by MM_TIME, MM_TMMAX and MM_GUI_WAIT together (one of them alone is an old setting of Proxy and does not count); Analyze comes without --sims
        t = env('MM_TIME', 0); deep = t > 0 and env('MM_TMMAX', 0) == t and env('MM_GUI_WAIT', 0) == t + 20
        m, sc, d, n = e.best_move(40, max(0.02, min(t if deep else env('HALO_TIME', 1) if a.sims else env('HALO_ANALYSE', 1), wait))); return 0, f'move={text(gui(m or moves[0]))}\n', f'[search] depth {d}  score {pawns(sc):+.2f}  boards {n:,}\n'
    # check: how much did the move of the human lose? His best before the move against his best after it, one move less deep
    try: x, y = a.played.split('-'); p = tuple(int(v) for v in x.split(',') + y.split(','))
    except ValueError: return 0, 'check error=no-move\n', ''
    if p in KING and e.piece_at(p[0], p[1])[0] == 6 and tuple(e.piece_at(p[2], p[3])) == (4, turn): p = KING[p]
    c = [m for m in moves if m[:4] == p]
    if not c: return 0, f'check error=illegal move={a.played}\n', ''
    t = max(0.02, min(env('HALO_CHECK', 0.1), wait / 4)); bm, s0, d0, _ = e.best_move(40, t); best = text(gui(bm)) if bm else '-'; same = bm is not None and tuple(bm[:4]) == p
    e.apply_move(max(c, key=lambda m: m[4] == 5)); r = e.result() if e.is_terminal() else 0
    s1, d1 = ({1: 1e6, 2: -1e6}.get(r, 0.0), 0) if r else e.best_move(max(1, d0 - 1), 3 * t)[1:3]
    s0, s1 = pawns(s0), pawns(s1); cut = lambda s: max(-50., min(50., own * s)); loss = cut(s0) - cut(s1); mate = lambda s: own * s if abs(s) > 9e5 else 0
    if mate(s1) < 0 and mate(s0) >= 0: kind, msg = 'mate', f'Blunder by {NAME} ({a.played}): it allows a forced mate. Better was {best}.'
    elif mate(s0) > 0 and mate(s1) <= 0: kind, msg = 'mate', f'{NAME} missed a forced mate with {best} ({a.played} was played).'
    elif same or loss < 1: kind, msg = 'ok', f'{NAME} {a.played}: fine.'
    elif loss < 1.5: kind, msg = 'inaccuracy', f'Inaccuracy by {NAME} ({a.played}): about {loss:.1f} pawns worse than {best}.'
    elif loss < 3: kind, msg = 'mistake', f'Mistake by {NAME} ({a.played}): about {loss:.1f} pawns lost. Better was {best}.'
    else: kind, msg = 'blunder', f'Blunder by {NAME} ({a.played}): about {loss:.1f} pawns lost. Better was {best}.'
    return 0, f'check loss={loss:.2f} kind={kind} best={best} before={s0:+.2f} after={s1:+.2f} | {msg}\n', f'[check] before {s0:+.2f} (depth {d0}), after {s1:+.2f} (depth {d1})\n'


def serve(kind, path):
    import fcntl, socket
    lock = open(path + '.lock', 'w')
    try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: return                                                # another one is waking up already
    e = halo_engine.make(hash_mb=num(os.environ.get('HALO_HASH'), 256) if kind == 'play' else 64, threads=max(1, int(num(os.environ.get('HALO_THREADS'), 1))))
    try: os.unlink(path)
    except OSError: pass
    s = socket.socket(socket.AF_UNIX); s.bind(path + '.new'); s.listen(16); os.rename(path + '.new', path); s.settimeout(900)
    while True:
        try: c, _ = s.accept()
        except socket.timeout: break
        with c:
            try:
                c.settimeout(10); q = b''
                while not q.endswith(b'\n'):
                    x = c.recv(65536)
                    if not x: break
                    q += x
                if not q.endswith(b'\n'): continue
                w = q.decode()[:-1].split('\0'); k = w.index('\1')
                try: r = answer(e, w[:k], dict(x.split('=', 1) for x in w[k + 1:]))
                except BaseException as x: r = 1, '', f'[halo] {type(x).__name__}: {x}\n'
                c.settimeout(10); c.sendall('\0'.join(map(str, r)).encode())
            except OSError: pass
    os.unlink(path)


if __name__ == '__main__':
    if sys.argv[1] == 'once': r = answer(halo_engine.make(hash_mb=64), sys.argv[2:], os.environ); sys.stderr.write(r[2]); sys.stdout.write(r[1]); sys.exit(r[0])
    serve(sys.argv[1], sys.argv[2])
