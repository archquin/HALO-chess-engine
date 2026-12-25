#!/usr/bin/env python3
"""selftest.py - is HALO installed correctly? Compares his glance and his moves with those of the version that won the matches, and measures his speed."""
import time, halo_engine
from halo_uci import from_fen, text
GLANCE = [-89.22, -28.33, 53.12, 75.24, -58.8, 30.25, 104.64, 43.35]        # openings 1, 26, 51 ... (hundredths of a pawn, the player to move)
MOVES = [[13, 4, 11, 5, 0], [12, 7, 11, 7, 0], [13, 4, 11, 5, 0], [12, 7, 11, 7, 0], [12, 5, 11, 5, 0], [12, 5, 11, 5, 0], [12, 7, 11, 7, 0], [12, 7, 11, 7, 0], [12, 7, 11, 7, 0], [13, 5, 12, 6, 0], [11, 10, 10, 10, 0], [12, 7, 11, 7, 0], [12, 7, 11, 7, 0], [12, 7, 11, 7, 0], [12, 5, 10, 5, 0], [12, 7, 11, 7, 0], [12, 7, 11, 7, 0], [12, 5, 11, 5, 0], [12, 5, 11, 5, 0], [12, 7, 11, 7, 0]]        # openings 1, 18, 35 ... with 5,000 boards
bad = 0; e = halo_engine.make(hash_mb=4); L = [l.strip() for l in open(halo_engine.os.path.join(halo_engine.HERE, 'openings_4pc.txt')) if l.strip()]
def put(fen): f, t = from_fen(fen); e.reset(); e.clear_tables(); e.set_fen4(f); e.turn = t
for l, want in zip(L[:200:25], GLANCE):
    put(l); got = e.halo_now()
    if abs(got - want) > 0.5: bad += 1; print(f'  WRONG glance: {got:.2f} instead of {want:.2f}')
print('1. glance at 8 positions:', 'all correct' if not bad else f'{bad} WRONG')
e.set_node_limit(5000, (1, 45)); same = legal = 0
for l, want in zip(L[::17], MOVES): put(l); m = e.best_move(40, 0.0)[0]; same += list(m) == want; legal += m in e.legal_moves()
bad += legal < len(MOVES) or same < len(MOVES) // 2; print(f'2. {legal} of {len(MOVES)} moves legal, {same} of {len(MOVES)} the same as the winner' + ('' if same == len(MOVES) else '  (a few others are normal on another kind of processor: the last digit is rounded differently)'))
e.set_node_limit(0, (1, 45)); halo_engine.set_hash(e, 128); put(L[3]); t = time.time(); n = e.best_move(40, 3.0)[3]; t = time.time() - t; print(f'3. speed: {n / t:,.0f} boards a second (one core)')
print('\nHALO is ready: python3 halo_uci.py' if not bad else '\nSomething is wrong. Please send this output to Alexis.'); raise SystemExit(bad > 0)
