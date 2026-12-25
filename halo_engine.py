"""halo_engine.py - HALO 8, ready to play: an alpha-beta search with HALO's law and feeling as the judge and the finger to sort the quiet moves.
Everything here is set exactly as in the matches that made him HALO 8 (25 December 2026)."""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, 'lib'))      # the engine lives in ./lib, so it never gets in the way of another chess4mm
import chess4mm

NAME = 'HALO 8'

# The walk through the boards (chess4mm/src/search/four.rs has a list of all knobs with a word about each one)
WALK = dict(op=1, on=1, oi=1, raz=0, pc=0, se=0, ev=0, tx=0, rfpi=0, rfps=0, qh=0, qf=100000, qchk=3, qev=3, qd=8, chk=0, chkn=6, chkm=3, one=1, lthr=1); WALK['or'] = 1
WALK.update(fg=2, fk=1, fkq=2, fkd=3, fkm=2)      # new since HALO 7: fg the finger, fk and fkq the king of the second enemy, fkd and fkm the mate check
OWN_TIME = dict(tm=0.92, tmw=600)                 # he decides himself how long he thinks: about the time given on average, up to 4 times as long for one hard move. On in the matches, for both sides


def make(hash_mb=128, threads=1, own_time=False):
    e = chess4mm.Engine(32); e.set_threads(threads); e.set_max_halfmoves(10 ** 6); net = lambda f: np.load(os.path.join(HERE, 'nets', f'halo_8.{f}.npz'))
    # the search
    t = np.load(os.path.join(HERE, 'search_tables.npz')); e.set_pst(t['pst'].ravel().tolist()); e.set_king_danger(t['kd'].tolist()); e.set_use_pst(True); e.set_king_lines(t['kx'].tolist())      # (small tables that help it to sort moves)
    e.set_quiesce_depth(8); e.set_mate_plies(0); e.set_qs_checks(3); e.set_iir(True); e.set_ext_mode(5); e.set_quiet_search(2, 3, False); e.set_see2(True); e.set_staged(2); e.set_hist2(True)
    e.set_eval_grain(0.5); e.set_trade_avoid(0.0); e.set_sac_margin(0.0)
    # the judge, first layer: the law (one unit of the search is 0.8 pawns)
    z = net('law'); e.set_halo2([z[f'v{i:02d}'].ravel().tolist() for i in range(len(z.files) - 1)], z['own'].ravel().tolist(), 1.25); e.set_halo_mix(0.0, 0.0); e.set_four(20)
    # the judge, second layer: the feeling, 52 + 64 squares and 12 single numbers
    z = net('feel'); e.set_feel(*[z[k].ravel().tolist() for k in ('al', 'be', 'f', 'la')]); e.set_feel_wide(z['f2'].ravel().tolist(), z['la2'].ravel().tolist())
    # the finger
    z = net('finger'); assert e.set_finger(np.concatenate([z[k].ravel() for k in ('F', 'Th', 'Pa', 'Pb', 'G', 'E', 'D', 'W', 'c', 'U')]).astype(np.float32).tolist())
    for k, v in WALK.items(): assert e.set_walk(k, float(v)), k
    set_own_time(e, own_time); set_hash(e, hash_mb)
    return e


def set_own_time(e, on):
    for k, v in OWN_TIME.items(): assert e.set_walk(k, float(v) if on else 0.0), k


def set_hash(e, mb): e.set_tt_bits(max(16, min(26, (int(mb) * 1024 * 1024 // 16).bit_length() - 1)))
