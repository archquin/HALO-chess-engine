#!/usr/bin/env python3
"""sprt.py - sequential probability ratio test (SPRT) for engine matches.

Every opening is played twice with the sides swapped, so results come in pairs.
A pair scores 0, 0.5, 1, 1.5 or 2 for the new version (pentanomial model).

  H0: the new version is not better than elo0   (default 0: not better at all)
  H1: the new version is better by elo1         (default 30 Elo)

After each pair the log-likelihood ratio (normal approximation, GSPRT):
  LLR = N (s1 - s0) (2 m - s0 - s1) / (2 var)
  N = pairs, m and var = mean and variance of the pair score (scaled to 0..1),
  s0, s1 = expected score for elo0, elo1:  s = 1 / (1 + 10^(-elo/400))
The match stops as soon as
  LLR >= log((1 - beta) / alpha)   -> PASS: the new version is better
  LLR <= log(beta / (1 - alpha))   -> FAIL: it is not better (by elo1)
alpha = chance of passing a version that is not better, beta = chance of
failing one that is better by elo1 (both 5% by default: bounds -2.94, +2.94).

Recheck a finished match with other bounds:  sprt.py result.json --elo1 50
"""
import math, json, argparse

XS = (0.0, 0.25, 0.5, 0.75, 1.0)


def expected_score(elo):
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def elo_of(score):
    score = min(max(score, 1e-3), 1 - 1e-3)
    return -400.0 * math.log10(1.0 / score - 1.0)


class SPRT:
    def __init__(self, elo0=0.0, elo1=30.0, alpha=0.05, beta=0.05, min_pairs=10):
        self.elo0, self.elo1, self.alpha, self.beta = float(elo0), float(elo1), float(alpha), float(beta)
        self.min_pairs = int(min_pairs)     # the variance estimate needs some pairs before a decision
        self.lower = math.log(beta / (1 - alpha))
        self.upper = math.log((1 - beta) / alpha)
        self.penta = [0] * 5            # pairs in which the new version scored 0, 0.5, 1, 1.5, 2
        self.wdl = [0, 0, 0]            # games won, drawn, lost by the new version

    def add_pair(self, s_a, s_b):
        self.penta[int(round(2 * (s_a + s_b)))] += 1
        for s in (s_a, s_b):
            self.wdl[0 if s == 1.0 else 1 if s == 0.5 else 2] += 1

    @property
    def pairs(self):
        return sum(self.penta)

    def stats(self):
        """(pairs, mean pair score 0..1, variance of the pair score)"""
        n = self.pairs
        if n == 0:
            return 0, 0.5, 0.0
        reg = [c + 0.5 for c in self.penta]               # half a pair in each outcome: early pairs that
                                                          # all agree (e.g. the side wins) must not make var ~0
        tot = sum(reg)
        m = sum(c * x for c, x in zip(reg, XS)) / tot
        var = sum(c * (x - m) ** 2 for c, x in zip(reg, XS)) / tot
        return n, m, var

    def llr(self):
        n, m, var = self.stats()
        if n < 2 or var <= 0:
            return 0.0
        s0, s1 = expected_score(self.elo0), expected_score(self.elo1)
        return n * (s1 - s0) * (2 * m - s0 - s1) / (2 * var)

    def decision(self):
        if self.pairs < self.min_pairs:
            return None
        l = self.llr()
        return 'PASS' if l >= self.upper else 'FAIL' if l <= self.lower else None

    def elo(self):
        """Elo estimate of new vs old with a 95% interval."""
        n, m, var = self.stats()
        if n < 2:
            return (elo_of(self.raw_score()) if n else 0.0), -999.0, 999.0
        se = math.sqrt(var / n)
        return elo_of(m), elo_of(m - 1.96 * se), elo_of(m + 1.96 * se)

    def raw_score(self):
        n = self.pairs
        return sum(c * x for c, x in zip(self.penta, XS)) / n if n else 0.5

    def line(self):
        n = self.pairs
        m = self.raw_score()
        e, lo, hi = self.elo()
        return (f"games {2 * n}  score {m:.3f}  Elo {e:+.0f} [{lo:+.0f}, {hi:+.0f}]  "
                f"LLR {self.llr():+.2f} ({self.lower:+.2f} .. {self.upper:+.2f})  "
                f"pairs 0/.5/1/1.5/2: {'-'.join(map(str, self.penta))}")

    def summary(self):
        d = self.decision()
        verdict = {'PASS': f'PASS: new version is better (H1, Elo >= {self.elo1:g})',
                   'FAIL': f'FAIL: new version is not better (H0, Elo <= {self.elo0:g})',
                   None: 'NO DECISION yet (LLR between the bounds): more games needed'}[d]
        return f"SPRT [{self.elo0:g}, {self.elo1:g}] alpha {self.alpha:g} beta {self.beta:g}: {verdict}\n  {self.line()}"

    def as_dict(self):
        e, lo, hi = self.elo()
        return dict(elo0=self.elo0, elo1=self.elo1, alpha=self.alpha, beta=self.beta, llr=self.llr(),
                    lower=self.lower, upper=self.upper, decision=self.decision(), penta=self.penta,
                    wdl=self.wdl, elo=e, elo_lo=lo, elo_hi=hi)


def add_args(ap, pairs_default):
    ap.add_argument('--pairs', type=int, default=pairs_default,
                    help='most game pairs to play (SPRT usually stops much earlier)')
    ap.add_argument('--elo0', type=float, default=0.0, help='SPRT H0: not better than this (Elo)')
    ap.add_argument('--elo1', type=float, default=30.0, help='SPRT H1: better by this (Elo)')
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--beta', type=float, default=0.05)
    ap.add_argument('--min-pairs', type=int, default=10, help='no SPRT decision before this many pairs')
    ap.add_argument('--no-sprt', action='store_true', help='play all --pairs, no early stop')


def pairs_from_games(games):
    """Group a match's game list into pairs: {pair: [score, score]}"""
    by = {}
    for g in games:
        by.setdefault(g['pair'], []).append(g['score'])
    return [v for k, v in sorted(by.items()) if len(v) == 2]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='SPRT of a finished match (release_match.py or arena.py json)')
    ap.add_argument('result')
    ap.add_argument('--elo0', type=float, default=0.0); ap.add_argument('--elo1', type=float, default=30.0)
    ap.add_argument('--alpha', type=float, default=0.05); ap.add_argument('--beta', type=float, default=0.05)
    ap.add_argument('--min-pairs', type=int, default=10)
    a = ap.parse_args()
    d = json.load(open(a.result))
    t = SPRT(a.elo0, a.elo1, a.alpha, a.beta, a.min_pairs)
    for s_a, s_b in pairs_from_games(d['games']):
        t.add_pair(s_a, s_b)
    print(t.summary())
