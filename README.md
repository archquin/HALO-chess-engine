# HALO 8

**Four armies. Two teams. One law.**

HALO plays four-player team chess: Red and Yellow against Blue and Green, on the 14 x 14 board of Chess.com.
HALO = Hermitian Attraction Law Operator. By Alexis Kafantaris. Version of 25 December 2026.

```
                 Yellow  (partner)
                    |
     Blue  ---------+---------  Green        Red moves, then Blue, Yellow, Green.
    (enemy)         |          (enemy)       Between two of your moves
                   Red                       three others have their say.
                  (you)
```

In normal chess you ask: what does he answer? Here you ask: what do **both** of them do, and can my partner still save me in between? HALO was built for that question.

| HALO 8 against HALO 7 | |
|---|---|
| **321 : 79** | 400 games, one core each, 0.1 seconds a move, about **+244 Elo** (+-22) |

## Start

```
bash setup.sh               # builds him for your computer and tests him: Linux or macOS, Python 3.8+ and Rust
python3 halo_uci.py         # he listens. Type:  go
```

**In the 4PlayerChess window:**

```
bash install_gui.sh                          # the window is in ~/4PlayerChess
bash install_gui.sh /path/to/4PlayerChess    # it is somewhere else
bash install_gui.sh --back                   # the window gets its old engine back
```

Then start the window as always: `cd ~/4PlayerChess && python3 4pc.py`. He thinks one second a move there. More: `HALO_TIME=3 python3 4pc.py`.

## Inside HALO

He has four parts. Three of them learned, together about 1.3 million numbers. That is small for a chess engine.

| Part | What it does | Numbers |
|---|---|---|
| **The law** | Every piece is a small state of 8 complex numbers. Pieces that reach each other act on each other, by laws that depend on who moves when. The board becomes one energy. | 176,000 |
| **The feeling** | All pieces add up to one state of the whole board, and that state is squared. The square of a sum holds every pair, so every piece feels every other piece, wherever it stands. | 492,000 |
| **The finger** | Points at the quiet moves worth a look: where from, where to, and what the board looks like. It never changes the score, only the order. | 634,000 |
| **The walk** | The search. The rules are made for four players and tested with four players. | by hand |

One law serves all four chairs. The board is only turned.

## What is new since HALO 7

Every step had to win its match. If it lost, it went out.

| Step | Match | Elo |
|---|---|---|
| **The finger** sorts the quiet moves | 243.5 : 156.5 | +77 |
| **The second king.** Attack the king of the enemy who moves *after* your partner, and your piece is not lost: your partner moves first | 438 : 362 | +33 |
| **The mate check.** One enemy attacks my partner's king, the other one can mate him: every move that does not stop it is thrown away at once | 548.5 : 251.5 | +135 |
| ... also when my partner is mated already | 1247 : 1153 | about +14 |
| **The whole feeling.** He learned it with many numbers but played with only the 52 strongest. Now he plays with 116, and after 60 million more lessons | 265 : 135 | +117 |

The first four were played with the same number of boards for both, the last one with the same time. The steps do not simply add up. All together, on the clock, they are the +244.

**The mate check, in one picture**

```
Green attacks Yellow's king   ->   Red to move   ->   Blue can mate Yellow now
                                       |
                    HALO 7: "a quiet board, I like my position"
                    HALO 8: "stop that mate, everything else is lost"
```

## For other programs (UCI)

`position startpos|fen <FEN4> [moves ...]`, `go movetime MS | depth N | nodes N | rtime .. btime .. ytime .. gtime ..`.
FEN4 as on Chess.com. Moves look like `e1f3`, a promotion like `g13g14q`. `eval` shows his glance at the board without any search.

| Option | Default | |
|---|---|---|
| `Hash` | 128 | memory in MB |
| `Threads` | 1 | all matches were played with one |
| `MoveTime` | 1000 | the most milliseconds he is given for a move, whatever the clock says. 0: no limit |
| `OwnTime` | false | false: he keeps to the time given. true: he decides himself, short when sure and up to 4 times as long when not, also longer than `MoveTime`. In the matches with a clock it was on for both sides |

**A match against another engine:**

```
python3 engine_match.py --a "python3 halo_uci.py" --name-a HALO --b "/path/to/other_engine" --name-b Other --movetime 1000 --pairs 50
```

Every opening is played twice with the sides changed. Ctrl+C stops it, the same command goes on where it stopped.

## Honest notes

- The +244 is HALO against HALO. HALO 8 has not played other engines yet.
- The +244 was played with 0.1 seconds for every move, not with a game clock. Both sides could spread their time (`OwnTime`): HALO 8 used 102 ms a move on average, HALO 7 113 ms. A game was stopped after 240 moves and the pieces decided.
- 0.1 seconds a move is fast chess. Slower games and a real clock are not measured.
- He looks at fewer boards a second than HALO 7, about a fifth fewer. He wins anyway, because he understands more of each one.
- Tried and thrown out, because it did not win: other forms of attention, echoes, temperature in his thinking time, sorting moves by what they make possible later, a different size for each kind of piece.
- Fastest on processors with AVX-512, then AVX2. If the fast version does not compile, `setup.sh` builds a plain one.
- Something wrong? Please send the output of `python3 selftest.py` and the file `build.log`.

## Thanks

- **Lessons:** the law and the feeling were taught with the dataset [sf-4pc-datagen-80](https://huggingface.co/datasets/4pc-engine/sf-4pc-datagen-80) by **4pc-engine** on Hugging Face: boards of four-player chess with the scores of a four-player Stockfish. Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The boards were filtered and turned into lessons for HALO. The dataset itself is not in this package.
- **Openings:** `openings_4pc.txt`, 1,000 balanced positions from the [4pchess](https://github.com/obryanlouis/4pchess) project, MIT licence, (c) 2023 obryanlouis.
- Many ideas of his search and his memory are known from normal chess engines such as Stockfish and Ethereal. The code was written anew for four players.

## Licence

MIT, see `LICENSE`. Copyright (c) 2026 Alexis Kafantaris. The work of others keeps its own licence, see `THIRD_PARTY.md`: please keep both files when you pass HALO on.
