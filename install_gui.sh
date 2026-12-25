#!/usr/bin/env bash
# install_gui.sh - puts HALO into the 4PlayerChess window.
#   ./install_gui.sh                          the window is in ~/4PlayerChess
#   ./install_gui.sh /path/to/4PlayerChess    it is somewhere else
#   ./install_gui.sh --back [folder]          the window gets its old engine back
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"; HERE="$PWD"; PY="${PYTHON:-python3}"
BACK=0; if [ "${1:-}" = "--back" ]; then BACK=1; shift; fi
GUI="${1:-$HOME/4PlayerChess}"; MAIN="$GUI/gui/main.py"
if [ ! -f "$MAIN" ]; then echo "I can't find the window in $GUI. Tell me where it is:  ./install_gui.sh /path/to/4PlayerChess"; exit 1; fi
NEW="$(cat chess4mm/src/*.rs chess4mm/src/*/*.rs 2>/dev/null | cksum)"
if [ $BACK = 0 ] && { [ "$(cat lib/built_from 2>/dev/null)" != "$NEW" ] || ! "$PY" selftest.py >/dev/null 2>&1; }; then bash ./setup.sh || exit 1; fi      # (built again when the engine has changed)
"$PY" - "$MAIN" "$HERE/halo_gui" $BACK <<'PYTHON'
import os, re, shutil, subprocess, sys, time
main, halo, back = sys.argv[1], sys.argv[2], sys.argv[3] == '1'; s = open(main, encoding='utf-8').read(); L = re.compile(r"^(\s*ENGINE_PATH\s*=\s*)(['\"])(.*?)\2[^\n]*$", re.M); m = L.search(s)
if not m: sys.exit(f'There is no ENGINE_PATH line in {main}. Nothing was changed.')
now = m.group(3); old = re.search(r"# HALO, before: (.*)$", m.group(0)); old = old.group(1).strip() if old else now
if back:
    if now == old: sys.exit('HALO is not in this window. Nothing was changed.')
    line = f'{m.group(1)}{old!r}'
else:
    line = f'{m.group(1)}{halo!r}   # HALO, before: {old}'
    if not os.path.exists(main + '.before_halo'): shutil.copy2(main, main + '.before_halo')
    # the engine is built for this Python: the window must start him with the same one
    h = open(halo, encoding='utf-8').read().split('\n'); h[0] = '#!' + (sys.executable + ' -SE' if ' ' not in sys.executable else '/usr/bin/env python3'); open(halo, 'w', encoding='utf-8').write('\n'.join(h)); os.chmod(halo, 0o755)
    ask = [halo, 'move', '--sims', '50', '--turn', '0', '--castling', 'rKrQbKbQyKyQgKgQ', '--fen4', '3yRyNyByKyQyByNyR3/3yPyPyPyPyPyPyPyP3/14/bRbP10gPgR/bNbP10gPgN/bBbP10gPgB/bQbP10gPgK/bKbP10gPgQ/bBbP10gPgB/bNbP10gPgN/bRbP10gPgR/14/3rPrPrPrPrPrPrPrP3/3rRrNrBrQrKrBrNrR3']
    for i in range(3): t = time.time(); r = subprocess.run(ask, capture_output=True, text=True); t = time.time() - t
    if 'move=' not in r.stdout: sys.exit('HALO gives no move here, so I left the window as it is:\n' + r.stderr[-800:])
s = s[:m.start()] + line + s[m.end():]
if not back: s = re.sub(r'singleShot\((?:300|400), self\.autoEnginePlay\)', 'singleShot(20, self.autoEnginePlay)', s)      # the window waited 0.3 to 0.4 seconds before every move of the engine
# you move all four colours yourself, HALO moves when you press "Engine move"; the new button "Auto" lets him play Blue and Green by himself
if not back and 'self.autoButton' not in s:
    for b in ('deepButton', 'analyzeButton', 'engineButton'):
        k = re.search(r"            self\.horizontalLayout\.addWidget\(self\." + b + r"\)\n        except:\n            pass\n", s)
        if k: break
    d = re.search(r"    def autoEnginePlay\(self\):\n(?:        \"\"\".*?\"\"\"\n)?", s, re.S)
    if k and d and k.end() < d.start():
        s = s[:d.end()] + "        if not self.autoButton.isChecked():  # HALO: he moves only when you ask him\n            return\n" + s[d.end():]
        s = s[:k.end()] + """
        self.autoButton = QPushButton('Auto: off')  # HALO
        self.autoButton.setCheckable(True)
        self.autoButton.setToolTip('On: the engine plays Blue and Green by itself. Off: it only moves when you press "Engine move"')
        self.autoButton.toggled.connect(lambda on: self.autoButton.setText('Auto: on' if on else 'Auto: off'))
        self.autoButton.toggled.connect(lambda on: self.autoEnginePlay())
        try:
            self.horizontalLayout.addWidget(self.autoButton)
        except:
            pass
""" + s[k.end():]
    else: print('(I could not add the button "Auto": this window is different from the one I know. The engine plays Blue and Green by itself, as before.)')
open(main, 'w', encoding='utf-8').write(s)
print(f'The window has its old engine back: {old}' if back else f'HALO is in the window now. A whole move takes him {t:.2f} seconds on this computer.\n\nStart it:   cd {os.path.dirname(os.path.dirname(main))} && python3 4pc.py\nStronger:   HALO_TIME=3 python3 4pc.py      (3 seconds a move instead of 1)\nFaster:     HALO_TIME=0.1 python3 4pc.py\nGo back:    ./install_gui.sh --back')
PYTHON
