#!/usr/bin/env bash
# setup.sh - builds HALO for this computer and tests him. Everything stays in this folder (./lib), nothing else on the computer changes
# except Python packages that are missing (numpy, maturin).
#   bash setup.sh
# Needs: Python 3.8 or newer with pip, and Rust (https://rustup.rs). Works on Linux and macOS.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
say() { printf '\n== %s\n' "$*"; }
die() { printf '\nFAILED: %s\n' "$*" >&2; exit 1; }
PY="${PYTHON:-python3}"
command -v "$PY" >/dev/null || die "$PY not found"
# on GitHub the engine's source is one packed file and the nets lie beside the scripts: put them where they belong
if [ ! -f chess4mm/Cargo.toml ]; then { [ -f chess4mm.tar.xz ] && tar -xJf chess4mm.tar.xz && [ -f chess4mm/Cargo.toml ]; } || die "the engine's source is missing: neither the folder chess4mm nor a good chess4mm.tar.xz is here"; fi
[ -f nets ] && rm -f nets
mkdir -p nets
for n in law feel finger; do [ -f "nets/halo_8.$n.npz" ] || cp "halo_8.$n.npz" nets/ 2>/dev/null || die "the file halo_8.$n.npz is missing"; done
[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
command -v cargo >/dev/null || die "Rust not found. Install it with:  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh   then run  bash setup.sh  again"
"$PY" -m pip --version >/dev/null 2>&1 || die "pip is missing for $PY"
# newer pips want --break-system-packages for the system's Python, older ones do not know it
pipi() { "$PY" -m pip install -q "$@" >/dev/null 2>&1 || "$PY" -m pip install -q --break-system-packages "$@" >/dev/null 2>&1 || "$PY" -m pip install -q --user "$@"; }
for m in numpy maturin; do "$PY" -c "import $m" 2>/dev/null || "$PY" -m "$m" --version >/dev/null 2>&1 || { say "installing $m"; pipi "$m"; }; done
"$PY" -c "import numpy" || die "numpy could not be installed"
"$PY" -m maturin --version >/dev/null 2>&1 || die "maturin could not be installed ($PY -m pip install maturin)"

say "Building HALO ($(rustc --version), $("$PY" --version 2>&1)). This takes 1 to 3 minutes"
FLAGS="-C target-cpu=native"
export PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1      # (a Python newer than the bridge between Rust and Python knows is fine too)
minor=$(rustc --version | sed -E 's/^rustc [0-9]+\.([0-9]+).*/\1/')
# Rust only knows the 512 bit instructions from 1.89 on
if [ "$minor" -lt 89 ] && grep -qs avx512f /proc/cpuinfo; then FLAGS="$FLAGS -C target-feature=-avx512f"; echo "(Rust before 1.89: built without AVX-512. 'rustup update' makes HALO faster on this computer)"; fi
build() { rm -rf wheels; (cd chess4mm && RUSTFLAGS="$FLAGS" "$PY" -m maturin build --release -i "$PY" -o ../wheels "$@") > build.log 2>&1; }
build || { echo "the fast version did not compile (see build.log), trying the plain one"; build --features plain; } || { tail -30 build.log; die "HALO did not compile. Please send build.log to Alexis"; }
rm -rf lib; "$PY" -m pip install -q --no-deps --target lib wheels/*.whl >/dev/null 2>&1 || "$PY" -m pip install -q --no-deps --break-system-packages --target lib wheels/*.whl || die "the engine could not be unpacked into ./lib"
rm -rf wheels; cat chess4mm/src/*.rs chess4mm/src/*/*.rs | cksum > lib/built_from

say "Testing"
"$PY" selftest.py
