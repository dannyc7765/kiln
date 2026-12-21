# Puts the project venv and, on Windows, the winget LLVM-MinGW toolchain on PATH.
#   source scripts/env.sh
_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
for _d in "$_root/.venv/Scripts" "$_root/.venv/bin" \
          "${LOCALAPPDATA:+$(cygpath -u "$LOCALAPPDATA" 2>/dev/null)}"/Microsoft/WinGet/Packages/MartinStorsjo.LLVM-MinGW*/llvm-mingw*/bin; do
  [ -d "$_d" ] && PATH="$_d:$PATH"
done
export PATH PYTHONUTF8=1
unset _root _d
