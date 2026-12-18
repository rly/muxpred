#!/bin/bash
# Build libmuxpred into the Python package. The range decoder uses NEON, so this builds on arm64 only.
set -euo pipefail
cd "$(dirname "$0")"
OUT=python/muxpred/lib
mkdir -p "$OUT"
case "$(uname -s)" in
  Darwin) EXT=dylib; SHARED="-dynamiclib" ;;
  *) EXT=so; SHARED="-shared" ;;
esac
if [ "$(uname -m)" != "arm64" ] && [ "$(uname -m)" != "aarch64" ]; then
  echo "muxpred's range decoder uses NEON and builds on arm64 only" >&2
  exit 1
fi
${CC:-cc} -O3 -fPIC $SHARED -o "$OUT/libmuxpred.$EXT" c/npxfast.c c/npxpred.c c/rc.c -lpthread
echo "built $OUT/libmuxpred.$EXT"
