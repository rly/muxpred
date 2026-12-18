#!/bin/bash
# Build libmuxpred into the Python package.
set -euo pipefail
cd "$(dirname "$0")"
OUT=python/muxpred/lib
mkdir -p "$OUT"
case "$(uname -s)" in
  Darwin) EXT=dylib; SHARED="-dynamiclib" ;;
  *) EXT=so; SHARED="-shared" ;;
esac
${CC:-cc} -O3 -fPIC $SHARED -o "$OUT/libmuxpred.$EXT" c/npxfast.c c/npxpred.c c/rc.c -lpthread
echo "built $OUT/libmuxpred.$EXT"
