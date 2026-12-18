"""ctypes bindings to libmuxpred (built by build.sh)."""
import ctypes
import sys
from pathlib import Path

_EXT = "dylib" if sys.platform == "darwin" else "so"
LIB_PATH = Path(__file__).resolve().parent / "lib" / f"libmuxpred.{_EXT}"
if not LIB_PATH.exists():
    raise ImportError(f"{LIB_PATH} not found; run build.sh in the muxpred repository")

P_ = ctypes.c_void_p
I32, I64, U32 = ctypes.c_int32, ctypes.c_int64, ctypes.c_uint32
lib = ctypes.CDLL(str(LIB_PATH))

# npxfast.c
lib.npx_lpc_stats.argtypes = [P_, I64, I32, I32, P_, P_]
lib.npx_s2_stats.argtypes = [P_, I32, I32, P_, I64, I32, I32, I32, P_, P_, P_]
lib.npx_s1_resid.argtypes = [P_, I64, I32, P_, I32, I32, P_, P_]
lib.npx_s2_resid.argtypes = [P_, P_, I64, I32, P_, P_, P_, P_, P_, I32, P_]
lib.npx_decode3.argtypes = [P_, I64, P_, I32, I32, P_, P_, P_, P_, P_, P_, I32, I32, P_]
# npxpred.c
lib.npx_residuals.argtypes = [P_, I64, I32, P_, I32, I32, P_, P_, I32, P_, P_]
lib.npx_decode.argtypes = [P_, I64, I32, P_, I32, I32, P_, I32, P_, P_, I32, P_, P_]
lib.npx_decode2.argtypes = [P_, I64, I32, P_, I32, I32, P_, P_, P_, P_, P_, I32, P_, P_, I32, P_, P_]
# rc.c
lib.rc_encode.restype = I64
lib.rc_encode.argtypes = [P_, I32, I64, ctypes.c_int, P_, U32, P_, I64, P_]
lib.rc_decode.argtypes = [P_, P_, I32, I64, ctypes.c_int, P_, U32, P_]
lib.rc_decode_fast.argtypes = [P_, P_, I32, I64, P_, U32, P_, I32]
