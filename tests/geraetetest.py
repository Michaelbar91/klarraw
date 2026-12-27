"""Im Docker-Image, ohne NPU und Grafikeinheit: Laden Intels Treiber, und uebersetzt der
NPU-Compiler die Vorgabemodelle und die zum Vergroessern fuer die NPU der Core Ultra 100 und 200S (3720)?"""

import ctypes
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from klarraw import devices, engines, models, upscale  # noqa: E402

LIB = Path("/usr/lib/x86_64-linux-gnu")


def main():
    for lib in ("libze_loader.so.1", "libze_intel_npu.so.1", "libOpenCL.so.1", "intel-opencl/libigdrcl.so"):
        ctypes.CDLL(str(LIB / lib))
        print("lädt:", lib)
    missing = subprocess.run(["ldd", str(LIB / "libopenvino_intel_npu_compiler.so")], capture_output=True, text=True).stdout
    assert "not found" not in missing, missing
    print(devices.available())
    bad = 0
    for model, kind, shape in (
        ("okeinla", "bayer", (1, 4, 512, 512)),
        ("greycard-best", "xtrans", (1, 1, 1008 + 2 * engines.MARGIN, 1008 + 2 * engines.MARGIN)),
        *((m, "x4", (1, 3, upscale.TILE, upscale.TILE)) for m in models.UPSCALERS),
        ("nerve", "x2", (1, 3, upscale.TILE, upscale.TILE)),
    ):
        models.fetch(model)
        net = devices.ov.Core().read_model(models.weights(model, kind))
        net.reshape({net.inputs[0].get_any_name(): list(shape)})
        t = time.time()
        try:
            devices.ov.Core().compile_model(
                net, "NPU", {"NPU_PLATFORM": "3720", "NPU_COMPILER_TYPE": "PLUGIN", "PERFORMANCE_HINT": "LATENCY"}
            )
            print(f"{model} {kind} {shape}: übersetzt in {time.time() - t:.0f} s", flush=True)
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"{model} {kind} {shape}: {e}", flush=True)
    return bad


if __name__ == "__main__":
    sys.exit(main())
