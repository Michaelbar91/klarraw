"""Worauf die Netze rechnen: CPU, Grafikeinheit oder NPU. Die beiden letzten ueber OpenVINO.

OpenVINO is optional: without it there is the CPU alone, through onnxruntime. A device other
than the CPU has to prove itself: its first tile is compared with the CPU's, and whatever goes
wrong with it, the work goes on on the CPU and the reason is kept."""

import os
import re
import threading
import time
from pathlib import Path

import numpy as np

from . import models, native

try:
    import openvino as ov
except ImportError:
    ov = None

NAMES = {"cpu": "CPU", "gpu": "Grafikeinheit", "npu": "NPU"}
NODES = {"gpu": ("/dev/dri", "renderD*"), "npu": ("/dev/accel", "accel*")}
# error against the CPU, relative to the spread of the test tile's values
TOLERANCE = 0.02

_core = None
_lock = threading.Lock()
doing = ""  # what takes long at the moment, for the interface


def core():
    global _core
    with _lock:
        if _core is None:
            _core = ov.Core()
            cache = models.data_dir() / "geraete"  # translated models: slow to make
            cache.mkdir(exist_ok=True)
            for d in ("GPU", "NPU"):
                try:
                    _core.set_property(d, {"CACHE_DIR": str(cache)})
                except Exception:  # noqa: BLE001 - no such plugin on this system
                    pass
        return _core


def structured(x):
    """The tile with stripes, squares and a slope of brightness laid over it. On an even tile the
    result hardly spreads, and the harmless rounding of half precision would look like a fault."""
    h, w = x.shape[2:]
    y, k = np.mgrid[:h, :w]
    slope = 0.2 + 1.2 * k / w
    squares = np.where((y // 64 + k // 64) % 2, 1.0, 0.5)
    stripes = np.where((y > h // 2) & (k // 8 % 2 == 1), 0.7, 1.0)
    return (x * (slope * squares * stripes)).astype(np.float32)


def short(error):
    """The telling line of an OpenVINO error, which come with a trail of source files."""
    lines = [s.strip() for s in str(error).splitlines()]
    lines = [s for s in lines if s and not re.match(r"(Exception from|Check .* failed at) ", s)]
    return (lines[-1] if lines else type(error).__name__)[:300]


def _missing(device):
    """Why a device is not to be had, as far as can be told, or ""."""
    folder, pattern = NODES[device]
    nodes = sorted(Path(folder).glob(pattern)) if os.name == "posix" else []
    if os.name == "posix" and not nodes:
        return f"{folder} ist nicht da. Bei Docker das Gerät an den Container durchreichen."
    if nodes and not any(os.access(n, os.R_OK | os.W_OK) for n in nodes):
        return f"Kein Zugriff auf {nodes[0]}"
    return "Gerät vorhanden, aber der Treiber meldet es nicht"


def available():
    """[{id, name, ok, note}]: note is the device's full name, or what is missing."""
    if ov is None:
        return [{"id": "cpu", "name": NAMES["cpu"], "ok": True, "note": ""}]
    out = []
    for d in NAMES:
        ok, note = d == "cpu", ""
        try:
            there = core().get_property(d.upper(), "AVAILABLE_DEVICES")
            if there or d == "cpu":
                ok, note = True, str(core().get_property(d.upper(), "FULL_DEVICE_NAME"))
        except Exception as e:  # noqa: BLE001 - drivers fail in many ways
            note = "" if d == "cpu" else short(e)
        if not ok:
            why = _missing(d)
            note = why if not note or "nicht" in why[:40] else f"{why}: {note}"
        out.append({"id": d, "name": NAMES[d], "ok": ok, "note": note})
    return out


class _Input:
    def __init__(self, name):
        self.name = name


class Session:
    """What the engines need of onnxruntime's InferenceSession, on any of the devices."""

    def __init__(self, weights, device="cpu", threads=0):
        self.weights, self.device, self.threads = weights, device, threads
        self.problem = ""
        self._made = {}
        self._name = core().read_model(weights).inputs[0].get_any_name()

    def get_inputs(self):
        return [_Input(self._name)]

    def _make(self, device, shape, full=False):
        m = core().read_model(self.weights)
        m.reshape({self._name: list(shape)})
        how = {"PERFORMANCE_HINT": "LATENCY"}
        # full precision on the CPU: some would pick a coarser one by themselves
        if device == "cpu" or full:
            how["INFERENCE_PRECISION_HINT"] = "f32"
        if device == "cpu":
            how["INFERENCE_NUM_THREADS"] = self.threads or native.cores()
        net = core().compile_model(m, device.upper(), how)
        ask = net.create_infer_request()
        return lambda x: np.array(ask.infer({0: x})[net.output(0)], dtype=np.float32)

    def _prove(self, x):
        """Translate for the device and hold a first result against the CPU's."""
        global doing
        doing = f"Modell wird für die {NAMES[self.device]} vorbereitet, beim ersten Mal kann das eine Weile dauern"
        try:
            test = structured(x)
            want = self._make("cpu", x.shape)(test)
            # half precision first, it is faster; the NPU has nothing else
            for full in (False, True) if self.device == "gpu" else (False,):
                run = self._make(self.device, x.shape, full)
                off = float(np.sqrt(np.mean((run(test) - want) ** 2)) / max(float(want.std()), 1e-9))
                if off < TOLERANCE:
                    return run
            raise RuntimeError(f"Ergebnis weicht um {off:.1%} von der CPU ab")  # NaN too
        finally:
            doing = ""

    def run(self, _names, feed):
        x = np.ascontiguousarray(feed[self._name])
        if self.device != "cpu":
            try:
                if x.shape not in self._made:
                    self._made[x.shape] = self._prove(x)
                out = self._made[x.shape](x)
                if np.isfinite(out).all():
                    return [out]
                raise RuntimeError("Das Gerät lieferte ungültige Werte")
            except Exception as e:  # noqa: BLE001
                self.problem = f"{NAMES[self.device]} ging nicht, die CPU hat gerechnet: {short(e)}"
                self.device, self._made = "cpu", {}
        if x.shape not in self._made:
            self._made[x.shape] = self._make("cpu", x.shape)
        return [self._made[x.shape](x)]


def measure(weights, shape, device, threads=0, seconds=4.0):
    """Seconds per tile on a device -> {seconds, problem}."""
    x = np.random.default_rng(1).normal(0.2, 0.03, shape).astype(np.float32)
    s = Session(weights, device, threads)
    feed = {s.get_inputs()[0].name: x}
    s.run(None, feed)
    times, end = [], time.monotonic() + seconds
    while not s.problem and (len(times) < 3 or time.monotonic() < end):
        t = time.monotonic()
        s.run(None, feed)
        times.append(time.monotonic() - t)
    return {"seconds": round(float(np.median(times)), 3) if times else None, "problem": s.problem}
