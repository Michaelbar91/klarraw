"""Worauf die Netze rechnen: CPU, Grafikeinheit oder NPU. Die beiden letzten ueber OpenVINO.

OpenVINO is optional: without it there is the CPU alone, through onnxruntime. A device other
than the CPU has to prove itself: its first tile is compared with the CPU's, and whatever goes
wrong with it, the work goes on on the CPU and the reason is kept."""

import os
import re
import threading
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import models, native

try:
    import openvino as ov
except ImportError:
    ov = None

NAMES = {"cpu": "CPU", "gpu": "Grafikeinheit", "npu": "NPU", "max": "Max-Leistung (NPU + CPU)"}
NODES = {"gpu": ("/dev/dri", "renderD*"), "npu": ("/dev/accel", "accel*")}
# error against the CPU, relative to the spread of the test tile's values
TOLERANCE = 0.02

_core = None
_lock = threading.Lock()
doing = ""  # what takes long at the moment, for the interface
_engaged = 0  # pictures the CPU is finishing right now


@contextmanager
def engaged():
    """While this lasts the CPU has work of its own and does not take tiles beside the NPU."""
    global _engaged
    with _lock:
        _engaged += 1
    try:
        yield
    finally:
        with _lock:
            _engaged -= 1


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


def sample(shape):
    """A tile to measure with: even brightness and noise."""
    x = np.random.default_rng(1).normal(0.2, 0.03, shape).astype(np.float32)
    if shape[1] == 7:  # KlarRaw 2: one plane per colour, which colour a pixel measures, the noise
        y, k = np.mgrid[: shape[2], : shape[3]]
        x[:, 3:6] = np.stack([y % 2 + k % 2 == c for c in range(3)])
        x[:, :3] *= x[:, 3:6]
        x[:, 6] = 0.3
    return x


def structured(x):
    """The tile with stripes, squares and a slope of brightness laid over it. On an even tile the
    result hardly spreads, and the harmless rounding of half precision would look like a fault."""
    h, w = x.shape[2:]
    y, k = np.mgrid[:h, :w]
    slope = 0.2 + 1.2 * k / w
    squares = np.where((y // 64 + k // 64) % 2, 1.0, 0.5)
    stripes = np.where((y > h // 2) & (k // 8 % 2 == 1), 0.7, 1.0)
    out = (x * (slope * squares * stripes)).astype(np.float32)
    if x.shape[1] == 7:  # only its first planes are brightness, and 1 is white
        out[:, :3], out[:, 3:] = np.minimum(out[:, :3], 1), x[:, 3:]
    return out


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
    for d in ("cpu", "gpu", "npu"):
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
    ok = out[-1]["ok"]
    note = "NPU und CPU teilen sich die Kacheln, und das nächste Bild beginnt schon, während die CPU das vorige fertigstellt" if ok else ""
    out.append({"id": "max", "name": NAMES["max"], "ok": ok, "note": note})
    return out


class _Input:
    def __init__(self, name):
        self.name = name


class _Tile:
    def __init__(self, key, x):
        self.key, self.x, self.out, self.error, self.done = key, x, None, None, threading.Event()


class Session:
    """What the engines need of onnxruntime's InferenceSession, on any of the devices. `max` is
    the NPU with the CPU beside it."""

    probe = None  # what the device proves itself on, instead of its first tile

    def __init__(self, weights, device="cpu", threads=0):
        self.weights, self.device, self.threads = weights, device, threads
        self.problem = ""
        self.off = None  # by how much a device differed from the CPU
        self._made, self._cpu, self._cpu_lock = {}, {}, threading.Lock()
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
        device = "npu" if self.device == "max" else self.device
        doing = f"Modell wird für die {NAMES[device]} vorbereitet, beim ersten Mal kann das eine Weile dauern"
        try:
            probe = x if self.probe is None else self.probe
            # KlarRaw 2 adds next to nothing to a black tile: any rounding would look like a fault
            test = structured(sample(x.shape) if x.shape[1] == 7 else probe)
            want = self._on_cpu(test)
            if self.device != "max":
                self._cpu = {}  # not needed again
            # half precision first, it is faster; the NPU has nothing else
            for full in (False, True) if device == "gpu" else (False,):
                run = self._make(device, x.shape, full)
                off = float(np.sqrt(np.mean((run(test) - want) ** 2)) / max(float(want.std()), 1e-9))
                if off < TOLERANCE:
                    self.off = off
                    return run
            raise RuntimeError(f"Ergebnis weicht um {off:.1%} von der CPU ab")  # NaN too
        finally:
            doing = ""

    def _on_cpu(self, x):
        with self._cpu_lock:  # a request takes one tile at a time
            if x.shape not in self._cpu:
                self._cpu[x.shape] = self._make("cpu", x.shape)
            return self._cpu[x.shape](x)

    def _on_device(self, x):
        if self.device != "cpu":
            try:
                if x.shape not in self._made:
                    self._made[x.shape] = self._prove(x)
                out = self._made[x.shape](x)
                if np.isfinite(out).all():
                    return out
                raise RuntimeError("Das Gerät lieferte ungültige Werte")
            except Exception as e:  # noqa: BLE001
                name = NAMES["npu" if self.device == "max" else self.device]
                self.problem = f"{name} ging nicht, die CPU hat gerechnet: {short(e)}"
                self.device, self._made = "cpu", {}
        return self._on_cpu(x)

    def run(self, _names, feed):
        return [self._on_device(np.ascontiguousarray(feed[self._name]))]

    def stream(self, jobs):
        """(key, feed) after (key, feed) -> (key, result), in the same order. The device works
        ahead while the caller deals with the last result; with `max` the CPU takes tiles, too."""
        jobs = ((key, np.ascontiguousarray(feed[self._name])) for key, feed in jobs)
        for key, x in jobs:  # the first alone: the device proves itself on it
            yield key, self._on_device(x)
            if self.device != "cpu":
                break
        else:
            return
        both = self.device == "max"
        change, waiting, closing = threading.Condition(), deque(), False

        def take(helper):
            with change:
                while True:
                    if waiting and not (helper and _engaged):
                        return waiting.popleft()
                    if closing:
                        return None
                    change.wait(0.05 if helper and waiting else None)

        def work(helper):
            while tile := take(helper):
                try:
                    tile.out = self._on_cpu(tile.x) if helper else self._on_device(tile.x)
                except BaseException as e:  # noqa: BLE001 - raised again where the result is awaited
                    tile.error = e
                tile.x = None
                tile.done.set()

        hands = [threading.Thread(target=work, args=(h,), daemon=True) for h in ((False, True) if both else (False,))]
        for t in hands:
            t.start()
        order, more = deque(), True
        try:
            while True:
                while more and len(order) < (6 if both else 3):
                    job = next(jobs, None)
                    if job is None:
                        more = False
                        break
                    order.append(_Tile(*job))
                    with change:
                        waiting.append(order[-1])
                        change.notify_all()
                if not order:
                    return
                tile = order.popleft()
                tile.done.wait()
                if tile.error:
                    raise tile.error
                yield tile.key, tile.out
        finally:
            with change:
                closing = True
                waiting.clear()
                change.notify_all()
            for t in hands:
                t.join()


def measure(weights, shape, device, threads=0, seconds=4.0, stop=lambda: False):
    """Time tiles on a device -> {seconds per tile, problem, off: difference from the CPU,
    prepare: seconds until the first tile was done}."""
    x = sample(shape)
    t0 = time.monotonic()
    s = Session(weights, device, threads) if ov else _Plain(weights, threads)
    feed = {s.get_inputs()[0].name: x}
    marks, end = [], [0.0]

    def tiles():
        while not stop() and (len(marks) < 6 or time.monotonic() < end[0]):
            yield None, feed

    for _ in s.stream(tiles()):
        marks.append(time.monotonic())
        end[0] = end[0] or marks[0] + seconds
        if s.problem:
            break
    # the first tile holds the preparation, the second and third fill the pipe
    per = (marks[-1] - marks[2]) / (len(marks) - 3) if len(marks) > 3 and not s.problem else None
    return {"seconds": per and round(per, 3), "problem": s.problem, "off": s.off,
            "prepare": round(marks[0] - t0, 1) if marks else None}  # fmt: skip


class _Plain:
    """Without OpenVINO: onnxruntime on the CPU, for `measure`."""

    problem, off = "", None

    def __init__(self, weights, threads):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = threads or native.cores()
        self.net = ort.InferenceSession(weights, so, providers=["CPUExecutionProvider"])
        self.get_inputs = self.net.get_inputs

    def stream(self, jobs):
        for key, feed in jobs:
            yield key, self.net.run(None, feed)[0]
