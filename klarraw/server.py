"""Lokaler Webserver: Oberflaeche, Ordnerwahl, Stapel, Vergleich. Nur Standardbibliothek."""

import ipaddress
import json
import os
import re
import secrets
import string
import subprocess
import sys
import threading
import time
import traceback
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from . import __version__, bench, devices, dng, engines, models, native, pipeline, rawio, render, report, upscale, watch

WEB = Path(__file__).with_name("web")
COMPARE = 832  # side of the compared crop


class Refused(Exception):
    pass


def roots():
    """Folders the interface may browse: KLARRAW_ROOTS (a path list, for a server or a
    container), else the whole computer."""
    given = [Path(p).resolve() for p in os.environ.get("KLARRAW_ROOTS", "").split(os.pathsep) if p]
    if given:
        there = [p for p in given if p.is_dir()]
        if not there:
            raise Refused("Es ist kein Bilderordner eingebunden: " + ", ".join(map(str, given)))
        return there
    if sys.platform == "win32":
        return [Path(f"{d}:\\") for d in string.ascii_uppercase if os.path.exists(f"{d}:\\")]
    return [Path("/")]


def allowed(path):
    p = Path(path).expanduser()
    if not p.is_absolute():
        raise Refused("Bitte einen vollständigen Pfad angeben")
    p = p.resolve()
    if os.environ.get("KLARRAW_ROOTS") and not any(p == r or r in p.parents for r in roots()):
        raise Refused("Dieser Ordner ist nicht freigegeben")
    return p


def is_raw(p):
    return p.suffix.lower() in rawio.EXTENSIONS and not p.name.startswith(".")


def new_raw(name):
    """A RAW file that is not one of our own results, which are DNGs too."""
    return is_raw(Path(name)) and not re.search(r"-KlarRaw(-\d+)?\.dng$", name, re.I)


def raws_in(folder, recursive=False, skip=None):
    out = []
    for base, dirs, files in os.walk(folder):
        dirs[:] = sorted(
            d for d in dirs if not d.startswith((".", "$", "@")) and Path(base, d) != skip
        )
        out += [Path(base, n) for n in sorted(files, key=str.lower) if is_raw(Path(n))]
        if not recursive:
            break
    return [p for p in out if new_raw(p.name)]


def known_host(name):
    """In the home network: an address, or a name nobody can register in the public DNS. Other
    names belong in KLARRAW_HOSTS, else any web page could point its own name at this server."""
    more = [h.strip().lower() for h in os.environ.get("KLARRAW_HOSTS", "").split(",")]
    if "." not in name or name in more:
        return True
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return name.endswith((".local", ".lan", ".home", ".internal", ".home.arpa", ".fritz.box"))


_caffeine = None


def awake(on):
    """Keep the computer from going to sleep in the middle of a batch."""
    global _caffeine
    if sys.platform == "darwin":
        if on:
            _caffeine = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
        elif _caffeine:
            _caffeine.terminate()
            _caffeine.wait()
            _caffeine = None
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


def picture(p):
    """A finished picture for enlarging, not one of our enlarged ones."""
    return p.suffix.lower() in upscale.KINDS and not p.name.startswith(".") and not re.search(r"-[24]x(-\d+)?\.(jpg|tif)$", p.name, re.I)


class Batch:
    """One batch at a time, on one thread. What it does with its items is up to `work`."""

    def __init__(self):
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = None
        self.state = {"running": False, "items": [], "message": ""}

    def start(self, files, src, out, work):
        self.begin([{"name": str(p.relative_to(src)), "state": "wartet", "progress": 0} for p in files], work, out=str(out))

    def begin(self, items, work, **more):
        with self.lock:
            if self.thread and self.thread.is_alive():
                raise Refused("Es läuft bereits ein Stapel")
            self.stop.clear()
            self.state = {
                "running": True, "started": time.time(), "message": "", "items": items, **more,
            }  # fmt: skip
            self.thread = threading.Thread(
                target=self._run, args=(work,), daemon=True
            )
            self.thread.start()

    def _run(self, work):
        items = self.state["items"]
        try:
            while not BUSY.acquire(timeout=0.3):
                if self.stop.is_set():
                    for i in items:
                        i["state"] = "abgebrochen"
                    return
                self.state["message"] = "Wartet, bis die Überwachung ihr Bild fertig hat" if WATCH.state["running"] else "Wartet, bis die laufende Berechnung fertig ist"
            try:
                self.state.update(message="", started=time.time())
                with working():
                    work(items, self.stop.is_set)
            finally:
                BUSY.release()
        except Exception as e:
            log(traceback.format_exc())
            self.state["message"] = f"Unerwarteter Fehler: {e}"
        finally:
            self.state["message"] = "" if self.state["message"].startswith("Wartet") else self.state["message"]
            self.state["finished"] = time.time()
            self.state["running"] = False
            WATCH.wake.set()


def batching():
    return any(b.state["running"] for b in (BATCH, ENLARGE, BENCH))


@contextmanager
def working():
    """Around a batch, with BUSY held."""
    _frame.clear()
    awake(True)
    try:
        yield
    finally:
        awake(False)
        _used[0] = time.monotonic()


def carry_out(jobs, settings, stop, existing="skip", done=lambda path, item: None):
    """Process (RAW file, result, item for the interface) one after the other; `done` hears of
    every finished item. At full power the CPU finishes one picture while the next one is
    already being denoised. Afterwards a text file beside the results says how it went."""
    pool = ThreadPoolExecutor(1) if settings.device == "max" else None
    last, pixels, taken = None, 0, set()
    reports = {}  # folder of the results -> RAW -> item

    def over(path, folder, item):
        item["ended"] = time.time()
        reports.setdefault(folder, {})[path] = item
        done(path, item)

    def rest(begun, path, dst, item):
        with told(path, item):
            r = pipeline.finish(begun, path, dst, settings, stop)
            item.update(state="fertig", progress=1, out=str(dst), **r)
            notes = [r["problem"], r["warning"] and f"Metadaten nicht übernommen: {r['warning']}"]
            item["note"] = ". ".join(n for n in notes if n)
            if r["problem"]:
                log(f"{path.name}: {r['problem']}")
        over(path, dst.parent, item)

    try:
        for path, dst, item in jobs:
            if stop():
                item["state"] = "abgebrochen"
                over(path, dst.parent, item)
                continue
            if existing == "skip" and (dst.exists() or dst in taken):
                item.update(state="übersprungen", progress=1, note="Ergebnis gibt es schon")
                over(path, dst.parent, item)
                continue
            n = 2
            while dst in taken or existing == "number" and dst.exists():
                dst = dst.with_name(f"{path.stem}-KlarRaw-{n}.dng")
                n += 1
            taken.add(dst)
            if last and not room(pixels):
                last.result()
            item.update(state="läuft", started=time.time())
            begun = None
            with told(path, item):
                begun = pipeline.begin(path, settings, lambda d, t, i=item: i.update(progress=round(d / t * 0.8, 3)), stop)
            if last:
                last.result()  # never more than two pictures in memory
                last = None
            if begun is None:
                over(path, dst.parent, item)
                continue
            pixels = begun.clean.shape[0] * begun.clean.shape[1]
            if pool:
                last = pool.submit(rest, begun, path, dst, item)
            else:
                rest(begun, path, dst, item)
            del begun
    finally:
        if pool:
            pool.shutdown(wait=True)
        for folder, items in reports.items():
            try:
                if any(p.parent.is_dir() for p in items):  # else the drive is gone
                    report.write(folder, {p.name: i for p, i in items.items()})
            except OSError as e:
                log(f"Bericht in {folder}: {e}")


def enlarge(files, out, items, settings, existing, stop):
    """The finished pictures one after the other, and the text file on them."""
    taken, reports = set(), {}
    for path, item in zip(files, items):
        folder = out or beside(path)
        dst, n = folder / (path.stem + settings.suffix), 2
        if stop():
            item["state"] = "abgebrochen"
        elif existing == "skip" and dst.exists() and dst not in taken:
            item.update(state="übersprungen", progress=1, note="Ergebnis gibt es schon")
        else:
            # one.jpg and one.tif would have the same result
            while dst in taken or existing == "number" and dst.exists():
                dst = dst.with_stem(f"{path.stem}-{settings.scale}x-{n}")
                n += 1
            taken.add(dst)
            item.update(state="läuft", started=time.time())
            with told(path, item):
                dims = upscale.size(path)
                if dims and free_memory(upscale.need(*dims, settings)) < upscale.need(*dims, settings):
                    raise MemoryError
                r = upscale.process(path, dst, settings, lambda d, t, i=item: i.update(progress=round(d / t * 0.95, 3)), stop)
                notes = [r["problem"], r["hint"], r["warning"] and f"Metadaten nicht übernommen: {r['warning']}"]
                item.update(state="fertig", progress=1, out=str(dst), note=". ".join(n for n in notes if n), **r)
        item["ended"] = time.time()
        reports.setdefault(folder, {})[f"{path.name} ({settings.scale}x)"] = item
    for folder, done in reports.items():
        try:
            report.write(folder, done)
        except OSError as e:
            log(f"Bericht in {folder}: {e}")


def beside(path):
    """Where results go when no folder is given."""
    return path.parent if path.parent.name == "KlarRaw" else path.parent / "KlarRaw"


@contextmanager
def told(path, item):
    """What went wrong with a picture goes into its item. `again`: it is worth another try."""
    try:
        yield
    except engines.Stopped:
        item["state"] = "abgebrochen"
    except rawio.Unsupported as e:
        item.update(state="Fehler", note=str(e))
    except MemoryError:
        item.update(state="Fehler", note="Zu wenig Arbeitsspeicher für dieses Bild")
    except OSError as e:  # full or missing drive, file still being written
        log(traceback.format_exc())
        item.update(state="Fehler", note=str(e) or type(e).__name__, again=True)
    except Exception as e:
        log(traceback.format_exc())
        item.update(state="Fehler", note=str(e) or type(e).__name__)


def free_memory(unknown, folder="/sys/fs/cgroup"):
    """Bytes there are for the program, or `unknown`."""
    free = []
    try:
        free.append(int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) * 1024)
        limit = Path(folder, "memory.max").read_text().strip()
        if limit != "max":
            cache = int(re.search(r"^inactive_file (\d+)", Path(folder, "memory.stat").read_text(), re.M)[1])
            free.append(int(limit) - int(Path(folder, "memory.current").read_text()) + cache)
    except (OSError, TypeError, ValueError):
        pass
    return min(free, default=unknown)


def room(pixels, folder="/sys/fs/cgroup"):
    """Is there memory for a second picture of this size beside the first?"""
    return free_memory(ROOM * pixels + 1, folder) > ROOM * pixels


ROOM = 45  # bytes per pixel, see the memory taken by pipeline.begin


class Watch:
    """New pictures in a folder and the folders in it are processed by themselves."""

    KEYS = ("on", "folder", "out", "device", "every", "existing", "settings")

    def __init__(self):
        self.lock = threading.RLock()  # the ledger and its file
        self.wake, self.stop = threading.Event(), threading.Event()
        self.thread, self.ledger, self.version = None, None, 0
        self.success = False
        self.next = 0.0  # when to go through the folders again
        self.state = {
            "on": False, "folder": "", "out": "", "device": "cpu", "every": 15, "existing": False, "settings": {},
            "running": False, "items": [], "message": "", "looked": 0, "waiting": 0, "copying": 0,
        }  # fmt: skip

    def file(self):
        return models.data_dir() / "ueberwachung.json"

    def _save(self):
        known = self.ledger.known if self.ledger else {}
        watch.write(self.file(), {**{k: self.state[k] for k in self.KEYS}, "known": known})
        if self.ledger:
            self.ledger.changed = False

    def _ledger(self, known=None):
        return watch.Ledger(self.state["folder"], self.state["out"], new_raw, known)

    def resume(self):
        """After a start of the program: go on where it was."""
        d = watch.read(self.file())
        self.state.update({k: d[k] for k in self.KEYS if k in d})
        if self.state["on"]:
            self.ledger = self._ledger(d.get("known"))
            self.now()

    def now(self):
        """Look right away."""
        self.next = 0.0
        if not (self.thread and self.thread.is_alive()):
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
        self.wake.set()

    def set(self, **new):
        """Switch on, or change something while it is on."""
        with self.lock:
            fresh = not self.state["on"] or str(new["folder"]) != self.state["folder"] or not self.ledger
            was = dict(self.state)
            self.state.update(new, on=True, message="")
            try:
                ledger = self._ledger() if fresh else self.ledger
                ledger.out = Path(new["out"]) if new["out"] else None
                if new["existing"]:
                    ledger.forget_baseline()
                elif fresh:
                    ledger.baseline()
            except OSError:
                self.state.update(was)
                raise
            if fresh:
                self.state["items"] = []
            self.ledger = ledger
            self.version += 1
            self.stop.clear()
            self._save()
        self.now()

    def off(self):
        with self.lock:
            self.state.update(on=False, message="", copying=0)
            self.version += 1
            self.stop.set()
            self._save()
        self.wake.set()

    def _run(self):
        """Asleep nearly all the time: until the next look, or until a file just being copied
        may be complete."""
        pause = 0
        while True:
            self.wake.wait(pause)
            self.wake.clear()
            pause = None
            if not self.state["on"]:
                continue
            try:
                if time.monotonic() >= self.next:
                    self._look()
                ready = self._ready()
                self.state["message"] = ""
                if ready and not batching():
                    if self._work():
                        self.next = 0.0  # whoever copies pictures often copies more
                    pause = 1
                    continue
            except OSError as e:
                self.state["message"] = f"Der Ordner ist gerade nicht erreichbar: {e.strerror or e}"
                self.next = time.monotonic() + self.state["every"] * 60
            except Exception as e:
                log(traceback.format_exc())
                self.state["message"] = f"Unerwarteter Fehler: {e}"
                self.next = time.monotonic() + self.state["every"] * 60
            if batching():
                continue  # its end wakes us
            due = self.ledger.due()
            pause = max(self.next - time.monotonic(), 0.05)
            pause = pause if due is None else min(pause, due)

    def _look(self):
        with self.lock:
            self.next = time.monotonic() + self.state["every"] * 60  # first: `now` may come meanwhile
            self.ledger.look()
            self.state["looked"] = time.time()
            if self.ledger.changed:
                self._save()

    def _ready(self):
        with self.lock:
            ready = self.ledger.ready()
            self.state["copying"] = len(self.ledger.pending) - len(ready)
        return ready

    def _work(self):
        """-> whether anything came of it: after a full drive the next try has time"""
        if not BUSY.acquire(timeout=1):
            return False
        self.success = False
        try:
            self.state["running"] = True
            st = pipeline.Settings.of({**self.state["settings"], "device": self.state["device"]})
            with working():
                carry_out(self._jobs(self.version), st, self.stop.is_set, done=self._done)
        finally:
            self.state.update(running=False, waiting=0)
            BUSY.release()
        return self.success

    def _jobs(self, version):
        """The new pictures. Ends when there are none, when the settings change, and for a batch
        someone has started."""
        given = set()
        while self.state["on"] and version == self.version and not batching():
            ready = [p for p in self._ready() if p not in given]
            self.state["waiting"] = max(len(ready) - 1, 0)
            if not ready:
                return
            path = ready[0]
            given.add(path)
            rel = path.relative_to(self.ledger.folder)
            base = Path(self.state["out"]) / rel.parent if self.state["out"] else path.parent / "KlarRaw"
            item = {"name": str(rel), "state": "wartet", "progress": 0, "at": time.time()}
            self.state["items"] = [i for i in self.state["items"] if i["name"] != item["name"]][-199:] + [item]
            yield path, base / f"{path.stem}-KlarRaw.dng", item

    def _done(self, path, item):
        with self.lock:
            if item["state"] == "abgebrochen" or self.ledger.folder not in path.parents:
                return
            self.success |= not item.get("again")
            self.ledger.done(path, None if item.get("again") else item["state"])
            if self.ledger.changed:
                self._save()


class Downloads:
    def __init__(self):
        self.state = {}
        self.lock = threading.Lock()

    def start(self, model):
        with self.lock:
            if self.state.get(model, {}).get("running"):
                return
            self.state[model] = {"running": True, "progress": 0, "error": ""}
        threading.Thread(target=self._run, args=(model,), daemon=True).start()

    def _run(self, model):
        st = self.state[model]
        try:
            models.fetch(model, lambda d, t: st.update(progress=round(d / max(t, 1), 3)))
        except Exception as e:
            log(traceback.format_exc())
            st["error"] = f"Download fehlgeschlagen: {e}"
        finally:
            st["running"] = False


BUSY = threading.Lock()  # one heavy computation at a time
BATCH = Batch()
ENLARGE = Batch()
BENCH = Batch()
WATCH = Watch()
DOWNLOADS = Downloads()
IMAGES = OrderedDict()  # finished JPEGs of the comparison
_frame = {}
_used = [0.0]  # when the last computation began; 0: nothing is held


def log(text):
    if os.environ.get("KLARRAW_ROOTS"):
        print(text.rstrip(), file=sys.stderr, flush=True)  # for the container's log
    try:
        p = models.data_dir() / "klarraw.log"
        if p.exists() and p.stat().st_size > 2_000_000:
            p.replace(p.with_suffix(".old.log"))
        with open(p, "a", encoding="utf-8") as f:
            f.write(time.strftime("%F %T ") + text.rstrip() + "\n")
    except OSError:
        pass


def keep(jpeg):
    key = secrets.token_hex(8)
    IMAGES[key] = jpeg
    while len(IMAGES) > 60:
        IMAGES.popitem(last=False)
    return f"/image/{key}.jpg"


def open_frame(path, settings):
    key = (str(path), path.stat().st_mtime, settings.hot_pixels, settings.lens)
    if _frame.get("key") != key:
        _frame.clear()
        f = pipeline.load(path, settings)
        s = render.small(f)
        if settings.lens and f.lens:
            s = f.lens.sized(s.shape[:2]).apply(s, (0, 0), (0, 0, *s.shape[:2]), pipeline.darkest(f), f.wb)
        _frame.update(key=key, frame=f, small=s, gain=render.exposure(f, s))
    return _frame["frame"], _frame["small"], _frame["gain"]


def turn(u, v, flip):
    """A point (u right, v down; 0..1) on the upright picture -> on the sensor."""
    return {3: (1 - u, 1 - v), 5: (1 - v, u), 6: (v, 1 - u)}.get(flip, (u, v))


def heavy():
    if WATCH.state["running"]:
        raise Refused("Die Überwachung rechnet gerade, bitte später noch einmal")
    if batching() or not BUSY.acquire(timeout=0.2):
        raise Refused("Gerade wird gerechnet, bitte kurz warten")
    _used[0] = time.monotonic()


def api_preview(q):
    path, st = allowed(q["file"]), pipeline.Settings.of(q.get("settings"))
    heavy()
    try:
        f, small, gain = open_frame(path, st)
        pic = render.upright(render.srgb8(f, small, gain), f.flip)
        y, x, h, w = f.crop
        return {
            "image": keep(render.encode(pic, size=1400)),
            "camera": f"{f.make} {f.model}".strip(), "iso": f.iso, "kind": f.kind,
            "width": w if f.flip in (0, 3) else h, "height": h if f.flip in (0, 3) else w,
            "crop": COMPARE, "auto": models.pick(st.model if st.model in models.CHOICES else "auto", f.kind, f.iso),
            "luma": round(pipeline.strength(st, f.iso)[0] * 100),
            "lens": f.lens_name, "corrected": bool(f.lens),
        }  # fmt: skip
    finally:
        BUSY.release()


def api_compare(q):
    path, st = allowed(q["file"]), pipeline.Settings.of(q.get("settings"))
    wanted = q["model"]
    heavy()
    try:
        f, _, gain = open_frame(path, st)
        u, v = turn(float(q.get("x", 0.5)), float(q.get("y", 0.5)), f.flip)
        h, w = f.crop[2:]
        side = min(COMPARE, h, w)
        view = (int(min(max(v * h - side / 2, 0), h - side)), int(min(max(u * w - side / 2, 0), w - side)), side, side)
        t = time.time()
        if wanted != "original":
            st.model = wanted
        rgb, _, luma = pipeline.develop(f, st, view, original=wanted == "original")
        pic = render.upright(render.srgb8(f, rgb, gain), f.flip)
        device, problem = ("", "") if wanted == "original" else engines.outcome()
        return {"image": keep(render.encode(pic, quality=95)), "seconds": round(time.time() - t, 1),
                "device": devices.NAMES.get(device, ""), "problem": problem,
                "luma": round(luma * 100)}  # fmt: skip
    finally:
        BUSY.release()


def api_browse(q):
    path = q.get("path")
    if not path:
        rs = roots()
        if len(rs) == 1:
            path = str(rs[0])
        else:
            places = []
            if not os.environ.get("KLARRAW_ROOTS"):
                for n, label in (("Pictures", "Bilder"), ("Desktop", "Desktop"), ("Downloads", "Downloads")):
                    if (Path.home() / n).is_dir():
                        places.append({"name": label, "path": str(Path.home() / n)})
            return {"path": "", "parent": None, "raws": 0, "pictures": [],
                    "dirs": places + [{"name": str(r), "path": str(r)} for r in rs]}  # fmt: skip
    p = allowed(path)
    dirs, raws, pictures = [], 0, []
    try:
        with os.scandir(p) as it:
            for e in it:
                try:
                    if e.is_dir():
                        if not e.name.startswith((".", "$", "@")):
                            dirs.append({"name": e.name, "path": e.path})
                    elif is_raw(Path(e.name)):
                        raws += 1
                    elif q.get("pictures") and picture(Path(e.name)):
                        pictures.append({"name": e.name, "path": e.path})
                except OSError:
                    continue
    except PermissionError as e:
        raise Refused("Kein Zugriff auf diesen Ordner") from e
    except (FileNotFoundError, NotADirectoryError) as e:
        raise Refused("Diesen Ordner gibt es nicht") from e
    at_root = p in roots()
    parent = None if at_root and len(roots()) == 1 else ("" if at_root or p.parent == p else str(p.parent))
    return {"path": str(p), "parent": parent, "raws": raws,
            "pictures": sorted(pictures, key=lambda d: d["name"].lower()), "dirs": sorted(dirs, key=lambda d: d["name"].lower())}  # fmt: skip


def _source(q):
    src = allowed(q["folder"])
    if not src.is_dir():
        raise Refused("Diesen Ordner gibt es nicht")
    out = allowed(q["out"]) if q.get("out") else src / "KlarRaw"
    return src, out


def api_files(q):
    src, out = _source(q)
    files = raws_in(src, bool(q.get("recursive")), out)
    return {"out": str(out), "files": [
        {"name": str(p.relative_to(src)), "path": str(p), "mb": round(p.stat().st_size / 1e6)} for p in files]}  # fmt: skip


def ready_to_go(settings, out):
    loaded(models.needed(settings.model))
    if settings.sharpen in models.SHARPENERS:
        try:
            models.sharpener(settings.sharpen)
        except FileNotFoundError as e:
            raise Refused(str(e)) from e
    writable(out)


def loaded(need):
    missing = [models.ALL[m]["name"] for m in need if not models.ready(m)]
    if missing:
        raise Refused("Bitte zuerst laden: " + ", ".join(missing))


def writable(out):
    try:
        out.mkdir(parents=True, exist_ok=True)
        probe = out / ".klarraw-test"
        probe.write_bytes(b"")
        probe.unlink()
    except OSError as e:
        raise Refused(f"In den Zielordner kann nicht geschrieben werden: {out}") from e


def api_watch(q):
    """Switch the watch over a folder on, with these settings, or off."""
    if not q.get("on"):
        WATCH.off()
        return {}
    src = allowed(q["folder"])
    if not src.is_dir():
        raise Refused("Diesen Ordner gibt es nicht")
    out = allowed(q["out"]) if q.get("out") else None
    if out and (out == src or out in src.parents):
        raise Refused("Der Zielordner darf nicht der überwachte Ordner oder ein Ordner darüber sein")
    st = pipeline.Settings.of({**q.get("settings", {}), "device": q.get("device", "cpu")})
    ready_to_go(st, out or src)
    WATCH.set(folder=str(src), out=str(out or ""), device=st.device,
              every=min(max(int(q.get("every") or 15), 1), 1440), existing=bool(q.get("existing")), settings=asdict(st))  # fmt: skip
    return {}


def api_look(q):
    """Do not wait for the next look into the watched folder."""
    if WATCH.state["on"]:
        WATCH.now()
    return {}


def api_start(q):
    src, out = _source(q)
    st = pipeline.Settings.of(q.get("settings"))
    files = raws_in(src, bool(q.get("recursive")), out)
    if not files:
        raise Refused("Keine RAW-Dateien in diesem Ordner")
    ready_to_go(st, out)
    save(q)

    def work(items, stop):
        jobs = ((p, out / p.relative_to(src).parent / f"{p.stem}-KlarRaw.dng", i) for p, i in zip(files, items))
        carry_out(jobs, st, stop, q.get("existing", "skip"))

    BATCH.start(files, src, out, work)
    return {"count": len(files), "out": str(out)}


def _pictures(q):
    """-> the pictures chosen, their folder, and the folder for the results if one is given"""
    src = allowed(q["source"])
    out = allowed(q["out"]) if q.get("out") else None
    if src.is_dir():
        files = sorted((p for p in src.iterdir() if picture(p) and p.is_file()), key=lambda p: p.name.lower())
        if not files:
            raise Refused("Hier liegen keine Bilder als JPEG, TIFF, PNG oder WebP")
        return files, src, out
    if not src.is_file():
        raise Refused("Dieses Bild oder diesen Ordner gibt es nicht")
    if is_raw(src):
        raise Refused("RAW und DNG bitte erst entwickeln, zum Beispiel in Lightroom, und als TIFF oder JPEG speichern")
    if src.suffix.lower() not in upscale.KINDS:
        raise Refused("Möglich sind JPEG, TIFF, PNG und WebP")
    return [src], src.parent, out


def api_pictures(q):
    files, _, out = _pictures(q)
    sizes = [upscale.size(p) if i < 200 else None for i, p in enumerate(files)]  # opens each file
    return {"out": str(out or beside(files[0])), "files": [
        {"name": p.name, "mb": round(p.stat().st_size / 1e6, 1), "size": s} for p, s in zip(files, sizes)]}  # fmt: skip


def api_enlarge(q):
    files, src, out = _pictures(q)
    try:
        st = upscale.Settings.of(q.get("settings"))
    except (TypeError, ValueError) as e:
        raise Refused("Unbekannte Einstellung") from e
    loaded([st.model])
    writable(out or beside(files[0]))
    existing = q.get("existing", "skip")
    remember(enlarge={"source": q["source"], "out": q.get("out", ""), "existing": existing, "settings": asdict(st)})
    ENLARGE.start(files, src, out or beside(files[0]), lambda items, stop: enlarge(files, out, items, st, existing, stop))
    return {"count": len(files)}


def api_stop(q):
    {"enlarge": ENLARGE, "bench": BENCH}.get(q.get("what"), BATCH).stop.set()
    return {}


def api_status(q):
    return {"batch": BATCH.state, "enlarge": ENLARGE.state, "bench": BENCH.state, "now": time.time(), "doing": devices.doing, "watch": WATCH.state, "downloads": DOWNLOADS.state}


def api_download(q):
    if q["model"] not in models.ALL:
        raise Refused("Unbekanntes Modell")
    DOWNLOADS.start(q["model"])
    return {}


def api_devices(q):
    return {"devices": devices.available()}


def api_measure(q):
    """Time one tile of the chosen model on one device."""
    st = pipeline.Settings.of(q.get("settings"))
    model = models.pick(st.model, "bayer")
    heavy()
    try:
        engines.release()  # gives its memory to the measurement
        shape, _ = bench.tile(model, "bayer")
        r = devices.measure(models.weights(model, "bayer"), shape, st.device, st.threads)
        log(f"Messung {model} auf {st.device}: {r}")
        return r
    finally:
        BUSY.release()


def bench_file():
    return models.data_dir() / "benchmark.json"


def api_bench(q):
    """Every loaded model on every device there is."""
    there = [d for d in devices.available() if d["ok"]]
    todo = bench.plan(bool(q.get("xtrans")), bool(q.get("enlarge")))
    if not todo:
        raise Refused("Bitte zuerst unter „Modelle“ mindestens ein Modell laden")
    threads = pipeline.Settings.of({"threads": q.get("threads", 0)}).threads
    items = [{"name": bench.label(m, k), "model": m, "kind": k, "device": d["id"], "state": "wartet", "progress": 0}
             for m, k in todo for d in there]  # fmt: skip

    def work(items, stop):
        engines.release()  # gives its memory to the measurements
        bench.run(items, threads, stop)
        BENCH.state["text"] = bench.text(BENCH.state, __version__)
        log(BENCH.state["text"])
        if not stop():
            keep_bench()

    BENCH.begin(items, work, devices=there, text="")
    return {"count": len(items)}


def keep_bench():
    d = {**{k: BENCH.state[k] for k in ("started", "items", "devices", "text", "message")}, "finished": time.time()}
    watch.write(bench_file(), d)


def last_bench():
    """After a start of the program: the last complete result."""
    d = watch.read(bench_file())
    if d.get("items"):
        BENCH.state = {**d, "running": False}


def api_init(q):
    return {"version": __version__, "models": models.status(), "choices": [{"id": k, **c} for k, c in models.CHOICES.items()], "sharpeners": models.sharpeners(), "saved": saved(), "cores": native.cores(),
            "defaults": asdict(pipeline.Settings()), "exiftool": bool(dng.exiftool()),
            "data": str(models.data_dir()), "local": Handler.hosts is not None}  # fmt: skip


def saved():
    try:
        d = json.loads((models.data_dir() / "settings.json").read_text("utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def remember(**new):
    (models.data_dir() / "settings.json").write_text(json.dumps({**saved(), **new}, ensure_ascii=False), "utf-8")


def save(q):
    remember(**{k: q.get(k) for k in ("folder", "out", "recursive", "existing", "settings")})


def api_open(q):
    """Show the result folder in the file manager, if this server runs for this computer only."""
    p = allowed(q["path"])
    if Handler.hosts is None or not p.is_dir():
        raise Refused("Nur am selben Rechner möglich")
    if sys.platform == "win32":
        os.startfile(str(p))
        return {}
    try:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(p)], start_new_session=True)
    except OSError as e:
        raise Refused(f"Der Ordner ließ sich nicht öffnen: {p}") from e
    return {}


def api_quit(q):
    if Handler.hosts is None:
        raise Refused("Der Server wird über den Container beendet")
    BATCH.stop.set()
    ENLARGE.stop.set()
    BENCH.stop.set()
    WATCH.stop.set()
    threading.Timer(0.3, os._exit, (0,)).start()
    return {}


API = {n[4:]: f for n, f in list(globals().items()) if n.startswith("api_")}


class Handler(BaseHTTPRequestHandler):
    token = ""
    hosts = None
    seen = False
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body, kind="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, data):
        self._send(code, json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def _host_ok(self):
        # a web page elsewhere must not reach this server under a name of its own
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
        return known_host(host) if self.hosts is None else host in self.hosts

    def do_GET(self):
        if not self._host_ok():
            return self._json(403, {"error": "Unbekannter Name, bitte in KLARRAW_HOSTS eintragen"})
        path = urlsplit(self.path).path
        if path == "/":
            page = (WEB / "index.html").read_text("utf-8").replace("%TOKEN%", self.token)
            return self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
        if path in ("/app.js", "/app.css"):
            kind = "text/javascript" if path.endswith("js") else "text/css"
            return self._send(200, (WEB / path[1:]).read_bytes(), kind + "; charset=utf-8")
        if path == "/health":
            return self._json(200, {"app": "klarraw", "version": __version__})
        m = re.fullmatch(r"/image/([0-9a-f]{16})\.jpg", path)
        if m and m[1] in IMAGES:
            return self._send(200, IMAGES[m[1]], "image/jpeg")
        self._json(404, {"error": "Nicht gefunden"})

    def do_POST(self):
        Handler.seen = True
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if 0 <= n <= 4_000_000 else b""
        if not self._host_ok() or not secrets.compare_digest(self.headers.get("X-KlarRaw", ""), self.token):
            return self._json(403, {"error": "Bitte die Seite neu laden"})
        fn = API.get(urlsplit(self.path).path.removeprefix("/api/"))
        if not fn:
            return self._json(404, {"error": "Nicht gefunden"})
        try:
            self._json(200, fn(json.loads(body or b"{}")))
        except (Refused, rawio.Unsupported, FileNotFoundError) as e:
            self._json(400, {"error": str(e)})
        except Exception as e:
            log(traceback.format_exc())
            self._json(500, {"error": f"Unerwarteter Fehler: {e}"})


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = sys.platform != "win32"


def quit_when_abandoned(minutes=5):
    """End the program some minutes after its window was closed, never during work. Counted
    in ticks, so a computer waking from sleep does not look like a closed window."""

    def watch():
        idle = 0
        while idle < minutes * 6:
            time.sleep(10)
            seen, Handler.seen = Handler.seen, False
            busy = batching() or WATCH.state["on"] or any(d["running"] for d in DOWNLOADS.state.values())
            idle = 0 if seen or busy else idle + 1
        os._exit(0)

    threading.Thread(target=watch, daemon=True).start()


def free_when_idle(minutes=5):
    """A server runs for months: give the memory of models and picture back after work."""

    def watch():
        while True:
            time.sleep(15)
            if _used[0] and time.monotonic() - _used[0] > minutes * 60 and BUSY.acquire(blocking=False):
                try:
                    _frame.clear()
                    IMAGES.clear()
                    engines.release()
                    _used[0] = 0.0
                finally:
                    BUSY.release()

    threading.Thread(target=watch, daemon=True).start()


def finish(*_):
    """End on request of the container: the picture in work is dropped, finished ones stay."""

    def end():
        BATCH.stop.set()
        ENLARGE.stop.set()
        BENCH.stop.set()
        WATCH.stop.set()  # still on for the next start
        until = time.monotonic() + 8
        while BUSY.locked() and time.monotonic() < until:
            time.sleep(0.1)
        os._exit(0)

    threading.Thread(target=end, daemon=True).start()


def make(host="127.0.0.1", port=8750):
    Handler.token = secrets.token_urlsafe(24)
    Handler.hosts = {"127.0.0.1", "localhost", "::1"} if host == "127.0.0.1" else None
    for p in [port] if host != "127.0.0.1" else range(port, port + 20):
        try:
            return Server((host, p), Handler)
        except OSError:
            continue
    raise SystemExit("Kein freier Port gefunden")


