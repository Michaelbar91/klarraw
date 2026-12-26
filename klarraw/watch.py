"""Welche Bilder in einem ueberwachten Ordner neu sind. Regelmaessiges Nachsehen statt
Benachrichtigungen, denn die gibt es auf Netzlaufwerken und Unraids Freigaben nicht verlaesslich."""

import json
import os
from pathlib import Path

BEFORE, FAILED = "vorher", "Fehler"


class Ledger:
    """The pictures already dealt with: path -> [size, time, state, gone]. An entry stays when its
    picture vanishes, so nothing starts over because a drive was away for a while."""

    def __init__(self, folder, out=None, wanted=lambda name: True, known=None):
        self.folder, self.out, self.wanted = Path(folder), out and Path(out), wanted
        self.known = dict(known or {})
        self.changed = False  # since it was last written down
        self._last = {}

    def _files(self):
        def fail(error):
            raise error  # half a listing would make pictures look vanished

        for base, dirs, files in os.walk(self.folder, onerror=fail):
            dirs[:] = sorted(
                d for d in dirs
                if not d.startswith((".", "$", "@")) and d.lower() != "klarraw" and Path(base, d) != self.out
            )  # fmt: skip
            for n in sorted(files, key=str.lower):
                if self.wanted(n):
                    p = Path(base, n)
                    yield p.relative_to(self.folder).as_posix(), p

    @staticmethod
    def stamp(path):
        s = path.stat()
        return [s.st_size, s.st_mtime_ns]

    def baseline(self):
        """Everything there now is old."""
        for rel, p in self._files():
            if rel not in self.known:
                self.known[rel] = [*self.stamp(p), BEFORE, False]
        self.changed = True

    def forget_baseline(self):
        self.known = {k: v for k, v in self.known.items() if v[2] != BEFORE}
        self.changed = True

    def look(self):
        """New pictures, complete ones only: unchanged since the last look."""
        here = dict(self._files())
        for rel, k in self.known.items():
            if rel not in here and not k[3]:
                k[3] = self.changed = True
        gone = {(Path(rel).name, k[0], k[1]): rel for rel, k in self.known.items() if k[3]}
        fresh = {}
        for rel, p in here.items():
            k = self.known.get(rel)
            if k and not k[3] and k[2] != FAILED:
                continue
            try:
                stamp = self.stamp(p)
            except FileNotFoundError:
                continue
            if k and k[:2] == stamp:
                self.changed |= k[3]  # back again
                k[3] = False
                continue
            old = gone.pop((p.name, *stamp), None)
            if old and not k:  # it, or its folder, was only renamed
                self.known[rel] = [*self.known.pop(old)[:3], False]
                self.changed = True
                continue
            fresh[rel] = stamp
        ready = [here[rel] for rel, stamp in fresh.items() if stamp[0] and self._last.get(rel) == stamp]
        self._last = fresh
        return ready

    def done(self, path, state):
        rel = path.relative_to(self.folder).as_posix()
        stamp = self._last.pop(rel, None)
        if stamp:
            self.known[rel] = [*stamp, state, False]
            self.changed = True


def read(file):
    try:
        d = json.loads(file.read_text("utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def write(file, data):
    part = file.with_suffix(".part")
    part.write_text(json.dumps(data, ensure_ascii=False), "utf-8")
    part.replace(file)
