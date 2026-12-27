"""The text file beside the results: its name says how it went, its lines say why."""

import re
import time
from pathlib import Path

GOOD, BAD, MIXED = "erfolgreich", "Fehler", "Teils mit Fehlern"
HEAD = "KlarRaw: "  # the first line starts with it; without it a file is not ours
LINE = re.compile(r"(\d\d\.\d\d\.\d{4} \d\d:\d\d) \| (\w+) \| (.+?)(?: \| (.*))?$")
CLOCK = "%d.%m.%Y %H:%M"
DONE = ("fertig", "übersprungen")


def _ours(file):
    """The lines of an earlier report, or None: there is none, or someone else wrote it."""
    try:
        head, *lines = file.read_text("utf-8-sig").splitlines() or [""]
    except (OSError, UnicodeDecodeError):
        return None
    return lines if head.startswith(HEAD) else None


def _line(item):
    parts = [item.get("note", "")]
    if item["state"] == "fertig":
        parts += [f"{item['seconds']:.0f} s"] if "seconds" in item else []
    return re.sub(r"\s+", " ", ", ".join(p for p in parts if p))


def write(folder, items):
    """Bring the report in `folder` up to date. `items`: name of the RAW -> item of the interface.
    Pictures of earlier runs stay in it, each with what happened last."""
    folder = Path(folder)
    files = {t: folder / f"{t}.txt" for t in (GOOD, BAD, MIXED)}
    before = {t: _ours(f) for t, f in files.items()}
    known = {}
    for lines in before.values():
        for m in filter(None, map(LINE.match, lines or [])):
            known[m[3]] = [m[1], m[2], m[4] or ""]
    now = time.strftime(CLOCK)
    for name, item in items.items():
        if item["state"] == "übersprungen" and known.get(name, [0, ""])[1] in DONE:
            continue  # says less than what is there
        ended = time.strftime(CLOCK, time.localtime(item.get("ended")))
        known.pop(name, None)  # to the end: the order is that of the work
        known[name] = [ended, item["state"], _line(item)]
    bad = {n: k for n, k in known.items() if k[1] not in DONE}
    title = GOOD if not bad else BAD if len(bad) == len(known) else MIXED
    file = files[title]
    if file.exists() and before[title] is None:
        raise FileExistsError(f"{file} stammt nicht von KlarRaw und bleibt, wie sie ist")

    good = {n: k for n, k in known.items() if n not in bad}
    text = [HEAD + title, f"Stand {now}: {len(good)} von {len(known)} Bildern in Ordnung"]
    for head, part in (("Nicht verarbeitet", bad), ("In Ordnung", good)):
        if part:
            text += ["", f"{head} ({len(part)}):"]
            text += [" | ".join([k[0], k[1], n] + [k[2]] * bool(k[2])) for n, k in sorted(part.items(), key=lambda e: time.strptime(e[1][0], CLOCK))]
    folder.mkdir(parents=True, exist_ok=True)
    part = file.with_suffix(".part")
    try:
        # the mark and the line ends are for the editors of Windows
        part.write_text("\n".join(text) + "\n", "utf-8-sig", newline="\r\n")
        part.replace(file)
    finally:
        part.unlink(missing_ok=True)
    for t, f in files.items():
        if t != title and before[t] is not None:
            f.unlink(missing_ok=True)
