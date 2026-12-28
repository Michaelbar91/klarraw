"""Schritt 1b: gemeinfreie RAWs (CC0) von raw.pixls.us laden, je Kamera eines, nur bis ISO 400.
Danach: 7_eigene.py daten/frei AUSGABE (begutachten), dann 2_vorbereiten.py --eigene daten/frei"""
import argparse
import concurrent.futures as cf
import html
import json
import re
import urllib.parse
import urllib.request

from gemeinsam import DATEN

laden = __import__("1_laden")
LISTE = "https://raw.pixls.us/json/getrepository.php?set=all"
ENDUNGEN = {".arw", ".nef", ".cr2", ".cr3", ".dng", ".srw", ".orf", ".rw2", ".raf", ".pef"}


def eintrag(z):
    """Eine Zeile der Liste -> alles, was wir brauchen, oder None."""
    link = re.search(r"href='([^']+)'", z[7])
    sha = re.search(r">([0-9a-f]{64})<", z[7])
    mb = re.search(r"\(([\d.]+)\s*MB\)", z[7])
    exif = re.search(r"href='([^']+)'", z[8] or "")
    if "publicdomain/zero" not in z[5] or not (link and sha and mb and exif):
        return None
    name = html.unescape(link[1]).rsplit("/", 1)[1]
    endung = "." + name.rsplit(".", 1)[-1].lower()
    if endung not in ENDUNGEN or float(z[3] or 0) < 11 or float(mb[1]) > 150:
        return None
    return {"kamera": re.sub(r"[^\w.+-]+", "-", f"{z[0]}-{z[1]}").replace("__", "_"), "url": html.unescape(link[1]),
            "sha": sha[1], "mb": float(mb[1]), "exif": html.unescape(exif[1]), "endung": endung}  # fmt: skip


def sicher(url):
    t = urllib.parse.urlsplit(url)
    if t.scheme != "https" or t.hostname != "raw.pixls.us":
        raise ValueError(f"fremde Adresse: {url}")
    return urllib.parse.urlunsplit(t._replace(path=urllib.parse.quote(urllib.parse.unquote(t.path))))


def iso(url):
    with urllib.request.urlopen(sicher(url), timeout=60) as r:
        t = r.read(1 << 20).decode("utf-8", "replace")
    m = re.search(r"Exif\.Photo\.ISOSpeedRatings\s+(?:[A-Za-z]\w*\s+\d+\s+)?(\d+)", t) or re.search(r"(?m)^(?:\[\w+\]\s*)?ISO\s*:\s*(\d+)\s*$", t)
    return int(m[1]) if m else None


def eine(auswahl):
    """Von einer Kamera das erste Bild mit niedriger ISO; höchstens vier Versuche."""
    for e in auswahl[:4]:
        try:
            i = iso(e["exif"])
            if i is None or not 0 < i <= 400:
                continue
            laden.hole(sicher(e["url"]), DATEN / "frei" / e["kamera"] / f"{e['sha'][:12]}{e['endung']}", sha=e["sha"])
            return e["mb"]
        except (OSError, ValueError, SystemExit) as f:
            print(f"  {e['kamera']}: {f}", flush=True)
    return None


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--kameras", type=int, default=1000, help="höchstens so viele")
    a = a.parse_args()
    with urllib.request.urlopen(LISTE, timeout=120) as r:
        zeilen = json.load(r)["data"]
    je = {}
    for e in filter(None, map(eintrag, zeilen)):
        je.setdefault(e["kamera"], []).append(e)
    # die größte Datei zuerst: volle Auflösung, wenig komprimiert
    listen = [sorted(v, key=lambda e: -e["mb"]) for _, v in sorted(je.items())][: a.kameras]
    print(f"{len(zeilen)} Einträge, {len(listen)} Kameras, höchstens {sum(v[0]['mb'] for v in listen) / 1000:.0f} GB", flush=True)
    da = []
    with cf.ThreadPoolExecutor(3) as pool:
        for i, mb in enumerate(pool.map(eine, listen), 1):
            da += [mb] if mb else []
            if i % 20 == 0 or i == len(listen):
                print(f"  {i} von {len(listen)} Kameras, {len(da)} Bilder, {sum(da) / 1000:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
