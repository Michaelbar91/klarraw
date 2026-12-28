"""Schritt 1: Okeinlas Gewichte und Trainingsbilder laden (rund 21 GB, setzt nach Abbruch fort)."""
import argparse
import concurrent.futures as cf
import hashlib
import json
import random
import time
import urllib.request

from gemeinsam import GEWICHTE, ROH

HF = "https://huggingface.co/"
SATZ, STAND = "AyedaOk/okeinla-dataset", "35f4034abe4428debaeb9bd6eb3896a5a7262d0f"
ONNX = "7ea8dc9e562eb554e11ad808f551bdc8989258e222bb3846c23d21ce8acf9543"


def pruefsumme(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def hole(url, ziel, groesse=None, sha=None):
    if ziel.exists() and (groesse is None or ziel.stat().st_size == groesse):
        return False
    ziel.parent.mkdir(parents=True, exist_ok=True)
    teil = ziel.with_name(ziel.name + ".teil")
    for versuch in range(10):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(teil, "wb") as f:
                while b := r.read(1 << 20):
                    f.write(b)
            if sha and pruefsumme(teil) != sha:
                raise OSError("Prüfsumme stimmt nicht")
            teil.replace(ziel)
            return True
        except OSError as e:
            fehler = e
            time.sleep(min(60, 2**versuch))
    raise SystemExit(f"{ziel.name}: {fehler}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--rauschbilder", type=int, default=200, help="so viele echte verrauschte Aufnahmen")
    a.add_argument("--hoechstens", type=int, default=0, help="nur zum Testen: so viele saubere Bilder")
    a = a.parse_args()
    print("Gewichte ...", flush=True)
    hole(HF + "AyedaOk/okeinla/resolve/main/pytorch/iter_100000.pt", GEWICHTE / "okeinla.pt")
    hole(HF + "AyedaOk/okeinla/resolve/main/onnx/model_bayer.onnx", GEWICHTE / "okeinla.onnx", sha=ONNX)
    with urllib.request.urlopen(f"{HF}api/datasets/{SATZ}/revision/{STAND}?blobs=true", timeout=60) as r:
        alle = [x for x in json.load(r)["siblings"] if x["rfilename"].endswith(".ARW")]
    sauber = [x for x in alle if "/gt/" in x["rfilename"]]
    laut = [x for x in alle if "/gt/" not in x["rfilename"] and int(x["rfilename"].split("_ISO")[1].split("_")[0]) >= 1600]
    random.Random(1).shuffle(laut)
    sauber = sauber[: a.hoechstens or None]
    liste = sauber + laut[: a.rauschbilder]
    print(f"{len(liste)} Bilder, {sum(x['size'] for x in liste) / 1e9:.1f} GB", flush=True)

    def eins(x):
        return hole(f"{HF}datasets/{SATZ}/resolve/{STAND}/{x['rfilename']}", ROH / x["rfilename"], x["size"], x["lfs"]["sha256"])

    with cf.ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(eins, liste), 1):
            if i % 10 == 0 or i == len(liste):
                print(f"  {i} von {len(liste)}", flush=True)


if __name__ == "__main__":
    main()
