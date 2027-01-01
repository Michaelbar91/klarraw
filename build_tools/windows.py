"""Baut das portable Windows-ZIP unter Linux: python build_tools/windows.py <Arbeitsordner>

Der Arbeitsordner enthaelt danach dl/ (Downloads), KlarRaw/ (Paket) und das ZIP. Jeder Download
ist auf Fassung und SHA-256 festgelegt; Pakete stehen mit Hash in windows-requirements.txt."""

import hashlib
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from klarraw import __version__  # noqa: E402

PYTHON = ("https://api.nuget.org/v3-flatcontainer/python/3.13.17/python.3.13.17.nupkg",
          "dce409744b088f94c6e37ba41f8100c384c27e029e843237364c602d30d475e5")  # fmt: skip
EXIFTOOL = ("https://downloads.sourceforge.net/project/exiftool/exiftool-13.68_64.zip",
            "5a8826d52ecbf52147ad97326b00b35e00168b83fa068931f11be3984295b7bf")  # fmt: skip
BAT = '@echo off\r\nstart "" "%~dp0python\\pythonw.exe" "%~dp0app\\start.pyw"\r\n'
UNUSED = {"test", "idlelib", "tkinter", "ensurepip", "turtledemo", "lib2to3", "venv", "__pycache__"}


def get(url, digest, dst):
    if not dst.exists():
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl/8"})) as r:
            dst.write_bytes(r.read())
    if hashlib.sha256(dst.read_bytes()).hexdigest() != digest:
        raise SystemExit(f"Pruefsumme falsch: {dst}")
    return dst


def main():
    work = Path(sys.argv[1]).resolve()
    dl, pkg = work / "dl", work / "KlarRaw"
    if pkg.exists():
        raise SystemExit(f"{pkg} gibt es schon, bitte einen frischen Arbeitsordner nehmen")
    dl.mkdir(parents=True, exist_ok=True)
    py, app = pkg / "python", pkg / "app"

    subprocess.run(
        ["x86_64-w64-mingw32-gcc", "-O3", "-march=x86-64-v2", "-shared", "-static", "-s",
         "-o", str(ROOT / "klarraw/klar.dll"), str(ROOT / "native/klar.c")], check=True)  # fmt: skip

    with zipfile.ZipFile(get(*PYTHON, dl / "python.nupkg")) as z:
        for n in z.namelist():
            p = Path(n).parts
            if p[0] != "tools" or len(p) < 2 or p[1] in ("include", "libs") or UNUSED & set(p):
                continue
            if p[1:3] == ("Lib", "site-packages") or n.endswith("/"):
                continue
            dst = py.joinpath(*p[1:])
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(z.read(n))
    site = py / "Lib" / "site-packages"
    subprocess.run(
        [sys.executable, "-m", "pip", "download", "-q", "--no-deps", "--require-hashes",
         "--only-binary=:all:", "--platform", "win_amd64", "--python-version", "3.13",
         "--implementation", "cp", "-d", str(dl / "wheels"),
         "-r", str(Path(__file__).with_name("windows-requirements.txt"))], check=True)  # fmt: skip
    for w in sorted((dl / "wheels").glob("*.whl")):
        with zipfile.ZipFile(w) as z:
            if w.name.startswith("msvc_runtime"):
                # onnxruntime wants these; a fresh Windows may lack them
                for n in z.namelist():
                    if n.split(".data/data/")[-1] in ("msvcp140.dll", "msvcp140_1.dll"):
                        (py / Path(n).name).write_bytes(z.read(n))
                continue
            z.extractall(site)
    # exactly these places are searched, nothing from another Python on the computer
    (py / "python313._pth").write_text("Lib\nDLLs\nLib\\site-packages\n..\\app\n", "ascii")

    shutil.copytree(ROOT / "klarraw", app / "klarraw", ignore=shutil.ignore_patterns("__pycache__", "*.so"))
    shutil.copy(ROOT / "build_tools/start.pyw", app)
    with zipfile.ZipFile(get(*EXIFTOOL, dl / "exiftool.zip")) as z:
        for n in z.namelist():
            rel = n.split("/", 1)[1]
            if rel and not n.endswith("/"):
                dst = app / "exiftool" / rel.replace("exiftool(-k).exe", "exiftool.exe")
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(z.read(n))
    src = pkg / "quelltext"
    for d in ("native", "build_tools", "tests"):
        shutil.copytree(ROOT / d, src / d, ignore=shutil.ignore_patterns("__pycache__"))
    (pkg / "KlarRaw starten.bat").write_bytes(BAT.encode("ascii"))
    for a, b in (("README.md", "LIESMICH.txt"), ("LICENSE", "LICENSE.txt"), ("THIRD_PARTY.md", "THIRD_PARTY.txt")):
        (pkg / b).write_text((ROOT / a).read_text("utf-8"), "utf-8-sig", newline="\r\n")

    out = work / f"KlarRaw-{__version__}-windows.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(pkg.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(work))
    print(out, round(out.stat().st_size / 1e6), "MB")


if __name__ == "__main__":
    main()
