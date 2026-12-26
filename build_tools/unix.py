"""Baut die Pakete fuer Linux und Mac unter Linux: python build_tools/unix.py <Arbeitsordner> linux|mac

Ohne Installation lauffaehig: eigenes Python (python-build-standalone), Pakete mit Hash, ExifTool.
Die C-Bibliothek uebersetzt Zig, unter Linux gegen die alte glibc 2.28. Braucht Python 3.13 und
build_tools/bau-requirements.txt. Das Mac-Paket ist erst nach mac_fertig.sh (auf einem Mac) vollstaendig."""

import plistlib
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from windows import ROOT, UNUSED, get

from klarraw import __version__

TAG = "20261215"
STANDALONE = f"https://github.com/astral-sh/python-build-standalone/releases/download/{TAG}/cpython-3.13.18%2B{TAG}-"
TARGETS = {
    "linux": {
        "python": ("x86_64-unknown-linux-gnu", "ff74eb4cbfedf13968cb04545b4626bbcd1c05bf976f7dbaa625cb5143ef44b7"),
        "zig": ["-target", "x86_64-linux-gnu.2.28", "-mcpu=x86_64_v2"],
        "library": "libklar.so",
        "requirements": "docker/requirements.txt",
        "platforms": ["manylinux_2_28_x86_64", "manylinux_2_27_x86_64", "manylinux2014_x86_64"],
    },
    "mac": {
        "python": ("aarch64-apple-darwin", "d48c41b0e03bb060c3a87e18b00e4b1947671fb0286fa6c9066e1637f40c82c8"),
        "zig": ["-target", "aarch64-macos.14.0", "-mcpu=apple_m1"],
        "library": "libklar.dylib",
        "requirements": "build_tools/mac-requirements.txt",
        "platforms": ["macosx_14_0_arm64", "macosx_11_0_arm64", "macosx_10_9_universal2"],
    },
}
LINUX_START = """#!/bin/sh
# KlarRaw starten; mit Ordnern oder --help: Kommandozeile
here=$(dirname "$(readlink -f "$0")")
export PYTHONPATH="$here/app" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
if [ $# -gt 0 ]; then exec "$here/python/bin/python3" -m klarraw "$@"; fi
exec "$here/python/bin/python3" "$here/app/start.pyw"
"""
MAC_START = """#!/bin/sh
here=$(cd "$(dirname "$0")/../Resources" && pwd)
export PYTHONPATH="$here/app" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
case "$1" in -psn_*) shift;; esac
if [ $# -gt 0 ]; then exec "$here/python/bin/python3" -m klarraw "$@"; fi
exec "$here/python/bin/python3" "$here/app/start.pyw"
"""


def unpack_python(archive, dst):
    with tarfile.open(archive) as t:
        for m in t.getmembers():
            parts = Path(m.name).parts[1:]
            if not parts or UNUSED & set(parts) or parts[0] in ("include", "share"):
                continue
            if "site-packages" in parts or parts[-1].startswith(("idle", "pip", "pydoc", "2to3")):
                continue
            m.name = str(Path(*parts))
            t.extract(m, dst, filter="tar")


def script(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, "utf-8")
    path.chmod(0o755)


def main():
    work, system = Path(sys.argv[1]).resolve(), sys.argv[2]
    t = TARGETS[system]
    if sys.version_info[:2] != (3, 13):
        raise SystemExit("Bitte mit Python 3.13 bauen")
    pkg, dl = work / system / "KlarRaw", work / "dl"
    if pkg.exists():
        raise SystemExit(f"{pkg} gibt es schon, bitte einen frischen Arbeitsordner nehmen")
    dl.mkdir(parents=True, exist_ok=True)
    pkg.mkdir(parents=True)
    home = pkg / "KlarRaw.app/Contents/Resources" if system == "mac" else pkg
    py, app = home / "python", home / "app"

    name, digest = t["python"]
    unpack_python(get(f"{STANDALONE}{name}-install_only_stripped.tar.gz", digest, dl / f"python-{system}.tgz"), py)
    site = py / "lib/python3.13/site-packages"
    platforms = [a for p in t["platforms"] for a in ("--platform", p)]
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--require-hashes", "--only-binary=:all:",
         "--no-compile", *platforms, "--python-version", "3.13", "--implementation", "cp",
         "--target", str(site), "-r", str(ROOT / t["requirements"])], check=True)  # fmt: skip
    shutil.rmtree(site / "bin", ignore_errors=True)

    hidden = shutil.ignore_patterns("__pycache__", "*.so", "*.dll", "*.dylib")
    shutil.copytree(ROOT / "klarraw", app / "klarraw", ignore=hidden)
    shutil.copy(ROOT / "build_tools/start.pyw", app)
    subprocess.run(
        [sys.executable, "-m", "ziglang", "cc", *t["zig"], "-O3", "-shared", "-fPIC", "-s", "-Wall",
         "-o", str(app / "klarraw" / t["library"]), str(ROOT / "native/klar.c"), "-lm"], check=True)  # fmt: skip
    subprocess.run([sys.executable, str(ROOT / "docker/exiftool.py"), str(app / "exiftool")], check=True)
    (app / "exiftool/exiftool").chmod(0o755)
    # the program folder stays unwritten, so the compiled files come along
    subprocess.run([sys.executable, "-m", "compileall", "-q", "--invalidation-mode", "unchecked-hash",
                    str(py / "lib/python3.13"), str(app / "klarraw")], check=False)  # fmt: skip

    for d in ("native", "build_tools", "tests", "docker"):
        shutil.copytree(ROOT / d, pkg / "quelltext" / d, ignore=hidden)
    for a, b in (("README.md", "LIESMICH.txt"), ("LICENSE", "LICENSE.txt"), ("THIRD_PARTY.md", "THIRD_PARTY.txt")):
        shutil.copy(ROOT / a, pkg / b)
    if system == "mac":
        script(home.parent / "MacOS/KlarRaw", MAC_START)
        from PIL import Image

        Image.open(ROOT / "unraid/icon.png").resize((512, 512)).save(home / "KlarRaw.icns")
        with open(home.parent / "Info.plist", "wb") as f:
            plistlib.dump(
                {"CFBundleName": "KlarRaw", "CFBundleDisplayName": "KlarRaw", "CFBundleExecutable": "KlarRaw",
                 "CFBundleIdentifier": "io.github.michaelbar91.klarraw", "CFBundlePackageType": "APPL",
                 "CFBundleIconFile": "KlarRaw", "CFBundleShortVersionString": __version__,
                 "CFBundleVersion": __version__, "LSMinimumSystemVersion": "14.0", "LSUIElement": True}, f)  # fmt: skip
        out = work / f"KlarRaw-{__version__}-mac-unsigniert.tar.gz"
    else:
        script(pkg / "klarraw.sh", LINUX_START)
        out = work / f"KlarRaw-{__version__}-linux-x86_64.tar.gz"
    with tarfile.open(out, "w:gz", compresslevel=9) as z:
        z.add(pkg, "KlarRaw", filter=lambda m: m.replace(uid=0, gid=0, uname="", gname="", deep=False))
    print(out, round(out.stat().st_size / 1e6), "MB")


if __name__ == "__main__":
    main()
