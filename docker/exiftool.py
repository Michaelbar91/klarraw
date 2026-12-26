"""Holt ExifTool in derselben Fassung wie das Windows-Paket: python exiftool.py <Zielordner>"""

import hashlib
import io
import sys
import tarfile
import urllib.request
from pathlib import Path

URL = "https://downloads.sourceforge.net/project/exiftool/Image-ExifTool-13.61.tar.gz"
SHA256 = "df7f42c14b4f58a60bec39feae0ee9593000ee27e44920d2b0a21c6627de0baa"

with urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "curl/8"}), timeout=120) as r:
    data = r.read()
if hashlib.sha256(data).hexdigest() != SHA256:
    raise SystemExit("ExifTool: Pruefsumme falsch")
out = Path(sys.argv[1])
with tarfile.open(fileobj=io.BytesIO(data)) as t:
    for m in t.getmembers():
        parts = Path(m.name).parts[1:]
        if m.isfile() and parts and parts[0] in ("exiftool", "lib", "README") and ".." not in parts:
            dst = out.joinpath(*parts)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(t.extractfile(m).read())
