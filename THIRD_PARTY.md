# Fremde Bestandteile

Modelle (nicht enthalten, werden von der Quelle geladen):

- Okeinla 1.2, GPL-3.0-only, https://github.com/AyedaOk/okeinla
- Greycard, GPL-3.0-or-later, https://github.com/jessolmstead/greycard (Aufbereitung der Eingaben danach nachgebaut)
- KlarRaw 1 Fein: am 28.12.2026 aus Greycard Best (denoise-v20, Jess Olmstead) weitertrainiert, GPL-3.0-or-later
- KlarRaw 1 Ruhig: am 28.12.2026 aus Okeinla 1.2 (Ayéda Okambawa) weitertrainiert, GPL-3.0-only; Bauart NAFNet,
  Copyright (c) 2022 megvii-model, MIT, https://github.com/megvii-research/NAFNet
- Trainiert wurden beide mit eigenen Aufnahmen, gemeinfreien RAWs (CC0) von https://raw.pixls.us und dem
  Okeinla dataset, Copyright Ayéda Okambawa, CC BY-SA 4.0, https://huggingface.co/datasets/AyedaOk/okeinla-dataset
  (Skripte und Aufrufe: training/ in https://github.com/Michaelbar91/klarraw)
- RawNIND in der Fassung von darktable, GPL-3.0, https://github.com/trougnouf/rawnind_jddc und
  https://github.com/darktable-org/darktable-ai
- NERVE von Philip Hofmann, Apache-2.0, https://huggingface.co/Phips/NERVE
- 4xNomos2_hq_mosr und 4xNomosWebPhoto_esrgan von Philip Hofmann, CC-BY-4.0, https://github.com/Phhofm/models

Das Schärfen folgt der Idee des „Capture Sharpening“ von RawTherapee und darktable (Ingo Weyrich, GPL-3.0);
der Code ist neu geschrieben. Die Bedeutung der Sony- und Fujifilm-Korrekturdaten stammt aus darktable
(GPL-3.0), Vignettierung und Farbsäume wurden an Bildern neu abgestimmt.

Im Windows-Paket:

- Python 3.13, PSF License, https://www.python.org (python/LICENSE.txt)
- NumPy, BSD-3-Clause; ONNX Runtime, MIT; rawpy, MIT; Pillow, MIT-CMU; protobuf, BSD-3-Clause;
  certifi, MPL-2.0; flatbuffers, Apache-2.0; packaging, Apache-2.0 oder BSD-2-Clause
  (Lizenztexte in python/Lib/site-packages/*.dist-info)
- LibRaw (in rawpy), LGPL-2.1 oder CDDL-1.0, https://www.libraw.org
- ExifTool von Phil Harvey, Artistic License oder GPL, https://exiftool.org (app/exiftool)
- Microsoft Visual C++ Runtime (msvcp140.dll, msvcp140_1.dll, vcruntime140*.dll), weitergegeben
  nach den Bedingungen von Microsoft für verteilbaren Code

In den Paketen für Linux und Mac: dieselben Python-Pakete und ExifTool, dazu Python aus
python-build-standalone (https://github.com/astral-sh/python-build-standalone; PSF License und die
Lizenzen der enthaltenen Bibliotheken).

Im Docker-Image: dieselben Python-Pakete und ExifTool (/opt/exiftool), dazu Python und Debian 13 mit Perl
aus den offiziellen Images python:3.13 (Lizenztexte in /usr/share/doc und den dist-info-Ordnern).

Nur im Docker-Image, unverändert von Intel:

- OpenVINO, Apache-2.0, https://github.com/openvinotoolkit/openvino
- NPU-Treiber und NPU-Compiler, MIT und Apache-2.0, https://github.com/intel/linux-npu-driver
- Compute Runtime und Graphics Memory Management Library, MIT, https://github.com/intel/compute-runtime
- Graphics Compiler, MIT, mit Teilen von LLVM (Apache-2.0 mit LLVM-Ausnahme), https://github.com/intel/intel-graphics-compiler

## NAFNet (Bauart von KlarRaw 1 Ruhig, Okeinla und RawNIND)

```
MIT License

Copyright (c) 2022 megvii-model

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
