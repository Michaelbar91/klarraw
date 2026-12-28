# Modelle weitertrainieren

Mit diesen Skripten sind KlarRaw 1 Fein (aus Greycard Best) und KlarRaw 1 Ruhig (aus Okeinla 1.2) entstanden.
Für KlarRaw selbst werden sie nicht gebraucht. Nötig sind Linux, eine NVIDIA-Karte mit 16 GB und rund 100 GB Platz.

    python3 -m venv umgebung
    umgebung/bin/pip install torch numpy rawpy onnx onnxruntime pillow

1. `1_laden.py`: Gewichte von Okeinla und dessen Trainingsbilder. `1b_frei.py`: gemeinfreie RAWs von raw.pixls.us.
   `greycard.py denoise-v20.onnx`: übernimmt die Gewichte von Greycard Best.
2. `2_vorbereiten.py`: verkleinert saubere RAWs auf ein Drittel. Dann hat jeder Pixel echte Messwerte aller
   drei Farben, die Vorlage also keine Farbsäume von der Farbberechnung. Eigene RAWs bis ISO 400: `--eigene ORDNER`.
   `2b_reihen.py`: ISO-Reihen vom Stativ und Aufnahmen mit Objektivdeckel.
3. `3_trainieren.py`: macht aus den Vorlagen künstliche Aufnahmen und lässt das Netz sie zurückgewinnen. Dazu
   kommen echte verrauschte Bilder mit der sauberen Aufnahme derselben Szene, auf Bruchteile von Pixeln ausgerichtet.
4. `4_ausgeben.py`: schreibt die ONNX-Datei für KlarRaw. `6_vergleichen.py`: vergleicht Netze an einer ISO-Reihe.

Die Läufe hinter KlarRaw 1 (Python 3.12, PyTorch 2.16):

    3_trainieren.py --name probe --schritte 20000
    3_trainieren.py --name zwei --schritte 60000 --von daten/laeufe/probe/netz-020000.pt
    # Ruhig
    3_trainieren.py --name drei-okeinla --netz okeinla --von daten/laeufe/zwei/netz-060000.pt --schritte 20000 --echt 0.35 --pruefen 2000
    # Fein
    3_trainieren.py --name drei-greycard --netz greycard --schritte 40000 --echt 0.35 --pruefen 2000

Die ersten beiden liefen mit früheren Fassungen der Skripte. Szenen, die in `pruefen.txt` stehen, und jede achte übrige werden nie trainiert, nur geprüft. Eigene Bilder
bleiben auf dem Rechner. Die eigenen Aufnahmen hinter KlarRaw 1 sind privat und nicht enthalten.

## Herkunft und Lizenz

GPL-3.0-or-later. `greycard.py` folgt [greycard](https://github.com/jessolmstead/greycard) von Jess Olmstead
(GPL-3.0-or-later), `nafnet.py` folgt [NAFNet](https://github.com/megvii-research/NAFNet) (MIT, siehe Kopf der
Datei) und [RawNIND](https://github.com/trougnouf/rawnind_jddc). Zu den Gewichten und Bildern siehe
[THIRD_PARTY.md](../THIRD_PARTY.md).
