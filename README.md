# KlarRaw

Entrauscht ganze Ordner von RAW-Dateien mit offenen KI-Modellen und schreibt lineare DNGs
für Lightroom, Capture One oder darktable. Rechnet nur auf der CPU und nur auf diesem Rechner.
Ins Internet geht KlarRaw nur, um Modelle zu laden. Die Telemetrie der ONNX Runtime ist abgeschaltet.

## Start unter Windows (10/11, 64 Bit)

Das Paket baut `python build_tools/windows.py <Arbeitsordner>` unter Linux (braucht mingw-w64).

1. ZIP vollständig entpacken, zum Beispiel nach `C:\KlarRaw`.
2. `KlarRaw starten.bat` doppelklicken. Meldet sich SmartScreen: „Weitere Informationen“,
   dann „Trotzdem ausführen“. Das Programm ist nicht signiert.
3. Beim ersten Start unter „Modelle“ Okeinla (234 MB) und für Fujifilm Greycard Best (41 MB) laden.
4. RAW-Ordner wählen, Go drücken. Die Ergebnisse liegen im Unterordner `KlarRaw`.
   Die Originale werden nie verändert.

## Auf einem Server (Docker, Unraid)

Einrichten und Updates: siehe [unraid/README.md](unraid/README.md). Bedient wird KlarRaw dann im Browser, der Stapel läuft auf dem Server.

## Modelle

| Modell | Wofür |
| --- | --- |
| Okeinla 1.2 | Vorgabe für Bayer-Kameras (Sony, Samsung und andere) |
| Greycard Best | Vorgabe für Fujifilm X-Trans |
| Greycard Balanced | kleinere, schnellere Stufe |
| RawNIND | am schnellsten bei Bayer |

Unter „Vergleich“ rechnet KlarRaw denselben Ausschnitt mit allen geladenen Modellen.
Ziehen in einem Bild verschiebt alle gemeinsam.

## Einstellungen

- **Stärke nach ISO**: bei ISO 200 werden 35 % des Helligkeitsrauschens entfernt, bei ISO 3200 74 %,
  bei ISO 51200 90 %. Das übrige feine Korn hält das Bild lebendig. Für ein ganz glattes Bild
  ausschalten und den Regler auf 100 % stellen.
- **Farbrauschen**: 100 % entfernt alles.
- **Schärfen**: KlarRaw misst an den schärfsten Kanten des Bildes, wie unscharf Objektiv und Sensor
  zeichnen, in der Mitte und zum Rand hin, und rechnet das aus dem linearen Bild heraus
  (Richardson-Lucy). Wo nur Rauschen übrig ist, wird nicht geschärft. Dazu kommt in Bereichen
  mit Struktur zusätzlich ein kleiner Teil der Feinheiten zurück, die das Entrauschen entfernt hat.
  Danach im RAW-Konverter die Eingangsschärfung ausschalten oder senken. „Aus“ lässt alles unverändert.
- **Objektivfehler korrigieren**: gleicht Verzeichnung, dunkle Ecken und Farbsäume aus, mit den Daten,
  die Sony- und Fujifilm-Kameras zum Objektiv ins RAW schreiben. Fehlen sie (alte Kameras, manuelle
  Objektive), bleibt das Bild geometrisch unverändert. Im RAW-Konverter dann kein Objektivprofil
  zusätzlich anwenden, sonst wird doppelt korrigiert.
- **Hotpixel entfernen**: ersetzt einzelne defekte Bildpunkte vor dem Entrauschen.

## Grenzen dieser Testversion

- Objektivkorrektur nur für Sony und Fujifilm. Bei anderen Kameras kann der RAW-Konverter sein
  Profil anwenden; das Objektiv steht in den Metadaten.
- darktable schaltet bei linearen DNGs sein Belichtungsmodul nicht von selbst ein, das Bild
  erscheint dort dunkler als das RAW.
- Schärfen holt keine Details zurück, die bei hoher ISO im Rauschen untergegangen sind.
- Verkleinerte RAWs (Sony M/S und ähnliche) werden abgelehnt.
- Ein DNG ist etwa zwei- bis dreimal so groß wie das RAW.
- Keine Grafikkarte.

Einstellungen, Modelle und das Protokoll `klarraw.log` liegen in `%LOCALAPPDATA%\KlarRaw`.
Zum Entfernen diesen Ordner und den Programmordner löschen.

## Kommandozeile

    python\python.exe -m klarraw D:\Fotos --out E:\Entrauscht --model okeinla --luma 80 --sharpen strong

## Lizenz

GPL-3.0-or-later. Fremde Bestandteile stehen in THIRD_PARTY.
