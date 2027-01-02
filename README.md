# KlarRaw

Entrauscht ganze Ordner von RAW-Dateien mit offenen KI-Modellen und schreibt lineare DNGs
für Lightroom, Capture One oder darktable. Rechnet nur auf diesem Rechner: auf der CPU,
im Docker-Image wahlweise auch auf Grafikeinheit oder NPU von Intel.
Ins Internet geht KlarRaw nur, um Modelle zu laden. Die Telemetrie der ONNX Runtime ist abgeschaltet.

## Start unter Windows (10/11, 64 Bit)

1. `KlarRaw-…-windows.zip` von [Releases](https://github.com/Michaelbar91/klarraw/releases/latest) laden und vollständig entpacken, zum Beispiel nach `C:\KlarRaw`.
2. `KlarRaw starten.bat` doppelklicken. Meldet sich SmartScreen: „Weitere Informationen“,
   dann „Trotzdem ausführen“. Das Programm ist nicht signiert.
3. Beim ersten Start unter „Modelle“ Okeinla (234 MB) und für Fujifilm Greycard Best (41 MB) laden.
4. RAW-Ordner wählen, Go drücken. Die Ergebnisse liegen im Unterordner `KlarRaw`.
   Die Originale werden nie verändert.

## Start unter Linux (x86-64)

`KlarRaw-…-linux-x86_64.tar.gz` von [Releases](https://github.com/Michaelbar91/klarraw/releases/latest)
entpacken und `./klarraw.sh` starten; die Oberfläche öffnet sich im Browser. Für die Kameradaten muss
Perl installiert sein, das ist es auf fast jedem System. Danach weiter wie unter Windows ab Schritt 3.

## Start auf dem Mac (Apple-Chip, ab macOS 14)

1. `KlarRaw-…-mac-apple-chip.zip` von [Releases](https://github.com/Michaelbar91/klarraw/releases/latest)
   laden, entpacken und `KlarRaw.app` in den Ordner „Programme“ legen.
2. Das Programm hat keine Apple-Signatur, macOS blockiert deshalb den ersten Start. Einmal im Terminal:

   ```bash
   xattr -dr com.apple.quarantine /Applications/KlarRaw.app
   ```

3. `KlarRaw.app` öffnen; die Oberfläche erscheint im Browser. Weiter wie unter Windows ab Schritt 3.

Für Macs mit Intel-Prozessor gibt es kein Paket, weil die ONNX Runtime dafür nicht mehr erscheint.

## Auf einem Server (Docker, Unraid)

Einrichten und Updates: siehe [unraid/README.md](unraid/README.md). Bedient wird KlarRaw dann im Browser, der Stapel läuft auf dem Server.

## Modelle

| Modell | Wofür |
| --- | --- |
| Okeinla 1.2 | Vorgabe für Bayer-Kameras (Sony, Samsung und andere) |
| Greycard Best | Vorgabe für Fujifilm X-Trans |
| Greycard Balanced | kleinere, schnellere Stufe |
| RawNIND | am schnellsten bei Bayer |
| KlarRaw 1 Fein | Greycard Best, für dieses Programm weitertrainiert: feine Zeichnung und kaum noch Farbflecken, bis etwa ISO 12800 |
| KlarRaw 1 Ruhig | Okeinla, weitertrainiert: schärfer als das Original, ruhige Farben über ISO 12800 |

„KlarRaw 1 (nach ISO)“ nimmt je Bild das passende der beiden; Fujifilm X-Trans rechnet darin Greycard Best.
Weitertrainiert wurde mit künstlich verrauschten Aufnahmen und mit ISO-Reihen vom Stativ, gemessen an Sony A1 II,
A7R IV und A9 III. Die ursprünglichen Modelle bleiben die Vorgabe.

**KlarRaw 2** ist ein eigenes, von Grund auf trainiertes Netz: ein Modell für jede ISO, für Bayer und X-Trans. Es ist
bisher nicht veröffentlicht. Wer die Datei `klarraw2.onnx` hat, legt sie in den Ordner `models` der Ablage (Docker:
`/daten/models`) und lädt die Seite neu, dann erscheint es in der Auswahl.

**KlarRaw 3** (`klarraw3.onnx`, ebenso nur als Datei) hat zusätzlich gelernt, Farbsäume des Objektivs wegzunehmen. Danach
gleicht KlarRaw die Farbe der Flächen wieder an die Sensordaten an.

Unter „Vergleich“ rechnet KlarRaw denselben Ausschnitt mit allen geladenen Modellen.
Ziehen in einem Bild verschiebt alle gemeinsam.

## Einstellungen

- **Stärke nach ISO**: bei ISO 200 werden 35 % des Helligkeitsrauschens entfernt, ab ISO 1600 rund
  70 %, bei ISO 51200 80 %. Das übrige feine Korn hält das Bild lebendig. In sehr
  dunklen Stellen bleibt weniger davon, dort sähe es grob aus. Für ein ganz glattes Bild ausschalten und den Regler auf 100 % stellen.
- **Farbrauschen**: 100 % entfernt alles.
- **Schärfen**: KlarRaw misst im Bild, wie unscharf Objektiv und Sensor zeichnen, in der Mitte und zum
  Rand hin, und rechnet das aus dem linearen Bild heraus (Richardson-Lucy). Bei wenig Rauschen misst es
  an der feinen Zeichnung selbst: Ein scharfes Objektiv wird dann sanfter geschärft als ein weiches, und
  was außerhalb des Fokus liegt, bleibt weitgehend unberührt. Bei viel Rauschen und bei X-Trans misst es
  an den schärfsten Kanten. Wo nur Rauschen übrig ist, wird nicht geschärft. Dazu kommt in Bereichen
  mit Struktur zusätzlich ein kleiner Teil der Feinheiten zurück, die das Entrauschen entfernt hat.
  Danach im RAW-Konverter die Eingangsschärfung ausschalten oder senken. „Aus“ lässt alles unverändert.
  „Netz Natürlich“ und „Netz Stark“ sind eigene Netze zum Schärfen, bisher nur als Dateien (`schaerfen-natuerlich.onnx`,
  `schaerfen-stark.onnx`, Ordner wie bei KlarRaw 2); erst wenn sie dort liegen, stehen sie zur Wahl. Sie ziehen deutlich
  weniger Säume an Kanten und lassen Unscharfes in Ruhe. „Natürlich“ bleibt nah an dem, was im Bild steckt, „Stark“ hebt
  Fell, Federn und Gewebe kräftiger hervor. Sie rechnen auf der CPU, bei 50 MP rund eine halbe Minute zusätzlich.
- **Objektivfehler korrigieren**: gleicht Verzeichnung, dunkle Ecken und Farbsäume aus, mit den Daten,
  die Sony- und Fujifilm-Kameras zum Objektiv ins RAW schreiben. Fehlen sie (alte Kameras, manuelle
  Objektive), bleibt das Bild geometrisch unverändert. Liegen Rot und Blau als Ganzes neben Grün, was
  diese Daten nicht kennen, misst KlarRaw das im Bild und richtet sie aus (nicht bei X-Trans und nur,
  wenn das Bild es deutlich zeigt). Mit KlarRaw 2 misst es den Versatz beider Farben am entrauschten Bild,
  auch den, der zum Rand hin wächst, und gleicht ihn ganz aus. Bei KlarRaw 2 und 3 verlieren außerdem dunkle
  Stellen dicht neben Hellem (Äste vor dem Himmel) das Violett, das ein offenes Objektiv dorthin streut; was
  Streulicht nicht erklärt, etwa violette Blüten, behält seine Farbe. Bei KlarRaw 3 rückt es Rot und Blau
  außerdem an feiner Zeichnung (Federn, Fell) Stelle für Stelle auf Grün und nimmt den schmalen
  Farbsaum weg, der an Dunklem neben hellen Kanten bleibt (weiße Schrift auf schwarzem Gehäuse), gemessen an der
  Farbe derselben Fläche ein Stück daneben. Im RAW-Konverter dann kein Objektivprofil
  zusätzlich anwenden, sonst wird doppelt korrigiert.
- Das Ergebnis zeigt bei Sony und Fujifilm immer den ganzen Sensor, auch wenn die Kamera auf 16:9 stand.
- **Hotpixel entfernen**: ersetzt einzelne defekte Bildpunkte vor dem Entrauschen.
- **Benchmark** (eigener Tab): misst jedes geladene Modell auf CPU, Grafikeinheit, NPU und Max-Leistung und
  rechnet auf ein 50-MP-Bild hoch. Das Ergebnis bleibt gespeichert und lässt sich als Text kopieren.
- **Rechnen auf** (Docker-Image): CPU, Grafikeinheit oder NPU für das Modell; Schärfen und alles Übrige
  rechnet immer die CPU. „Messen“ zeigt, was auf diesem Rechner am schnellsten ist. Das erste Ergebnis
  eines Geräts wird mit dem der CPU verglichen. Weicht es ab oder fällt das Gerät aus, rechnet die CPU
  weiter, und beim Bild steht der Grund. **Max-Leistung** lässt NPU und CPU gemeinsam rechnen: Sie
  teilen sich die Kacheln, und während die CPU ein Bild fertigstellt, entrauscht die NPU schon das
  nächste. Das braucht mehr Arbeitsspeicher; reicht er nicht, laufen die Bilder nacheinander.

## Die Textdatei bei den Ergebnissen

Nach jedem Durchgang, von Hand gestartet oder aus der Überwachung, liegt bei den Ergebnissen eine Textdatei:
`erfolgreich.txt`, `Teils mit Fehlern.txt` oder `Fehler.txt`. Darin steht je Bild, was zuletzt damit geschah,
bei Fehlern mit dem Grund; Fehler und abgebrochene Bilder stehen oben. Klappt ein Bild später doch noch,
ändern sich Inhalt und Name. Löscht man die Datei, beginnt die Liste neu.

## Ordner überwachen

Unter „Überwachung“ einen Ordner wählen und einschalten. Neue RAW-Dateien darin und in allen
Unterordnern verarbeitet KlarRaw dann von selbst, mit eigener Wahl unter „Rechnen auf“.

- Die Ergebnisse liegen in einem Unterordner `KlarRaw` neben den Bildern, also in `Fotos_1/KlarRaw`,
  `Fotos_2/KlarRaw` und so weiter. Mit eigenem Zielordner bleibt die Ordnerstruktur dort erhalten.
- Verarbeitet wird, was nach dem Einschalten dazukommt; auf Wunsch auch, was schon da ist.
- Wie oft KlarRaw nachsieht, ist einstellbar, vorgegeben sind 15 Minuten. Dazwischen schläft die
  Überwachung. „Jetzt nachsehen“ wartet nicht so lange.
- Ein Bild, das gerade kopiert wird, bleibt liegen, bis es sich eine Minute lang nicht mehr geändert hat.
  Ist sein Ende noch leer, weil die Kopie stockt, wartet KlarRaw eine Viertelstunde. Ändert sich die Datei
  während des Entrauschens doch noch, wird das Ergebnis verworfen und das Bild später neu verarbeitet.
- Modell, Stärke, Schärfe und Ausgabe gelten so, wie sie beim Einschalten eingestellt waren.
- Die Überwachung bleibt nach einem Neustart an und holt nach, was inzwischen dazukam.
- Umbenannte Ordner werden nicht noch einmal verarbeitet, vorhandene Ergebnisse nie überschrieben.
- Ein von Hand gestarteter Stapel hat Vorrang.

## Fertige Bilder vergrößern

Unter „Vergrößern“ ein einzelnes Bild oder einen ganzen Ordner wählen, dann 2-fach oder 4-fach je Seite.
Gedacht für starke Ausschnitte, alte kleine Bilder und große Drucke. Aus einem scharfen Bild mit 50 Megapixeln
holt auch das beste Modell kaum mehr heraus, als schon drin ist.

| Modell | Größe | Wofür |
| --- | --- | --- |
| NERVE | 14 MB | Vorgabe: natürlich, erfindet am wenigsten, lässt Unschärfe unscharf, am schnellsten |
| MoSR | 17 MB | zeichnet Fell, Haare und Laub schärfer nach; nur für saubere Bilder, es verstärkt Rauschen und JPEG-Spuren |
| NomosWebPhoto | 67 MB | für verrauschte oder stark komprimierte Vorlagen; erfindet Feines dazu, rund zehnmal langsamer als NERVE |

- Gelesen werden JPEG, TIFF (8 und 16 Bit, RGB oder Schwarzweiß), PNG und WebP. RAW und DNG erst entwickeln.
- Gespeichert wird als JPEG oder als TIFF mit 16 Bit, mit Farbprofil und Kameradaten, im Unterordner `KlarRaw`
  mit `-2x` oder `-4x` im Namen. Auch hier liegt danach die Textdatei dabei.
- Ein Ergebnis darf höchstens 400 Megapixel haben. 50 Megapixel gehen also 2-fach, 4-fach bis 25 Megapixel.
- Farbe und Helligkeit gleicht KlarRaw laufend mit dem Ausgangsbild ab, denn manche Modelle verschieben sie.
- Vergrößern, Stapel und Überwachung warten aufeinander. Neue Bilder der Überwachung kommen danach an die Reihe.

## Grenzen dieser Testversion

- Verzeichnung und dunkle Ecken korrigiert KlarRaw nur bei Sony und Fujifilm. Bei anderen Kameras kann der RAW-Konverter sein
  Profil anwenden; das Objektiv steht in den Metadaten.
- darktable schaltet bei linearen DNGs sein Belichtungsmodul nicht von selbst ein, das Bild
  erscheint dort dunkler als das RAW.
- Sony-Sensoren zeichnen meist etwas mehr Licht auf, als die Kamera im RAW angibt. KlarRaw nutzt diesen Bereich, damit
  helles Fell nicht rosa wird, und vermerkt den Ausgleich der Helligkeit im DNG. Programme, die den Vermerk nicht
  beachten, zeigen das Bild etwa eine Zehntelblende dunkler.
- Schärfen holt keine Details zurück, die bei hoher ISO im Rauschen untergegangen sind.
- Verkleinerte RAWs (Sony M/S und ähnliche) werden abgelehnt.
- Ein DNG ist etwa zwei- bis dreimal so groß wie das RAW.
- Grafikeinheit und NPU nur im Docker-Image und nur von Intel.

Einstellungen, Modelle und das Protokoll `klarraw.log` liegen in `%LOCALAPPDATA%\KlarRaw` (Windows),
`~/.local/share/klarraw` (Linux) oder `~/Library/Application Support/KlarRaw` (Mac).
Zum Entfernen diesen Ordner und den Programmordner löschen.

## Kommandozeile

    python\python.exe -m klarraw D:\Fotos --out E:\Entrauscht --model okeinla --luma 80 --sharpen strong

Linux: `./klarraw.sh ~/Fotos …`, Mac: `/Applications/KlarRaw.app/Contents/MacOS/KlarRaw ~/Fotos …`

## Neue Fassungen

Ein Push auf `main` baut das Docker-Image neu. Steigt dabei die Nummer in `klarraw/__init__.py`, entsteht
zusätzlich ein Release mit den Paketen für Windows, Linux und Mac. Veröffentlicht wird nur, was die Tests
auf dem jeweiligen System besteht. Von Hand: `build_tools/windows.py` und `build_tools/unix.py`.

## Lizenz

GPL-3.0-or-later. Fremde Bestandteile stehen in THIRD_PARTY.
