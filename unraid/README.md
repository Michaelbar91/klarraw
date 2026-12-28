# KlarRaw auf Unraid

Image: `ghcr.io/michaelbar91/klarraw:latest`

## Einrichten

1. Im Unraid-Terminal die Vorlage holen:

   ```bash
   wget -O /boot/config/plugins/dockerMan/templates-user/my-klarraw.xml https://raw.githubusercontent.com/Michaelbar91/klarraw/main/unraid/my-klarraw.xml
   ```

2. Docker-Tab, **Add Container**, bei Template **KlarRaw** wählen.
3. Bei **Bilder** den Ordner mit den RAW-Dateien eintragen, zum Beispiel `/mnt/user/Fotos`. **Apply**.
4. Auf das Symbol von KlarRaw klicken, **WebUI**. Unter „Modelle“ einmal Okeinla (234 MB) und für
   Fujifilm Greycard Best (41 MB) laden.

## NPU oder Grafikeinheit von Intel nutzen

Das Gerät muss einmal an den Container durchgereicht werden:

1. Im Unraid-Terminal nachsehen, was es gibt. Nur eintragen, was hier erscheint, sonst startet der Container nicht:

   ```bash
   ls -d /dev/accel/accel0 /dev/dri
   ```

2. Docker-Tab, KlarRaw, **Edit**, ganz unten **Add another Path, Port, Variable, Label or Device**.
3. Config Type **Device**, Name `NPU`, Value `/dev/accel/accel0`, **Add**. Für die Grafikeinheit ebenso mit `/dev/dri`.
4. **Apply**. In KlarRaw unter „Rechnen auf“ das Gerät wählen. Der Tab „Benchmark“ vergleicht alle Modelle auf allen Geräten.

**Max-Leistung** nutzt NPU und CPU gemeinsam. Es lohnt sich vor allem bei mehreren Bildern hintereinander.

Beim ersten Mal übersetzt KlarRaw das Modell für das Gerät. Das Ergebnis liegt danach unter `/daten/geraete`.

## Updates

Jede Änderung am Programm auf `main` baut GitHub zu einem neuen Image. Veröffentlicht wird es nur, wenn
die Tests und ein echtes Entrauschen darin gelingen. Unraid zeigt es im Docker-Tab nach **Check for
Updates** als „update ready“. Modelle und Einstellungen bleiben erhalten.

Zurück auf eine ältere Fassung: im Container bei Repository `latest` durch ein anderes Tag von der
[Paketseite](https://github.com/Michaelbar91/klarraw/pkgs/container/klarraw) ersetzen, zum Beispiel `0.4.0` oder `sha-…`.

## Gut zu wissen

- **Der Stapel läuft auf dem Server.** Browser oder Rechner dürfen zu, später zeigt die Seite den Stand.
- **Ordner überwachen**: Unter „Überwachung“ zum Beispiel `/bilder` wählen, dann werden neue Bilder in
  `Fotos_1`, `Fotos_2` und allen weiteren Unterordnern von selbst verarbeitet. KlarRaw liest dafür
  alle 15 Minuten die Ordnerliste, der Abstand ist einstellbar. Liegen die Bilder auf Festplatten, kann das
  schlafende Platten wecken; auf dem Cache (SSD) spielt es keine Rolle.
- **Ergebnisse** liegen im Unterordner `KlarRaw` neben den RAWs, oder unter „Ausgabe“, wenn dort ein
  Ordner eingetragen und im Programm als Zielordner gewählt ist. Sie gehören nobody:users wie andere
  Dateien auf Freigaben. Originale werden nie geändert; wer sicher gehen will, setzt „Bilder“ auf nur
  lesen und nutzt „Ausgabe“.
- **Ging alles gut?** Das sagt die Textdatei bei den Ergebnissen schon mit ihrem Namen: `erfolgreich.txt`,
  `Teils mit Fehlern.txt` oder `Fehler.txt`.
- **Fertige Bilder vergrößern**: im Tab „Vergrößern“, nur auf Knopfdruck. Die Modelle dafür (zusammen 98 MB) einmal
  unter „Modelle“ laden. Solange das läuft, wartet die Überwachung.
- **Arbeitsspeicher**: etwa 5 bis 6 GB während der Arbeit (50 bis 61 MP), fünf Minuten danach wird er freigegeben.
- **CPU**: Andere Container haben Vorrang (`--cpu-shares=256`). Wer Kerne frei halten will, nutzt das
  CPU-Pinning von Unraid; KlarRaw hält sich daran.
- **Keine Anmeldung.** Wer die Seite im Heimnetz öffnen kann, kann sie bedienen und die eingebundenen
  Ordner sehen. Den Port nicht ins Internet weiterleiten. Hinter einem Reverse Proxy dessen Namen bei
  `KLARRAW_HOSTS` eintragen.
- **Entfernen**: Container samt Image im Docker-Tab löschen, dann `/mnt/user/appdata/klarraw`.

## Selbst bauen

```bash
docker build -t klarraw:latest -f docker/Dockerfile .
```

Grundlagen, Pakete und ExifTool sind auf Prüfsummen festgelegt. Ohne Unraid: `docker/compose.yaml`.
