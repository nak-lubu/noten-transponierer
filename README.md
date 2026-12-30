# 🎼 Noten-Transponierer

Web-App in Python: Notenblatt als PDF oder Bild laden, eine Stimme auswählen,
einzeln anzeigen und in Halbtonschritten transponieren – mit passender
Tonartvorzeichnung und korrekt gesetzten Versetzungszeichen.

## Funktionen

- **Laden:** PDF (auch mehrseitig), PNG, JPG, WebP, TIFF, BMP oder MusicXML; mehrere
  Bilder und PDFs lassen sich anordnen und werden als ein Stück erkannt
- **Doppelseiten:** Fotos eines aufgeschlagenen Buchs werden erkannt und in linke und
  rechte Seite geteilt
- **Vom Blatt übernommen:** Titel, Urheber, Tempo, Taktart, Wiederholungszeichen samt
  Klammern und der Liedtext, Silbe für Silbe und nach Strophen getrennt
- **Takte abgleichen:** alle Stimmen haben gleich viele Takte; fehlende Zeilen werden zu
  Pausen, Takte mit falscher Länge und abweichende Taktzahlen werden gemeldet
- **Wiederholungen setzen:** für Lieder, deren Strophen ohne Zeichen untereinander stehen
- **Stimme wählen:** jede Notenzeile einzeln, bei mehrstimmigen Zeilen auch nur
  Ober- oder Unterstimme
- **Transponieren:** ±1 Halbton und ±1 Oktave per Knopf, bis ±2 Oktaven
- **Seiten auswählen:** aus einem größeren PDF (z. B. Liederheft) nicht benötigte Seiten
  entfernen, damit nur ein Lied erkannt wird
- **Alle Stimmen:** das ganze Stück sauber neu gesetzt, transponierbar, als PDF und
  MusicXML; alle Stimmen zusammen mit einem Instrument abspielen
- **Notieren für:** Stimme für transponierende Instrumente umschreiben, z. B. für das
  Altsaxophon (Es) eine große Sexte höher (aus C-Dur wird A-Dur); auch Horn (F),
  Klarinette, Trompete und Fagott, jeweils im üblichen Schlüssel
- **Korrigieren:** Note für Note durchgehen (Buttons oder Pfeiltasten), falsch
  erkannte Töne höher oder tiefer setzen, dazu die ungefähre Stelle der Vorlage
- **Anhören:** Einzelstimme mit Klavier, Saxophonen, Klarinette, Flöte, Streichern und
  weiteren Instrumenten abspielen, Tempo und Starttakt wählbar
- **Export:** Stimme als PDF, MusicXML oder MP3, ganze Partitur als MusicXML

## Installation

Benötigt Python 3.11 oder neuer.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Bei der ersten Erkennung lädt homr einmalig seine Modelle und die der Texterkennung aus dem
Internet. Danach läuft die Erkennung lokal. Auch jeder Instrumentenklang wird beim
ersten Abspielen einmalig geladen (rund 3 MB, abgelegt in `~/.cache/notentool`).

## Online stellen

Gedacht für die [Streamlit Community Cloud](https://share.streamlit.io)
(kostenlos, höchstens 2,7 GB Speicher je App; die Erkennung braucht rund 1,5 GB):

1. Dieses Projekt in ein GitHub-Repository legen.
2. Auf share.streamlit.io mit GitHub anmelden, **Create app** wählen.
3. Repository, Branch `main` und Datei `app.py` angeben, unter **Advanced settings**
   Python 3.12 einstellen und **Deploy** drücken.

Mehrere Erkennungen gleichzeitig laufen nacheinander. Nach längerer Pause schläft die
App ein und lädt beim nächsten Start die Modelle neu. Hochgeladene Noten werden nur zur
Erkennung zwischengespeichert, nicht dauerhaft abgelegt.

## So wird transponiert

Gerechnet wird im Quintenzirkel statt nur mit Halbtönen. Gewählt wird die
Zieltonart mit den wenigsten Vorzeichen; alle Töne wandern um dasselbe Intervall.
Leitereigene Töne bleiben dadurch leitereigen und Leittöne bleiben Leittöne.
Tonartwechsel im Stück werden abschnittsweise behandelt. Versetzungszeichen werden
danach neu gesetzt: gültig bis Taktende, nur in ihrer Oktave, nicht wiederholt bei
Überbindungen. Erinnerungszeichen in Klammern sind abschaltbar.

## Grenzen

- Die Erkennung ist auf **gedruckte** Noten ausgelegt; Handschrift funktioniert
  kaum. Fehler kommen vor, also immer mit der Vorlage vergleichen.
- Liedtext kann Lesefehler enthalten; eng gesetzte Wörter kleben manchmal zusammen.
  Dynamik und Fingersätze werden nicht zuverlässig übernommen.
- Sprünge wie D.C., D.S. und Coda werden nicht erkannt.
- Im Tool lassen sich Tonhöhen und Vorzeichen korrigieren. Falsche Notenwerte oder
  fehlende Noten: „Erkannte Partitur als MusicXML“ laden, in
  [MuseScore](https://musescore.org) ausbessern, hier wieder hochladen.
- Die Wiedergabe führt Wiederholungen und Klammern aus. Vorschlagsnoten, Dynamik und
  Artikulation werden nicht berücksichtigt.
- „Notieren für“ setzt voraus, dass die Vorlage klingend notiert ist.

## Aufbau

| Datei | Aufgabe |
|---|---|
| `app.py` | Oberfläche (Streamlit) |
| `notentool/order.py` | Reihenfolge mehrerer Dateien |
| `notentool/omr.py` | PDF/Bild → MusicXML mit [homr](https://github.com/liebharc/homr) |
| `notentool/page_text.py` | Text der Seite lesen (RapidOCR) |
| `notentool/assemble.py` | Seiten und Systeme zu einer Partitur zusammensetzen |
| `notentool/lyrics.py` | Silben den Noten zuordnen |
| `notentool/repeats.py` | Wiederholungen setzen und ausführen |
| `notentool/score.py` | Stimmen auflisten und herauslösen |
| `notentool/edit.py` | Einzelne Noten korrigieren |
| `notentool/transpose.py` | Transposition und Versetzungszeichen |
| `notentool/audio.py` | Wiedergabe mit Instrumentenklängen |
| `notentool/render.py` | Notensatz mit [Verovio](https://www.verovio.org), PDF-Export |

Tests: `pip install -r requirements-dev.txt && pytest`

## Lizenzhinweis

Dieses Projekt steht unter der [AGPL-3.0](LICENSE), passend zur eingebundenen
Notenerkennung homr. Wer eine veränderte Fassung öffentlich betreibt, muss deren
Quelltext anbieten. Verovio steht unter der LGPL-3.0.

Die Instrumentenklänge stammen aus dem SoundFont FluidR3_GM von Frank Wen
([CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)), aufbereitet in
[midi-js-soundfonts](https://github.com/gleitz/midi-js-soundfonts).
