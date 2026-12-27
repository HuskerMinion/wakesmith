# wakesmith auf Deutsch (experimentell)

wakesmith kann testweise deutsche Wake Words trainieren, zum Beispiel „hallo computer“. Sie laufen auf
ESPHome-Geräten (microWakeWord, z. B. Home Assistant Voice PE) und mit openWakeWord. Das ist neu und
noch nicht ausgereift. Am Ende steht, welche Rückmeldung am meisten hilft.

Die Oberfläche ist auf Englisch. Die Namen der Schaltflächen stehen hier **fett**, so wie auf der Seite.

## Was du brauchst

- System: Linux (z. B. Ubuntu), Windows 11 mit WSL2 oder macOS mit Apple-Silicon (dort rechnet die
  Apple-GPU).
- Grafikkarte: NVIDIA, Intel Arc, Apple-Silicon oder AMD (experimentell). Ohne GPU geht es auch, nur
  langsamer.
- Speicher: etwa 50 GB freier Plattenplatz (plus rund 20 GB pro Projekt während des Trainings) und
  16 GB RAM oder mehr.
- Python 3.10 bis 3.12. uv lädt 3.12 bei Bedarf selbst.
- Mikrofon für echte Aufnahmen im Browser. Deine Stimme und die deiner Familie machen das Modell viel
  besser.

## 1. Installieren

Lade die neueste `wakesmith-<version>-py3-none-any.whl` (0.4.15 oder neuer) von der
[Releases-Seite](https://github.com/HuskerMinion/wakesmith/releases) herunter. Dann in einem
Terminal, im Ordner mit der Datei:

```bash
sudo apt install espeak-ng git                       # Debian/Ubuntu; espeak-ng wandelt Text in Lautschrift um
# auf macOS stattdessen: brew install espeak-ng git
curl -LsSf https://astral.sh/uv/install.sh | sh      # uv installiert Python-Programme
uv tool install --python 3.12 ./wakesmith-<version>-py3-none-any.whl
wakesmith setup      # passendes PyTorch für deine GPU, lädt ~25 GB Daten
wakesmith serve      # dann http://localhost:8765/ im Browser öffnen
```

`--python 3.12` sorgt dafür, dass uv die passende Python-Version nimmt und sie bei Bedarf lädt.

Öffne nach der uv-Installation einmal ein neues Terminal, damit der Befehl `wakesmith` gefunden wird.
`wakesmith setup` dauert je nach Leitung eine Weile. `wakesmith doctor` zeigt, ob alles da ist und
welche GPU erkannt wurde.

## 2. Deutsch einschalten

Öffne links **Data & licenses**. Setze im Abschnitt **Languages** den Haken bei **Offer German for new
wake words (experimental)**.

Auf der Kommandozeile:

```bash
WAKESMITH_EXPERIMENTAL_LANGUAGES=1 wakesmith new "hallo computer" --language de
```

## 3. Das Wort anlegen

- Links **New wake word**, dann den Einsatzzweck wählen (z. B. ESPHome-Gerät).
- Wähle bei **Language** **Deutsch (experimental)**. Tippe die Phrase klein geschrieben ein. Umlaute
  sind erlaubt.
- **Hear it** spielt die Phrase mit einer deutschen Stimme ab. Klingt sie falsch, schreib sie so, wie
  man sie spricht.
- **Suggest sound-alikes** schlägt ähnlich klingende Wörter vor, auf die das Modell *nicht* reagieren
  soll. Klick unpassende weg und ergänze eigene.

Gute Wake Words haben drei bis fünf Silben und kommen im Alltag selten genau so vor. „Computer“ allein
löst öfter aus als „hallo computer“.

Wähle für den ersten Durchlauf unter **Advanced** die Größe **Quick test**. Nach wenigen Minuten siehst
du, ob alles läuft. Für ein brauchbares Modell nimm danach **Standard**.

## 4. Echte Aufnahmen machen

Mit **Next: real voices** geht es zum Aufnehmen. Drück unter **Record here** auf das Mikrofon und sag
die Phrase einmal. Die Aufnahme endet von selbst. Die Seite sagt dir jedes Mal, wie du sprechen sollst
(leise, laut, von weiter weg, mit Fernseher im Hintergrund).

- Ziel: mindestens 40 bis 50 Aufnahmen, gern von mehreren Personen. Trag bei jeder Aufnahme den Namen
  der Person ein.
- Jede vierte Aufnahme wird zurückgelegt und nie trainiert. Damit wird das Modell ehrlich getestet.
- Ein paar Aufnahmen mit Raumgeräusch helfen gegen Fehlauslösungen: Gespräche, Fernseher, ohne das Wort.

Auf Deutsch sind echte Aufnahmen wichtiger als auf Englisch. Für Englisch gibt es über 900
synthetische Sprecher, für Deutsch nur eine Handvoll Stimmen. In unserem Test hat ein Modell nur aus
synthetischen Stimmen eine deutsche Stimme, die es nie gehört hatte, meist erkannt. Sprecher mit
fremdem Akzent erkannte es kaum. Echte Aufnahmen aus deinem Haushalt sind der größte Gewinn.

Das Mikrofon funktioniert nur auf `localhost` oder über HTTPS. Läuft wakesmith auf einem anderen
Rechner, starte es mit `wakesmith serve --host 0.0.0.0 --https`. Bestätige die Zertifikatswarnung
einmal. Der Tab **Common Voice** hilft bei Deutsch noch nicht.

## 5. Trainieren

**Train** startet das Training. Fortschritt und Restzeit stehen auf der Seite **Training**.

Beim ersten deutschen Wort werden die deutschen Stimmen geladen (etwa 0,5 GB).

Mit einer GPU dauert ein Durchlauf bei **Standard** etwa 15 bis 30 Minuten (15 auf einer RTX 5060 Ti).
Ein **Quick test** dauert etwa 8 Minuten. Ohne GPU dauert es deutlich länger.

Beim ersten Durchlauf hört Whisper alle ähnlich klingenden Aufnahmen ab. Es lässt die weg, die es als
das Wort selbst hört. Sonst lernt das Modell, sein eigenes Wort zu überhören. Das braucht eine GPU, ohne
GPU wird es übersprungen. Mit einer Karte dauert es bei **Standard** etwa eine halbe Stunde, nur einmal.

## 6. Ergebnis prüfen und exportieren

Unter **Results & export** siehst du, wie viele deiner zurückgelegten Aufnahmen erkannt werden und wie
oft das Modell pro Tag fälschlich auslöst. Dort wählst du die Schwelle (**cutoff**) und lädst das
Modell herunter:

- Für microWakeWord: `.tflite` und `.json` plus ein ESPHome-YAML-Schnipsel
- Für openWakeWord: `.tflite` für das Wyoming-Add-on

Das Modell meldet seine Sprache als `trained_languages: ["de"]`.

## Was am meisten hilft

Bitte eröffne ein [Issue auf GitHub](https://github.com/HuskerMinion/wakesmith/issues), gern auf
Deutsch, mit:

- Phrase, Gerät und GPU (die Ausgabe von `wakesmith doctor` genügt)
- Wie viele Aufnahmen von wie vielen Personen
- Im Alltag: Wie oft reagiert das Gerät bei 20 Versuchen? Und wie oft löst es pro Tag ungewollt aus?
- Klingen die deutschen Stimmen bei **Hear it** richtig? Passen die vorgeschlagenen Sound-alikes?
- Bei Fehlern: die letzten Zeilen aus dem Protokoll auf der Seite **Training**

## Mehr Funktionen

Die [englische README](../README.md) beschreibt weitere Funktionen: Aufnahmen von Geräten
(**Device clips**, mit Whisper auf Deutsch), **Record a room**, neue Versionen (**New version**, mit
der Angabe, wie sicher das Ergebnis ist), die Warteschlange (**Queue**) und Updates über die Seite
**Hardware**.

## Lizenzen

wakesmith ist für nichtkommerzielle Nutzung frei ([PolyForm Noncommercial](../LICENSE)).

Von den deutschen Stimmen sind Thorsten und Kerstin CC0. Pavoque ist CC BY-NC-SA (nicht kommerziell).
Eva K, Karlsson und Ramona stammen aus dem M-AILABS-Datensatz. Piper nennt dessen Bedingungen nicht
ausdrücklich, darum behandelt wakesmith sie als nur privat nutzbar. Das gilt auch für Modelle, die mit
ihnen trainiert wurden.
