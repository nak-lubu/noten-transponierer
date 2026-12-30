"""Transposition von MusicXML mit korrekter Notenschreibweise.

Statt nur MIDI-Tonhöhen zu verschieben, wird im Quintenzirkel gerechnet: Aus
Halbtonzahl und alter Tonart folgt die neue Tonart mit den wenigsten Vorzeichen
und daraus das passende Intervall. Alle Töne wandern um genau dieses Intervall,
dadurch bleibt ihre Funktion erhalten (Leitton bleibt Leitton: fis in g-Moll
wird einen Halbton höher zu fisis in gis-Moll, nicht zu g).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

STEPS = "CDEFGAB"
STEP_SEMITONES = (0, 2, 4, 5, 7, 9, 11)
SHARP_ORDER = "FCGDAEB"

ACCIDENTAL_NAMES = {
    -2: "flat-flat",
    -1: "flat",
    0: "natural",
    1: "sharp",
    2: "double-sharp",
}

_MAJOR = ["Ces", "Ges", "Des", "As", "Es", "B", "F", "C", "G", "D", "A", "E", "H", "Fis", "Cis"]
_MINOR = ["as", "es", "b", "f", "c", "g", "d", "a", "e", "h", "fis", "cis", "gis", "dis", "ais"]

# Elemente, die laut MusicXML-Schema in <note> vor <accidental> stehen.
_BEFORE_ACCIDENTAL = {
    "grace", "cue", "chord", "pitch", "unpitched", "rest", "duration", "tie",
    "instrument", "footnote", "level", "voice", "type", "dot",
}


def key_name(fifths: int) -> str:
    """Deutscher Name der Tonart, z. B. 'D-Dur / h-Moll'."""
    if not -7 <= fifths <= 7:
        return f"{fifths:+d} Quinten"
    return f"{_MAJOR[fifths + 7]}-Dur / {_MINOR[fifths + 7]}-Moll"


def key_alter(step: str, fifths: int) -> int:
    """Alteration, die die Tonartvorzeichnung für eine Stammtonstufe vorgibt."""
    if fifths > 0:
        return 1 if step in SHARP_ORDER[:fifths] else 0
    if fifths < 0:
        return -1 if step in SHARP_ORDER[fifths:] else 0
    return 0


@dataclass(frozen=True)
class Interval:
    fifths: int  # Verschiebung im Quintenzirkel (= Änderung der Vorzeichnung)
    steps: int  # Verschiebung in Stammtonstufen
    semitones: int


def choose_interval(semitones: int, old_fifths: int) -> Interval:
    """Wählt das Intervall, das zur Tonart mit den wenigsten Vorzeichen führt."""
    if semitones % 12 == 0:
        shift = 0
    else:
        base = (7 * semitones) % 12

        def cost(shift: int) -> tuple[int, bool]:
            new = old_fifths + shift
            # Gleichstand Fis-Dur/Ges-Dur: bei der bisherigen Vorzeichenart
            # bleiben; aus C-Dur aufwärts Kreuze, abwärts Been.
            prefer_sharps = old_fifths > 0 or (old_fifths == 0 and semitones > 0)
            return abs(new), (new > 0) != prefer_sharps

        shift = min((base + 12 * i for i in range(-3, 3)), key=cost)
    octaves = (7 * shift - semitones) // 12
    return Interval(shift, 4 * shift - 7 * octaves, semitones)


def midi(step: str, alter: float, octave: int) -> float:
    return 12 * (octave + 1) + STEP_SEMITONES[STEPS.index(step)] + alter


def transpose_pitch(
    step: str, alter: float, octave: int, interval: Interval, simplify: bool = False
) -> tuple[str, float, int]:
    """Verschiebt einen Ton. `simplify` schreibt Doppelvorzeichen enharmonisch um."""
    target = midi(step, alter, octave) + interval.semitones
    index = octave * 7 + STEPS.index(step) + interval.steps

    def spelled(i: int) -> tuple[str, float, int]:
        new_step, new_octave = STEPS[i % 7], i // 7
        return new_step, target - midi(new_step, 0, new_octave), new_octave

    result = spelled(index)
    limit = 1 if simplify else 2  # Dreifachvorzeichen gibt es praktisch nicht
    while abs(result[1]) > limit:
        index += 1 if result[1] > 0 else -1
        result = spelled(index)
    return result


# --------------------------------------------------------------------------
# MusicXML
# --------------------------------------------------------------------------


def _number(value: float) -> str:
    return str(int(value)) if value == int(value) else str(value)


def _read_pitch(pitch: ET.Element) -> tuple[str, float, int]:
    return (
        pitch.findtext("step", "C").strip(),
        float(pitch.findtext("alter") or 0),
        int(pitch.findtext("octave", "4")),
    )


def _write_pitch(pitch: ET.Element, step: str, alter: float, octave: int) -> None:
    for child in list(pitch):
        pitch.remove(child)
    ET.SubElement(pitch, "step").text = step
    if alter:
        ET.SubElement(pitch, "alter").text = _number(alter)
    ET.SubElement(pitch, "octave").text = str(octave)


def timeline(measure: ET.Element) -> tuple[list[tuple[int, int, ET.Element]], int]:
    """Liefert (Einsatzzeit, Dauer, Element) je Taktinhalt und die Taktlänge."""
    items: list[tuple[int, int, ET.Element]] = []
    cursor = end = chord_onset = 0
    for element in measure:
        duration = int(float(element.findtext("duration") or 0))
        if element.tag == "backup":
            cursor = max(0, cursor - duration)
        elif element.tag == "forward":
            cursor += duration
        elif element.tag == "note" and element.find("chord") is not None:
            items.append((chord_onset, duration, element))
        elif element.tag == "note":
            chord_onset = cursor
            items.append((cursor, duration, element))
            cursor += duration
        else:
            items.append((cursor, 0, element))
        end = max(end, cursor)
    return items, end


def _in_time_order(measure: ET.Element) -> list[ET.Element]:
    """Taktinhalt nach Einsatzzeit; Tonartwechsel vor gleichzeitigen Noten."""
    items, _ = timeline(measure)
    return [e for _, _, e in sorted(items, key=lambda i: (i[0], i[2].tag != "attributes"))]


def _ensure_key(part: ET.Element) -> None:
    """C-Dur wird oft ohne <key> notiert - zum Transponieren wird es gebraucht."""
    measure = part.find("measure")
    if measure is None:
        return
    attributes = measure.find("attributes")
    if attributes is None:
        attributes = ET.Element("attributes")
        measure.insert(0, attributes)
    if attributes.find("key") is None:
        key = ET.Element("key")
        ET.SubElement(key, "fifths").text = "0"
        position = sum(c.tag in {"footnote", "level", "divisions"} for c in attributes)
        attributes.insert(position, key)


def first_key(part: ET.Element) -> int:
    return int(part.findtext("measure/attributes/key/fifths") or 0)


def _shift_root(parent: ET.Element, prefix: str, interval: Interval) -> None:
    """Grundton bzw. Basston eines Akkordsymbols verschieben."""
    step_element = parent.find(f"{prefix}-step")
    if step_element is None or not step_element.text:
        return
    alter_element = parent.find(f"{prefix}-alter")
    alter = float(alter_element.text or 0) if alter_element is not None else 0
    step, alter, _ = transpose_pitch(step_element.text.strip(), alter, 4, interval, True)
    step_element.text = step
    if alter_element is not None:
        parent.remove(alter_element)
    if alter:
        element = ET.Element(f"{prefix}-alter")
        element.text = _number(alter)
        parent.insert(list(parent).index(step_element) + 1, element)


def transpose_part(part: ET.Element, semitones: int, simplify: bool = False) -> None:
    """Transponiert eine Stimme (auch mit mehreren Notenzeilen) an Ort und Stelle.

    Die Versetzungszeichen passen danach noch nicht: `write_accidentals` aufrufen.
    """
    _ensure_key(part)
    interval = choose_interval(semitones, first_key(part))
    for measure in part.iter("measure"):
        for element in _in_time_order(measure):
            if element.tag == "attributes":
                fifths = element.find("key/fifths")
                if fifths is not None:
                    old = int(fifths.text or 0)
                    interval = choose_interval(semitones, old)
                    for key in element.findall("key"):  # evtl. je Notenzeile eine
                        fifths = key.find("fifths")
                        if fifths is not None:
                            fifths.text = str(int(fifths.text or 0) + interval.fifths)
                        # Auflösungszeichen der alten Tonart gelten nicht mehr
                        cancel = key.find("cancel")
                        if cancel is not None:
                            key.remove(cancel)
            elif element.tag == "harmony":
                for tag in ("root", "bass"):
                    for parent in element.iter(tag):
                        _shift_root(parent, tag, interval)
            elif element.tag == "note":
                pitch = element.find("pitch")
                if pitch is not None:
                    _write_pitch(
                        pitch, *transpose_pitch(*_read_pitch(pitch), interval, simplify)
                    )


def _set_accidental(note: ET.Element, alter: float, courtesy: bool) -> None:
    name = ACCIDENTAL_NAMES.get(alter)
    if name is None:
        return
    element = ET.Element("accidental")
    element.text = name
    if courtesy:
        element.set("cautionary", "yes")
        element.set("parentheses", "yes")
    position = 0
    for i, child in enumerate(note):
        if child.tag in _BEFORE_ACCIDENTAL:
            position = i + 1
    note.insert(position, element)


def write_accidentals(part: ET.Element, courtesy: bool = True) -> None:
    """Setzt alle Versetzungszeichen neu, bei mehreren Notenzeilen je Zeile getrennt.

    Regeln: Ein Zeichen gilt bis zum Taktende und nur in seiner Oktave.
    Übergebundene Töne wiederholen es im neuen Takt nicht. Mit `courtesy` kommen
    eingeklammerte Erinnerungszeichen hinzu, wenn derselbe Ton in anderer Oktave
    oder im vorigen Takt abweichend alteriert war.
    """
    fifths = 0
    previous: dict[tuple[str, str, int], float] = {}
    for measure in part.iter("measure"):
        active: dict[tuple[str, str, int], float] = {}
        # Letzte tatsächlich erklungene Alteration, auch durch Überbindung
        sounded: dict[tuple[str, str, int], float] = {}
        for element in _in_time_order(measure):
            if element.tag == "attributes":
                value = element.findtext("key/fifths")
                if value is not None:
                    fifths = int(value)
                continue
            if element.tag != "note":
                continue
            for old in element.findall("accidental"):
                element.remove(old)
            pitch = element.find("pitch")
            if pitch is None:
                continue
            step, alter, octave = _read_pitch(pitch)
            staff = element.findtext("staff") or "1"
            place = (staff, step, octave)
            tied = any(t.get("type") == "stop" for t in element.findall("tie"))
            if tied and place not in sounded and previous.get(place) == alter:
                sounded[place] = alter
                continue
            expected = active.get(place, key_alter(step, fifths))
            if alter != expected:
                _set_accidental(element, alter, courtesy=False)
                active[place] = alter
            elif courtesy and place not in active and (
                any(p[:2] == place[:2] and a != alter for p, a in active.items())
                or (place not in sounded and previous.get(place, alter) != alter)
            ):
                _set_accidental(element, alter, courtesy=True)
                active[place] = alter
            sounded[place] = alter
        previous = sounded
