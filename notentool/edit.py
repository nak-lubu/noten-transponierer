"""Falsch erkannte Noten in der Partitur korrigieren."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

from .transpose import (
    STEPS, _in_time_order, _read_pitch, _write_pitch, key_alter, write_accidentals,
)

_GERMAN = dict(zip(STEPS, ("C", "D", "E", "F", "G", "A", "H")))
_SPECIAL = {("E", -1): "Es", ("A", -1): "As", ("B", -1): "B",
            ("E", -2): "Eses", ("A", -2): "Ases", ("B", -2): "Heses"}
_SUFFIX = {-2: "eses", -1: "es", 0: "", 1: "is", 2: "isis"}


@dataclass(frozen=True)
class NoteInfo:
    id: str
    measure: int  # Position des Taktes ab 1
    name: str


def german_name(step: str, alter: float, octave: int) -> str:
    name = _SPECIAL.get((step, alter)) or _GERMAN[step] + _SUFFIX.get(alter, "")
    return f"{name}{octave}"


def assign_ids(root: ET.Element) -> None:
    """Feste Kennungen, die Herauslösen, Transponieren und Notensatz überstehen."""
    for number, note in enumerate(root.iter("note"), 1):
        note.set("id", f"note-{number}")


def list_notes(score: ET.Element) -> list[NoteInfo]:
    """Töne (ohne Pausen) einer Einzelstimme in Spielreihenfolge."""
    notes = []
    for number, measure in enumerate(score.iterfind("part/measure"), 1):
        for element in _in_time_order(measure):
            pitch = element.find("pitch") if element.tag == "note" else None
            if pitch is not None and element.get("id"):
                notes.append(NoteInfo(element.get("id"), number, german_name(*_read_pitch(pitch))))
    return notes


def _find(root: ET.Element, note_id: str) -> tuple[ET.Element, ET.Element, ET.Element]:
    for part in root.findall("part"):
        for measure in part.findall("measure"):
            for note in measure.findall("note"):
                if note.get("id") == note_id and note.find("pitch") is not None:
                    return part, measure, note
    raise KeyError(note_id)


def _staff(note: ET.Element) -> str:
    return note.findtext("staff") or "1"


def _tied_group(part: ET.Element, note: ET.Element) -> list[ET.Element]:
    """Die Note samt allen angebundenen: Sie sind ein einziger Ton."""
    pitch = _read_pitch(note.find("pitch"))
    same = [
        e
        for measure in part.findall("measure")
        for e in _in_time_order(measure)
        if e.tag == "note"
        and e.find("pitch") is not None
        and _staff(e) == _staff(note)
        and _read_pitch(e.find("pitch")) == pitch
    ]

    def tied(element: ET.Element, kind: str) -> bool:
        return any(t.get("type") == kind for t in element.findall("tie"))

    first = last = same.index(note)
    while first > 0 and tied(same[first], "stop") and tied(same[first - 1], "start"):
        first -= 1
    while last + 1 < len(same) and tied(same[last], "start") and tied(same[last + 1], "stop"):
        last += 1
    return same[first : last + 1]


def _alter_in_force(part, measure, note, step: str, octave: int) -> float:
    """Alteration, die an dieser Stelle ohne eigenes Zeichen gilt."""
    fifths = 0
    for current in part.findall("measure"):
        result = None
        for element in _in_time_order(current):
            if element is note:
                return key_alter(step, fifths) if result is None else result
            if element.tag == "attributes" and element.findtext("key/fifths") is not None:
                fifths = int(element.findtext("key/fifths"))
            elif element.tag == "note" and _staff(element) == _staff(note):
                pitch = element.find("pitch")
                if pitch is not None:
                    s, a, o = _read_pitch(pitch)
                    if (s, o) == (step, octave):
                        result = a
        if current is measure:
            break
    return key_alter(step, fifths)


def _apply(part: ET.Element, note: ET.Element, step: str, alter: float, octave: int) -> None:
    for element in _tied_group(part, note):
        _write_pitch(element.find("pitch"), step, alter, octave)
    write_accidentals(part, courtesy=False)


def move_position(root: ET.Element, note_id: str, direction: int) -> bool:
    """Einen Platz im Liniensystem nach oben (+1) oder unten (-1).

    Die Note bekommt das Vorzeichen, das auf dem neuen Platz gerade gilt.
    """
    part, measure, note = _find(root, note_id)
    step, _, octave = _read_pitch(note.find("pitch"))
    octave, index = divmod(octave * 7 + STEPS.index(step) + direction, 7)
    if not 0 <= octave <= 9:
        return False
    step = STEPS[index]
    _apply(part, note, step, _alter_in_force(part, measure, note, step, octave), octave)
    return True


def change_accidental(root: ET.Element, note_id: str, direction: int) -> bool:
    """Gleicher Platz, aber einen Halbton höher (+1) oder tiefer (-1)."""
    part, _, note = _find(root, note_id)
    step, alter, octave = _read_pitch(note.find("pitch"))
    if abs(alter + direction) > 2:
        return False
    _apply(part, note, step, alter + direction, octave)
    return True
