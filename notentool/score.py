"""Stimmen einer MusicXML-Partitur auflisten und einzeln herauslösen."""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from .transpose import STEPS, timeline, transpose_part, write_accidentals

_CLEFS = {
    ("G", "2"): "Violinschlüssel",
    ("F", "4"): "Bassschlüssel",
    ("C", "3"): "Altschlüssel",
    ("C", "4"): "Tenorschlüssel",
}
_GENERIC_NAMES = {"", "voice", "piano", "music", "part"}
_STAFF_NUMBERED = {"clef", "key", "time", "staff-details", "transpose"}


@dataclass(frozen=True)
class Voice:
    part_id: str
    staff: int
    line: str  # "all" = ganzes System, "upper"/"lower" = Ober-/Unterstimme
    label: str


def parse(xml: str | bytes) -> ET.Element:
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as error:
        raise ValueError("Die Datei ist kein gültiges MusicXML.") from error
    if root.tag != "score-partwise" or root.find("part/measure") is None:
        raise ValueError("Die Datei enthält keine lesbare Partitur (score-partwise).")
    return root


def _staff_of(element: ET.Element) -> int:
    return int(element.findtext("staff") or 1)


def _is_polyphonic(part: ET.Element, staff: int) -> bool:
    for measure in part.iter("measure"):
        voices = set()
        for note in measure.findall("note"):
            if _staff_of(note) != staff or note.find("rest") is not None:
                continue
            if note.find("chord") is not None:
                return True
            voices.add(note.findtext("voice") or "1")
        if len(voices) > 1:
            return True
    return False


def _clef_name(part: ET.Element, staff: int) -> str:
    for clef in part.iter("clef"):
        if int(clef.get("number", "1")) == staff:
            return _CLEFS.get((clef.findtext("sign"), clef.findtext("line")), "")
    return ""


def list_voices(root: ET.Element) -> list[Voice]:
    names = {
        p.get("id"): (p.findtext("part-name") or "").strip() for p in root.iter("score-part")
    }
    voices = []
    line_number = 0
    for part in root.findall("part"):
        part_id = part.get("id", "")
        staves = max([int(s.text or 1) for s in part.iter("staves")], default=1)
        for staff in range(1, staves + 1):
            line_number += 1
            name = names.get(part_id, "")
            label = f"Stimme {line_number}"
            if name.lower() not in _GENERIC_NAMES:
                label += f": {name}"
            clef = _clef_name(part, staff)
            if clef:
                label += f" ({clef})"
            voices.append(Voice(part_id, staff, "all", label))
            if _is_polyphonic(part, staff):
                voices.append(Voice(part_id, staff, "upper", f"{label} – nur Oberstimme"))
                voices.append(Voice(part_id, staff, "lower", f"{label} – nur Unterstimme"))
    return voices


# --------------------------------------------------------------------------
# Herauslösen
# --------------------------------------------------------------------------

_Item = tuple[int, int, ET.Element]


def _height(note: ET.Element) -> int:
    pitch = note.find("pitch")
    if pitch is None:
        return 0
    return int(pitch.findtext("octave", "4")) * 7 + STEPS.index(pitch.findtext("step", "C").strip())


def _single_line(items: list[_Item], line: str) -> list[_Item]:
    """Reduziert die Noten eines Taktes auf die oberste bzw. unterste Linie."""
    sign = 1 if line == "upper" else -1
    voices: dict[str, list[list[_Item]]] = {}
    for item in items:
        groups = voices.setdefault(item[2].findtext("voice") or "1", [])
        if item[2].find("chord") is not None and groups:
            groups[-1].append(item)
        else:
            groups.append([item])

    def rank(groups: list[list[_Item]]) -> float:
        heights = [_height(i[2]) for g in groups for i in g if i[2].find("pitch") is not None]
        return sign * sum(heights) / len(heights) if heights else float("-inf")

    ordered = sorted(voices.values(), key=rank, reverse=True)
    chosen = list(ordered[0]) if ordered else []
    # Setzt die Stimme zeitweise aus, spielen beide Stimmen meist dieselben
    # Noten: Lücken daher aus den übrigen Stimmen füllen.
    for groups in ordered[1:]:
        for group in groups:
            start, duration, _ = group[0]
            if duration and all(
                start + duration <= g[0][0] or start >= g[0][0] + g[0][1] for g in chosen
            ):
                chosen.append(group)
    chosen.sort(key=lambda g: g[0][0])

    result = []
    for group in chosen:
        first = group[0][2]
        onset, duration, note = max(group, key=lambda i: sign * _height(i[2]))
        if note is not first:
            # Balken und Artikulation hängen an der ersten Note des Akkords
            note.remove(note.find("chord"))
            for tag in ("beam", "notations"):
                if note.find(tag) is None:
                    note.extend(first.findall(tag))
        voice = note.find("voice")
        if voice is not None:
            voice.text = "1"
        result.append((onset, duration, note))
    return result


def _filter_attributes(attributes: ET.Element, staff: int) -> None:
    for child in list(attributes):
        if child.tag in {"staves", "part-symbol"}:
            attributes.remove(child)
        elif child.tag in _STAFF_NUMBERED and "number" in child.attrib:
            if int(child.attrib.pop("number")) != staff:
                attributes.remove(child)
        elif child.tag == "clef" and staff != 1:
            attributes.remove(child)  # ohne Nummer gilt der Schlüssel für System 1


def _move(tag: str, duration: int) -> ET.Element:
    element = ET.Element(tag)
    ET.SubElement(element, "duration").text = str(duration)
    return element


def _extract_measure(measure: ET.Element, staff: int, line: str) -> None:
    items, length = timeline(measure)
    notes = [i for i in items if i[2].tag == "note" and _staff_of(i[2]) == staff]
    others = []
    for item in items:
        element = item[2]
        if element.tag in {"note", "print"}:
            continue  # Umbrüche der Vorlage passen nicht zur Einzelstimme
        if element.tag in {"direction", "harmony"} and _staff_of(element) != staff:
            continue
        if element.tag == "attributes":
            _filter_attributes(element, staff)
        if element.tag == "barline" and element.findtext("bar-style") == "heavy-heavy":
            element.find("bar-style").text = "light-heavy"  # homr schreibt Schlussstriche so
        others.append(item)
    if line != "all":
        sung = {}  # der Text hängt an einer der Noten, gilt aber für alle gleichzeitigen
        for onset, _, note in notes:
            for lyric in note.findall("lyric"):
                sung.setdefault(onset, []).append(lyric)
                note.remove(lyric)
        notes = _single_line(notes, line)
        for onset, _, note in notes:
            if note.find("rest") is None and note.find("chord") is None:
                note.extend(sung.pop(onset, []))
    if len({n.findtext("voice") for _, _, n in notes}) <= 1:
        for _, _, note in notes:  # Halsrichtung neu bestimmen lassen
            for stem in note.findall("stem"):
                note.remove(stem)

    if not notes and length:
        rest = ET.Element("note")
        ET.SubElement(rest, "rest", measure="yes")
        ET.SubElement(rest, "duration").text = str(length)
        ET.SubElement(rest, "voice").text = "1"
        notes = [(0, length, rest)]

    # Alles ohne Dauer an seiner Zeitposition in die Notenfolge einsortieren
    sequence = list(notes)
    for item in others:
        if item[2].tag == "barline" and item[2].get("location", "right") == "right":
            continue
        position = next((i for i, n in enumerate(sequence) if n[0] >= item[0]
                         and n[2].tag == "note" and n[2].find("chord") is None), len(sequence))
        sequence.insert(position, item)

    for child in list(measure):
        measure.remove(child)
    cursor = 0
    for onset, duration, element in sequence:
        for child in element.findall("staff"):
            element.remove(child)
        if element.find("chord") is None:
            if onset > cursor:
                measure.append(_move("forward", onset - cursor))
            elif onset < cursor:
                measure.append(_move("backup", cursor - onset))
            cursor = onset + duration
        measure.append(element)
    if cursor < length:
        measure.append(_move("forward", length - cursor))
    for item in others:
        if item[2].tag == "barline" and item[2].get("location", "right") == "right":
            measure.append(item[2])


def extract_voice(root: ET.Element, voice: Voice) -> ET.Element:
    """Neue Partitur, die nur die gewählte Stimme enthält."""
    source = next(p for p in root.findall("part") if p.get("id") == voice.part_id)
    score = ET.Element("score-partwise", version="4.0")
    ET.SubElement(ET.SubElement(score, "work"), "work-title")
    creators = root.findall("identification/creator")
    if creators:
        ET.SubElement(score, "identification").extend(copy.deepcopy(creators))
    score_part = ET.SubElement(ET.SubElement(score, "part-list"), "score-part", id="P1")
    ET.SubElement(score_part, "part-name")
    part = copy.deepcopy(source)
    part.set("id", "P1")
    score.append(part)
    for measure in part.findall("measure"):
        _extract_measure(measure, voice.staff, voice.line)
    return score


def _set_clef(part: ET.Element, sign: str) -> None:
    """Setzt das ganze Stück in einen Schlüssel; die Töne bleiben gleich."""
    for measure in part.findall("measure"):
        for attributes in measure.findall("attributes"):
            for clef in attributes.findall("clef"):
                attributes.remove(clef)
            if len(attributes) == 0:
                measure.remove(attributes)
    first = part.find("measure")
    attributes = first.find("attributes")
    if attributes is None:
        attributes = ET.Element("attributes")
        first.insert(0, attributes)
    clef = ET.Element("clef")
    ET.SubElement(clef, "sign").text = sign
    ET.SubElement(clef, "line").text = {"G": "2", "F": "4"}[sign]
    # Reihenfolge laut MusicXML: vor diesen Angaben, nach Tonart und Taktart
    position = next((i for i, e in enumerate(attributes)
                     if e.tag in {"staff-details", "transpose", "measure-style"}), len(attributes))
    attributes.insert(position, clef)


def make_part(
    root: ET.Element,
    voice: Voice,
    semitones: int = 0,
    title: str = "",
    simplify: bool = False,
    courtesy: bool = True,
    clef: str = "",
) -> ET.Element:
    """Stimme herauslösen, transponieren und Vorzeichen neu setzen."""
    score = extract_voice(root, voice)
    score.find("work/work-title").text = title
    part = score.find("part")
    if clef:
        _set_clef(part, clef)
    transpose_part(part, semitones, simplify)
    write_accidentals(part, courtesy)
    return score


def make_full(
    root: ET.Element,
    semitones: int = 0,
    title: str = "",
    simplify: bool = False,
    courtesy: bool = True,
) -> ET.Element:
    """Das ganze Stück mit allen Stimmen, transponiert und mit neuen Vorzeichen."""
    score = copy.deepcopy(root)
    work = score.find("work")
    if work is None:
        work = ET.Element("work")
        score.insert(0, work)
    work_title = work.find("work-title")
    if work_title is None:
        work_title = ET.SubElement(work, "work-title")
    work_title.text = title
    for tag in ("movement-title", "defaults", "credit"):  # Layout und Texte der Vorlage
        for child in score.findall(tag):
            score.remove(child)
    for part in score.findall("part"):
        for measure in part.findall("measure"):
            for child in measure.findall("print"):
                measure.remove(child)
            for style in measure.iterfind("barline/bar-style"):
                if style.text == "heavy-heavy":  # homr schreibt Schlussstriche so
                    style.text = "light-heavy"
            _free_stems(measure)
        transpose_part(part, semitones, simplify)
        write_accidentals(part, courtesy)
    _single_tempo(score)
    return score


def _single_tempo(score: ET.Element) -> None:
    """Tempoangaben nur über der obersten Zeile; für Einzelstimmen stehen sie überall."""

    def marks(measure: ET.Element) -> list[ET.Element]:
        return [d for d in measure.findall("direction")
                if d.find("direction-type/metronome") is not None
                or (d.find("sound") is not None and d.find("sound").get("tempo"))]

    first, *others = [p.findall("measure") for p in score.findall("part")]
    for measures in others:
        for top, measure in zip(first, measures):
            if marks(top):
                for mark in marks(measure):
                    measure.remove(mark)


def _free_stems(measure: ET.Element) -> None:
    """Halsrichtung neu bestimmen lassen, wo eine Notenzeile nur eine Stimme hat."""
    staves: dict[int, list[ET.Element]] = {}
    for note in measure.findall("note"):
        staves.setdefault(_staff_of(note), []).append(note)
    for notes in staves.values():
        if len({n.findtext("voice") for n in notes}) <= 1:
            for note in notes:
                for stem in note.findall("stem"):
                    note.remove(stem)


def find_title(root: ET.Element) -> str:
    return (root.findtext("work/work-title") or root.findtext("movement-title") or "").strip()


def find_tempo(root: ET.Element) -> int | None:
    """Erste Tempoangabe in Vierteln pro Minute."""
    for sound in root.iter("sound"):
        try:
            return round(float(sound.get("tempo", "")))
        except ValueError:
            continue
    return None


def verses(root: ET.Element) -> tuple[int, int]:
    """Zahl der Strophen und erster Takt mit mehreren Strophen (Position ab 1)."""
    count, first = 1, 1
    for part in root.findall("part"):
        for number, measure in enumerate(part.findall("measure"), 1):
            numbers = {t.get("number", "1") for t in measure.iter("lyric")}
            if len(numbers) > 1 and count == 1:
                first = number
            count = max(count, len(numbers))
    return count, first


def to_xml(score: ET.Element) -> str:
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(score, encoding="unicode")
