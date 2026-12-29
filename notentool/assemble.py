"""Setzt die einzeln erkannten Seiten zu einer Partitur zusammen.

Buchseiten zeigen oft nicht in jedem System alle Stimmen (Vorspiel nur Klavier,
Strophe einstimmig, Refrain vierstimmig). Die Systeme werden hier einer festen
Besetzung zugeordnet, fehlende Zeilen mit Pausen gefüllt und alle Takte auf
gleiche Länge gebracht.
"""

from __future__ import annotations

import copy
import math
import re
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction

from . import lyrics
from .edit import assign_ids
from .transpose import timeline

Position = tuple[int, int, int]  # Seite ab 0, x, y in Bildpunkten

_RESTS = [(Fraction(4), "whole"), (Fraction(2), "half"), (Fraction(1), "quarter"),
          (Fraction(1, 2), "eighth"), (Fraction(1, 4), "16th"), (Fraction(1, 8), "32nd")]
_CREDIT = re.compile(
    r"\b(text|musik|melodie|satz|worte|words|music|lyrics|komponist|arr|trad|von|by)\b", re.I)
_TEMPO_WORD = re.compile(
    r"\b(largo|lento|adagio|andante|andantino|moderato|allegretto|allegro|vivace|presto|"
    r"langsam|mäßig|schnell|bewegt|ruhig|swing|slow|fast)\b", re.I)


@dataclass
class PageData:
    root: ET.Element  # mit Kommentaren, die die Bildposition enthalten
    systems: list[list[dict]]
    text: list[dict] | None


@dataclass
class Result:
    root: ET.Element
    positions: dict[str, Position] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    title: str = ""
    tempo: int | None = None


# ------------------------------------------------------------- Hilfsfunktionen


def _rest(length: Fraction, divisions: int, staff: int, whole: bool = False) -> list[ET.Element]:
    """Pausen einer Gesamtlänge in Vierteln."""
    pieces = [(length, None)] if whole else []
    while not whole and length >= _RESTS[-1][0]:
        value, name = next(r for r in _RESTS if r[0] <= length)
        pieces.append((value, name))
        length -= value
    result = []
    for value, name in pieces:
        note = ET.Element("note")
        ET.SubElement(note, "rest", {"measure": "yes"} if whole else {})
        ET.SubElement(note, "duration").text = str(int(value * divisions))
        ET.SubElement(note, "voice").text = str(1 + 4 * (staff - 1))
        if name:
            ET.SubElement(note, "type").text = name
        ET.SubElement(note, "staff").text = str(staff)
        result.append(note)
    return result


def _rewrite(measure: ET.Element, items: list[tuple[int, int, ET.Element]]) -> None:
    """Schreibt den Taktinhalt neu und berechnet die Zeitsprünge dabei selbst."""
    for child in list(measure):
        measure.remove(child)
    cursor = 0
    for onset, duration, element in items:
        if element.find("chord") is None or element.tag != "note":
            if onset != cursor:
                move = ET.SubElement(measure, "forward" if onset > cursor else "backup")
                ET.SubElement(move, "duration").text = str(abs(onset - cursor))
            cursor = onset + duration
        measure.append(element)


def _is_right_barline(element: ET.Element) -> bool:
    return element.tag == "barline" and element.get("location", "right") == "right"


def _length(measure: ET.Element, divisions: int) -> Fraction:
    return Fraction(timeline(measure)[1], divisions)


def _has_pitch(measure: ET.Element) -> bool:
    return measure.find("note/pitch") is not None


# ------------------------------------------------------------------- Struktur


@dataclass
class _System:
    parts: dict[int, list[ET.Element]]  # Stimme -> Takte
    page: int
    index: int  # auf der Seite


def _assign(flags: list[bool], layout: list[bool]) -> list[int]:
    """Ordnet Zeilen (True = Klaviersystem) der Gesamtbesetzung zu, notfalls erweitert."""
    slots: list[int] = []
    for grand in flags:
        start = slots[-1] + 1 if slots else 0
        slot = next((i for i in range(start, len(layout)) if layout[i] == grand), None)
        if slot is None:
            layout.append(grand)
            slot = len(layout) - 1
        slots.append(slot)
    return slots


def _is_grand(part: ET.Element) -> bool:
    return any(int(s.text or 1) > 1 for s in part.iter("staves"))


def _split_systems(part: ET.Element) -> list[list[ET.Element]]:
    systems: list[list[ET.Element]] = [[]]
    for measure in part.findall("measure"):
        starts = any(p.get("new-system") == "yes" for p in measure.findall("print"))
        if starts and systems[-1]:
            systems.append([])
        systems[-1].append(measure)
    return systems


def _unify_divisions(roots: list[ET.Element]) -> int:
    found = [int(d.text) for root in roots for d in root.iter("divisions") if d.text]
    common = math.lcm(*found) if found else 1
    for root in roots:
        for part in root.findall("part"):
            factor = 1
            for measure in part.findall("measure"):
                value = measure.findtext("attributes/divisions")
                if value:
                    factor = common // int(value)
                for element in measure:
                    duration = element.find("duration")
                    if duration is not None:
                        duration.text = str(int(duration.text) * factor)
                for attributes in measure.findall("attributes"):
                    for divisions in attributes.findall("divisions"):
                        attributes.remove(divisions)
    return common


def _blank(length: Fraction, divisions: int, grand: bool) -> ET.Element:
    measure = ET.Element("measure")
    items = []
    for staff in (1, 2) if grand else (1,):
        items += [(0, int(length * divisions), r) for r in _rest(length, divisions, staff, True)]
    _rewrite(measure, items)
    return measure


def _time_of(measure: ET.Element) -> tuple[str, str] | None:
    beats, kind = measure.findtext("attributes/time/beats"), measure.findtext(
        "attributes/time/beat-type")
    return (beats, kind) if beats and kind else None


def _bar_length(time: tuple[str, str]) -> Fraction:
    beats = sum(int(b) for b in time[0].split("+"))
    return Fraction(4 * beats, int(time[1]))


def _join(first: ET.Element, second: ET.Element, offset: int) -> None:
    """Hängt den Taktrest aus der nächsten Zeile an; er beginnt bei `offset`."""
    head = []
    for onset, duration, element in timeline(first)[0]:
        if element.tag == "barline" or (element.tag == "note" and onset >= offset):
            continue  # über den Taktstrich hinaus gelesen
        if element.tag == "note" and onset + duration > offset:
            element.find("duration").text = str(offset - onset)
            duration = offset - onset
        head.append((onset, duration, element))
    tail = [(onset + offset, duration, element) for onset, duration, element
            in timeline(second)[0] if element.tag not in {"print", "attributes"}]
    _rewrite(first, head + tail)


def _join_split_measures(systems: list[_System], times: list[Fraction], divisions: int) -> None:
    """Fügt Takte zusammen, die der Zeilenumbruch in zwei Teile trennt."""
    for before, after, full in zip(systems, systems[1:], times[1:]):
        start = [_length(m[0], divisions) for m in after.parts.values() if _has_pitch(m[0])]
        end = [_length(m[-1], divisions) for m in before.parts.values() if _has_pitch(m[-1])]
        if not start or not end or min(len(m) for m in after.parts.values()) < 2:
            continue
        rest = max(start)
        repeated = any(m[-1].find("barline/repeat") is not None for m in before.parts.values())
        if not 0 < rest < full or full - rest not in end or repeated:
            continue
        for slot in before.parts:
            head, tail = before.parts[slot][-1], after.parts[slot].pop(0)
            if not _has_pitch(head) and not _has_pitch(tail):
                continue
            offset = int((full - rest) * divisions)
            if not _has_pitch(tail):
                tail = ET.Element("measure")
            _join(head, tail, offset)


def _agree_on_barlines(measures: list[ET.Element]) -> None:
    """Taktstriche und Wiederholungen gelten für alle Zeilen; es entscheidet die Mehrheit."""
    visible = [m for m in measures if _has_pitch(m)] or measures
    for location in ("left", "right"):
        def barlines(measure):
            return [b for b in measure.findall("barline")
                    if b.get("location", "right") == location]

        votes = Counter(
            "".join(ET.tostring(c, "unicode").strip() for b in barlines(m) for c in b)
            for m in visible
        )
        signs = {k: v for k, v in votes.items() if k}
        winner = max(signs, key=signs.get) if signs else ""
        if winner and 2 * sum(signs.values()) < len(visible):
            winner = ""
        for measure in measures:
            for barline in barlines(measure):
                measure.remove(barline)
            if winner:
                barline = ET.fromstring(f'<barline location="{location}">{winner}</barline>')
                if location == "left":
                    measure.insert(0, barline)
                else:
                    measure.append(barline)


def _equalize(measure: ET.Element, full: Fraction, divisions: int, staves: int) -> Fraction | None:
    """Füllt zu kurze Zeilen mit Pausen auf; liefert die erkannte Länge, falls sie nicht passt."""
    items, _ = timeline(measure)
    wrong = None
    fill = []
    for staff in range(1, staves + 1):
        ends = [on + d for on, d, e in items
                if e.tag == "note" and int(e.findtext("staff") or 1) == staff]
        length = Fraction(max(ends, default=0), divisions)
        if length == full:
            continue
        if length:
            wrong = length
        if length < full:
            position = int(length * divisions)
            for rest in _rest(full - length, divisions, staff, whole=not length):
                duration = int(rest.findtext("duration"))
                fill.append((position, duration, rest))
                position += duration
    if fill:
        notes = [i for i in items if not _is_right_barline(i[2])]
        _rewrite(measure, notes + fill + [i for i in items if _is_right_barline(i[2])])
    return wrong


def _clean_attributes(part: ET.Element) -> None:
    """Entfernt Schlüssel, Tonart und Taktart, die ohnehin schon gelten."""
    current: dict[tuple[str, str], str] = {}
    for measure in part.findall("measure"):
        for attributes in measure.findall("attributes"):
            for child in list(attributes):
                if child.tag in {"staves", "part-symbol", "key", "time", "clef"}:
                    key = (child.tag, child.get("number", "1"))
                    value = "|".join((e.text or "").strip() for e in child.iter())
                    if current.get(key) == value:
                        attributes.remove(child)
                    current[key] = value
            if len(attributes) == 0:
                measure.remove(attributes)


# ----------------------------------------------------------- Text auf dem Blatt


def _attach_lyrics(
    page: PageData, positions: dict[int, tuple[int, int]], labels: dict[int, list[str]]
) -> None:
    """`labels` merkt sich je Zeile die zuletzt gezeigten Strophennummern."""
    parts = [_split_systems(p) for p in page.root.findall("part")]
    if not page.text or any(len(s) != len(page.systems) for s in parts):
        return
    bottom_edge = max(line["box"][3] for line in page.text) + 1
    for number, system in enumerate(page.systems):
        rows: list[lyrics.Row] = []
        for index, line in enumerate(system):
            if line["grand"]:
                continue
            left, top, right, bottom = line["box"]
            unit = (bottom - top) / 5  # Fotos sind schief, daher eher großzügig
            following = [s["box"][1] for s in system[index + 1:]]
            if not following and number + 1 < len(page.systems):
                following = [(bottom + page.systems[number + 1][0]["box"][1]) / 2]
            limit = min(following, default=bottom_edge)
            own = lyrics.find_rows(page.text, left, right, bottom - unit, limit)
            rows = own or rows  # Text zwischen den Chorzeilen gilt für beide
            if not rows:
                continue
            onsets: list[tuple[ET.Element, float, bool]] = []
            for measure in parts[line["part"]][number]:
                seen = set()
                for onset, duration, note in sorted(timeline(measure)[0], key=lambda i: i[0]):
                    if (note.tag != "note" or note.find("pitch") is None or not duration
                            or onset in seen or id(note) not in positions):
                        continue
                    seen.add(onset)
                    tied = any(t.get("type") == "stop" for t in note.findall("tie"))
                    onsets.append((note, positions[id(note)][0], tied))
            xs = lyrics.refine_positions(
                [o[1] for o in onsets], [h[0] for h in line["heads"]], unit)
            sung = [(o[0], x) for o, x in zip(onsets, xs) if not o[2]]
            if sung:
                current = [r.label for r in rows]
                # Nummern nur beim Wechsel, nicht am Anfang jeder Zeile der Vorlage
                lyrics.attach(rows, [n for n, _ in sung], [x for _, x in sung], unit,
                              labels=current != labels.get(line["part"]))
                labels[line["part"]] = current


def _headline(page: PageData) -> tuple[str, str, str, int | None]:
    """Titel, Urheber, Tempowort und Metronomzahl über dem ersten System."""
    if not page.text or not page.systems:
        return "", "", "", None
    top = min(line["box"][1] for line in page.systems[0])
    above = [t for t in page.text if (t["box"][1] + t["box"][3]) / 2 < top]
    if not above:
        return "", "", "", None
    heights = sorted(t["box"][3] - t["box"][1] for t in page.text)
    usual = heights[len(heights) // 2]
    title = composer = word = ""
    bpm = None
    names = []
    for line in above:
        text = line["text"].strip()
        height = line["box"][3] - line["box"][1]
        number = re.search(r"=\s*(?:ca\.?\s*)?(\d{2,3})", text)
        if number or (_TEMPO_WORD.search(text) and height < 1.25 * usual):
            word = word or re.split(r"[(=]", text)[0].strip(" .:,")
            if number and 20 <= int(number[1]) <= 300:
                bpm = int(number[1])
        elif _CREDIT.search(text) and height < 1.25 * usual:
            composer = composer or text
        elif height >= 1.25 * usual and re.search(r"[^\W\d]{2}", text):
            names.append((height, text))
    if names:
        title = re.sub(r"^\d{1,4}\s*[.):]?\s+", "", max(names)[1])
    return title, composer, word, bpm


def _printed_number(page: PageData, system: list[dict]) -> int | None:
    """Die kleine Taktzahl links über einem System."""
    left, top, right, bottom = system[0]["box"]
    height = bottom - top
    found = []
    for line in page.text or []:
        x, y = (line["box"][0] + line["box"][2]) / 2, (line["box"][1] + line["box"][3]) / 2
        text = line["text"].strip()
        if (re.fullmatch(r"\d{1,3}", text) and top - 1.2 * height < y < top + 0.2 * height
                and left - 0.6 * height < x < left + 0.6 * height):
            found.append((y, int(text)))
    return max(found)[1] if found else None  # weiter oben steht eher die Liednummer


def _tempo_direction(word: str, bpm: int | None, time: tuple[str, str]) -> ET.Element | None:
    if not word and not bpm:
        return None
    direction = ET.Element("direction", placement="above")
    if word:
        kind = ET.SubElement(direction, "direction-type")
        ET.SubElement(kind, "words", {"font-weight": "bold"}).text = word
    if bpm:
        compound = time[1] == "8" and time[0] in {"6", "9", "12"}
        metronome = ET.SubElement(ET.SubElement(direction, "direction-type"), "metronome")
        ET.SubElement(metronome, "beat-unit").text = "quarter"
        if compound:
            ET.SubElement(metronome, "beat-unit-dot")
        ET.SubElement(metronome, "per-minute").text = str(bpm)
        ET.SubElement(direction, "sound", tempo=str(bpm * 1.5 if compound else bpm))
    return direction


# ---------------------------------------------------------------- Hauptfunktion


def assemble(pages: list[PageData | None]) -> Result:
    """Fügt alle Seiten zusammen; None steht für eine Seite ohne Noten."""
    warnings = [f"Auf Seite {n} wurden keine Noten gefunden."
                for n, page in enumerate(pages, 1) if page is None]
    found: dict[int, Position] = {}
    labels: dict[int, list[str]] = {}
    for number, page in enumerate(pages):
        if page is None:
            continue
        here = {}
        for note in page.root.iterfind("part/measure/note"):
            for child in list(note):
                if child.tag is ET.Comment:
                    match = re.search(r"imgpos: (-?\d+), (-?\d+)", child.text or "")
                    if match:
                        here[id(note)] = (int(match[1]), int(match[2]))
                    note.remove(child)
        found.update({k: (number, *v) for k, v in here.items()})
        _attach_lyrics(page, here, labels)

    used = [p for p in pages if p is not None]
    divisions = _unify_divisions([p.root for p in used])
    all_flags = [[_is_grand(part) for part in p.root.findall("part")] for p in used]
    layout = list(max(all_flags, key=len))
    systems: list[_System] = []
    for number, (page, flags) in enumerate(zip(used, all_flags)):
        slots = _assign(flags, layout)
        split = [_split_systems(part) for part in page.root.findall("part")]
        if len({len(s) for s in split}) > 1:  # Zeilen passen nicht zusammen
            split = [[[m for system in s for m in system]] for s in split]
        for index in range(len(split[0])):
            systems.append(_System({slot: s[index] for slot, s in zip(slots, split)},
                                   number, index))

    # Taktart je System; bei widersprüchlicher Lesung gilt die Mehrheit
    time, lengths, starting_time = ("4", "4"), [], None
    for system in systems:
        lengths.append(_bar_length(time))
        for index in range(max(len(m) for m in system.parts.values())):
            votes = Counter(t for m in system.parts.values() if index < len(m)
                            and (t := _time_of(m[index])))
            if votes:
                time = votes.most_common(1)[0][0]
                starting_time = starting_time or time
            for measures in system.parts.values():
                if index < len(measures):
                    for attributes in measures[index].findall("attributes"):
                        for element in attributes.findall("time"):
                            if votes:
                                element.find("beats").text, element.find("beat-type").text = time
            if index == 0:
                lengths[-1] = _bar_length(time)

    for system in systems:  # gleich viele Takte in allen Zeilen
        counts = {slot: len(m) for slot, m in system.parts.items()}
        target = max(counts.values())
        if len(set(counts.values())) > 1:
            warnings.append(
                f"Seite {system.page + 1}, System {system.index + 1}: Die Zeilen haben "
                f"unterschiedlich viele Takte ({', '.join(map(str, counts.values()))}). "
                "Fehlende Takte sind als Pausen ergänzt.")
            for slot, measures in system.parts.items():
                while len(measures) < target:
                    measures.append(_blank(lengths[0], divisions, layout[slot]))
    _join_split_measures(systems, lengths, divisions)

    root = ET.Element("score-partwise", version="4.0")
    work_title = ET.SubElement(ET.SubElement(root, "work"), "work-title")
    identification = ET.SubElement(root, "identification")
    part_list = ET.SubElement(root, "part-list")
    parts = []
    for slot, grand in enumerate(layout):
        score_part = ET.SubElement(part_list, "score-part", id=f"P{slot + 1}")
        ET.SubElement(score_part, "part-name").text = "Klavier" if grand else ""
        part = ET.SubElement(root, "part", id=f"P{slot + 1}")
        for system in systems:
            count = len(next(iter(system.parts.values())))
            part.extend(system.parts.get(slot) or [ET.Element("measure") for _ in range(count)])
        parts.append(part)

    # Takte angleichen
    columns = list(zip(*(part.findall("measure") for part in parts)))
    full = _bar_length(starting_time or ("4", "4"))
    short = []
    pickup = False
    for index, column in enumerate(columns):
        for measure in column:
            for element in measure.findall("print"):
                measure.remove(element)
        full = next((_bar_length(t) for m in column if (t := _time_of(m))), full)
        _agree_on_barlines(list(column))
        longest = max(_length(m, divisions) for m in column)
        target = full
        if index == 0 and 0 < longest < full:
            target, pickup = longest, True  # Auftakt
        elif 0 < longest < full and (
            index == len(columns) - 1
            or any(m.find("barline/repeat") is not None for m in column)
            or (index and any(m.find("barline/repeat") is not None for m in columns[index - 1]))
        ):
            target = longest  # Rest zum Auftakt bzw. an einer Wiederholung
        for slot, measure in enumerate(column):
            wrong = _equalize(measure, target, divisions, 2 if layout[slot] else 1)
            if wrong is not None:
                short.append((index + (0 if pickup else 1), slot, wrong, target))
        for measure in column:
            measure.set("number", str(index + (0 if pickup else 1)))
            if pickup and index == 0:
                measure.set("implicit", "yes")
    for slot in range(len(layout)):
        for problem, word in ((lambda a, b: a < b, "zu kurz, mit Pausen ergänzt"),
                              (lambda a, b: a > b, "zu lang")):
            numbers = [str(n) for n, s, a, b in short if s == slot and problem(a, b)]
            if numbers:
                kind = "Klavier" if layout[slot] else f"Notenzeile {slot + 1}"
                warnings.append(f"{kind}, bitte prüfen – Takt {', '.join(numbers)}: "
                                f"Notenwerte {word}.")

    _first_attributes(parts, layout, starting_time or ("4", "4"), divisions)
    for part in parts:
        _clean_attributes(part)

    # Gezählte Takte mit den gedruckten Taktzahlen vergleichen
    index, drift, page_start = 0, 0, 0
    for system in systems:
        page = used[system.page]
        if system.index == 0:
            page_start = index
        if system.index < len(page.systems):
            printed = _printed_number(page, page.systems[system.index])
            counted = index + (0 if pickup else 1)
            if printed is not None and printed == index - page_start + 1:
                drift = printed - counted  # das Blatt zählt wieder ab 1
            if printed is not None and printed - counted != drift:
                warnings.append(
                    f"Seite {system.page + 1}, System {system.index + 1}: Auf dem Blatt beginnt "
                    f"es mit Takt {printed}, gezählt ist {counted}. Davor stimmt vermutlich die "
                    "Zahl der Takte nicht.")
                drift = printed - counted
        index += len(next(iter(system.parts.values())))

    title, composer, word, bpm = _headline(used[0])
    work_title.text = title
    if composer:
        ET.SubElement(identification, "creator", type="composer").text = composer
    direction = _tempo_direction(word, bpm, starting_time or ("4", "4"))
    if direction is not None:
        for part in parts:
            measure = part.find("measure")
            position = 1 + max((i for i, c in enumerate(measure)
                                if c.tag == "attributes"), default=-1)
            measure.insert(position, copy.deepcopy(direction))

    marks = [(note, found.get(id(note))) for note in root.iter("note")]
    assign_ids(root)
    positions = {note.get("id"): position for note, position in marks if position}
    return Result(root, positions, warnings, title, bpm)


def _first_attributes(
    parts: list[ET.Element], layout: list[bool], time: tuple[str, str], divisions: int
) -> None:
    """Jede Stimme beginnt mit vollständigen Angaben, auch wenn sie erst später einsetzt."""
    keys = [p.findtext("measure/attributes/key/fifths") for p in parts]
    usual = next((k for k in keys if k is not None), "0")
    for part, grand in zip(parts, layout):
        first = part.find("measure")
        old = first.find("attributes")
        new = ET.Element("attributes")
        ET.SubElement(new, "divisions").text = str(divisions)
        key = old.findtext("key/fifths") if old is not None else None
        ET.SubElement(ET.SubElement(new, "key"), "fifths").text = key or usual
        element = ET.SubElement(new, "time")
        ET.SubElement(element, "beats").text, ET.SubElement(element, "beat-type").text = time
        if grand:
            ET.SubElement(new, "staves").text = "2"
        for staff in ("1", "2") if grand else ("1",):
            clef = next((c for c in part.iter("clef") if c.get("number", "1") == staff), None)
            if clef is not None:
                new.append(copy.deepcopy(clef))
        if old is not None:
            first.remove(old)
        position = sum(c.tag == "barline" and c.get("location") == "left" for c in first)
        first.insert(position, new)
