"""Wiederholungen: setzen, löschen und Spielreihenfolge bestimmen."""

from __future__ import annotations

import xml.etree.ElementTree as ET


def _barline(measure: ET.Element, location: str) -> ET.Element:
    for barline in measure.findall("barline"):
        if barline.get("location", "right") == location:
            return barline
    barline = ET.Element("barline", location=location)
    if location == "left":
        measure.insert(0, barline)
    else:
        measure.append(barline)
    return barline


def _set(measure: ET.Element, location: str, direction: str, times: int) -> None:
    barline = _barline(measure, location)
    for tag in ("bar-style", "repeat"):
        for child in barline.findall(tag):
            barline.remove(child)
    style = ET.Element("bar-style")
    style.text = "heavy-light" if direction == "forward" else "light-heavy"
    barline.insert(0, style)
    repeat = ET.SubElement(barline, "repeat", direction=direction)
    if direction == "backward" and times > 2:
        repeat.set("times", str(times))


def add_repeat(root: ET.Element, first: int, last: int, times: int = 2) -> None:
    """Wiederholt die Takte `first` bis `last` (Position ab 1) in allen Stimmen."""
    for part in root.findall("part"):
        measures = part.findall("measure")
        _set(measures[first - 1], "left", "forward", times)
        _set(measures[last - 1], "right", "backward", times)


def remove_repeats(root: ET.Element) -> None:
    for measure in root.iterfind("part/measure"):
        for barline in measure.findall("barline"):
            if barline.find("repeat") is None and barline.find("ending") is None:
                continue
            for tag in ("repeat", "ending", "bar-style"):
                for child in barline.findall(tag):
                    barline.remove(child)
            if len(barline) == 0:
                measure.remove(barline)


def find_repeats(part: ET.Element) -> list[tuple[int, int, int]]:
    """Alle Wiederholungen als (erster Takt, letzter Takt, Durchgänge)."""
    result, start = [], 1
    for number, measure in enumerate(part.findall("measure"), 1):
        for repeat in measure.iterfind("barline/repeat"):
            if repeat.get("direction") == "forward":
                start = number
            else:
                result.append((start, number, int(repeat.get("times") or 2)))
                start = number + 1
    return result


def _endings(measures: list[ET.Element]) -> list[set[int]]:
    """Je Takt die Durchgänge, für die er gilt (leer: alle)."""
    result, current = [], set()
    for measure in measures:
        stop = False
        for ending in measure.iterfind("barline/ending"):
            if ending.get("type") == "start":
                numbers = (ending.get("number") or "1").replace(",", " ").split()
                current = {int(n) for n in numbers if n.isdigit()}
            else:
                stop = True
        result.append(set(current))
        if stop:
            current = set()
    return result


def play_order(part: ET.Element) -> list[tuple[int, int]]:
    """Spielreihenfolge als (Taktindex ab 0, Durchgang ab 1)."""
    measures = part.findall("measure")
    endings = _endings(measures)
    repeats = {last: (first, times) for first, last, times in find_repeats(part)}
    order: list[tuple[int, int]] = []
    index, turn = 0, 1
    while index < len(measures):
        if not endings[index] or turn in endings[index]:
            order.append((index, turn))
        first, times = repeats.get(index + 1, (1, 1))
        # Gilt eine Klammer für mehr Durchgänge als üblich, zählen diese
        if endings[index]:
            times = max(times, max(endings[index]) + 1) if index + 1 in repeats else times
        if index + 1 in repeats and turn < times and (not endings[index] or turn in endings[index]):
            turn += 1
            index = first - 1
            continue
        index += 1
        if index in repeats and not (index < len(measures) and endings[index]):
            turn = 1
        elif index < len(measures) and endings[index - 1] and not endings[index]:
            turn = 1
    return order
