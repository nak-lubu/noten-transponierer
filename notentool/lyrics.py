"""Liedtext aus der Texterkennung silbenweise den Noten zuordnen."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

_NOT_LYRICS = re.compile(
    r"^(p{1,3}|f{1,3}|m[pf]|sfz?|fp|cresc\.?|dim\.?|rit\.?|a tempo|uni ?sono|refrain|"
    r"[\d\s.,:;=()\-–]*)$", re.IGNORECASE)
_VERSE = re.compile(r"^\s*(\d)\s*(?:\.?\s*[-–]\s*(\d))?\s*\.\s*")
_HYPHENS = "-–—_"


@dataclass
class Syllable:
    text: str
    x: float
    joined_before: bool = False
    joined_after: bool = False


@dataclass
class Row:
    """Eine Textzeile unter einem System, also eine Strophe."""

    y: float
    verse: int | None = None
    label: str = ""  # gedruckte Strophenangabe, z. B. '2.' oder '1.–3.'
    syllables: list[Syllable] = field(default_factory=list)


def _syllables(words: list[list]) -> list[Syllable]:
    result: list[Syllable] = []
    hyphen = False
    for text, left, _, right, _ in words:
        width = (right - left) / max(1, len(text))
        for match in re.finditer(rf"[{_HYPHENS}]+|[^{_HYPHENS}]+", text):
            piece = match.group()
            if piece[0] in _HYPHENS:
                hyphen = True
                if result:
                    result[-1].joined_after = True
            elif piece.strip():
                center = left + width * (match.start() + match.end()) / 2
                result.append(Syllable(piece.strip(), center, joined_before=hyphen))
                hyphen = False
    return result


def find_rows(lines: list[dict], left: float, right: float, top: float, bottom: float) -> list[Row]:
    """Gruppiert die Textzeilen in einem Bereich zu Strophen."""
    boxes = []
    for line in lines:
        x0, y0, x1, y1 = line["box"]
        if not top < (y0 + y1) / 2 < bottom or x1 < left or x0 > right:
            continue
        if line["text"] == "-" or not _NOT_LYRICS.match(line["text"].strip()):
            boxes.append(line)
    if all(line["text"] == "-" for line in boxes):
        return []
    heights = sorted(b["box"][3] - b["box"][1] for b in boxes if b["text"] != "-")
    usual = heights[len(heights) // 2]
    rows: list[tuple[Row, list, float]] = []
    for line in sorted(boxes, key=lambda b: b["box"][0]):
        _, y0, _, y1 = line["box"]
        center, height = (y0 + y1) / 2, y1 - y0
        if line["text"] == "-":  # flaches Zeichen: Höhe der Nachbarn zählt
            height = usual
        # Fotos sind schief: mit dem jeweils letzten Stück der Zeile vergleichen
        near = [r for r in rows if abs(r[2] - center) < 0.45 * height]
        if near:
            row = min(near, key=lambda r: abs(r[2] - center))
            rows.remove(row)
            rows.append((row[0], row[1] + [line], center))
        else:
            rows.append((Row(center), [line], center))
    result = []
    for row, parts, _ in sorted(rows, key=lambda r: r[0].y):
        words = [list(w) for part in parts for w in part["words"]]
        match = _VERSE.match(" ".join(w[0] for w in words))
        if match:
            row.verse = int(match[1])
            row.label = f"{match[1]}.–{match[2]}." if match[2] else f"{match[1]}."
            _strip_prefix(words, len(re.sub(r"\s", "", match.group())))
        row.syllables = _syllables([w for w in words if w[0].strip()])
        if row.syllables:
            result.append(row)
    for index, row in enumerate(result, 1):
        if row.verse is None:
            row.verse = index
    return result


def _strip_prefix(words: list[list], count: int) -> None:
    """Entfernt die Strophennummer; sie kann an der ersten Silbe kleben ('2.Calm')."""
    while count and words:
        text = words[0][0]
        if len(text) <= count:
            count -= len(text)
            words.pop(0)
        else:
            width = (words[0][3] - words[0][1]) / len(text)
            words[0][0] = text[count:]
            words[0][1] += width * count
            count = 0


def align(sources: list[float], targets: list[float], skip: float) -> list[int | None]:
    """Ordnet zwei aufsteigende x-Folgen einander zu, ohne die Reihenfolge zu ändern.

    Jedes Ziel wird höchstens einmal vergeben; `skip` kostet es, eine Quelle
    auszulassen. Übersprungene Ziele kosten nichts.
    """
    n, m = len(sources), len(targets)
    cost = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i * skip
        for j in range(1, m + 1):
            cost[i][j] = min(
                cost[i][j - 1],
                cost[i - 1][j] + skip,
                cost[i - 1][j - 1] + abs(sources[i - 1] - targets[j - 1]),
            )
    result: list[int | None] = [None] * n
    i, j = n, m
    while i and j:
        if cost[i][j] == cost[i][j - 1]:
            j -= 1
        elif cost[i][j] == cost[i - 1][j] + skip:
            i -= 1
        else:
            i, j = i - 1, j - 1
            result[i] = j
    return result


def refine_positions(estimated: list[float], heads: list[float], unit: float) -> list[float]:
    """Ersetzt geschätzte Notenpositionen durch die gemessenen Notenköpfe."""
    columns: list[float] = []
    for x in sorted(heads):
        if not columns or x - columns[-1] > 1.2 * unit:
            columns.append(x)
    if len(columns) == len(estimated):
        return columns
    found = align(estimated, columns, 8 * unit)
    return [columns[j] if j is not None else x for x, j in zip(estimated, found)]


def attach(
    rows: list[Row], notes: list[ET.Element], xs: list[float], unit: float, labels: bool = True
) -> int:
    """Hängt jede Silbe an ihre Note; liefert die Zahl der zugeordneten Silben."""
    count = 0
    for row in rows:
        found = align([s.x for s in row.syllables], xs, 14 * unit)
        texts: dict[int, list[Syllable]] = {}
        last = None
        for syllable, index in zip(row.syllables, found):
            if index is None:
                index = last  # mehr Silben als Noten: an die vorige anhängen
            if index is None:
                continue
            texts.setdefault(index, []).append(syllable)
            last = index
        for index, syllables in texts.items():
            before, after = syllables[0].joined_before, syllables[-1].joined_after
            kind = {(False, False): "single", (False, True): "begin",
                    (True, True): "middle", (True, False): "end"}[before, after]
            lyric = ET.SubElement(notes[index], "lyric", number=str(row.verse))
            ET.SubElement(lyric, "syllabic").text = kind
            text = syllables[0].text
            for previous, syllable in zip(syllables, syllables[1:]):
                text += ("" if previous.joined_after else " ") + syllable.text
            ET.SubElement(lyric, "text").text = text
            if labels and row.label and index == min(texts):
                lyric.find("text").text = f"{row.label} {text}"
            count += len(syllables)
    return count
