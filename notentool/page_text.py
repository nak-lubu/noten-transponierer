"""Liest den gedruckten Text einer Notenseite (Titel, Tempo, Liedtext).

Aufbauend auf RapidOCR, das homr mitbringt. Liedtext ist für Texterkennung
ungewohnt gesetzt, daher drei Nachbesserungen: weit abgesetzte Trennstriche
finden, zusammengeklebte Wörter trennen, doppelt gelesene Ränder entfernen.
"""

from __future__ import annotations

import cv2
import numpy as np

_reader = None


def _read(image: np.ndarray, search: bool = True):
    global _reader
    if _reader is None:
        from rapidocr import RapidOCR

        # Ohne Drehungserkennung: sie stellt kurze Silben oft auf den Kopf
        _reader = RapidOCR(params={"Global.use_cls": False})
    # RapidOCR merkt sich Optionen über den Aufruf hinaus: immer alle angeben
    return _reader(image, use_det=search, use_cls=False, use_rec=True,
                   return_word_box=search, return_single_char_box=search)


def _bounds(points) -> list[float]:
    xs, ys = [float(p[0]) for p in points], [float(p[1]) for p in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def _words(text: str, chars) -> list[list]:
    """Fasst Einzelzeichen zu Wörtern [Text, links, oben, rechts, unten] zusammen."""
    words: list[list] = []
    boxes = iter(chars)
    fresh = True
    for char in text:
        if char.isspace():
            fresh = True
            continue
        box = next(boxes, None)
        if box is None:
            break
        left, top, right, bottom = _bounds(box[2])
        if fresh:
            words.append([char, left, top, right, bottom])
            fresh = False
        else:
            word = words[-1]
            words[-1] = [word[0] + char, min(word[1], left), min(word[2], top),
                         max(word[3], right), max(word[4], bottom)]
    return words


def _split_glued(image: np.ndarray, word: list) -> list[list]:
    """Trennt 'andnow' an der sichtbaren Lücke, wenn beide Teile einzeln dasselbe ergeben."""
    text, left, top, right, bottom = word
    height = bottom - top
    if len(text) < 4 or "-" in text:
        return [word]
    x0, x1 = max(0, int(left)), min(image.shape[1], int(right))
    body = image[int(top + 0.2 * height):int(top + 0.8 * height), x0:x1]
    if body.size == 0:
        return [word]
    level = np.median(body) - 0.35 * (np.median(body) - body.min())
    blank = (body > level).all(axis=0)
    gaps, start = [], None
    for x, empty in enumerate([*blank, False]):
        if empty and start is None:
            start = x
        elif not empty and start is not None:
            gaps.append((x - start, start))
            start = None
    margin = 0.18 * (x1 - x0)
    gaps = [g for g in gaps if g[1] > margin and g[0] + g[1] < x1 - x0 - margin]
    if not gaps or max(gaps)[0] < 0.12 * height:
        return [word]
    width, start = max(gaps)
    cut = x0 + start + width // 2
    pad = int(0.15 * height)
    y0, y1 = max(0, int(top)), int(bottom)
    parts = []
    for a, b in ((max(0, x0 - pad), cut), (cut, x1 + pad)):
        result = _read(image[y0:y1, a:b], search=False)
        parts.append("".join(result.txts or ()).strip())
    if "".join(parts) != text or min(map(len, parts)) < 2:
        return [word]
    return [[parts[0], left, top, cut, bottom], [parts[1], cut, top, right, bottom]]


def _drop_overlap(lines: list[dict]) -> None:
    """Nebeneinander liegende Felder lesen denselben Buchstaben manchmal doppelt."""
    for first in lines:
        for second in lines:
            a, b = first["box"], second["box"]
            height = a[3] - a[1]
            if (first is second or not a[0] < b[0] < a[2] < b[2]
                    or abs(a[1] + a[3] - b[1] - b[3]) > 0.8 * height
                    or not first["words"] or not second["words"]):
                continue
            tail, head = first["words"][-1], second["words"][0]
            for size in (3, 2, 1):
                if len(tail[0]) >= size and tail[0][-size:] == head[0][:size]:
                    if head[0] == tail[0][-size:]:
                        second["words"].pop(0)
                    elif tail[0] == head[0][:size]:
                        first["words"].pop()
                    else:
                        head[0] = head[0][size:]
                    break


def _find_hyphens(dark: np.ndarray, lines: list[dict]) -> list[dict]:
    """Sucht Trennstriche in den Lücken zwischen den Textfeldern einer Zeile."""
    found = []

    def search(x0: float, x1: float, center: float, height: float) -> None:
        x0, x1 = max(0, int(x0)), min(dark.shape[1], int(x1))
        y0, y1 = max(0, int(center - 0.35 * height)), int(center + 0.35 * height)
        if x1 - x0 < 0.15 * height:
            return
        count, _, stats, _ = cv2.connectedComponentsWithStats(dark[y0:y1, x0:x1])
        for x, y, width, tall, _ in stats[1:count]:
            if (0.15 * height < width < 0.7 * height and 0.02 * height < tall < 0.17 * height
                    and width > 2 * tall and x > 0 and x + width < x1 - x0):
                box = [float(v) for v in (x0 + x, y0 + y, x0 + x + width, y0 + y + tall)]
                found.append({"text": "-", "box": box, "words": [["-", *box]]})
                return

    texts = [t for t in lines if any(c.isalpha() for c in t["text"])]
    for line in texts:
        left, top, right, bottom = line["box"]
        center, height = (top + bottom) / 2, bottom - top
        row = [t["box"] for t in texts if t is not line
               and abs((t["box"][1] + t["box"][3]) / 2 - center) < 0.45 * height]
        following = [b for b in row if b[0] > left and b[2] > right]
        if following:
            box = min(following, key=lambda b: b[0])
            search(right, box[0], (center + (box[1] + box[3]) / 2) / 2, height)
        else:
            search(right, right + 2.5 * height, center, height)
        if not any(b[0] < left for b in row):
            search(left - 2.5 * height, left, center, height)
    return found


def read_page(image_path: str) -> list[dict]:
    """Alle Textzeilen der Seite mit Wortpositionen."""
    image = cv2.imread(image_path)
    result = _read(image)
    if result.boxes is None:
        return []
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lines = []
    for box, text, chars in zip(result.boxes, result.txts, result.word_results, strict=True):
        words = _words(text, [c for c in chars if c[2] is not None and c[0].strip()])
        for word in words:  # griechisches Beta statt ß
            word[0] = word[0].replace("β", "ß")
        lines.append({"text": text.replace("β", "ß"), "box": _bounds(box), "words": words})
    _drop_overlap(lines)
    for line in lines:
        line["words"] = [part for word in line["words"] for part in _split_glued(gray, word)]
    heights = sorted(t["box"][3] - t["box"][1] for t in lines)
    size = int(heights[len(heights) // 2]) | 1
    dark = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, max(15, size), 15)
    return lines + _find_hyphens(dark, lines)
