"""Notensatz mit Verovio: MusicXML -> SVG-Seiten -> PDF."""

from __future__ import annotations

import html
import io
import re
from pathlib import Path

import resvg_py
import verovio
from PIL import Image

A4_AT_300_DPI = 2480


def _plain(match: re.Match) -> str:
    """Ein verschachteltes Verovio-<text> als einfaches <text>."""
    text = match.group(0)
    position = re.search(r'x="([-\d.]+)" y="([-\d.]+)"', text)
    pieces = re.findall(r'font-size="([\d.]+)px">([^<]*)</tspan>', text)
    pieces = [(size, content) for size, content in pieces if content.strip()]
    if not position or not pieces:
        return text
    anchor = re.search(r'text-anchor="(\w+)"', text)
    return (
        f'<text x="{position[1]}" y="{position[2]}" text-anchor="{anchor[1] if anchor else "start"}" '
        f'font-size="{pieces[0][0]}px">{" ".join(c.strip() for _, c in pieces)}</text>'
    )


def _flatten_title(svg: str) -> str:
    """Kopfzeile vereinfachen: resvg zentriert Verovios verschachtelte tspans nicht."""
    return re.sub(
        r'<g [^>]*class="pgHead[^>]*>.*?</g>',
        lambda head: re.sub(r"<text.*?</text>", _plain, head.group(0), flags=re.S),
        svg,
        flags=re.S,
    )


def _width(text: str, size: float) -> float:
    """Ungefähre Breite in fetter Times."""
    narrow, wide = "iljtfr.,'()- ", "mwMW"
    return size * sum(
        0.35 if c in narrow else 0.85 if c in wide else 0.72 if c.isupper() else 0.53
        for c in text
    )


def _draw_tempo(svg: str) -> str:
    """Tempoangabe ohne Notenschrift-Zeichen, die im PDF als Kästchen erscheinen."""

    def replace(match: re.Match) -> str:
        text = match.group(0)
        position = re.search(r'x="([-\d.]+)" y="([-\d.]+)"', text)
        pieces = re.findall(r'<tspan([^>]*font-size="([\d.]+)px"[^>]*)>([^<]*)</tspan>', text)
        if not position or not pieces:
            return text
        x, y = float(position[1]), float(position[2])
        result, dotted = [], False
        for attributes, size, content in pieces:
            size = float(size)
            if "Leipzig" not in attributes:
                if content.strip():
                    result.append(f'<text x="{x:.0f}" y="{y:.0f}" font-size="{size:.0f}px" '
                                  f'font-weight="bold">{content.strip()}</text>')
                    x += _width(content.strip(), size) + 0.25 * size
                continue
            dotted = len(html.unescape(content).strip()) > 1
            result.append(
                f'<ellipse cx="{x + 80:.0f}" cy="{y - 60:.0f}" rx="85" ry="60" stroke="none" '
                f'fill="currentColor" transform="rotate(-22 {x + 80:.0f} {y - 60:.0f})" />'
                f'<path d="M{x + 152:.0f} {y - 80:.0f} V{y - 420:.0f}" stroke-width="22" />'
            )
            if dotted:
                result.append(f'<circle cx="{x + 225:.0f}" cy="{y - 60:.0f}" r="26" '
                              'stroke="none" fill="currentColor" />')
            x += 330 if dotted else 250
        return "".join(result)

    def group(match: re.Match) -> str:
        return re.sub(r"<text.*?</text>", replace, match.group(0), flags=re.S)

    return re.sub(r'<g [^>]*class="tempo"[^>]*>.*?</g>', group, svg, flags=re.S)


def render_svg(xml: str, staves: int = 1) -> list[str]:
    """`staves`: Notenzeilen je System; Partituren werden kleiner gesetzt."""
    scale = 100 if staves == 1 else 75 if staves <= 6 else max(35, 450 // staves)
    # Verovio kennt den Schriftpfad nur im importierenden Thread; Streamlit nutzt andere.
    toolkit = verovio.toolkit(False)
    toolkit.setResourcePath(str(Path(verovio.__file__).parent / "data"))
    toolkit.setOptions(
        {
            "pageWidth": 2100 * 100 // scale,
            "pageHeight": 2970 * 100 // scale,
            "scale": scale,  # 100: Notenzeile 7,2 mm hoch, üblich für Einzelstimmen
            "header": "auto",
            "footer": "none",
            "breaks": "auto",
        }
    )
    if not toolkit.loadData(xml):
        raise ValueError("Die Noten konnten nicht gesetzt werden.")
    return [
        _draw_tempo(_flatten_title(toolkit.renderToSVG(page)))
        for page in range(1, toolkit.getPageCount() + 1)
    ]


def highlight(svg: str, note_id: str) -> str:
    """Färbt eine Note; sie wird über ihre MusicXML-ID gefunden."""
    return svg.replace(
        f'id="{note_id}"', f'id="{note_id}" style="color:#e00000;fill:#e00000"', 1
    )


def svg_to_pdf(pages: list[str]) -> bytes:
    images = [
        Image.open(
            io.BytesIO(
                bytes(resvg_py.svg_to_bytes(svg_string=svg, width=A4_AT_300_DPI, background="white"))
            )
        ).convert("L")
        for svg in pages
    ]
    buffer = io.BytesIO()
    images[0].save(buffer, "PDF", save_all=True, append_images=images[1:], resolution=300)
    return buffer.getvalue()
