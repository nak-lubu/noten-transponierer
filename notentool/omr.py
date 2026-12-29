"""Notenerkennung (OMR) für PDF- und Bilddateien mit homr."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageChops, ImageOps

from .assemble import PageData, Result, assemble

DPI = 300
CACHE = Path.home() / ".cache" / "notentool"
TIMEOUT_PER_PAGE = 600  # Sekunden; großzügig, da beim ersten Mal Modelle geladen werden


class RecognitionError(Exception):
    """Fehler, dessen Text direkt angezeigt werden kann."""


def is_pdf(data: bytes) -> bool:
    return data[:1024].lstrip().startswith(b"%PDF")


def page_count(data: bytes) -> int:
    if not is_pdf(data):
        return 1
    try:
        pdf = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as error:
        raise RecognitionError("Das PDF lässt sich nicht öffnen (defekt oder geschützt).") from error
    try:
        return len(pdf)
    finally:
        pdf.close()


def load_pages(data: bytes, first: int = 1, last: int = 1, dpi: int = DPI) -> list[Image.Image]:
    """Seiten `first` bis `last` (ab 1, einschließlich) als RGB-Bilder."""
    if is_pdf(data):
        pdf = pdfium.PdfDocument(data)
        try:
            return [
                pdf[i].render(scale=dpi / 72).to_pil().convert("RGB")
                for i in range(first - 1, min(last, len(pdf)))
            ]
        finally:
            pdf.close()
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))  # Handyfotos aufrichten
        if image.mode in {"RGBA", "LA", "P"}:  # Transparenz wird weiß, nicht schwarz
            image = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
        return [image.convert("RGB")]
    except (OSError, Image.DecompressionBombError) as error:
        raise RecognitionError("Das Bild lässt sich nicht öffnen.") from error


def find_gutter(image: Image.Image) -> int | None:
    """x-Position des Bundstegs, falls das Bild eine Buch-Doppelseite zeigt.

    Kennzeichen: Querformat und in der Mitte ein Streifen, den keine Notenlinie kreuzt.
    """
    if image.width < 1.15 * image.height:
        return None
    small = image.convert("L")
    small.thumbnail((1400, 1400))
    dark = cv2.adaptiveThreshold(
        np.asarray(small), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 10)
    lines = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((1, 25), np.uint8))
    amount = (lines > 0).sum(axis=0).astype(float)
    width = small.width
    usual = min(np.median(amount[: width // 2]), np.median(amount[width // 2 :]))
    if usual < 8:
        return None
    free = amount < 0.15 * usual
    best = (0, 0)
    start = None
    for x in range(int(0.38 * width), int(0.62 * width) + 1):
        if free[x] and start is None:
            start = x
        if start is not None and (not free[x] or x == int(0.62 * width)):
            best = max(best, (x - start, start))
            start = None
    if best[0] < 0.012 * width:
        return None
    return round((best[1] + best[0] / 2) * image.width / width)


def split_spread(image: Image.Image) -> list[Image.Image]:
    """Teilt eine Doppelseite in linke und rechte Buchseite."""
    x = find_gutter(image) or image.width // 2
    return [image.crop((0, 0, x, image.height)), image.crop((x, 0, image.width, image.height))]


def _load_result(path: str) -> PageData | None:
    xml, extra = Path(path + ".seite.xml"), Path(path + ".seite.json")
    if not xml.exists() or not extra.exists():
        return None  # Seite ohne Noten
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    details = json.loads(extra.read_text(encoding="utf-8"))
    return PageData(ET.parse(xml, parser).getroot(), details["systems"], details["text"])


def _environment(folder: Path = CACHE) -> dict[str, str]:
    """Umgebung für homr; notfalls mit einer beschreibbaren Kopie der Pakete.

    homr und RapidOCR laden ihre Modelle in den eigenen Paketordner. Auf manchen
    Servern (z. B. Streamlit Community Cloud) darf die App dort nicht schreiben.
    """
    environment = dict(os.environ)
    packages = {}
    for name in ("homr", "rapidocr"):
        spec = importlib.util.find_spec(name)
        if spec and spec.origin:
            packages[name] = Path(spec.origin).parent
    if all(os.access(f, os.W_OK) for p in packages.values() for f in (p, *p.rglob("*/"))):
        return environment
    versions = "-".join(importlib.metadata.version(name) for name in packages)
    target = folder / f"pakete-{versions}"
    if not target.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as temporary:
            copy = Path(temporary) / "pakete"
            for name, source in packages.items():
                # copyfile: Schreibschutz der Vorlage nicht mitkopieren
                for file in source.rglob("*"):
                    if file.is_file() and "__pycache__" not in file.parts:
                        goal = copy / name / file.relative_to(source)
                        goal.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(file, goal)
            copy.rename(target)
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(target), environment.get("PYTHONPATH")]))
    return environment


def recognize(pages: list[Image.Image]) -> Result:
    """Erkennt alle Seiten als ein Stück."""
    with tempfile.TemporaryDirectory(prefix="notentool-") as folder:
        paths = []
        for number, page in enumerate(pages, 1):
            path = Path(folder) / f"seite_{number:03d}.png"
            page.save(path)
            paths.append(str(path))
        # Eigener Prozess: gibt den Speicher der Modelle danach wieder frei
        try:
            process = subprocess.run(
                [sys.executable, "-m", "notentool.homr_runner", "--no-title", *paths],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=Path(__file__).parent.parent,
                env=_environment(),
                timeout=TIMEOUT_PER_PAGE * len(pages),
            )
        except subprocess.TimeoutExpired as error:
            raise RecognitionError("Die Erkennung hat zu lange gedauert und wurde beendet.") from error
        results = [_load_result(path) for path in paths]
        if not any(results):
            log = process.stderr + process.stdout
            if "No staffs found" in log or "No noteheads" in log:
                raise RecognitionError("Es wurden keine Notenzeilen gefunden.")
            raise RecognitionError("Die Erkennung ist fehlgeschlagen:\n\n" + log[-1500:])
        if process.returncode != 0 and None in results:
            raise RecognitionError("Die Erkennung ist auf Seite "
                                   f"{results.index(None) + 1} fehlgeschlagen.")
        result = assemble(results)
        if any(r and r.text is None for r in results):
            result.warnings.append("Liedtext und Titel konnten nicht gelesen werden "
                                   "(beim ersten Mal ist dafür Internet nötig).")
        return result


def crop_around(page: Image.Image, x: int, y: int) -> Image.Image:
    """Ausschnitt der Vorlage, die Gegend der Note ist hell hinterlegt.

    homr schätzt die Position nur (mitunter liegt sie beim Nachbarton), daher ein
    breiter Bereich statt einer punktgenauen Markierung.
    """
    width, height = page.width // 5, page.width // 14
    band = page.width // 22
    marked = page.copy()
    overlay = Image.new("RGB", (2 * band, 2 * height), (255, 243, 200))
    box = (x - band, y - height)
    area = marked.crop((*box, box[0] + 2 * band, box[1] + 2 * height))
    marked.paste(ImageChops.multiply(area, overlay), box)
    return marked.crop(
        (max(0, x - width), max(0, y - height),
         min(page.width, x + width), min(page.height, y + height))
    )
