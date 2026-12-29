"""Startet homr und legt je Seite zusätzlich ab, was homr sonst verwirft.

Neben jedem Seitenbild `x.png` entstehen:
  x.png.seite.xml   Noten der Seite (mit Bildposition jeder Note als Kommentar)
  x.png.seite.json  Lage der Notensysteme und der gesamte erkannte Text

Aufruf: python -m notentool.homr_runner bild1.png bild2.png …
"""

import itertools
import json
import shutil
import sys

from homr import main as homr_main
import onnxruntime
from homr import staff_parsing
from homr.segmentation import inference_segnet

from .page_text import read_page

_process_image = homr_main.process_image
_parse_staffs = homr_main.parse_staffs
_systems: list = []


def _save_memory() -> None:
    """Senkt den Spitzenbedarf, damit die Erkennung auf kleinen Servern läuft.

    homr rechnet acht Bildausschnitte zugleich, und ONNX Runtime behält einmal
    belegten Speicher. Beides ändert nur den Bedarf, nicht das Ergebnis.
    """
    create, infer = onnxruntime.InferenceSession, inference_segnet.inference

    def session(path, sess_options=None, **kwargs):
        options = sess_options or onnxruntime.SessionOptions()
        options.enable_cpu_mem_arena = False
        return create(path, sess_options=options, **kwargs)

    def one_by_one(image, use_gpu_inference, batch_size, **kwargs):
        return infer(image, use_gpu_inference=use_gpu_inference,
                     batch_size=batch_size if use_gpu_inference else 1, **kwargs)

    onnxruntime.InferenceSession = session
    inference_segnet.inference = one_by_one


def _slots_in_layout(row, layout):
    """Welche Zeilen der größten Besetzung ein kleineres System zeigt.

    homr gibt auf, wenn das nicht eindeutig ist (eine Singstimme bei sonst zwei
    Chorzeilen), und liest dann alle Zeilen hintereinander. Hier gilt die oberste.
    """
    for slots in itertools.combinations(range(len(layout)), len(row)):
        if all(layout[s] == grand for s, grand in zip(slots, row, strict=True)):
            return slots
    return None


def _parse_and_remember(debug, staffs, image, *args, page_to_input_image, **kwargs):
    slots = [tuple(range(len(row.staffs))) for row in staffs]
    if len({len(s) for s in slots}) > 1:
        slots = staff_parsing._assign_parts(staffs)
    _systems.clear()
    for index, row in enumerate(staffs if slots else []):
        lines = []
        for slot, staff in zip(slots[index], row.staffs, strict=True):
            left, top = page_to_input_image((staff.min_x, staff.min_y))
            right, bottom = page_to_input_image((staff.max_x, staff.max_y))
            heads = [page_to_input_image(n.center) for n in staff.get_notes()]
            lines.append({
                "part": slot,
                "grand": bool(staff.is_grandstaff),
                "box": [float(v) for v in (left, top, right, bottom)],
                "heads": sorted([float(x), float(y)] for x, y in heads),
            })
        _systems.append(lines)
    return _parse_staffs(
        debug, staffs, image, *args, page_to_input_image=page_to_input_image, **kwargs
    )


def _process_and_keep(image_path, config, xml_args, inherited_times=None):
    if inherited_times:  # Taktart gilt für alle Zeilen, auch neu hinzukommende
        known = next((t for t in inherited_times if t), None)
        inherited_times = [known] * 16
    xml_path = _process_image(image_path, config, xml_args, inherited_times)
    shutil.copyfile(xml_path, image_path + ".seite.xml")
    try:
        text = read_page(image_path)
    except Exception as error:  # ohne Text (z. B. offline) sind die Noten trotzdem nützlich
        print("Texterkennung nicht möglich:", error, file=sys.stderr)
        text = None
    with open(image_path + ".seite.json", "w", encoding="utf-8") as file:
        json.dump({"systems": _systems, "text": text}, file, ensure_ascii=False)
    return xml_path


if __name__ == "__main__":
    _save_memory()
    staff_parsing._slots_in_layout = _slots_in_layout
    homr_main.parse_staffs = _parse_and_remember
    homr_main.process_image = _process_and_keep
    homr_main.main()
