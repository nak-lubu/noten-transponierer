"""Einzelstimme mit Instrumentenklang als MP3 erzeugen.

Die Klänge stammen aus dem SoundFont FluidR3_GM (Frank Wen, CC BY 3.0) in der
Fassung von https://github.com/gleitz/midi-js-soundfonts. Jedes Instrument wird
beim ersten Abspielen einmalig geladen (rund 3 MB) und lokal aufbewahrt.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests
import soundfile

from .repeats import play_order
from .transpose import _read_pitch, midi, timeline

SOUND_URL = "https://gleitz.github.io/midi-js-soundfonts/FluidR3_GM/{}-mp3.js"
CACHE = Path.home() / ".cache" / "notentool"
RATE = 44100
_NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")


class AudioError(Exception):
    """Fehler, dessen Text direkt angezeigt werden kann."""


@dataclass(frozen=True)
class Instrument:
    sound: str
    sustained: bool = True  # False: Ton verklingt von selbst (Klavier, Gitarre)
    sounds_at: int = 0  # klingende gegenüber notierter Tonhöhe in Halbtönen
    clef: str = ""  # üblicher Schlüssel (G oder F), wenn für das Instrument notiert wird


INSTRUMENTS = {
    "Klavier": Instrument("acoustic_grand_piano", False),
    "Altsaxophon (Es)": Instrument("alto_sax", sounds_at=-9, clef="G"),
    "Tenorsaxophon (B)": Instrument("tenor_sax", sounds_at=-14, clef="G"),
    "Sopransaxophon (B)": Instrument("soprano_sax", sounds_at=-2, clef="G"),
    "Baritonsaxophon (Es)": Instrument("baritone_sax", sounds_at=-21, clef="G"),
    "Klarinette (B)": Instrument("clarinet", sounds_at=-2, clef="G"),
    "Querflöte": Instrument("flute"),
    "Blockflöte": Instrument("recorder"),
    "Oboe": Instrument("oboe"),
    "Fagott": Instrument("bassoon", clef="F"),
    "Trompete (B)": Instrument("trumpet", sounds_at=-2, clef="G"),
    "Horn (F)": Instrument("french_horn", sounds_at=-7, clef="G"),
    "Posaune": Instrument("trombone"),
    "Tuba": Instrument("tuba"),
    "Violine": Instrument("violin"),
    "Bratsche": Instrument("viola"),
    "Cello": Instrument("cello"),
    "Kontrabass": Instrument("contrabass", sounds_at=-12, clef="F"),
    "Gitarre": Instrument("acoustic_guitar_nylon", False, -12, "G"),
    "Harfe": Instrument("orchestral_harp", False),
    "Orgel": Instrument("church_organ"),
    "Akkordeon": Instrument("accordion"),
    "Chor": Instrument("choir_aahs"),
}


@dataclass
class Tone:
    start: float  # in Vierteln
    length: float
    pitch: int  # MIDI-Nummer


def tones(score: ET.Element, first_measure: int = 1) -> list[Tone]:
    """Klingende Töne ab einem Takt; Überbindungen werden zu einem Ton."""
    """Alle Töne in Spielreihenfolge, Wiederholungen ausgeführt."""
    result: list[Tone] = []
    open_ties: dict[int, Tone] = {}
    divisions, position = 1.0, 0.0
    part = score.find("part")
    measures = []
    for measure in part.findall("measure"):
        divisions = float(measure.findtext("attributes/divisions") or divisions)
        measures.append((*timeline(measure), divisions))
    order = [index for index, _ in play_order(part)]
    if first_measure - 1 in order:
        order = order[order.index(first_measure - 1):]
    for index in order:
        items, length, divisions = measures[index]
        for onset, duration, element in sorted(items, key=lambda i: i[0]):
            pitch = element.find("pitch") if element.tag == "note" else None
            if pitch is None or not duration:
                continue
            key = round(midi(*_read_pitch(pitch)))
            start = position + onset / divisions
            end = start + duration / divisions
            ties = {t.get("type") for t in element.findall("tie")}
            tone = open_ties.pop(key, None) if "stop" in ties else None
            if tone is not None and abs(tone.start + tone.length - start) < 0.01:
                tone.length = end - tone.start
            else:
                tone = Tone(start, end - start, key)
                result.append(tone)
            if "start" in ties:
                open_ties[key] = tone
        position += length / divisions
    return result


def _sound_file(sound: str) -> dict[str, str]:
    path = CACHE / f"{sound}.json"
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        pass
    try:
        response = requests.get(SOUND_URL.format(sound), timeout=60)
        response.raise_for_status()
    except requests.RequestException as error:
        raise AudioError(
            "Der Instrumentenklang konnte nicht geladen werden. "
            "Beim ersten Abspielen eines Instruments ist Internet nötig."
        ) from error
    notes = dict(
        re.findall(r'"([A-G]b?\d)":\s*"data:audio/mp3;base64,([^"]+)"', response.text)
    )
    if not notes:
        raise AudioError("Der Instrumentenklang hat ein unerwartetes Format.")
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=CACHE, delete=False) as file:
            json.dump(notes, file)
        os.replace(file.name, path)
    except OSError:
        pass  # nur lesbares System: dann ohne Zwischenspeicher
    return notes


def _decode(notes: dict[str, str], pitch: int) -> np.ndarray | None:
    data = notes.get(f"{_NAMES[pitch % 12]}{pitch // 12 - 1}")
    if not data:
        return None
    sample, _ = soundfile.read(io.BytesIO(base64.b64decode(data)), dtype="float32", always_2d=True)
    # Außerhalb des Tonumfangs eines Instruments enthält die Bibliothek nur Stille
    return sample if np.abs(sample).max() > 0.003 else None


def _repitch(sample: np.ndarray, semitones: int) -> np.ndarray:
    factor = 2 ** (semitones / 12)
    source = np.arange(len(sample))
    target = np.arange(0, len(sample) - 1, factor)
    return np.stack(
        [np.interp(target, source, sample[:, c]) for c in range(sample.shape[1])], axis=1
    ).astype(np.float32)


def load_samples(instrument: Instrument, pitches: set[int]) -> dict[int, np.ndarray]:
    """Stereo-Klang je Tonhöhe; fehlende Töne entstehen aus dem nächstgelegenen."""
    notes = _sound_file(instrument.sound)
    samples = {}
    for pitch in pitches:
        for distance in sorted(range(-48, 49), key=abs):
            sample = _decode(notes, pitch + distance)
            if sample is not None:
                samples[pitch] = _repitch(sample, -distance) if distance else sample
                break
    return samples


def _stretch(sample: np.ndarray, length: int, sustained: bool) -> np.ndarray:
    """Bringt einen Klang auf Länge; gehaltene Töne werden weich geschleift."""
    if not sustained or length <= len(sample):
        return sample[:length].copy()
    begin, end, fade = (int(len(sample) * share) for share in (0.25, 0.9, 0.08))
    ramp = np.linspace(0, 1, fade, dtype=np.float32)[:, None]
    # Der Übergang blendet das Schleifenende in den Bereich vor dem Schleifenanfang
    loop = sample[begin:end].copy()
    loop[-fade:] = loop[-fade:] * np.sqrt(1 - ramp) + sample[begin - fade:begin] * np.sqrt(ramp)
    repeats = -(-(length - begin) // len(loop))
    return np.concatenate([sample[:begin], *[loop] * repeats])[:length]


def mix(
    events: list[Tone], samples: dict[int, np.ndarray], bpm: int, sustained: bool
) -> np.ndarray:
    seconds = 60 / bpm
    release = int((0.08 if sustained else 0.25) * RATE)
    total = max((t.start + t.length for t in events), default=0) * seconds
    out = np.zeros((int(total * RATE) + release + RATE // 2, 2), dtype=np.float32)
    for tone in events:
        sample = samples.get(tone.pitch)
        if sample is None:
            continue
        held = int(tone.length * seconds * RATE)
        sound = _stretch(sample, held + release, sustained)
        fade = min(release, len(sound))
        if len(sound) > held:
            sound[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None]
        start = int(tone.start * seconds * RATE)
        out[start : start + len(sound)] += sound
    peak = float(np.abs(out).max())
    return out * (0.85 / peak) if peak else out


def make_mp3(
    score: ET.Element,
    instrument: Instrument,
    bpm: int,
    first_measure: int = 1,
    shift: int = 0,
) -> bytes:
    """`as_sounding`: so klingend, wie das echte Instrument die Noten spielt."""
    events = tones(score, first_measure)
    for tone in events:  # von der Notation zum klingenden Ton
        tone.pitch += shift
    samples = load_samples(instrument, {t.pitch for t in events})
    if not samples:
        raise AudioError("Ab diesem Takt gibt es keine spielbaren Töne.")
    buffer = io.BytesIO()
    soundfile.write(
        buffer, mix(events, samples, bpm, instrument.sustained), RATE, format="MP3"
    )
    return buffer.getvalue()
