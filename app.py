"""Weboberfläche: `streamlit run app.py`"""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path

import streamlit as st

from notentool import audio, edit, omr, order, render, repeats, score, transpose

IMAGE_TYPES = ["pdf", "png", "jpg", "jpeg", "webp", "tif", "tiff", "bmp"]
XML_TYPES = ["musicxml", "xml"]
LIMIT = 24
MAX_SHOWN = 30  # so viele Seiten eines PDFs sind anfangs ausgewählt
CONCERT = "klingend (wie im Original)"
ALL = "Alle Stimmen (ganzes Stück)"

st.set_page_config(page_title="Noten-Transponierer", page_icon="🎼", layout="wide")


# Dateiinhalt, Seitennummer ab 1 und Buchseite (0 links, 1 rechts, None ungeteilt)
Page = tuple[bytes, int, int | None]


def load(data: bytes, page: int, side: int | None = None, dpi: int = omr.DPI):
    image = omr.load_pages(data, page, page, dpi=dpi)[0]
    return image if side is None else omr.split_spread(image)[side]


@st.cache_data(show_spinner=False, max_entries=100)
def is_spread(data: bytes, page: int) -> bool:
    return omr.find_gutter(load(data, page)) is not None


@st.cache_resource
def recognition_lock() -> threading.Lock:
    return threading.Lock()


@st.cache_data(show_spinner=False, max_entries=20)
def recognize(pages: tuple[Page, ...]) -> tuple[str, dict, list[str]]:
    images = [load(*page) for page in pages]
    with recognition_lock():  # gemeinsam genutzter Server: der Speicher reicht für eine
        result = omr.recognize(images)
    return score.to_xml(result.root), result.positions, result.warnings


@st.cache_data(show_spinner=False, max_entries=300)
def preview(data: bytes, page: int, side: int | None = None, size: int = 1200):
    image = load(data, page, side, dpi=110)
    image.thumbnail((size, 2 * size))
    return image


@st.cache_data(show_spinner=False, max_entries=3)
def full_page(data: bytes, page: int, side: int | None = None):
    return load(data, page, side)


@st.cache_data(show_spinner=False, max_entries=100)
def page_count(data: bytes) -> int:
    return omr.page_count(data)


@st.cache_data(show_spinner=False, max_entries=50)
def engrave(xml: str, staves: int) -> list[str]:
    return render.render_svg(xml, staves)


@st.cache_data(show_spinner=False, max_entries=20)
def make_pdf(xml: str, staves: int) -> bytes:
    return render.svg_to_pdf(render.render_svg(xml, staves))


@st.cache_data(show_spinner=False, max_entries=10)
def make_audio(xml: str, name: str, bpm: int, first_measure: int, shift: int) -> bytes:
    return audio.make_mp3(
        score.parse(xml), audio.INSTRUMENTS[name], bpm, first_measure, shift
    )


def player(xml: str, measures: int, file_name: str, whole: bool) -> None:
    state = st.session_state
    state.play_from = min(state.get("play_from", 1), measures)
    with st.container(border=True):
        row = st.columns([3, 3, 2, 2], vertical_alignment="bottom")
        name = row[0].selectbox("Instrument", list(audio.INSTRUMENTS), key="instrument")
        bpm = row[1].slider("Tempo (Viertel pro Minute)", 40, 220, state.tempo, 1, key="bpm")
        first_measure = row[2].number_input("Ab Takt", 1, measures, key="play_from")
        pressed = row[3].button("Abspielen", icon=":material/play_arrow:", type="primary",
                                width="stretch")
        # Für ein Instrument notiert: Es bestimmt den Klang, egal womit abgespielt wird
        written_for = state.get("written_for", CONCERT)
        offset = audio.INSTRUMENTS[name if written_for == CONCERT else written_for].sounds_at
        if whole:  # die Partitur steht klingend da, egal welches Instrument sie spielt
            offset = 0
        sounding = bool(offset) and st.checkbox(
            f"Klingend wie auf dem echten Instrument ({offset:+d} Halbtöne zur Notation)",
            key="as_sounding",
            help="Aus: Du hörst genau die notierten Töne. An: Du hörst, was herauskommt, "
            "wenn jemand auf diesem Instrument vom Blatt spielt.",
        )
        settings = (xml, name, bpm, first_measure, offset if sounding else 0)
        if pressed:
            state.playing = settings
        if state.get("playing") != settings:
            return  # nach einer Änderung erst auf Knopfdruck neu erzeugen
        try:
            with st.spinner("Klang wird erzeugt …"):
                sound = make_audio(*settings)
        except audio.AudioError as error:
            st.error(str(error))
            return
        st.audio(sound, format="audio/mpeg", autoplay=pressed)
        st.download_button("Als MP3 speichern", sound, f"{file_name}.mp3", "audio/mpeg",
                           on_click="ignore")


def move_file(file_id: str, direction: int) -> None:
    st.session_state.order = order.move(st.session_state.order, file_id, direction)


def remove_page(file_id: str, page: int) -> None:
    st.session_state.setdefault(f"removed_{file_id}", set()).add(page)


def restore_pages(file_id: str) -> None:
    st.session_state[f"removed_{file_id}"] = set()


def choose_pages(file, data: bytes, count: int) -> list[int]:
    """Seiten eines PDFs als Miniaturen; nicht benötigte lassen sich entfernen."""
    removed = st.session_state.get(f"removed_{file.file_id}", set())
    with st.container(border=True):
        st.markdown(f"**Seiten von {file.name}**")
        first, last = st.slider(
            "Bereich", 1, count, (1, min(count, MAX_SHOWN)), key=f"pages_{file.file_id}",
            help="Grob eingrenzen, danach einzelne Seiten mit dem Papierkorb entfernen.",
        )
        in_range = range(first, last + 1)
        kept = [page for page in in_range if page not in removed]
        info, restore = st.columns([3, 2], vertical_alignment="center")
        info.caption(f"{len(kept)} von {count} Seiten werden verwendet. "
                     "Deine PDF-Datei selbst bleibt unverändert.")
        gone = len(in_range) - len(kept)
        if gone:
            restore.button(f"Entfernte zurückholen ({gone})", icon=":material/undo:",
                           key=f"restore_{file.file_id}", on_click=restore_pages,
                           args=(file.file_id,), width="stretch")
        per_row = 5
        for start in range(0, len(kept), per_row):
            for column, page in zip(st.columns(per_row), kept[start : start + per_row]):
                with column.container(border=True):
                    st.image(preview(data, page, None, 600), width="stretch")
                    st.button(f"Seite {page}", icon=":material/delete:",
                              help=f"Seite {page} entfernen",
                              key=f"remove_{file.file_id}_{page}", on_click=remove_page,
                              args=(file.file_id, page), width="stretch")
    return kept


def arrange(files: list) -> tuple[Page, ...]:
    """Zeigt alle Dateien zum Anordnen; liefert die Seiten in gewählter Reihenfolge."""
    if len(files) > 1:
        st.caption("Mit den Pfeilen bringst du die Blätter in die richtige Reihenfolge.")
    cards, page_lists = st.container(), st.container()
    pages = []
    per_row = 4
    for start in range(0, len(files), per_row):
        row = cards.columns(per_row if len(files) > 1 else 2)
        for i, column in enumerate(row[: len(files) - start], start):
            file = files[i]
            data = file.getvalue()
            try:
                count = page_count(data)
                kept = [1]
                if count > 1:
                    with page_lists:
                        kept = choose_pages(file, data, count)
                with column.container(border=True):
                    st.markdown(f"**{i + 1}.** {file.name}")
                    spread = False
                    if kept:
                        if count == 1:
                            st.image(preview(data, 1, None, 600), width="stretch")
                        spread = st.checkbox(
                            "Doppelseite (links | rechts)", value=is_spread(data, kept[0]),
                            key=f"spread_{file.file_id}",
                            help="Aufgeschlagenes Buch: Beide Seiten werden getrennt gelesen, "
                            "erst die linke, dann die rechte.",
                        )
                    else:
                        st.caption("Keine Seite ausgewählt")
                    if len(files) > 1:
                        back, forward = st.columns(2)
                        back.button("←", help="Nach vorn", width="stretch",
                                    key=f"back_{file.file_id}", on_click=move_file,
                                    args=(file.file_id, -1), disabled=i == 0)
                        forward.button("→", help="Nach hinten", width="stretch",
                                       key=f"forward_{file.file_id}",
                                       on_click=move_file, args=(file.file_id, 1),
                                       disabled=i == len(files) - 1)
            except omr.RecognitionError as error:
                raise omr.RecognitionError(f"{file.name}: {error}") from error
            sides = (0, 1) if spread else (None,)
            pages += [(data, page, side) for page in kept for side in sides]
    return tuple(pages)


def shift(amount: int) -> None:
    st.session_state.semitones = max(-LIMIT, min(LIMIT, st.session_state.semitones + amount))


def reset() -> None:
    st.session_state.semitones = 0
    st.session_state.written_for = CONCERT


def choose_written_for() -> None:
    state = st.session_state
    if state.written_for != CONCERT:
        state.instrument = state.written_for
        state.as_sounding = True


def select_note(note_id: str) -> None:
    st.session_state.note = note_id


def jump_to_measure(notes: list) -> None:
    target = st.session_state.measure
    # Takt nur mit Pausen: nächste Note danach, sonst die letzte
    st.session_state.note = next((n.id for n in notes if n.measure >= target), notes[-1].id)


def change_note(change, note_id: str, direction: int) -> None:
    root = score.parse(st.session_state.xml)
    if change(root, note_id, direction):
        st.session_state.undo.append((st.session_state.xml, note_id))
        st.session_state.xml = score.to_xml(root)


def undo() -> None:
    st.session_state.xml, st.session_state.note = st.session_state.undo.pop()


def add_repeat() -> None:
    state = st.session_state
    first, last = sorted((state.repeat_first, state.repeat_last))
    root = score.parse(state.xml)
    repeats.add_repeat(root, first, last, state.repeat_times)
    state.undo.append((state.xml, state.get("note")))
    state.xml = score.to_xml(root)


def clear_repeats() -> None:
    state = st.session_state
    root = score.parse(state.xml)
    repeats.remove_repeats(root)
    state.undo.append((state.xml, state.get("note")))
    state.xml = score.to_xml(root)


def repeat_panel(root) -> None:
    """Wiederholungen anzeigen, setzen und entfernen; sie gelten für alle Stimmen."""
    count = len(root.find("part").findall("measure"))
    found = repeats.find_repeats(root.find("part"))
    verse_count, first_verse = score.verses(root)
    with st.container(border=True):
        if found:
            st.markdown("  \n".join(
                f"Takt **{first}** bis **{last}**: {times}-mal gespielt"
                for first, last, times in found))
        else:
            st.markdown("Keine Wiederholung gesetzt.")
            if verse_count > 1:
                st.caption(f"Ab Takt {first_verse} stehen {verse_count} Strophen untereinander. "
                           "Ohne Wiederholungszeichen auf dem Blatt musst du hier angeben, "
                           "welcher Abschnitt für jede Strophe wiederholt wird.")
        row = st.columns([1, 1, 1, 2, 2], vertical_alignment="bottom")
        row[0].number_input("Von Takt", 1, count, first_verse, key="repeat_first")
        row[1].number_input("Bis Takt", 1, count, count, key="repeat_last")
        row[2].number_input("Durchgänge", 2, 9, max(2, verse_count), key="repeat_times")
        row[3].button("Wiederholung setzen", icon=":material/repeat:", width="stretch",
                      on_click=add_repeat)
        row[4].button("Alle entfernen", icon=":material/delete:", width="stretch",
                      on_click=clear_repeats, disabled=not found)


def correction_panel(notes: list) -> str:
    """Bedienfeld zum Durchgehen und Korrigieren; liefert die ID der gewählten Note."""
    state = st.session_state
    ids = [n.id for n in notes]
    if state.get("note") in ids:
        index = ids.index(state.note)
    else:  # andere Stimme gewählt: im selben Takt bleiben
        index = next(
            (i for i, n in enumerate(notes) if n.measure >= state.note_measure), len(ids) - 1
        )
    note = notes[index]
    state.note, state.note_measure, state.measure = note.id, note.measure, note.measure

    in_measure = [n.id for n in notes if n.measure == note.measure]

    with st.container(border=True):
        info, jump = st.columns([3, 1], vertical_alignment="center")
        info.markdown(f"### {note.name}\nNote {index + 1} von {len(notes)} "
                      f" · Takt {note.measure}, {in_measure.index(note.id) + 1}. Ton im Takt")
        jump.number_input("Gehe zu Takt", 1, notes[-1].measure, key="measure",
                          on_change=jump_to_measure, args=(notes,))

        row = st.columns(4)
        row[0].button("Vorige", icon=":material/arrow_back:", shortcut="Left", width="stretch",
                      on_click=select_note, args=(ids[max(0, index - 1)],), disabled=index == 0)
        row[1].button("Nächste", icon=":material/arrow_forward:", shortcut="Right",
                      width="stretch", on_click=select_note,
                      args=(ids[min(len(ids) - 1, index + 1)],), disabled=index == len(ids) - 1)
        row[2].button("Höher", icon=":material/arrow_upward:", shortcut="Up", type="primary",
                      width="stretch", on_click=change_note,
                      args=(edit.move_position, note.id, 1),
                      help="Einen Platz im Liniensystem nach oben")
        row[3].button("Tiefer", icon=":material/arrow_downward:", shortcut="Down", type="primary",
                      width="stretch", on_click=change_note,
                      args=(edit.move_position, note.id, -1),
                      help="Einen Platz im Liniensystem nach unten")
        row = st.columns(4)
        row[0].button("Rückgängig", icon=":material/undo:", width="stretch", on_click=undo,
                      disabled=not state.undo)
        row[2].button("♯ Halbton höher", width="stretch", on_click=change_note,
                      args=(edit.change_accidental, note.id, 1),
                      help="Gleicher Platz, anderes Vorzeichen")
        row[3].button("♭ Halbton tiefer", width="stretch", on_click=change_note,
                      args=(edit.change_accidental, note.id, -1),
                      help="Gleicher Platz, anderes Vorzeichen")

        position = state.positions.get(note.id)
        if position:
            page, x, y = position
            st.caption("Ungefähre Stelle in der Vorlage (immer in Originaltonhöhe):")
            st.image(omr.crop_around(full_page(*pages[page]), x, y), width="stretch")
    return note.id


st.session_state.setdefault("semitones", 0)

st.title("🎼 Noten-Transponierer")
st.caption("Freie Software (AGPL-3.0) · [Quelltext auf GitHub]"
           "(https://github.com/nak-lubu/noten-transponierer)")
uploads = st.file_uploader(
    "Notenblätter laden (PDF, Bilder oder MusicXML) – auch mehrere auf einmal",
    type=IMAGE_TYPES + XML_TYPES,
    accept_multiple_files=True,
)
if not uploads:
    st.info(
        "Lade gedruckte Noten als PDF, Scan oder Foto hoch. Hat das Stück mehrere Blätter, "
        "wähle sie alle aus oder füge sie nach und nach hinzu."
    )
    st.stop()

by_id = {file.file_id: file for file in uploads}
st.session_state.order = order.update_order(
    st.session_state.get("order", []), {i: file.name for i, file in by_id.items()}
)
files = [by_id[i] for i in st.session_state.order]
is_xml = any(Path(f.name).suffix.lower().lstrip(".") in XML_TYPES for f in files)
if is_xml and len(files) > 1:
    st.error("Eine MusicXML-Datei enthält schon das ganze Stück. Bitte lade sie einzeln.")
    st.stop()
stem = Path(files[0].name).stem

try:
    pages: tuple[Page, ...] = ()
    if is_xml:
        source = hashlib.sha256(files[0].getvalue()).hexdigest()
    else:
        recognized = "source" in st.session_state
        with st.expander("Blätter und Reihenfolge", expanded=not recognized):
            pages = arrange(files)
        if not pages:
            st.info("Es ist keine Seite ausgewählt. Hole entfernte Seiten zurück oder "
                    "ändere den Bereich.")
            st.stop()
        source = tuple((hashlib.sha256(data).hexdigest(), page, side) for data, page, side in pages)

    if st.session_state.get("source") != source:
        if is_xml:
            uploaded = score.parse(files[0].getvalue())
            edit.assign_ids(uploaded)
            xml, positions, warnings = score.to_xml(uploaded), {}, []
        else:
            count = f"{len(pages)} Seiten" if len(pages) > 1 else "1 Seite"
            if "source" in st.session_state:
                st.info("Die Auswahl oder Reihenfolge hat sich geändert. Eine neue Erkennung "
                        "ersetzt das bisherige Ergebnis samt Korrekturen.")
            if len(pages) > 6:
                st.caption(f"{len(pages)} Seiten dauern mehrere Minuten. Enthält das PDF mehrere "
                           "Lieder, entferne oben die Seiten, die du nicht brauchst.")
            if not st.button(f"Noten erkennen ({count})", type="primary"):
                st.stop()
            with st.spinner(
                "Noten werden erkannt – etwa 10 bis 60 Sekunden pro Seite, "
                "beim allerersten Mal länger (Modelle werden geladen) …"
            ):
                xml, positions, warnings = recognize(pages)
        recognized_score = score.parse(xml)
        st.session_state.pop("bpm", None)
        st.session_state.pop("title", None)
        st.session_state.update(
            tempo=max(40, min(220, score.find_tempo(recognized_score) or 100)),
            found_title=score.find_title(recognized_score) or stem,
            source=source, xml=xml, positions=positions, warnings=warnings,
            semitones=0, undo=[], note_measure=1,
            written_for=CONCERT,
        )
        st.session_state.pop("voice", None)
        st.session_state.pop("note", None)
        st.rerun()

    root = score.parse(st.session_state.xml)
except (omr.RecognitionError, ValueError) as error:
    st.error(str(error))
    st.stop()

for warning in st.session_state.warnings:
    st.warning(warning)

voices = score.list_voices(root)
left, right = st.columns(2)
staves = sum(v.line == "all" for v in voices)
voice = left.selectbox(
    "Stimme", [ALL, *voices] if staves > 1 else voices, index=1 if staves > 1 else 0,
    format_func=lambda v: v if v == ALL else v.label, key="voice",
)
whole = voice == ALL
title = right.text_input("Titel", st.session_state.found_title, key="title")

st.markdown("**Tonhöhe ändern**")
buttons = st.columns(5)
for column, (label, amount) in zip(
    buttons, [("− Oktave", -12), ("− Halbton", -1), ("+ Halbton", 1), ("+ Oktave", 12)]
):
    column.button(
        label,
        on_click=shift,
        args=(amount,),
        disabled=abs(st.session_state.semitones + amount) > LIMIT,
        width="stretch",
    )
buttons[4].button(
    "Zurücksetzen", on_click=reset, width="stretch",
    disabled=st.session_state.semitones == 0
    and (whole or st.session_state.get("written_for", CONCERT) == CONCERT),
)
if whole:
    written_for = CONCERT
    # Streamlit vergisst Felder, die gerade nicht zu sehen sind: Auswahl aufheben
    for key in ("written_for", "as_sounding"):
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]
else:
    written_for = st.selectbox(
        "Notieren für",
        [CONCERT, *(n for n, i in audio.INSTRUMENTS.items() if i.clef)],
        key="written_for",
        on_change=choose_written_for,
        help="Schreibt die Stimme so um, dass das Instrument die Originaltöne spielt. "
        "Das Altsaxophon (Es) bekommt sie eine große Sexte höher: Für ein klingendes C steht "
        "dort A, aus C-Dur wird A-Dur. Geht davon aus, dass dein Blatt klingend notiert ist.",
    )

with st.expander("Schreibweise"):
    simplify = st.checkbox("Doppelvorzeichen vereinfachen (z. B. fisis als g schreiben)")
    courtesy = st.checkbox("Erinnerungsvorzeichen in Klammern setzen", value=True)

written = 0 if written_for == CONCERT else -audio.INSTRUMENTS[written_for].sounds_at
semitones = st.session_state.semitones + written
clef = "" if written_for == CONCERT else audio.INSTRUMENTS[written_for].clef
if whole:
    result = score.make_full(root, semitones, title, simplify, courtesy)
    source_part = root.find("part")
else:
    result = score.make_part(root, voice, semitones, title, simplify, courtesy, clef)
    source_part = score.make_part(root, voice).find("part")
old_key = transpose.key_name(transpose.first_key(source_part))
new_key = transpose.key_name(transpose.first_key(result.find("part")))
unit = "Halbton" if abs(semitones) == 1 else "Halbtöne"
st.markdown(
    f"**{semitones:+d} {unit}** · {old_key} → **{new_key}**"
    if semitones
    else f"**Originaltonhöhe** · {old_key}"
)
if written_for != CONCERT:
    own = st.session_state.semitones
    shifted = f"{written:+d} Halbtöne gegenüber dem Klang" if written else "wie es klingt"
    st.caption(f"Notiert für {written_for}: {shifted}"
               + (f", dazu {own:+d} von dir eingestellt" if own else "")
               + f", im {'Bass' if clef == 'F' else 'Violin'}schlüssel."
               + " Liegt die Stimme zu hoch oder zu tief, hilft der Oktav-Knopf.")

result_xml = score.to_xml(result)
try:
    shown_staves = staves if whole else 1
    svg_pages = engrave(result_xml, shown_staves)
except ValueError as error:
    st.error(str(error))
    st.stop()

part_name = "alle_stimmen" if whole else f"stimme{voices.index(voice) + 1}"
name = f"{stem}_{part_name}_{semitones:+d}"

if st.toggle("🔁 Wiederholungen", key="repeating"):
    repeat_panel(root)

if st.toggle("🔊 Anhören", key="listening"):
    player(result_xml, len(result.find("part").findall("measure")), name, whole)

notes = [] if whole else edit.list_notes(result)
if whole:
    st.caption("✏️ Noten korrigierst du bei den Einzelstimmen; hier erscheint alles korrigiert.")
if notes and st.toggle("✏️ Noten korrigieren", key="correcting"):
    selected = correction_panel(notes)
    # Nur die Seite mit der gewählten Note zeigen
    svg_pages = [render.highlight(s, selected) for s in svg_pages if f'id="{selected}"' in s]

part_tab, original_tab = st.tabs(["Ganzes Stück" if whole else "Einzelstimme", "Vorlage"])
with part_tab:
    for svg in svg_pages:
        st.image(svg.replace("<svg ", '<svg style="background:white" ', 1), width="stretch")
with original_tab:
    if is_xml:
        st.caption("Bei MusicXML gibt es kein Vorlagenbild.")
    else:
        for page in pages:
            st.image(preview(*page), width="stretch")

downloads = st.columns(3)
downloads[0].download_button(
    f"{'Ganzes Stück' if whole else 'Stimme'} als PDF",
    lambda: make_pdf(result_xml, shown_staves), f"{name}.pdf", "application/pdf", width="stretch",
)
downloads[1].download_button(
    f"{'Ganzes Stück' if whole else 'Stimme'} als MusicXML",
    result_xml,
    f"{name}.musicxml",
    "application/vnd.recordare.musicxml+xml",
    width="stretch",
)
downloads[2].download_button(
    "Erkannte Partitur als MusicXML",
    st.session_state.xml,
    f"{stem}.musicxml",
    "application/vnd.recordare.musicxml+xml",
    help="Alle Stimmen mit deinen Korrekturen, in Originaltonhöhe.",
    width="stretch",
)
st.caption("Automatische Erkennung macht Fehler: Bitte mit der Vorlage vergleichen.")
