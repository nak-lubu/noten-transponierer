from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from PIL import Image, ImageDraw

from notentool import assemble, audio, edit, lyrics, omr, order, render, repeats, score
from notentool.transpose import (
    STEPS, choose_interval, key_alter, midi, timeline, transpose_pitch,
)

HERE = Path(__file__).parent
ALTER = {"flat-flat": -2, "flat": -1, "natural": 0, "sharp": 1, "double-sharp": 2}


def make_xml(notes: str, fifths: int | None = 0) -> str:
    """Kurzschreibweise: 'F#4 Bb4 | C5~ | ~C5' (Viertel, | = Taktstrich, ~ = Bindebogen)."""
    measures = []
    for i, content in enumerate(notes.split("|")):
        body = ""
        if i == 0:
            key = "" if fifths is None else f"<key><fifths>{fifths}</fifths></key>"
            body = (f"<attributes><divisions>1</divisions>{key}"
                    "<clef><sign>G</sign><line>2</line></clef></attributes>")
        for token in content.split():
            name = token.strip("~")
            alter = name.count("#") - name[1:].count("b")
            ties = ('<tie type="stop"/>' if token[0] == "~" else "") + (
                '<tie type="start"/>' if token[-1] == "~" else "")
            body += (f"<note><pitch><step>{name[0]}</step><alter>{alter}</alter>"
                     f"<octave>{name[-1]}</octave></pitch><duration>1</duration>{ties}"
                     "<voice>1</voice><type>quarter</type></note>")
        measures.append(f'<measure number="{i + 1}">{body}</measure>')
    return ('<score-partwise><part-list><score-part id="P1"><part-name/></score-part></part-list>'
            f'<part id="P1">{"".join(measures)}</part></score-partwise>')


def convert(notes, fifths=0, semitones=0, **options):
    root = score.parse(make_xml(notes, fifths))
    return score.make_part(root, score.list_voices(root)[0], semitones, **options)


def spelled(result) -> str:
    out = []
    for pitch in result.iter("pitch"):
        alter = int(pitch.findtext("alter") or 0)
        out.append(pitch.findtext("step") + ("#" * alter or "b" * -alter) + pitch.findtext("octave"))
    return " ".join(out)


def signs(result) -> list:
    """Gedruckte Zeichen je Note; Erinnerungszeichen in Klammern."""
    out = []
    for note in result.iter("note"):
        sign = note.find("accidental")
        text = None if sign is None else sign.text
        out.append(f"({text})" if text and sign.get("cautionary") else text)
    return out


def fifths_of(result) -> list[int]:
    return [int(f.text) for f in result.iter("fifths")]


def sounding(result) -> list[float]:
    return [midi(p.findtext("step"), float(p.findtext("alter") or 0), int(p.findtext("octave")))
            for p in result.iter("pitch")]


def as_read_by_musician(result) -> list[int]:
    """Tonhöhen allein aus Vorzeichnung, gedruckten Zeichen und Bindebögen."""
    out, fifths, last = [], 0, {}
    for measure in result.iter("measure"):
        active = {}
        now = {}
        for _, _, e in sorted(timeline(measure)[0], key=lambda i: i[0]):
            if e.tag == "attributes" and e.find("key") is not None:
                fifths = int(e.findtext("key/fifths"))
            if e.tag != "note" or e.find("pitch") is None:
                continue
            place = (e.findtext("pitch/step"), int(e.findtext("pitch/octave")))
            sign = e.findtext("accidental")
            tied = any(t.get("type") == "stop" for t in e.findall("tie"))
            if sign:
                alter = active[place] = ALTER[sign]
            elif tied and place not in now and place in last:
                alter = last[place]
            else:
                alter = active.get(place, key_alter(place[0], fifths))
            now[place] = alter
            out.append((e, midi(place[0], alter, place[1])))
        last = now
    order = {id(e): value for e, value in out}
    return [order[id(n)] for n in result.iter("note") if n.find("pitch") is not None]


# ---------------------------------------------------------------- Intervalle


@pytest.mark.parametrize("fifths", range(-7, 8))
def test_every_key_and_distance(fifths):
    for semitones in range(-24, 25):
        interval = choose_interval(semitones, fifths)
        new = fifths + interval.fifths
        assert abs(new) <= (6 if semitones % 12 else 7)
        for step in STEPS:
            for extra in (-1, 0, 1):
                alter = key_alter(step, fifths) + extra
                s, a, o = transpose_pitch(step, alter, 4, interval)
                assert midi(s, a, o) == midi(step, alter, 4) + semitones
                assert abs(a) <= 2
                if extra == 0:  # leitereigen bleibt leitereigen
                    assert a == key_alter(s, new)
                s, a, o = transpose_pitch(step, alter, 4, interval, simplify=True)
                assert midi(s, a, o) == midi(step, alter, 4) + semitones
                assert abs(a) <= 1


@pytest.mark.parametrize("notes, key, semitones, expected, new_key", [
    ("C4 E4 G4 B4", 0, 2, "D4 F#4 A4 C#5", 2),
    ("C4 E4 G4 B4", 0, 1, "Db4 F4 Ab4 C5", -5),
    ("C4 E4 G4 B4", 0, -1, "B3 D#4 F#4 A#4", 5),
    ("C4 E4 G4 B4", 0, 6, "F#4 A#4 C#5 E#5", 6),
    ("C4 E4 G4 B4", 0, -6, "Gb3 Bb3 Db4 F4", -6),
    ("B4 D#5", 5, 1, "C5 E5", 0),
    ("G4 F#4 Bb4", -2, 2, "A4 G#4 C5", 0),  # Leitton in Moll bleibt Leitton
    ("G4 F#4", -2, 1, "G#4 F##4", 5),
    ("B4 C5", 0, 12, "B5 C6", 0),
])
def test_known_examples(notes, key, semitones, expected, new_key):
    result = convert(notes, key, semitones)
    assert spelled(result) == expected
    assert fifths_of(result) == [new_key]


def test_simplify_double_accidentals():
    assert spelled(convert("G4 F#4", -2, 1, simplify=True)) == "G#4 G4"


def test_missing_key_counts_as_c_major():
    assert fifths_of(convert("C4", None, 2)) == [2]


def test_key_change_is_transposed_separately():
    xml = make_xml("C4 | D4 F#4").replace(
        '<measure number="2">',
        '<measure number="2"><attributes><key><fifths>2</fifths></key></attributes>')
    root = score.parse(xml)
    result = score.make_part(root, score.list_voices(root)[0], 1)
    assert fifths_of(result) == [-5, -3]
    assert spelled(result) == "Db4 Eb4 G4"


# ---------------------------------------------------------- Versetzungszeichen


def test_accidental_lasts_until_barline():
    assert signs(convert("F#4 F#4 F4 | F4 F#4")) == ["sharp", None, "natural", None, "sharp"]


def test_courtesy_accidentals():
    assert signs(convert("F#4 F5 | F4")) == ["sharp", "(natural)", "(natural)"]
    assert signs(convert("F#4 F5 | F4", courtesy=False)) == ["sharp", None, None]


def test_tied_note_over_barline():
    assert signs(convert("F#4~ | ~F#4 F#4")) == ["sharp", None, "sharp"]


# ------------------------------------------------- echte Erkennungsergebnisse


@pytest.mark.parametrize("name", ["trio", "klavier"])
def test_recognized_scores(name):
    root = score.parse((HERE / f"{name}.musicxml").read_bytes())
    for voice in score.list_voices(root):
        original = sounding(score.make_part(root, voice))
        assert original
        for semitones in range(-12, 13):
            result = score.make_part(root, voice, semitones)
            assert sounding(result) == [p + semitones for p in original]
            assert as_read_by_musician(result) == sounding(result)


def test_voice_list_and_polyphony():
    trio = score.parse((HERE / "trio.musicxml").read_bytes())
    assert [v.label for v in score.list_voices(trio)] == [
        "Stimme 1 (Violinschlüssel)", "Stimme 2 (Altschlüssel)", "Stimme 3 (Bassschlüssel)"]
    piano = score.parse((HERE / "klavier.musicxml").read_bytes())
    voices = {(v.staff, v.line): v for v in score.list_voices(piano)}
    assert len(voices) == 6
    upper = score.make_part(piano, voices[1, "upper"])
    lower = score.make_part(piano, voices[1, "lower"])
    bass = score.make_part(piano, voices[2, "lower"])
    assert spelled(upper) == "G4 A4 Bb4 C5 D5 C5 Bb4 A4 G4 F#4 G4"
    assert spelled(lower) == "D4 D4 G4 F4 E4 D4 D4 D4"
    assert spelled(bass) == "G2 F#3 Bb2 C3 D3 D2 G2"
    assert bass.find(".//chord") is None


def test_gaps_in_second_voice_are_filled():
    xml = make_xml("C5 D5 E5").replace("</measure>", (
        "<backup><duration>3</duration></backup><note><pitch><step>A</step><octave>4</octave>"
        "</pitch><duration>1</duration><voice>2</voice></note></measure>"))
    root = score.parse(xml)
    lower = next(v for v in score.list_voices(root) if v.line == "lower")
    assert spelled(score.make_part(root, lower)) == "A4 D5 E5"


def test_rendering():
    root = score.parse((HERE / "trio.musicxml").read_bytes())
    xml = score.to_xml(score.make_part(root, score.list_voices(root)[1], 3, "A & B"))
    with ThreadPoolExecutor(1) as pool:  # wie in Streamlit: nicht im Hauptthread
        pages = pool.submit(render.render_svg, xml).result()
    assert "A &amp; B</text>" in pages[0]
    assert pages[0].startswith("<svg")
    assert render.svg_to_pdf(pages).startswith(b"%PDF")


@pytest.mark.parametrize("bad", ["kein xml", "<html/>"])
def test_invalid_xml(bad):
    with pytest.raises(ValueError):
        score.parse(bad)


# ---------------------------------------------------------------- Korrigieren


def edited(notes, index, change, direction, fifths=0):
    root = score.parse(make_xml(notes, fifths))
    edit.assign_ids(root)
    assert change(root, f"note-{index}", direction)
    return score.make_part(root, score.list_voices(root)[0], courtesy=False)


def test_move_position_uses_key_signature():
    result = edited("E4 G4", 1, edit.move_position, 1, fifths=1)
    assert spelled(result) == "F#4 G4"
    assert signs(result) == [None, None]


def test_move_position_respects_earlier_accidental():
    result = edited("F#4 E4 | E4", 2, edit.move_position, 1)
    assert spelled(result) == "F#4 F#4 E4"
    assert signs(result) == ["sharp", None, None]
    assert spelled(edited("F#4 E4 | E4", 3, edit.move_position, 1)) == "F#4 E4 F4"


def test_move_position_over_octave():
    assert spelled(edited("B4", 1, edit.move_position, 1)) == "C5"
    assert spelled(edited("C4", 1, edit.move_position, -1)) == "B3"


def test_change_accidental_keeps_later_notes():
    result = edited("F4 F4", 1, edit.change_accidental, 1)
    assert spelled(result) == "F#4 F4"
    assert signs(result) == ["sharp", "natural"]


def test_accidental_limit():
    root = score.parse(make_xml("F##4"))
    edit.assign_ids(root)
    assert not edit.change_accidental(root, "note-1", 1)


def test_tied_notes_move_together():
    for index in (1, 2):
        assert spelled(edited("G4~ | ~G4 G4", index, edit.move_position, 1)) == "A4 A4 G4"


def test_edit_in_transposed_piano_part():
    root = score.parse((HERE / "klavier.musicxml").read_bytes())
    edit.assign_ids(root)
    voice = score.list_voices(root)[1]
    before = score.make_part(root, voice, 2)
    notes = edit.list_notes(before)
    assert [n.name for n in notes][:4] == ["A4", "H4", "C5", "D5"]
    others = [sounding(score.make_part(root, v)) for v in score.list_voices(root) if v.staff == 2]
    assert edit.move_position(root, notes[1].id, 1)
    after = score.make_part(root, voice, 2)
    assert [n.name for n in edit.list_notes(after)][:4] == ["A4", "C5", "C5", "D5"]
    assert as_read_by_musician(after) == sounding(after)
    assert others == [
        sounding(score.make_part(root, v)) for v in score.list_voices(root) if v.staff == 2]
    svg = render.render_svg(score.to_xml(after))[0]
    assert render.highlight(svg, notes[1].id) != svg


def test_german_names():
    names = [edit.german_name(s, a, 4) for s, a in
             [("B", 0), ("B", -1), ("E", -1), ("A", -1), ("F", 1), ("D", -1), ("F", 2)]]
    assert names == ["H4", "B4", "Es4", "As4", "Fis4", "Des4", "Fisis4"]


# ----------------------------------------------------------------- Wiedergabe


def sine(pitch, seconds=3.1):
    t = np.arange(int(seconds * audio.RATE)) / audio.RATE
    wave = np.sin(2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * t).astype(np.float32)
    return np.stack([wave, wave], axis=1)


def loudest_pitch(sound, start, stop):
    part = sound[int(start * audio.RATE):int(stop * audio.RATE), 0]
    spectrum = np.abs(np.fft.rfft(part * np.hanning(len(part)), audio.RATE * 4))
    return round(69 + 12 * np.log2(spectrum.argmax() / 4 / 440))


def test_tones_merge_ties_and_follow_transposition():
    result = convert("A4 C5~ | ~C5 C5", semitones=2)
    assert [(t.start, t.length, t.pitch) for t in audio.tones(result)] == [
        (0, 1, 71), (1, 2, 74), (3, 1, 74)]
    assert [(t.start, t.pitch) for t in audio.tones(result, first_measure=2)] == [
        (0, 74), (1, 74)]


def test_two_voices_sound_together():
    root = score.parse((HERE / "klavier.musicxml").read_bytes())
    events = audio.tones(score.make_part(root, score.list_voices(root)[0]))
    assert [t.pitch for t in events if t.start == 0] == [67, 62]
    assert max(t.start + t.length for t in events) == 16


def test_mix_plays_right_pitch_at_right_time():
    events = audio.tones(convert("A4 C5"))
    sound = audio.mix(events, {p: sine(p) for p in (69, 72)}, 60, True)
    assert loudest_pitch(sound, 0.1, 0.9) == 69
    assert loudest_pitch(sound, 1.2, 1.9) == 72
    assert np.abs(sound).max() < 1


def test_long_tone_is_held_without_gaps():
    sound = audio.mix([audio.Tone(0, 12, 69)], {69: sine(69)}, 60, True)
    level = [np.abs(sound[i:i + 4410]).max() for i in range(0, 12 * audio.RATE - 4410, 4410)]
    assert min(level) > 0.3 * max(level)


def test_mp3_uses_sounding_pitch(monkeypatch):
    asked = []
    monkeypatch.setattr(audio, "load_samples", lambda instrument, pitches: (
        asked.append(pitches), {p: sine(p) for p in pitches})[1])
    alto = audio.INSTRUMENTS["Altsaxophon (Es)"]
    assert len(audio.make_mp3(convert("A4"), alto, 100)) > 1000
    audio.make_mp3(convert("A4"), alto, 100, shift=alto.sounds_at)
    assert asked == [{69}, {60}]


def test_offline_gives_readable_error(monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise audio.requests.ConnectionError

    monkeypatch.setattr(audio, "CACHE", tmp_path)
    monkeypatch.setattr(audio.requests, "get", fail)
    with pytest.raises(audio.AudioError, match="Internet"):
        audio.make_mp3(convert("A4"), audio.INSTRUMENTS["Klavier"], 100)


def test_missing_sounds_are_derived_from_nearest(monkeypatch):
    monkeypatch.setattr(audio, "_sound_file", lambda sound: {})
    monkeypatch.setattr(audio, "_decode", lambda notes, p: sine(p) if p <= 60 else None)
    samples = audio.load_samples(audio.INSTRUMENTS["Tuba"], {60, 67})
    assert loudest_pitch(samples[60], 0.1, 1) == 60
    assert loudest_pitch(samples[67], 0.1, 1) == 67


# ----------------------------------------------------------- mehrere Dateien


def test_new_files_are_sorted_naturally_and_order_is_kept():
    names = {"a": "Seite 10.jpg", "b": "Seite 2.jpg", "c": "seite 1.jpg", "d": "2.jpg"}
    assert order.update_order([], names) == ["d", "c", "b", "a"]
    assert order.update_order(["a", "weg", "c"], names) == ["a", "c", "d", "b"]


def test_move_files():
    assert order.move(["a", "b", "c"], "c", -1) == ["a", "c", "b"]
    assert order.move(["a", "b", "c"], "a", -1) == ["a", "b", "c"]


# ------------------------------------------------- Seiten zusammensetzen

def bar(length=4, extra="", pitch="G"):
    """Ein Takt mit `length` Vierteln."""
    return extra + "".join(
        f"<note><pitch><step>{pitch}</step><octave>4</octave></pitch><duration>1</duration>"
        "<voice>1</voice><type>quarter</type><staff>1</staff></note>" for _ in range(length))


def page(*parts, systems=(), text=None, time="4"):
    """parts: Liste aus (Klaviersystem?, [[Takte je System], …])."""
    xml = "<score-partwise>"
    for number, (grand, rows) in enumerate(parts, 1):
        xml += f'<part id="P{number}">'
        for r, row in enumerate(rows):
            for m, content in enumerate(row):
                head = '<print new-system="yes"/>' if r and not m else ""
                if not r and not m:
                    head = (f"<attributes><divisions>1</divisions><time><beats>{time}</beats>"
                            "<beat-type>4</beat-type></time>"
                            + ("<staves>2</staves>" if grand else "")
                            + "<clef><sign>G</sign><line>2</line></clef></attributes>")
                xml += f"<measure>{head}{content}</measure>"
        xml += "</part>"
    return assemble.PageData(ET.fromstring(xml + "</score-partwise>"), list(systems), text)


def lengths(result):
    return [[timeline(m)[1] for m in p.findall("measure")] for p in result.root.findall("part")]


def words(text, x, y, step=100):
    """Textzeile, deren Wörter im Abstand `step` stehen."""
    found = [[w, x + i * step - 20, y, x + i * step + 20, y + 30]
             for i, w in enumerate(text.split())]
    return {"text": text, "box": [found[0][1], y, found[-1][3], y + 30], "words": found}


def test_pages_with_different_staves_get_equal_measures():
    piano_only = page((True, [[bar(), bar()]]))
    choir = page((False, [[bar()]]), (False, [[bar()]]), (True, [[bar()]]))
    result = assemble.assemble([piano_only, choir])
    assert lengths(result) == [[4, 4, 4]] * 3
    assert result.warnings == []
    upper = result.root.find("part")
    assert [m.find("note/pitch") is not None for m in upper] == [False, False, True]


def test_short_and_long_measures_are_reported():
    result = assemble.assemble([page((False, [[bar(), bar(3), bar(5), bar()]]))])
    assert lengths(result) == [[4, 4, 5, 4]]
    short, long = result.warnings
    assert "Takt 2" in short and "zu kurz" in short
    assert "Takt 3" in long and "zu lang" in long


def test_pickup_measure_is_not_filled():
    result = assemble.assemble([page((False, [[bar(1), bar(), bar()]]))])
    assert lengths(result) == [[1, 4, 4]]
    assert [m.get("number") for m in result.root.iter("measure")] == ["0", "1", "2"]
    assert result.warnings == []


def test_measure_split_by_line_break_is_joined():
    result = assemble.assemble([page((False, [[bar(), bar(3)], [bar(1), bar()]]))])
    assert lengths(result) == [[4, 4, 4]]
    assert result.warnings == []


def test_unequal_number_of_measures_is_filled_and_reported():
    result = assemble.assemble([page((False, [[bar(), bar()]]), (False, [[bar()]]))])
    assert lengths(result) == [[4, 4], [4, 4]]
    assert "unterschiedlich viele Takte" in result.warnings[0]


def test_printed_measure_number_reveals_missing_measure():
    line = {"part": 0, "grand": False, "box": [100, 300, 900, 340], "heads": []}
    lower = {**line, "box": [100, 600, 900, 640]}
    number = {"text": "4", "box": [95, 575, 110, 595], "words": []}
    data = page((False, [[bar(), bar()], [bar()]]), systems=[[line], [lower]], text=[number])
    assert any("Takt 4, gezählt ist 3" in w for w in assemble.assemble([data]).warnings)


def test_sheets_that_both_count_from_one_are_fine():
    line = {"part": 0, "grand": False, "box": [100, 300, 900, 340], "heads": []}
    lower = {**line, "box": [100, 600, 900, 640]}
    number = {"text": "3", "box": [95, 575, 110, 595], "words": []}
    sheets = [page((False, [[bar(), bar()], [bar()]]), systems=[[line], [lower]], text=[number])
              for _ in range(2)]
    assert assemble.assemble(sheets).warnings == []


def test_title_tempo_and_lyrics_from_page():
    line = {"part": 0, "grand": False, "box": [100, 300, 900, 340],
            "heads": [[200 + 100 * i, 320] for i in range(4)]}
    text = [
        {"text": "15 Schöner Tag", "box": [100, 50, 500, 110], "words": []},
        {"text": "Musik: A. Beispiel", "box": [600, 100, 900, 130], "words": []},
        {"text": "Allegro (= 126)", "box": [100, 200, 300, 230], "words": []},
        words("1. Schö - ner Tag heu-te", 100, 400, 100),
        {"text": "2. Grü-ße ihn", "box": [80, 440, 520, 470], "words": [
            ["2.", 80, 440, 110, 470], ["Grü-ße", 180, 440, 320, 470],
            ["ihn", 480, 440, 520, 470]]},
    ]
    data = page((False, [[bar()]]), systems=[[line]], text=text)
    for i, note in enumerate(data.root.iter("note")):
        comment = ET.Comment(f" imgpos: {190 + 100 * i}, 320 ")
        note.append(comment)
    result = assemble.assemble([data])
    assert (result.title, result.tempo) == ("Schöner Tag", 126)
    assert score.find_tempo(result.root) == 126
    assert result.root.findtext("identification/creator") == "Musik: A. Beispiel"
    verse = [(n.findtext("lyric[@number='2']/syllabic"), n.findtext("lyric[@number='2']/text"))
             for n in result.root.iter("note")]
    assert verse == [("begin", "2. Grü"), ("end", "ße"), (None, None), ("single", "ihn")]
    assert len(result.positions) == 4


def test_syllables_keep_order_and_skip_notes():
    assert lyrics.align([100, 210], [95, 150, 205, 300], 60) == [0, 2]
    # Zwei Silben nah an derselben Note bekommen zwei verschiedene Noten
    assert lyrics.align([100, 110], [100, 160], 80) == [0, 1]
    assert lyrics.align([100, 500], [100], 60) == [0, None]


def test_lyrics_survive_voice_extraction_and_engraving():
    root = score.parse((HERE / "klavier.musicxml").read_text())
    voices = score.list_voices(root)
    first = next(n for n in root.iter("note") if n.find("pitch") is not None)
    lyric = ET.SubElement(first, "lyric", number="1")
    ET.SubElement(lyric, "syllabic").text = "single"
    ET.SubElement(lyric, "text").text = "Prüfsilbe"
    for voice in [v for v in voices if v.staff == 1]:
        xml = score.to_xml(score.make_part(root, voice, 2))
        assert xml.count("Prüfsilbe") == 1
        assert "Prüfsilbe" in render.render_svg(xml)[0]


# ------------------------------------------------------- Wiederholungen

def order_of(root):
    return [i + 1 for i, _ in repeats.play_order(root.find("part"))]


def test_repeat_can_be_set_played_and_removed():
    root = score.parse(make_xml("C4|D4|E4|F4"))
    repeats.add_repeat(root, 2, 3, 3)
    assert repeats.find_repeats(root.find("part")) == [(2, 3, 3)]
    assert order_of(root) == [1, 2, 3, 2, 3, 2, 3, 4]
    extracted = score.make_part(root, score.list_voices(root)[0], 2)
    assert order_of(extracted) == [1, 2, 3, 2, 3, 2, 3, 4]
    assert [t.start for t in audio.tones(extracted)] == list(range(8))
    assert len(audio.tones(extracted, 3)) == 6
    repeats.remove_repeats(root)
    assert order_of(root) == [1, 2, 3, 4]


def test_endings_are_played_in_turn():
    def ending(number, kind, location, repeat=""):
        return (f'<barline location="{location}"><ending number="{number}" type="{kind}"/>'
                f"{repeat}</barline>")

    back = '<repeat direction="backward"/>'
    root = score.parse(make_xml("C4|D4|E4|F4"))
    measures = root.findall("part/measure")
    for index, number, repeat in ((1, "1, 2", back), (2, "3", "")):
        measures[index].insert(0, ET.fromstring(ending(number, "start", "left")))
        measures[index].append(ET.fromstring(ending(number, "stop", "right", repeat)))
    assert order_of(root) == [1, 2, 1, 2, 1, 3, 4]


def test_two_repeats_after_each_other():
    root = score.parse(make_xml("C4|D4|E4"))
    repeats.add_repeat(root, 1, 1)
    repeats.add_repeat(root, 2, 3)
    assert order_of(root) == [1, 1, 2, 3, 2, 3]


# ----------------------------------------------------------- Doppelseiten

def sheet(width, height, spans):
    image = Image.new("L", (width, height), 235)
    draw = ImageDraw.Draw(image)
    for left, right in spans:
        for y in range(100, height - 100, 150):
            for line in range(5):
                draw.line((left, y + 12 * line, right, y + 12 * line), fill=20, width=2)
    return image.convert("RGB")


def test_open_book_is_split_at_the_gutter():
    book = sheet(1600, 1200, [(80, 740), (860, 1520)])
    assert 740 < omr.find_gutter(book) < 860
    left, right = omr.split_spread(book)
    assert left.width + right.width == 1600


def test_single_pages_are_not_split():
    assert omr.find_gutter(sheet(1600, 1200, [(80, 1520)])) is None
    assert omr.find_gutter(sheet(1000, 1400, [(80, 920)])) is None


def test_tempo_mark_is_drawn_without_music_font():
    xml = make_xml("C4 D4").replace(
        "</attributes>",
        '</attributes><direction><direction-type><words>Allegro</words></direction-type>'
        "<direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>126</per-minute>"
        '</metronome></direction-type><sound tempo="126"/></direction>')
    svg = render.render_svg(xml)[0]
    mark = svg[svg.index('class="tempo"'):][:1500].split("</g>")[0]
    assert "Allegro" in mark and "126" in mark and "Leipzig" not in mark and "<ellipse" in mark



def test_models_go_to_a_writable_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(omr.os, "access", lambda *_: True)
    assert "PYTHONPATH" not in omr._environment(tmp_path / "a") or not (tmp_path / "a").exists()
    monkeypatch.setattr(omr.os, "access", lambda *_: False)
    folder = Path(omr._environment(tmp_path / "b")["PYTHONPATH"].split(omr.os.pathsep)[0])
    assert (folder / "homr" / "main.py").exists()
    assert (folder / "rapidocr" / "__init__.py").exists()


@pytest.mark.parametrize("fifths, written", [(-3, 0), (-1, 2), (0, 3), (1, 4), (2, 5)])
def test_alto_sax_is_written_a_major_sixth_higher(fifths, written):
    alto = audio.INSTRUMENTS["Altsaxophon (Es)"]
    part = convert("C4 E4 G4", fifths, -alto.sounds_at).find("part")
    assert int(part.findtext("measure/attributes/key/fifths")) == written
    notes = [(p.findtext("step"), int(float(p.findtext("alter") or 0)), p.findtext("octave"))
             for p in part.iter("pitch")]
    assert notes == [("A", 0, "4"), ("C", 1, "5"), ("E", 0, "5")]


@pytest.mark.parametrize("name, first, clef", [
    ("Fagott", ("C", "4"), ("F", "4")), ("Horn (F)", ("G", "4"), ("G", "2"))])
def test_bassoon_and_horn_get_their_notation(name, first, clef):
    instrument = audio.INSTRUMENTS[name]
    for number in (0, -1):  # höchste und tiefste Zeile: Violin- und Bassschlüssel
        root = score.parse((HERE / "klavier.musicxml").read_text())
        part = score.make_part(root, score.list_voices(root)[number],
                               -instrument.sounds_at, clef=instrument.clef)
        found = [(c.findtext("sign"), c.findtext("line")) for c in part.iter("clef")]
        assert found == [clef]
        assert render.render_svg(score.to_xml(part))
    pitch = convert("C4", 0, -instrument.sounds_at, clef=instrument.clef).find(".//pitch")
    assert (pitch.findtext("step"), pitch.findtext("octave")) == first


def two_parts(second_attributes="", first_length=4):
    """Zwei Takte je Stimme: oben c'' (Takt 1 evtl. zu kurz), unten c'."""
    def part(name, octave, length, extra):
        def measure(number, duration, attributes=""):
            return (f'<measure number="{number}">{attributes}'
                    '<direction><direction-type><metronome><beat-unit>quarter</beat-unit>'
                    '<per-minute>90</per-minute></metronome></direction-type></direction>'
                    f'<note><pitch><step>C</step><octave>{octave}</octave></pitch>'
                    f'<duration>{duration}</duration><voice>1</voice></note></measure>')
        attributes = ('<attributes><divisions>1</divisions><key><fifths>0</fifths></key>'
                      f'{extra}</attributes>')
        return f'<part id="{name}">{measure(1, length, attributes)}{measure(2, 4)}</part>'
    return score.parse(
        '<score-partwise><part-list><score-part id="P1"><part-name/></score-part>'
        '<score-part id="P2"><part-name/></score-part></part-list>'
        + part("P1", 5, first_length, "") + part("P2", 4, 4, second_attributes)
        + "</score-partwise>")


def test_full_score_keeps_all_voices_and_transposes_them():
    root = two_parts()
    before = score.to_xml(root)
    full = score.make_full(root, 2, "Titel")
    assert score.to_xml(root) == before
    assert full.findtext("work/work-title") == "Titel"
    assert [p.findtext("measure/attributes/key/fifths") for p in full.findall("part")] == ["2", "2"]
    assert [p.findtext(".//pitch/step") for p in full.findall("part")] == ["D", "D"]
    # Tempo nur über der obersten Zeile
    assert [len(list(p.iter("metronome"))) for p in full.findall("part")] == [2, 0]
    assert render.render_svg(score.to_xml(full), 2)


def test_full_score_of_piano_keeps_both_staves():
    root = score.parse((HERE / "klavier.musicxml").read_text())
    full = score.make_full(root, 0)
    pitches = lambda r: [n.findtext("pitch/step") for n in r.iter("note")]
    assert pitches(full) == pitches(root)
    lines = [v for v in score.list_voices(root) if v.line == "all"]
    single = {(t.start, t.pitch) for v in lines for t in audio.tones(score.make_part(root, v))}
    assert {(t.start, t.pitch) for t in audio.tones(full)} == single


def test_all_voices_sound_together_even_if_a_measure_is_too_short():
    found = {(t.start, t.pitch) for t in audio.tones(two_parts(first_length=3))}
    assert found == {(0, 72), (0, 60), (4, 72), (4, 60)}


def test_transposing_instruments_and_unison_in_full_score():
    # Zweite Stimme notiert c', klingt durch <transpose> eine Oktave höher: Einklang
    extra = "<transpose><chromatic>0</chromatic><octave-change>1</octave-change></transpose>"
    found = [(t.start, t.pitch) for t in audio.tones(two_parts(extra))]
    assert found == [(0, 72), (4, 72)]


def test_repeats_apply_to_all_voices():
    root = two_parts()
    repeats.add_repeat(root, 1, 1, 2)
    assert len(audio.tones(root)) == 6
