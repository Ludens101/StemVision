"""Run with: .venv\\Scripts\\python.exe -m unittest discover tests"""
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pretty_midi
import soundfile as sf
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pipeline
import server

SR = 44100


def clicks(times, seconds):
    y = np.zeros(int(SR * seconds), dtype=np.float32)
    burst = np.random.default_rng(0).normal(0, 0.4, 1500) * np.exp(-np.arange(1500) / 250)
    for t in times:
        i = int(t * SR)
        y[i:i + 1500] += burst[: max(0, len(y) - i)]
    return y


class Lrc(unittest.TestCase):
    def test_rounding_carries_into_minutes(self):
        self.assertEqual(pipeline.format_lrc([{"start": 59.999, "text": "a\nb"}]), "[01:00.00] a b")


class Beats(unittest.TestCase):
    def test_beats_follow_a_tempo_change(self):
        true = list(np.arange(0.5, 15, 0.5)) + list(np.arange(15, 30, 0.46))
        _, beats = pipeline.track_beats(clicks(true, 31), SR, 256)
        late = [t for t in true if t > 20]
        errors = [min(abs(t - b) for b in beats) for t in late[:-2]]
        self.assertLess(float(np.median(errors)), 0.03)

    def test_song_without_drums_uses_other_stems(self):
        with tempfile.TemporaryDirectory() as d:
            sf.write(f"{d}/drums.wav", np.zeros(SR * 12), SR)
            sf.write(f"{d}/guitar.wav", clicks(np.arange(0.5, 12, 0.5), 12), SR)
            hits, bpm, _, beats = pipeline.analyze_clean_drums(Path(d, "drums.wav"))
        self.assertEqual(sum(map(len, hits.values())), 0)
        self.assertAlmostEqual(bpm, 120, delta=2)
        self.assertGreater(len(beats), 15)


class Midi(unittest.TestCase):
    """The file must keep every note at its real time, and put bar lines where the song has them."""

    beats = [0.3 + 0.5 * i for i in range(20)] + [10.3 + 0.55 * i for i in range(20)]  # slows down halfway

    def song(self, **more):
        notes = [{"midi": 40 + i % 5, "start": t, "end": t + 0.3, "velocity": 90} for i, t in enumerate(self.beats)]
        return {"stems": ["bass"], "notes": {"bass": notes}, "duration": 22, "bpm": 120, "beats": self.beats, "key": "A# major", **more}

    def read(self, mid):
        buf = io.BytesIO()
        mid.save(file=buf)
        return pretty_midi.PrettyMIDI(io.BytesIO(buf.getvalue()))

    def test_notes_keep_their_time(self):
        for downbeat in (None, self.beats[1], self.beats[3], self.beats[30]):
            starts = [n.start for n in self.read(pipeline.build_midi(self.song(), "bass", 4, downbeat)).instruments[0].notes]
            np.testing.assert_allclose(sorted(starts), self.beats, atol=0.002)

    def test_bars_follow_the_song(self):
        bars = self.read(pipeline.build_midi(self.song(), "bass", 4, self.beats[2])).get_downbeats()
        for i in range(2, len(self.beats), 4):
            self.assertLess(np.abs(bars - self.beats[i]).min(), 0.003)
        waltz = self.read(pipeline.build_midi(self.song(), "bass", 3, self.beats[0])).get_downbeats()
        self.assertLess(np.abs(waltz - self.beats[33]).min(), 0.003)

    def test_song_without_beats_uses_its_bpm(self):
        mid = self.read(pipeline.build_midi(self.song(beats=[], bpm=90.0, first_beat=0.0), "bass"))
        self.assertAlmostEqual(mid.get_tempo_changes()[1][0], 90, places=1)
        self.assertEqual(mid.key_signature_changes[0].key_number, 10)  # B flat major

    def test_repeated_note_is_not_cut(self):
        notes = [{"midi": 40, "start": 1.0, "end": 2.0}, {"midi": 40, "start": 1.5, "end": 2.5}]
        got = self.read(pipeline.build_midi(self.song(notes={"bass": notes}), "bass")).instruments[0].notes
        self.assertEqual([(round(n.start, 1), round(n.end, 1)) for n in got], [(1.0, 1.5), (1.5, 2.5)])


class Chords(unittest.TestCase):
    """A made-up song at 100 BPM whose chords are known."""

    song = [("E5", 4), ("G5", 1), ("E5", 1), ("D5", 2), ("C", 4), ("B7", 4), ("Am", 4), ("Dsus4", 2), ("D", 2), ("Em7", 4)]
    shapes = {"5": (0, 7, 12), "": (0, 7, 12, 16), "m": (0, 7, 12, 15), "7": (0, 7, 10, 16), "m7": (0, 7, 10, 15), "sus4": (0, 7, 12, 17)}

    def make(self, folder, overtones=1.0):
        beats, notes, truth, t = [round(0.5 + 0.6 * i, 3) for i in range(28)], {"guitar": [], "bass": []}, [], 0.5
        size = int(18 * 22050)
        audio = {"guitar": np.zeros(size), "bass": np.zeros(size)}
        for name, length in self.song:
            root = pipeline.NOTE_NAMES.index(name[0])
            end = t + 0.6 * length
            truth.append((name, t, end))
            played = [("guitar", 48 + root + i) for i in self.shapes[name[1:]]] + [("bass", 36 + root)]
            for stem, midi in played:
                notes[stem].append({"midi": midi, "start": t, "end": end, "velocity": 90})
                x = np.arange(int((end - t) * 22050)) / 22050
                wave = sum(np.sin(2 * np.pi * 440 * 2 ** ((midi - 69) / 12) * k * x) / k ** overtones for k in range(1, 9))
                audio[stem][int(t * 22050):][:len(x)] += wave * np.exp(-x)
            t = end
        for stem, y in audio.items():
            sf.write(f"{folder}/{stem}.wav", y / 40, 22050)
        return beats, notes, truth

    def test_known_chords_are_found_on_the_beat(self):
        for overtones in (1.0, 0.4):  # the second sounds like a distorted guitar
            with tempfile.TemporaryDirectory() as d:
                beats, notes, truth = self.make(d, overtones)
                got = pipeline.analyze_chords(Path(d), ["guitar", "bass"], notes, beats, 100.0, 0.5, 18.0)
            found = [c for c in got if c["chord"] != "N.C."]
            self.assertEqual([c["chord"] for c in found], [name for name, _, _ in truth])
            for c, (_, start, _) in list(zip(found, truth))[1:]:
                self.assertAlmostEqual(c["start"], start, places=2)
            self.assertEqual((got[0]["start"], got[-1]["end"]), (0, 18))
            self.assertTrue(all(a["end"] == b["start"] for a, b in zip(got, got[1:])))

    def test_silence_and_missing_beats(self):
        with tempfile.TemporaryDirectory() as d:
            for stem in ("guitar", "bass"):
                sf.write(f"{d}/{stem}.wav", np.zeros(22050 * 5), 22050)
            got = pipeline.analyze_chords(Path(d), ["guitar", "bass"], {}, [], 120.0, 0.0, 5.0)
            self.assertEqual(got, [{"chord": "N.C.", "start": 0, "end": 5}])
            self.assertEqual(pipeline.analyze_chords(Path(d), ["drums"], {}, [], 120.0, 0.0, 5.0), [])


class Projects(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        patch = mock.patch.object(server, "PROJECTS_DIR", self.dir)
        patch.start()
        self.addCleanup(patch.stop)
        for name, day in (("aaaa", "2026-01-01"), ("bbbb", "2026-01-02")):
            (self.dir / name).mkdir()
            data = {"id": name, "filename": "Пісня: 1.mp3", "created_at": day, "lyrics": []}
            (self.dir / name / "analysis.json").write_text(json.dumps(data), encoding="utf-8")

    def ids(self):
        return [p["id"] for p in server.api_list_projects()["projects"]]

    def test_editing_lyrics_keeps_order_and_data(self):
        line = {"start": 1, "end": 2, "text": "hi", "words": [{"start": 1, "end": 2, "word": "hi"}]}
        server.api_update_lyrics("aaaa", server.LyricsUpdate(lyrics=[line]))
        self.assertEqual(self.ids(), ["bbbb", "aaaa"])
        saved = json.loads((self.dir / "aaaa" / "analysis.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["lyrics"], [line])
        self.assertEqual(saved["created_at"], "2026-01-01")

    def test_delete_removes_only_that_project(self):
        server.api_delete_project("aaaa")
        self.assertEqual([p.name for p in self.dir.iterdir()], ["bbbb"])

    def test_running_project_cannot_be_deleted(self):
        with mock.patch.dict(server.JOBS, {"x": {"project_id": "aaaa", "status": "running"}}), self.assertRaises(HTTPException) as e:
            server.api_delete_project("aaaa")
        self.assertEqual(e.exception.status_code, 409)
        self.assertTrue((self.dir / "aaaa").exists())

    def test_failed_retranscription_keeps_the_song(self):
        before = (self.dir / "aaaa" / "analysis.json").read_text(encoding="utf-8")
        done = threading.Event()
        with mock.patch.dict(server.JOBS, clear=True):
            def work(progress):
                raise RuntimeError("boom")
            server._start_job("job1", "aaaa", "retranscribe", "x", "en", "", work)
            server.JOB_QUEUE.submit(done.set)
            self.assertTrue(done.wait(5))
            self.assertEqual(server.JOBS["job1"]["status"], "error")
        self.assertEqual((self.dir / "aaaa" / "analysis.json").read_text(encoding="utf-8"), before)

    def test_new_results_keep_edited_lyrics(self):
        line = {"start": 1, "end": 2, "text": "mine", "words": []}
        meta = self.dir / "aaaa" / "analysis.json"
        data = json.loads(meta.read_text(encoding="utf-8"))
        meta.write_text(json.dumps({**data, "stems": ["bass"], "notes": {"bass": []}, "lyrics": [line]}), encoding="utf-8")
        note = {"midi": 30, "start": 0.5, "end": 1.0, "velocity": 90}
        saved = server._update_project(self.dir / "aaaa", lambda _: {"notes": {"bass": [note]}, "bpm": 100})
        self.assertEqual((saved["lyrics"], saved["midi_files"]), ([line], ["bass"]))
        self.assertTrue((self.dir / "aaaa" / "midi" / "bass.mid").exists())

    def melodic_song(self):
        meta = self.dir / "aaaa" / "analysis.json"
        data = json.loads(meta.read_text(encoding="utf-8"))
        old = [{"midi": 30, "note": "F#1", "start": 0.5, "end": 1.0, "velocity": 90}]
        data |= {"stems": ["guitar", "bass", "drums"], "notes": {"guitar": old, "bass": old}, "bpm": 100, "duration": 9}
        meta.write_text(json.dumps(data), encoding="utf-8")
        return meta, old

    def test_edited_notes_are_saved_for_one_part(self):
        meta, old = self.melodic_song()
        late = server.Note(midi=42, start=2, end=2.5, edited=True, string=3)
        answer = server.api_update_notes("aaaa", "bass", server.NotesUpdate(notes=[late, server.Note(midi=30, start=0.5, end=1)]))
        saved = json.loads(meta.read_text(encoding="utf-8"))
        self.assertEqual(saved["notes"]["guitar"], old)
        self.assertEqual(saved["notes"]["bass"], old + [
            {"midi": 42, "note": "F#2", "start": 2.0, "end": 2.5, "velocity": 90, "edited": True, "string": 3}])
        self.assertEqual(answer, {"midi_files": ["bass", "guitar"], "edited_parts": ["bass"]})
        midi = pretty_midi.PrettyMIDI(str(self.dir / "aaaa" / "midi" / "bass.mid"))
        self.assertEqual([n.pitch for n in midi.instruments[0].notes], [30, 42])

    def test_bad_note_edits_change_nothing(self):
        meta, _ = self.melodic_song()
        before = meta.read_text(encoding="utf-8")
        with self.assertRaises(ValueError):
            server.Note(midi=42, start=2, end=2)
        for part, job, code in (("drums", {}, 404), ("piano", {}, 404), ("bass", {"x": {"project_id": "aaaa", "status": "running"}}, 409)):
            with mock.patch.dict(server.JOBS, job), self.assertRaises(HTTPException) as e:
                server.api_update_notes("aaaa", part, server.NotesUpdate(notes=[]))
            self.assertEqual(e.exception.status_code, code)
        self.assertEqual(meta.read_text(encoding="utf-8"), before)

    def test_transcribing_again_keeps_edited_parts_unless_told_not_to(self):
        meta, _ = self.melodic_song()
        (self.dir / "aaaa" / "stems").mkdir()
        for stem in ("guitar", "bass", "drums"):
            (self.dir / "aaaa" / "stems" / f"{stem}.wav").touch()
        mine = server.Note(midi=42, start=2, end=2.5, edited=True)
        server.api_update_notes("aaaa", "bass", server.NotesUpdate(notes=[mine]))
        new = [{"midi": 50, "start": 3.0, "end": 4.0, "velocity": 90}]
        fresh = {"notes": {"guitar": new, "bass": new}, "drums": {}, "bpm": 90, "first_beat": 0, "beats": [], "chords": []}
        chord = {"chord": "F#m7", "start": 0, "end": 4}
        server.api_update_chords("aaaa", server.ChordsUpdate(chords=[chord]))
        for keep, bass, edited in ((True, 42, ["bass"]), (False, 50, [])):
            done = threading.Event()
            with mock.patch.dict(server.JOBS, clear=True), mock.patch.object(server, "retranscribe_project", return_value=fresh):
                server.api_retranscribe("aaaa", "en", keep)
                server.JOB_QUEUE.submit(done.set)
                self.assertTrue(done.wait(5))
            saved = json.loads(meta.read_text(encoding="utf-8"))
            self.assertEqual([saved["notes"][p][0]["midi"] for p in ("guitar", "bass")], [50, bass])
            self.assertEqual((saved["edited_parts"], saved["bpm"]), (edited, 90))
            self.assertEqual((saved["chords"], saved["chords_edited"]), ([chord], True) if keep else ([], False))

    def test_chord_names_are_checked(self):
        for name in ("C", "A#m7b5", "N.C.", "Gsus4"):
            server.Chord(chord=name, start=0, end=1)
        for name in ("H", "Cfoo", "", "<b>"):
            with self.assertRaises(ValueError):
                server.Chord(chord=name, start=0, end=1)

    def test_renaming_a_song(self):
        server.api_rename("aaaa", server.SongName(title=" Vol. 2: Live ", artist="AC/DC"))
        song = next(p for p in server.api_list_projects()["projects"] if p["id"] == "aaaa")
        self.assertEqual((song["title"], song["artist"], song["filename"]), ("Vol. 2: Live", "AC/DC", "Пісня: 1.mp3"))
        self.assertEqual(server._download_name("aaaa", "bass.wav"), "AC_DC - Vol. 2_ Live - bass.wav")
        server.api_rename("aaaa", server.SongName(title="", artist="AC/DC"))
        self.assertEqual(server._download_name("aaaa", "bass.wav"), "Пісня_ 1 - bass.wav")

    def test_sections_are_saved_in_order(self):
        rows = [server.Section(start=20, name="Chorus"), server.Section(start=0, name="Intro")]
        server.api_update_sections("aaaa", server.SectionsUpdate(sections=rows))
        saved = json.loads((self.dir / "aaaa" / "analysis.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["sections"], [{"start": 0.0, "name": "Intro"}, {"start": 20.0, "name": "Chorus"}])
        with self.assertRaises(HTTPException):
            server.api_update_sections("nope", server.SectionsUpdate(sections=[]))

    def test_download_name_is_safe(self):
        self.assertEqual(server._download_name("aaaa", "bass.wav"), "Пісня_ 1 - bass.wav")


if __name__ == "__main__":
    unittest.main()
