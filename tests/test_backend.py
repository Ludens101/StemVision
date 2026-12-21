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
        saved = server._update_project(self.dir / "aaaa", {"notes": {"bass": [note]}, "bpm": 100})
        self.assertEqual((saved["lyrics"], saved["midi_files"]), ([line], ["bass"]))
        self.assertTrue((self.dir / "aaaa" / "midi" / "bass.mid").exists())

    def test_download_name_is_safe(self):
        self.assertEqual(server._download_name("aaaa", "bass.wav"), "Пісня_ 1 - bass.wav")


if __name__ == "__main__":
    unittest.main()
