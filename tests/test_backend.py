"""Run with: .venv\\Scripts\\python.exe -m unittest discover tests"""
import asyncio
import hashlib
import io
import json
import re
import sys
import tempfile
import threading
import unittest
import urllib.error
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import pretty_midi
import soundfile as sf
import torch
from fastapi import HTTPException, UploadFile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import backing
import lyrics
import pipeline
import roformer
import sections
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

    def test_transposing(self):
        mid = self.read(pipeline.build_midi(self.song(key="F# minor"), "bass", 4, None, -3))
        self.assertEqual([n.pitch for n in mid.instruments[0].notes[:5]], [37, 38, 39, 40, 41])
        self.assertEqual(mid.key_signature_changes[0].key_number, 12 + 3)  # D sharp minor
        drums = self.read(pipeline.build_midi(self.song(drums={"kick": [1.0]}), "drums", 4, None, 5))
        self.assertEqual([n.pitch for n in drums.instruments[0].notes], [36])

    def test_song_without_beats_uses_its_bpm(self):
        mid = self.read(pipeline.build_midi(self.song(beats=[], bpm=90.0, first_beat=0.0), "bass"))
        self.assertAlmostEqual(mid.get_tempo_changes()[1][0], 90, places=1)
        self.assertEqual(mid.key_signature_changes[0].key_number, 10)  # B flat major

    def test_repeated_note_is_not_cut(self):
        notes = [{"midi": 40, "start": 1.0, "end": 2.0}, {"midi": 40, "start": 1.5, "end": 2.5}]
        got = self.read(pipeline.build_midi(self.song(notes={"bass": notes}), "bass")).instruments[0].notes
        self.assertEqual([(round(n.start, 1), round(n.end, 1)) for n in got], [(1.0, 1.5), (1.5, 2.5)])


class Roformer(unittest.TestCase):
    def test_pieces_are_put_together_without_seams(self):
        class Halves(torch.nn.Module):
            def forward(self, x):
                return torch.stack([x * 0.25, x * 0.75])

        t = torch.arange(50000) / 1000
        mix = torch.stack([torch.sin(t), torch.cos(t * 3)])
        for length in (50000, 700, 20000):
            heard = []
            out = roformer.separate(Halves(), mix[:, :length], "cpu", heard.append, chunk=8000)
            self.assertEqual(tuple(out.shape), (2, 2, length))
            torch.testing.assert_close(out[0], mix[:, :length] * 0.25, atol=1e-5, rtol=0)
            torch.testing.assert_close(out.sum(0), mix[:, :length], atol=1e-5, rtol=0)
            self.assertEqual((heard[-1], heard == sorted(heard)), (1.0, True))

    def test_the_network_keeps_the_shape(self):
        model = roformer.BSRoformer(dim=16, depth=1).eval()
        with torch.inference_mode():
            self.assertEqual(tuple(model(torch.randn(2, 9000)).shape), (6, 2, 9000))

    def fetch(self, folder, content, status=206, cut=None):
        """Downloads from a pretend server. Returns the byte the client asked to start from."""
        asked = []

        def reply(request, timeout):
            start = int(request.headers["Range"][6:-1])
            asked.append(start)
            body = io.BytesIO(content[start if status == 206 else 0:cut])
            body.status = status
            return body

        with mock.patch.object(roformer.urllib.request, "urlopen", reply):
            try:
                roformer.download(Path(folder))
            finally:
                self.asked = asked

    def test_download_is_checked_and_goes_on_after_a_break(self):
        good = bytes(range(256)) * 9000
        known = {"SIZE": len(good), "SHA256": hashlib.sha256(good).hexdigest()}
        with tempfile.TemporaryDirectory() as d, mock.patch.multiple(roformer, **known):
            path = roformer.weights_path(Path(d))
            with self.assertRaises(OSError):
                self.fetch(d, good, cut=1_500_000)
            self.assertFalse(path.exists())
            self.fetch(d, good)
            self.assertEqual((self.asked, path.read_bytes() == good), ([1_500_000], True))
            self.fetch(d, good)
            self.assertEqual(self.asked, [])  # nothing to do any more
            path.unlink()
            with self.assertRaises(OSError):
                self.fetch(d, good[:-1] + b"x")
            self.assertEqual(list(path.parent.iterdir()), [])  # a wrong file is not kept

    def test_a_failed_download_tells_what_to_do(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(pipeline, "MODELS_CACHE", Path(d)), \
                mock.patch.object(roformer.urllib.request, "urlopen", side_effect=urllib.error.URLError("offline")):
            sf.write(f"{d}/x.wav", np.zeros((SR, 2)), SR)
            with self.assertRaisesRegex(RuntimeError, "choose the fast option"):
                pipeline.separate_stems(Path(d, "x.wav"), Path(d, "stems"), "bs_roformer")


class Sections(unittest.TestCase):
    FORM = [("intro", 4), ("verse", 8), ("chorus", 8), ("verse", 8), ("chorus", 8), ("instrumental", 8), ("chorus", 8)]

    def make(self, folder, first=0.0):
        """120 BPM, 4 beats a bar: verses quiet, choruses loud, bright and with the same words."""
        rate, rng, bar = 8000, np.random.default_rng(1), 2.0
        size = int((sum(n for _, n in self.FORM) * bar + first) * rate)
        audio = {p: rng.normal(0, 0.001, size) for p in ("drums", "guitar", "bass", "vocals")}
        lyrics, at, unique = [], 0, 0
        for kind, length in self.FORM:
            drums, guitar, sung = {"intro": (0, 0.3, 0), "verse": (0.3, 0.2, 0.5), "chorus": (0.6, 0.6, 0.6), "instrumental": (0.6, 0.6, 0)}[kind]
            a, z = int((at * bar + first) * rate), int(((at + length) * bar + first) * rate)
            x = np.arange(z - a) / rate
            audio["drums"][a:z] += rng.normal(0, 0.4, z - a) * drums * np.exp(-(x % 0.5) * (5 if drums > 0.5 else 30))
            audio["guitar"][a:z] += np.tanh(np.sin(2 * np.pi * 220 * x) * (5 if guitar > 0.5 else 1)) * guitar
            audio["bass"][a:z] += np.sin(2 * np.pi * 70 * x) * 0.4
            audio["vocals"][a:z] += np.sin(2 * np.pi * 330 * x) * sung
            for i in range(length * 4 if sung else 0):
                unique += 1
                t = at * bar + first + i * 0.5
                lyrics.append({"word": f"again{i}" if kind == "chorus" else f"new{unique}", "start": t, "end": t + 0.4})
            at += length
        (Path(folder) / "stems").mkdir()
        for p, y in audio.items():
            sf.write(f"{folder}/stems/{p}.flac", np.clip(y, -1, 1), rate)
        return {"duration": size / rate, "bpm": 120.0, "beats": [first + 0.5 * i for i in range(at * 4 + 1)], "stems": list(audio),
                "notes": {}, "drums": {}, "lyrics": [{"words": lyrics}]}

    def test_a_known_song_form_is_found(self):
        for first in (0.0, 0.7):
            with tempfile.TemporaryDirectory() as d:
                got = sections.find_sections(Path(d), self.make(d, first), 4, first)
            self.assertEqual([s["kind"] for s in got], [k for k, _ in self.FORM])
            bars = np.cumsum([0] + [n for _, n in self.FORM[:-1]])
            want = [0.0] + [b * 2.0 + first for b in bars[1:]]
            np.testing.assert_allclose([s["start"] for s in got], want, atol=0.01)

    def test_songs_without_much_to_go_on(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "stems").mkdir()
            data = {"duration": 60.0, "bpm": 120.0, "beats": [], "stems": ["bass"], "notes": {}, "lyrics": []}
            self.assertEqual(sections.find_sections(Path(d), data), [])  # no audio saved
            sf.write(f"{d}/stems/bass.flac", np.zeros(60 * 8000), 8000)
            self.assertLessEqual({s["kind"] for s in sections.find_sections(Path(d), data)}, {"intro", "part", "outro"})
            self.assertEqual(sections.find_sections(Path(d), {**data, "duration": 5.0}), [])


class DrumKit(unittest.TestCase):
    """Two made-up kits. The kicks have overtones where toms sound, and the second snare often falls on a kick."""

    def play(self, kit, song):
        x, rng = np.arange(int(SR * 1.2)) / SR, np.random.default_rng(5)

        def noise(low, high):
            spectrum, f = np.fft.rfft(rng.normal(0, 1, len(x))), np.fft.rfftfreq(len(x), 1 / SR)
            return np.fft.irfft(spectrum * ((f > low) & (f < high)), len(x))

        def drop(pitch, extra, fast):
            return np.sin(2 * np.pi * np.cumsum(pitch + extra * np.exp(-x * fast)) / SR)

        kick, snare, tom, wires = kit
        sounds = {
            "kick": drop(kick, 120, 40) * np.exp(-x * 11) + 0.45 * np.sin(2 * np.pi * kick * 2.2 * x) * np.exp(-x * 14) + 0.4 * noise(1000, 9000) * np.exp(-x * 250),
            "snare": 0.6 * np.sin(2 * np.pi * snare * x) * np.exp(-x * 24) + wires * noise(700, 11000) * np.exp(-x * 18),
            "toms": drop(tom, tom * 0.3, 25) * np.exp(-x * 8) + 0.1 * noise(800, 6000) * np.exp(-x * 150),
        }
        y = rng.normal(0, 0.0005, int(SR * (max(max(times) for times in song.values() if times) + 1.5)))
        for piece, times in song.items():
            for t in times:
                a = int(t * SR)
                y[a:a + len(x)] += 0.7 * rng.uniform(0.8, 1) * sounds[piece] / np.abs(sounds[piece]).max()
        with tempfile.TemporaryDirectory() as d:
            sf.write(f"{d}/drums.wav", y / np.abs(y).max() * 0.8, SR, subtype="PCM_16")
            return pipeline.analyze_clean_drums(Path(d, "drums.wav"))[0]

    def test_kick_snare_and_toms(self):
        bars = [0.5 + 2 * b for b in range(12)]
        for kit, together in (((55, 190, 130, 0.8), False), ((62, 175, 115, 0.6), True)):
            fills = [b for i, b in enumerate(bars) if i % 4 == 3]
            song = {
                "kick": sorted([b + k for b in bars for k in (0, 0.75)] + ([b + 0.5 for b in bars] if together else [])),
                "snare": [b + 0.5 for b in bars] + [b + 1.5 for b in bars if b not in fills],
                "toms": [b + t for b in fills for t in (1.25, 1.5, 1.75)],
            }
            got = self.play(kit, song)
            for piece, times in song.items():
                right = [t for t in times if any(abs(t - g) < 0.03 for g in got[piece])]
                self.assertGreaterEqual(len(right), 0.85 * len(times), f"{kit} {piece}")
                self.assertLessEqual(len(got[piece]) - len(right), 1, f"{kit} {piece}")

    def test_the_page_offers_the_update_for_older_songs(self):
        page = (Path(server.STATIC_DIR) / "studio" / "js" / "app.js").read_text(encoding="utf-8")
        self.assertIn(f"project.chord_version >= {pipeline.CHORD_VERSION};", page)

    def test_a_ringing_kick_is_not_a_tom(self):
        got = self.play((58, 180, 120, 0.7), {"kick": [0.5 + 0.5 * i for i in range(24)]})
        self.assertEqual((len(got["kick"]), got["snare"], got["toms"]), (24, [], []))


class Cymbals(unittest.TestCase):
    """Made-up cymbals: noise above 5 kHz that dies away at different speeds."""

    def drums(self, seconds, **hits):
        rng, y = np.random.default_rng(3), np.zeros(int(SR * seconds))
        for piece, times in hits.items():
            decay, loud, low = {"hihat": (45, 0.25, 5500), "ride": (1.6, 0.12, 5500), "crash": (1.8, 0.6, 3000), "snare": (22, 0.6, 200), "kick": (0, 0, 0)}[piece]
            for t in times:
                x = np.arange(int(SR * 2.5)) / SR
                if piece == "kick":
                    sound = np.sin(2 * np.pi * (55 + 60 * np.exp(-x * 40)) * x) * np.exp(-x * 18) + rng.normal(0, 0.3, len(x)) * np.exp(-x * 400)
                else:
                    spectrum = np.fft.rfft(rng.normal(0, 1, len(x)))
                    spectrum[: int(low * 2.5)] = 0
                    sound = np.fft.irfft(spectrum, len(x)) * np.exp(-x * decay) * loud
                    if piece == "snare":
                        sound += np.sin(2 * np.pi * 220 * x) * np.exp(-x * 25) * 0.6
                a = int(t * SR)
                y[a:a + len(x)] += sound[: len(y) - a]
        with tempfile.TemporaryDirectory() as d:
            sf.write(f"{d}/drums.wav", y / np.abs(y).max() * 0.8, SR, subtype="PCM_16")
            return pipeline.analyze_clean_drums(Path(d, "drums.wav"))[0]

    def same_times(self, got, want):
        self.assertEqual(len(got), len(want), f"{got} instead of {want}")
        for a, b in zip(got, want):
            self.assertAlmostEqual(a, b, delta=0.03)

    def test_crash_hihat_and_no_cymbal(self):
        kick, snare = [0.5 + i for i in range(12)], [1.0 + i for i in range(12)]
        plain = self.drums(13, kick=kick, snare=snare)
        self.assertEqual([plain[p] for p in ("hihat", "ride", "crash")], [[], [], []])  # only clicks of the drums
        hats = [0.5 + 0.25 * i for i in range(20)]
        got = self.drums(13, kick=kick, snare=snare, hihat=hats, crash=[6.5, 10.5])
        self.same_times(got["crash"], [6.5, 10.5])
        self.same_times(got["hihat"][:20], hats)
        self.assertLessEqual(len(got["hihat"]), 22)  # the clicks right after the last one may still pass

    def test_a_ringing_row_is_ride(self):
        ride = [1 + 0.5 * i for i in range(20)]
        got = self.drums(13, kick=[0.5], crash=[0.5], ride=ride, hihat=[])
        self.same_times(got["crash"], [0.5])
        self.assertGreaterEqual(len(got["ride"]), 17)
        self.assertLessEqual(len(got["hihat"]), 1)


def said(text, start=0.0, sure=0.9, each=0.4):
    """A segment as Whisper returns it, one word after another."""
    words = [mock.Mock(start=start + i * each, end=start + (i + 0.9) * each, word=w, probability=sure) for i, w in enumerate(re.findall(r" ?[^ ]+", text))]
    return mock.Mock(text=text, words=words)


class Lyrics(unittest.TestCase):
    def words(self, *segments):
        return lyrics.tidy(segments, 0.0)

    def voice(self, sung, seconds):
        y = np.zeros(seconds * lyrics.SR, np.float32)
        for a, b in sung:
            t = np.arange(int((b - a) * lyrics.SR)) / lyrics.SR
            y[int(a * lyrics.SR):int(a * lyrics.SR) + len(t)] = 0.3 * np.sin(2 * np.pi * 220 * t)
        return y

    def test_phrases_are_cut_at_rests_and_fit_whisper(self):
        parts, level = lyrics.sung_parts(self.voice([(5, 8), (9, 12), (20, 23), (30, 85)], 90))
        got = lyrics.phrases(parts, level)
        for (a, b), (x, y) in zip(got[:2], [(5, 12), (20, 23)]):
            self.assertAlmostEqual(a / 100, x, delta=0.1)
            self.assertAlmostEqual(b / 100, y, delta=0.1)
        self.assertTrue(all(b - a <= lyrics.LONGEST for a, b in got))
        self.assertEqual([b for _, b in got[2:-1]], [a for a, _ in got[3:]])  # nothing of the long one is lost
        self.assertEqual(lyrics.sung_parts(self.voice([], 9))[0], [])
        self.assertEqual(lyrics.sung_parts(np.zeros(0, np.float32))[0], [])

    def test_made_up_words_and_loops_go(self):
        self.assertEqual(self.words(said(" Дякую за перегляд!")), [])
        self.assertEqual(self.words(said(" Thank you.")), [])
        self.assertEqual(len(self.words(said(" хочу" + " ми хочу" * 60))), 9)  # four times, and the odd word at the end
        self.assertEqual(len(self.words(said(" go go go go"))), 4)
        self.assertEqual(self.words(said(" run and run and burn", each=0.03)), [])
        self.assertEqual([w["word"] for w in self.words(mock.Mock(text=" п'ять", words=[
            mock.Mock(start=1, end=1.2, word=" п", probability=1), mock.Mock(start=1.2, end=1.5, word="'ять", probability=1)]))], ["п'ять"])

    def test_the_best_supported_reading_wins(self):
        good, near, bad = (self.words(said(t, sure=s)) for t, s in ((" one two three four", 0.8), (" one two tree four", 0.8), (" something else altogether here", 0.85)))
        self.assertEqual(lyrics.best_reading([bad, good, near], (0, 160), [(0, 160)]), good)
        self.assertEqual(lyrics.best_reading([[], self.words(said(" xyz abc", sure=0.4)), []], (0, 160), [(0, 160)]), [])
        self.assertEqual(lyrics.best_reading([[], [], []], (0, 160), [(0, 160)]), [])

    def test_a_skipped_line_comes_from_another_reading(self):
        one = said(" we will stay here now")
        short, full = self.words(one), self.words(one, said(" we will stay here now", start=3.0, sure=0.75))
        got = lyrics.best_reading([self.words(said(" we will stay here now", sure=0.99)), short, full], (0, 500), [(0, 200)])
        self.assertEqual(len(got), 10)

    def test_whole_song(self):
        class Model:
            heard = []

            def detect_language(self, audio, **_):
                return "uk", 0.9, []

            def transcribe(self, audio, language, **_):
                self.heard.append((len(audio) / lyrics.SR, language))
                return iter([said(" перший рядок тут.", 0.3), said(" другий рядок там", 1.6)]), None

        steps = []
        lines, language = lyrics.recognize(Model(), self.voice([(10, 13), (40, 43)], 60), self.voice([(0, 60)], 60), None, steps.append)
        self.assertEqual((language, len(Model.heard), [ln["text"] for ln in lines]), ("uk", 6, ["перший рядок тут.", "другий рядок там"] * 2))
        self.assertTrue(all(3 <= sec < 4 and lang == "uk" for sec, lang in Model.heard))
        self.assertAlmostEqual(lines[2]["start"], 40, delta=0.1)
        self.assertEqual(steps, sorted(steps))
        self.assertEqual(lyrics.recognize(Model(), self.voice([], 9), None), ([], "unknown"))


    def test_automatic_model(self):
        cases = [  # graphics card, large-v3 downloaded, language asked, language heard -> model used
            (True, True, "auto", "uk", "large-v3"), (True, True, "uk", "en", "large-v3"), (True, True, "auto", "en", "large-v3-turbo"),
            (True, False, "uk", "uk", "large-v3-turbo"), (False, True, "uk", "uk", "small"),
        ]
        voice = self.voice([(1, 3)], 4)
        for card, there, asked, heard, want in cases:
            model = mock.Mock(**{"detect_language.return_value": (heard, 1, []), "transcribe.side_effect": lambda *a, **k: (iter([said(" ля ля ля")]), None)})
            with mock.patch.object(torch.cuda, "is_available", return_value=card), mock.patch.object(pipeline, "whisper_is_downloaded", return_value=there), \
                    mock.patch.object(lyrics, "load_voice_and_band", return_value=(voice, voice)), mock.patch.object(pipeline, "_whisper", return_value=model) as load:
                lines, language, used = pipeline.transcribe_lyrics(Path("x"), ["vocals"], "auto", asked)
            self.assertEqual((used, load.call_args.args[0], language, len(lines)), (want, want, heard if asked == "auto" else asked, 1))


class Starts(unittest.TestCase):
    def test_note_starts_move_onto_the_attack(self):
        sr, true = 22050, [0.5 + 0.37 * i for i in range(12)]
        t = np.arange(sr * 6) / sr
        y = sum(np.sin(2 * np.pi * 196 * (t - s)) * np.exp(-6 * (t - s)) * (t >= s) for s in true)
        off = [0.03 * (-1) ** i for i in range(12)]
        notes = [{"midi": 55, "start": round(s + d, 3), "end": round(s + 0.3, 3), "velocity": 90} for s, d in zip(true, off)]
        notes.append({"midi": 55, "start": 5.5, "end": 5.8, "velocity": 90})  # nothing is struck here
        got = pipeline.sharpen_starts(notes, y.astype(np.float32), sr)
        for n, s in zip(got, true):
            self.assertAlmostEqual(n["start"], s, delta=0.012)
            self.assertGreater(n["sharp"], 1)
            self.assertGreater(n["end"], n["start"])
        self.assertEqual(got[-1], notes[-1])
        self.assertEqual(pipeline.sharpen_starts([], y, sr), [])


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


class Backing(unittest.TestCase):
    """Guitar at 440 Hz with a hit every beat of a 120 BPM song, bass at 110 Hz."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        (self.dir / "stems").mkdir()
        t = np.arange(10 * SR) / SR
        self.hits = [0.5 + 0.5 * i for i in range(19)]
        decay = np.exp(-20 * ((t - 0.5) % 0.5)) * (t >= 0.5)
        for stem, y in (("guitar", 0.4 * np.sin(2 * np.pi * 440 * t) * decay), ("bass", 0.3 * np.sin(2 * np.pi * 110 * t))):
            sf.write(str(self.dir / "stems" / f"{stem}.wav"), np.stack([y, y], axis=1), SR, subtype="PCM_16")
        self.data = {"filename": "x.mp3", "duration": 10.0, "bpm": 120.0, "beats": self.hits, "stems": ["guitar", "bass"]}

    def make(self, name="a.wav", **kw):
        out = self.dir / name
        backing.make_backing_track(self.dir, self.data, out, **{"gains": {"guitar": 1.0}, **kw})
        y, sr = sf.read(str(out), always_2d=True)
        self.assertEqual(sr, SR)
        return y[:, 0]

    def loudest_pitch(self, y):
        return np.abs(np.fft.rfft(y)).argmax() * SR / len(y)

    def test_left_out_parts_are_silent_and_the_rest_is_exact(self):
        bass, _ = sf.read(str(self.dir / "stems" / "bass.wav"))
        np.testing.assert_allclose(self.make(gains={"bass": 0.5, "guitar": 0}), bass[:, 0] * 0.5, atol=1e-4)

    def test_speed_keeps_pitch_and_timing(self):
        for speed, semitones in ((0.4, 0), (0.75, 0), (1.25, 0), (1, -5), (1, 4), (0.75, 3)):
            y = self.make(speed=speed, transpose=semitones)
            self.assertEqual(len(y), round(10 * SR / speed))
            pitch = 440 * 2 ** (semitones / 12)
            self.assertAlmostEqual(self.loudest_pitch(y) / pitch, 1, delta=0.015)  # a quarter of a semitone
            for hit in self.hits[2:16:4]:  # loud right after each hit, quiet right before it
                at = int(hit / speed * SR)
                near = np.abs(y[at - 8820:at + 8820]).reshape(-1, 441).max(axis=1)  # 10 ms steps, 200 ms each way
                rise = (int(np.argmax(np.diff(np.log(near + 0.02)))) + 1 - 20) * 10
                self.assertLessEqual(abs(rise), 20, f"{speed} {hit}")

    def test_count_in_and_clicks(self):
        beats = pipeline.full_beats(self.data)
        lead, marks = backing.click_times(beats, 1, 4, 0.5, 10, 1, "count")
        self.assertAlmostEqual(lead, 2)
        self.assertEqual([(round(t, 3), a) for t, a in marks], [(0, True), (0.5, False), (1, False), (1.5, False)])
        lead, marks = backing.click_times(beats, 1, 4, 1.5, 3.5, 0.5, "all")  # from beat 3 of a bar, half speed
        self.assertAlmostEqual(lead, 4)
        self.assertEqual([round(t, 3) for t, _ in marks], [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertEqual([i for i, (_, a) in enumerate(marks) if a], [2, 6])
        self.assertEqual(backing.click_times(beats, 1, 4, 0, 10, 1, "none"), (0, []))
        y = self.make(gains={"bass": 0.0001}, clicks="count", downbeat=0.5, start=0.5, end=2.5)
        self.assertEqual(len(y), 4 * SR)
        self.assertGreater(np.abs(y[:200]).max(), 0.3)

    def test_mp3_of_a_stretch_never_clips(self):
        y = self.make("a.mp3", gains={"guitar": 2.0, "bass": 2.0}, start=2.0, end=6.0, clicks="all")
        self.assertLessEqual(np.abs(y).max(), 1.02)
        self.assertAlmostEqual(len(y) / SR, 6, delta=0.1)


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

    def test_lyrics_are_recognized_again(self):
        pdir = self.dir / "aaaa"
        with self.assertRaises(HTTPException) as e:
            server.api_recognize_lyrics("aaaa", "small", "auto")
        self.assertEqual(e.exception.status_code, 409)
        (pdir / "stems").mkdir()
        (pdir / "stems" / "vocals.wav").touch()
        meta = pdir / "analysis.json"
        old = [{"start": 1, "end": 2, "text": "old", "words": []}]
        meta.write_text(json.dumps({**json.loads(meta.read_text(encoding="utf-8")), "stems": ["vocals"], "lyrics": old, "warnings": ["lyrics_failed"], "bpm": 99}), encoding="utf-8")
        new = [{"start": 3.0, "end": 4.0, "text": "нове", "words": []}]
        for found, status, want in (([], "error", old), (new, "done", new)):
            with mock.patch.object(server, "transcribe_lyrics", return_value=(found, "uk", "large-v3")) as run:
                job = server.api_recognize_lyrics("aaaa", "medium", "uk")["job_id"]
                done = threading.Event()
                server.JOB_QUEUE.submit(done.set)
                self.assertTrue(done.wait(5))
            self.assertEqual((server.JOBS.pop(job)["status"], run.call_args.args[2:4]), (status, ("medium", "uk")))
            saved = json.loads(meta.read_text(encoding="utf-8"))
            self.assertEqual((saved["lyrics"], saved["bpm"]), (want, 99))
        self.assertEqual((saved["warnings"], saved["whisper_model"], saved["language"]), ([], "large-v3", "uk"))
        self.assertIn("нове", (pdir / "lyrics.lrc").read_text(encoding="utf-8"))
        with self.assertRaises(HTTPException):
            server.api_recognize_lyrics("aaaa", "../evil", "uk")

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

    def test_edited_drums(self):
        meta, old = self.melodic_song()
        answer = server.api_update_drums("aaaa", server.DrumsUpdate(drums={"kick": [2.0, 1.0], "hihat": [0.5]}))
        saved = json.loads(meta.read_text(encoding="utf-8"))
        self.assertEqual(saved["drums"], {"kick": [1.0, 2.0], "snare": [], "toms": [], "hihat": [0.5], "ride": [], "crash": []})
        self.assertEqual((saved["notes"]["bass"], answer["edited_parts"], "drums" in answer["midi_files"]), (old, ["drums"], True))
        for bad in ({"cowbell": [1]}, {"kick": [-1]}, {"kick": [float("nan")]}):
            with self.assertRaises(ValueError):
                server.DrumsUpdate(drums=bad)
        with mock.patch.dict(server.JOBS, {"x": {"project_id": "aaaa", "status": "running"}}), self.assertRaises(HTTPException):
            server.api_update_drums("aaaa", server.DrumsUpdate(drums={}))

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
        server.api_update_drums("aaaa", server.DrumsUpdate(drums={"kick": [1.5]}))
        new = [{"midi": 50, "start": 3.0, "end": 4.0, "velocity": 90}]
        fresh = {"notes": {"guitar": new, "bass": new}, "drums": {}, "bpm": 90, "first_beat": 0, "beats": [], "chords": []}
        chord = {"chord": "F#m7", "start": 0, "end": 4}
        server.api_update_chords("aaaa", server.ChordsUpdate(chords=[chord]))
        for keep, bass, edited in ((True, 42, ["bass", "drums"]), (False, 50, [])):
            done = threading.Event()
            with mock.patch.dict(server.JOBS, clear=True), mock.patch.object(server, "retranscribe_project", return_value=fresh):
                server.api_analyze_again(server.Again(songs=["aaaa"], lyrics=False, keep_edited=keep))
                server.JOB_QUEUE.submit(done.set)
                self.assertTrue(done.wait(5))
            saved = json.loads(meta.read_text(encoding="utf-8"))
            self.assertEqual([saved["notes"][p][0]["midi"] for p in ("guitar", "bass")], [50, bass])
            self.assertEqual((saved["edited_parts"], saved["bpm"]), (edited, 90))
            self.assertEqual(saved["drums"].get("kick"), [1.5] if keep else None)
            self.assertEqual((saved["chords"], saved["chords_edited"]), ([chord], True) if keep else ([], False))

    def again(self, songs, **how):
        """Runs the job to its end and returns it."""
        with mock.patch.dict(server.JOBS, clear=True):
            job = server.api_analyze_again(server.Again(songs=songs, **how))["job_id"]
            done = threading.Event()
            server.JOB_QUEUE.submit(done.set)
            self.assertTrue(done.wait(5))
            return server.JOBS[job]

    def test_analyzing_again_keeps_lyrics_corrected_by_hand(self):
        pdir = self.dir / "aaaa"
        (pdir / "stems").mkdir()
        (pdir / "stems" / "vocals.wav").touch()
        meta = pdir / "analysis.json"
        meta.write_text(json.dumps({**json.loads(meta.read_text(encoding="utf-8")), "stems": ["vocals"], "language": "uk", "notes": {}, "drums": {}}), encoding="utf-8")
        line = {"start": 1, "end": 2, "words": []}
        lyrics_now = lambda: json.loads(meta.read_text(encoding="utf-8"))["lyrics"]
        with mock.patch.object(server, "transcribe_lyrics", return_value=([{**line, "text": "new"}], "uk", "large-v3")) as run:
            self.assertEqual(self.again(["aaaa"], notes=False)["status"], "done")
            self.assertEqual((lyrics_now()[0]["text"], run.call_args.args[2:4]), ("new", ("auto", "uk")))
            server.api_update_lyrics("aaaa", server.LyricsUpdate(lyrics=[{**line, "text": "mine"}]))
            self.again(["aaaa"], notes=False)
            self.assertEqual((lyrics_now()[0]["text"], run.call_count), ("mine", 1))
            self.again(["aaaa"], notes=False, keep_edited=False)
            self.assertEqual(lyrics_now()[0]["text"], "new")
            self.assertIn("new", (pdir / "lyrics.lrc").read_text(encoding="utf-8"))
            run.return_value = ([], "uk", "large-v3")
            self.again(["aaaa"], notes=False)
            self.assertEqual(lyrics_now()[0]["text"], "new")  # nothing found: the old ones stay

    def test_analyzing_many_songs_goes_on_after_a_failure(self):
        done = []

        def one(pid, order, progress):
            progress(0.5, "x")
            done.append(pid)
            if pid == "aaaa":
                raise RuntimeError("boom")

        ids = [p["id"] for p in server.api_list_projects()["projects"]]
        self.assertGreater(len(ids), 1)
        with mock.patch.object(server, "_analyze_again", side_effect=one):
            job = self.again(ids + ids[:1])
            self.assertEqual((job["status"], sorted(done), job["songs"]), ("done", sorted(ids), ids))
            self.assertIn("Could not update", job["message"])
            self.assertEqual(self.again(["aaaa"])["status"], "error")
        for bad in ({"songs": ["nope"]}, {"songs": ["aaaa"], "notes": False, "lyrics": False}, {"songs": ["../x"]}):
            with self.assertRaises(HTTPException):
                server.api_analyze_again(server.Again(**bad))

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

    def folder_of(self, song):
        return next(p["folder"] for p in server.api_list_projects()["projects"] if p["id"] == song)

    def test_folders(self):
        meta = self.dir / "aaaa" / "analysis.json"
        before = meta.read_bytes()
        rock = server.api_create_folder(server.FolderName(name=" Рок "))
        live = server.api_create_folder(server.FolderName(name="Live"))
        server.api_move_to_folder("aaaa", server.SongFolder(folder=rock["id"]))
        self.assertEqual((self.folder_of("aaaa"), self.folder_of("bbbb")), (rock["id"], None))
        server.api_move_to_folder("aaaa", server.SongFolder(folder=live["id"]))
        server.api_move_to_folder("bbbb", server.SongFolder(folder=rock["id"]))
        server.api_rename_folder(rock["id"], server.FolderName(name="Rock"))
        self.assertEqual([f["name"] for f in server.api_list_projects()["folders"]], ["Rock", "Live"])
        server.api_delete_folder(live["id"])  # its song stays
        self.assertEqual((self.folder_of("aaaa"), self.folder_of("bbbb")), (None, rock["id"]))
        self.assertEqual(meta.read_bytes(), before)
        server.api_delete_project("bbbb")
        self.assertEqual(server._read_folders()["songs"], {})
        for bad in (lambda: server.api_move_to_folder("aaaa", server.SongFolder(folder=live["id"])),
                    lambda: server.api_move_to_folder("nope", server.SongFolder(folder=rock["id"])),
                    lambda: server.api_delete_folder("nope")):
            with self.assertRaises(HTTPException):
                bad()
        with self.assertRaises(ValueError):
            server.FolderName(name="  ")

    def test_songs_are_listed_even_if_the_folders_are_unreadable(self):
        (self.dir / "folders.json").write_text("{broken", encoding="utf-8")
        self.assertEqual(self.ids(), ["bbbb", "aaaa"])
        server.api_delete_project("aaaa")
        self.assertEqual(self.ids(), ["bbbb"])
        with self.assertRaises(ValueError):  # and that file is not overwritten
            server.api_create_folder(server.FolderName(name="Rock"))
        self.assertEqual((self.dir / "folders.json").read_text(encoding="utf-8"), "{broken")

    def full_song(self, pid="aaaa"):
        """A song with audio (one part still WAV), edits, a name and a folder."""
        folder = self.dir / pid / "stems"
        folder.mkdir()
        rng = np.random.default_rng(2)
        audio = {n: rng.integers(-9000, 9000, (SR, 2), dtype=np.int16) for n in ("bass", "drums")}
        sf.write(str(folder / "bass.wav"), audio["bass"], SR, subtype="PCM_16")
        sf.write(str(folder / "drums.flac"), audio["drums"], SR, subtype="PCM_16")
        note = {"midi": 40, "note": "E2", "start": 0.1, "end": 0.5, "velocity": 90, "edited": True, "string": 2}
        data = {
            "id": pid, "filename": "Пісня: 1.mp3", "created_at": "2026-01-01", "duration": 1.0, "bpm": 100.0, "key": "E minor",
            "beats": [], "stems": ["bass", "drums"], "notes": {"bass": [note]}, "drums": {"kick": [0.2]}, "edited_parts": ["bass"],
            "chords": [{"chord": "E5", "start": 0, "end": 1}], "sections": [{"start": 0, "name": "Вступ"}], "title": "Назва",
            "lyrics": [{"start": 0.1, "end": 0.6, "text": "ля ля", "words": []}], "midi_files": ["bass", "drums"],
        }
        (self.dir / pid / "analysis.json").write_text(json.dumps(data), encoding="utf-8")
        server._put_in_named_folder(pid, "Рок")
        return data, audio

    def back_up(self, ids=(), **settings):
        reply = server.api_backup(json.dumps(list(ids)), json.dumps(settings))

        async def collect():
            return b"".join([part async for part in reply.body_iterator])

        return asyncio.run(collect())

    def open_backup(self, content):
        return server.api_open_backup(UploadFile(io.BytesIO(content), filename="x.stemvision"))

    def test_backup_brings_back_everything(self):
        data, audio = self.full_song()
        file = self.back_up(["aaaa"], aaaa={"perBar": 3, "phase": 2, "shift": -2, "junk": 1})
        server.api_delete_project("aaaa")
        server.api_delete_folder(server._read_folders()["folders"][0]["id"])
        opened = self.open_backup(file)
        self.assertEqual([(s["id"], s["title"], s["exists"]) for s in opened["songs"]], [("aaaa", "Назва", False)])
        done = server.api_restore(opened["token"], server.RestoreChoice())
        self.assertEqual(done, {"songs": [{"id": "aaaa", "settings": {"perBar": 3, "phase": 2, "shift": -2}}], "skipped": 0, "failed": []})
        self.assertEqual(json.loads((self.dir / "aaaa" / "analysis.json").read_text(encoding="utf-8")), {**data, "copy": False})
        for part, y in audio.items():
            np.testing.assert_array_equal(sf.read(str(self.dir / "aaaa" / "stems" / f"{part}.flac"), dtype="int16")[0], y)
        self.assertTrue((self.dir / "aaaa" / "midi" / "bass.mid").exists())
        self.assertIn("ля ля", (self.dir / "aaaa" / "lyrics.lrc").read_text(encoding="utf-8"))
        self.assertEqual(server._read_folders()["folders"][0]["name"], "Рок")
        self.assertIsNotNone(self.folder_of("aaaa"))
        self.assertEqual(list(self.dir.glob(".restore*")), [])

    def test_restoring_never_changes_a_song_that_is_there(self):
        self.full_song()
        file = self.back_up(["aaaa"])
        server.api_rename("aaaa", server.SongName(title="Newer"))
        now = (self.dir / "aaaa" / "analysis.json").read_bytes()
        opened = self.open_backup(file)
        self.assertTrue(opened["songs"][0]["exists"])
        self.assertEqual(server.api_restore(opened["token"], server.RestoreChoice())["skipped"], 1)
        self.assertEqual(sorted(self.ids()), ["aaaa", "bbbb"])
        copy = server.api_restore(self.open_backup(file)["token"], server.RestoreChoice(copies=True))["songs"][0]["id"]
        songs = {p["id"]: p for p in server.api_list_projects()["projects"]}
        self.assertEqual((songs[copy]["title"], songs[copy]["copy"], songs["aaaa"]["copy"]), ("Назва", True, False))
        self.assertEqual((self.dir / "aaaa" / "analysis.json").read_bytes(), now)
        token = self.open_backup(file)["token"]
        server.api_cancel_restore(token)
        with self.assertRaises(HTTPException):
            server.api_restore(token, server.RestoreChoice())

    def test_bad_backups_add_nothing(self):
        self.full_song()
        file = self.back_up(["aaaa"])
        server.api_delete_project("aaaa")
        files = {i.filename: i for i in zipfile.ZipFile(io.BytesIO(file)).infolist()}

        def changed(**new):
            out = io.BytesIO()
            with zipfile.ZipFile(io.BytesIO(file)) as old, zipfile.ZipFile(out, "w") as z:
                for name in files:
                    z.writestr(name, new.get(name.rsplit("/")[-1].split(".")[0], old.read(name)))
                z.writestr("../evil.txt", "x")
            return out.getvalue()

        head = lambda **kw: json.dumps({"format": 1, "songs": [{"id": "aaaa"}], **kw})
        for bad in (b"not a zip", file[: len(file) // 2], changed(stemvision=head(songs=[{"id": "../x"}])), changed(stemvision=head(songs=[])),
                    changed(stemvision=head(format=2)), changed(analysis='{"stems": ["../../x"]}'), changed(analysis='{"bpm": NaN}')):
            with self.assertRaises(HTTPException) as caught:
                self.open_backup(bad)
            self.assertEqual(caught.exception.status_code, 400)
        at = file.index(b"fLaC") + 5000  # one damaged byte inside the audio
        broken = file[:at] + bytes([file[at] ^ 255]) + file[at + 1:]
        for content in (broken, changed(bass=b"no audio")):
            done = server.api_restore(self.open_backup(content)["token"], server.RestoreChoice())
            self.assertEqual((done["songs"], done["failed"]), ([], ["Назва"]))
        self.assertEqual(self.ids(), ["bbbb"])
        self.assertEqual(list(self.dir.glob(".restore*")), [])
        self.assertFalse((self.dir.parent / "evil.txt").exists())

    def test_sections_are_saved_in_order(self):
        rows = [server.Section(start=20, name="Chorus"), server.Section(start=0, name="Intro")]
        server.api_update_sections("aaaa", server.SectionsUpdate(sections=rows))
        saved = json.loads((self.dir / "aaaa" / "analysis.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["sections"], [{"start": 0.0, "name": "Intro"}, {"start": 20.0, "name": "Chorus"}])
        with self.assertRaises(HTTPException):
            server.api_update_sections("nope", server.SectionsUpdate(sections=[]))

    def stems_of(self, song, names=("bass", "drums")):
        folder = self.dir / song / "stems"
        folder.mkdir()
        rng = np.random.default_rng(1)
        audio = {n: rng.integers(-32768, 32768, (SR, 2), dtype=np.int16) for n in names}
        for n, y in audio.items():
            sf.write(str(folder / f"{n}.wav"), y, SR, subtype="PCM_16")
            (folder / f"{n}.mp3").write_bytes(b"x" * 1000)
        return folder, audio

    def shrink(self):
        done = threading.Event()
        with mock.patch.dict(server.JOBS, clear=True):
            job = server.api_shrink("en")["job_id"]
            server.JOB_QUEUE.submit(done.set)
            self.assertTrue(done.wait(20))
            return dict(server.JOBS[job])

    def test_shrinking_keeps_every_sample(self):
        folder, audio = self.stems_of("aaaa")
        self.assertGreater(server.api_list_projects()["projects"][1]["can_free"], 0)
        self.assertEqual(self.shrink()["status"], "done")
        self.assertEqual(sorted(f.name for f in folder.iterdir()), ["bass.flac", "drums.flac"])
        for name, y in audio.items():
            np.testing.assert_array_equal(sf.read(str(folder / f"{name}.flac"), dtype="int16")[0], y)
            wav = server.api_export_wav("aaaa", name).body
            np.testing.assert_array_equal(sf.read(io.BytesIO(wav), dtype="int16")[0], y)
        self.assertEqual(server.api_stream_stem("aaaa", "bass").media_type, "audio/flac")
        self.assertEqual(server.api_list_projects()["projects"][1]["can_free"], 0)
        self.assertEqual(self.shrink()["message"], "Freed 0 MB.")

    def test_originals_stay_when_a_copy_is_not_identical(self):
        folder, audio = self.stems_of("aaaa")
        before = {f.name: f.read_bytes() for f in folder.iterdir()}
        read = sf.read

        def damaged(path, *args, **kw):
            y, sr = read(path, *args, **kw)
            if str(path).endswith("bass.flac.part"):
                y[500] += 1
            return y, sr

        with mock.patch.object(pipeline.sf, "read", damaged):
            job = self.shrink()
        self.assertEqual(job["status"], "done")
        self.assertIn("1 files could not be shrunk", job["message"])
        after = {f.name: f.read_bytes() for f in folder.iterdir()}
        self.assertEqual(sorted(after), ["bass.mp3", "bass.wav", "drums.flac"])
        self.assertEqual((after["bass.wav"], after["bass.mp3"]), (before["bass.wav"], before["bass.mp3"]))

    def test_download_name_is_safe(self):
        self.assertEqual(server._download_name("aaaa", "bass.wav"), "Пісня_ 1 - bass.wav")


if __name__ == "__main__":
    unittest.main()
