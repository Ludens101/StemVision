/* Music logic without any drawing: beat grid, spelling, note clean-up, fingering, rhythm. */
import { BEAT, TRIPLET } from './rhythm.js';

export const PARTS = {
  vocals: { clef: 'treble', shift: 0 },
  guitar: { clef: 'treble', shift: 12, fretted: true }, // guitar and bass are written an octave above their sound
  bass: { clef: 'bass', shift: 12, fretted: true },
  drums: { clef: 'drums', shift: 0 },
  piano: { clef: 'grand', shift: 0 },
  other: { clef: 'treble', shift: 0 },
};
export const DRUMS = ['crash', 'ride', 'hihat', 'toms', 'snare', 'kick'];
export const CYMBALS = ['crash', 'ride', 'hihat'];

export const TUNINGS = {
  guitar: {
    std: { label: 'E standard', open: [64, 59, 55, 50, 45, 40], names: ['e', 'B', 'G', 'D', 'A', 'E'] },
    eb: { label: 'E♭ standard', open: [63, 58, 54, 49, 44, 39], names: ['e♭', 'B♭', 'G♭', 'D♭', 'A♭', 'E♭'] },
    dropd: { label: 'Drop D', open: [64, 59, 55, 50, 45, 38], names: ['e', 'B', 'G', 'D', 'A', 'D'] },
    dstd: { label: 'D standard', open: [62, 57, 53, 48, 43, 38], names: ['d', 'A', 'F', 'C', 'G', 'D'] },
    dropc: { label: 'Drop C', open: [62, 57, 53, 48, 43, 36], names: ['d', 'A', 'F', 'C', 'G', 'C'] },
    dropb: { label: 'Drop B', open: [61, 56, 52, 47, 42, 35], names: ['c♯', 'G♯', 'E', 'B', 'F♯', 'B'] },
  },
  bass: {
    std4: { label: '4-string E', open: [43, 38, 33, 28], names: ['G', 'D', 'A', 'E'] },
    dropd4: { label: '4-string drop D', open: [43, 38, 33, 26], names: ['G', 'D', 'A', 'D'] },
    dropc4: { label: '4-string drop C', open: [41, 36, 31, 24], names: ['F', 'C', 'G', 'C'] },
    std5: { label: '5-string B', open: [43, 38, 33, 28, 23], names: ['G', 'D', 'A', 'E', 'B'] },
  },
};
const AUTO_ORDER = { guitar: ['std', 'dropd', 'dropc', 'dropb'], bass: ['std4', 'dropd4', 'dropc4', 'std5'] };

/** Highest tuning that reaches (nearly) all of the notes. */
export function detectTuning(part, notes) {
  const order = AUTO_ORDER[part];
  return order.find((id) => {
    const low = Math.min(...TUNINGS[part][id].open);
    return notes.filter((n) => n.midi < low).length <= notes.length * 0.015;
  }) || order.at(-1);
}

const median = (a) => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1]; };
const near = (times, t, tol) => {
  let lo = 0, hi = times.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (times[m] < t - tol) lo = m + 1; else hi = m; }
  return lo < times.length && times[lo] <= t + tol;
};

/** Beats and bars of a real performance. Beat 0 is the first beat of bar 1. */
export class Grid {
  constructor(project, { perBar = 4, phase = null } = {}) {
    const bpm = project.bpm > 40 ? project.bpm : 120, dur = project.duration;
    let b = project.beats?.length > 8 ? [...project.beats] : null;
    this.approximate = !b;
    if (!b) { b = []; for (let t = project.first_beat || 0; t < dur; t += 60 / bpm) b.push(t); }
    if (b.length < 2) b = [0, 60 / bpm];
    const gaps = b.slice(1).map((t, i) => t - b[i]);
    const head = median(gaps.slice(0, 8)), tail = median(gaps.slice(-8));
    while (b[0] > 0.02) b.unshift(b[0] - head);
    while (b.at(-1) < dur) b.push(b.at(-1) + tail);
    this.perBar = perBar;
    this.phase = (phase ?? this.#guessPhase(project, b)) % perBar;
    if (this.phase) for (let i = this.phase; i < perBar; i++) b.unshift(b[0] - head);
    while ((b.length - 1) % perBar) b.push(b.at(-1) + tail);
    this.beats = b;
    this.bars = (b.length - 1) / perBar;
  }

  /** Which beat is "one": the bass moves to a new, long note there; kick on 1 and 3, snare on 2 and 4. */
  #guessPhase(project, b) {
    const { kick = [], snare = [] } = project.drums || {};
    const bass = project.notes?.bass || [], beat = median(b.slice(1).map((t, i) => t - b[i]));
    const moves = bass.filter((n, i) => i && n.midi !== bass[i - 1].midi && n.end - n.start > beat * 0.6).map((n) => n.start);
    const score = new Array(this.perBar).fill(0);
    b.forEach((t, i) => {
      const k = near(kick, t, 0.07), s = near(snare, t, 0.07), m = near(moves, t, 0.1);
      for (let p = 0; p < this.perBar; p++) {
        const place = (((i - p) % this.perBar) + this.perBar) % this.perBar;
        if (place === 0) score[p] += k - s + m * 2;
        else if (place % 2) score[p] += s * 1 - k * 0.3;
        else score[p] += k * 0.4 - s * 1;
      }
    });
    return score.indexOf(Math.max(...score));
  }

  beatAt(t) {
    const b = this.beats;
    let lo = 0, hi = b.length - 2;
    while (lo < hi) { const m = (lo + hi + 1) >> 1; if (b[m] <= t) lo = m; else hi = m - 1; }
    return lo + (t - b[lo]) / (b[lo + 1] - b[lo]);
  }
  timeAt(beat) {
    const b = this.beats, i = Math.max(0, Math.min(b.length - 2, Math.floor(beat)));
    return b[i] + (beat - i) * (b[i + 1] - b[i]);
  }
  barAt(t) { return Math.max(0, Math.min(this.bars - 1, Math.floor(this.beatAt(t) / this.perBar))); }
  barTime(bar) { return this.timeAt(bar * this.perBar); }
}

// ---------------------------------------------------------------- spelling

const PC = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
const LETTERS = 'CDEFGAB';
const mod = (a, n) => ((a % n) + n) % n;
const SIGNS = { '-2': '𝄫', '-1': '♭', 0: '', 1: '♯', 2: '𝄪' };

/** Spells notes and chords the way the key does, so F minor shows A♭ and not G♯. */
export class Key {
  constructor(name) {
    const m = /^([A-G])(#?) (major|minor)$/.exec(name || '');
    this.known = !!m;
    this.minor = m?.[3] === 'minor';
    const pc = m ? PC[m[1]] + (m[2] ? 1 : 0) : 0;
    // Position on the line of fifths (F -1, C 0, G 1, ...); the signature is the relative major's
    this.fifths = [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6].find((k) => mod((k + (this.minor ? 3 : 0)) * 7, 12) === mod(pc, 12));
    this.table = [];
    const from = this.fifths - (this.minor ? 3 : 5);
    for (let i = from; i < from + 12; i++) {
      this.table[mod(i * 7, 12)] = { step: mod(i * 4, 7), alter: Math.floor((i + 1) / 7) };
    }
    this.name = m ? `${this.pitchClass(pc)} ${m[3]}` : '';
    this.signature = new Array(7).fill(0);
    for (let i = 0; i < Math.abs(this.fifths); i++) {
      this.signature[this.fifths > 0 ? mod(3 + i * 4, 7) : mod(6 - i * 4, 7)] = Math.sign(this.fifths);
    }
  }
  /** { row: diatonic staff row, step: 0-6, alter } */
  spell(midi) {
    const { step, alter } = this.table[mod(midi, 12)];
    return { step, alter, row: Math.floor((midi - alter) / 12) * 7 + step };
  }
  pitchClass(pc) { const { step, alter } = this.table[mod(pc, 12)]; return LETTERS[step] + SIGNS[alter]; }
  note(midi) { const s = this.spell(midi); return LETTERS[s.step] + SIGNS[s.alter] + (Math.floor(s.row / 7) - 1); }
  chord(label) {
    const m = /^([A-G])(#?)(.*)$/.exec(label);
    return !m || label === 'N.C.' ? '' : this.pitchClass(PC[m[1]] + (m[2] ? 1 : 0)) + m[3].replace('b5', '♭5');
  }
}

/** Chord types that can be chosen by hand, with their notes above the root. */
export const CHORDS = {
  '': [0, 4, 7], m: [0, 3, 7], 5: [0, 7, 12], 7: [0, 4, 7, 10], m7: [0, 3, 7, 10], maj7: [0, 4, 7, 11], sus2: [0, 2, 7], sus4: [0, 5, 7],
  6: [0, 4, 7, 9], m6: [0, 3, 7, 9], add9: [0, 4, 7, 14], dim: [0, 3, 6], aug: [0, 4, 8], m7b5: [0, 3, 6, 10],
};
export const ROOTS = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
/** "F#m7" -> { root: "F#", type: "m7" }, or null for "N.C." */
export function splitChord(label) {
  const m = /^([A-G]#?)(.*)$/.exec(label);
  return m && { root: m[1], type: m[2] };
}

/** A copy of a song some semitones higher or lower. Drums, lyrics and all times stay the same. */
export function transposeSong(song, semitones) {
  if (!semitones) return song;
  const up = (name) => name.replace(/^[A-G]#?/, (root) => ROOTS[mod(ROOTS.indexOf(root) + semitones, 12)]);
  return {
    ...song, key: up(song.key || ''),
    notes: Object.fromEntries(Object.entries(song.notes || {}).map(([p, notes]) => [p, notes.map((n) => ({ ...n, midi: n.midi + semitones }))])),
    chords: (song.chords || []).map((c) => ({ ...c, chord: up(c.chord) })),
  };
}

// ---------------------------------------------------------------- notes

/**
 * Joins sustained notes that the transcriber split into fast repeats, and drops faint blips. Notes edited by
 * hand stay exactly as they are. `src` lists the saved notes behind each result.
 */
export function mergeRepeats(notes, beatSec) {
  const out = [], last = new Map();
  for (const n of [...notes].sort((a, b) => a.start - b.start || a.midi - b.midi)) {
    if (n.edited) { out.push({ ...n, src: [n] }); last.delete(n.midi); continue; }
    const vel = n.velocity || 80, prev = last.get(n.midi);
    if (n.end - n.start < 0.065 && vel < 48) continue;
    const tooFast = prev && n.start - prev.start < Math.min(0.13, beatSec * 0.28);
    const split = prev && n.start - prev.end < 0.05 && vel <= (prev.velocity || 80) * 1.06 && n.start - prev.start < beatSec * 0.65;
    if (tooFast || split) {
      prev.end = Math.max(prev.end, n.end);
      prev.velocity = Math.max(prev.velocity || 80, vel);
      prev.src.push(n);
    } else {
      const copy = { ...n, src: [n] };
      out.push(copy);
      last.set(n.midi, copy);
    }
  }
  return out;
}

/** Adds q0/q1: start and end in ticks from bar 1, in the rhythm of `feel`. With `snap`, also moves the times onto it. */
export function quantize(notes, feel, snap) {
  const out = [], seen = new Map();
  for (const n of notes) {
    const q0 = feel.startOf(n), q1 = feel.endOf(n);
    const same = seen.get(q0 * 128 + n.midi);
    if (same) {
      same.q1 = Math.max(same.q1, q1); same.end = Math.max(same.end, n.end);
      same.velocity = Math.max(same.velocity || 80, n.velocity || 80);
      same.string ??= n.string;
      if (n.src) same.src = [...same.src, ...n.src];
      continue;
    }
    const m = { ...n, q0, q1 };
    if (snap) { m.start = Math.max(0, feel.timeAt(q0)); m.end = feel.timeAt(q1); }
    seen.set(q0 * 128 + n.midi, m);
    out.push(m);
  }
  return out.sort((a, b) => a.start - b.start || a.midi - b.midi);
}

/**
 * Chooses a string and fret for every note (Viterbi): the cheapest path through the playable shapes,
 * where moving the hand, wide stretches and high frets cost extra. Same model as the old UI.
 * A note with a `string` chosen by hand stays on it, as long as the tuning has that note there.
 */
export const MAX_FRET = 21;
export function fingering(notes, tuning, position) {
  const open = tuning.open;
  const reaches = (midi, s) => midi >= open[s] && midi - open[s] <= MAX_FRET;
  const pinned = (n) => n.string != null && reaches(n.midi, n.string);
  const clusters = [];
  for (let i = 0; i < notes.length;) {
    const time = notes[i].start;
    let group = [];
    while (i < notes.length && notes[i].start - time <= 0.045) group.push(notes[i++]);
    if (group.length > open.length) group = group.sort((a, b) => !!b.edited - !!a.edited || (b.velocity || 80) - (a.velocity || 80)).slice(0, open.length);
    clusters.push({ time, notes: group.sort((a, b) => a.midi - b.midi) });
  }

  const fretCost = (f) => {
    if (position === 'low') return f > 5 ? (f - 5) * 3.2 : f * 0.1;
    if (position === 'mid') return f === 0 ? 5.5 : f < 5 ? (5 - f) * 2.6 : f > 12 ? (f - 12) * 2.2 : 0;
    return f > 12 ? (f - 12) * 1.4 : f * 0.12;
  };
  const shape = (items, extra) => {
    const frets = items.filter((x) => x.f > 0).map((x) => x.f);
    const span = frets.length > 1 ? Math.max(...frets) - Math.min(...frets) : 0;
    const stretch = span > 4 ? 16 : span > 3 ? 3.5 : span * 0.5;
    return {
      items, span,
      hand: frets.length ? frets.reduce((a, b) => a + b, 0) / frets.length : 1.5,
      string: items.reduce((a, x) => a + x.s, 0) / items.length,
      cost: extra ?? stretch + items.reduce((a, x) => a + fretCost(x.f), 0),
    };
  };
  const shapes = (group) => {
    const found = [], byHand = group.some(pinned), limit = byHand ? 2000 : 24;
    const walk = (i, maxString, items) => { // notes go low to high, strings high index to low
      if (found.length > limit) return;
      if (i === group.length) {
        const s = shape([...items]);
        if (items.length < 2 || s.span <= 5 || byHand) found.push(s);
        return;
      }
      for (let s = maxString; s >= 0; s--) {
        if (!reaches(group[i].midi, s) || (pinned(group[i]) && group[i].string !== s)) continue;
        if (byHand && items.some((x) => x.s === s)) continue;
        items.push({ note: group[i], s, f: group[i].midi - open[s] });
        walk(i + 1, byHand ? maxString : s - 1, items); // by hand, a high note may sit on a low string
        items.pop();
      }
    };
    walk(0, open.length - 1, []);
    if (!found.length) { // not one playable shape: keep the notes that fit somewhere
      const items = [], used = new Set();
      for (const note of [...group].sort((a, b) => pinned(b) - pinned(a))) {
        let best = null;
        open.forEach((o, s) => {
          const f = note.midi - o;
          if (used.has(s) || !reaches(note.midi, s)) return;
          if (!best || note.string === s || (f < best.f && note.string !== best.s)) best = { note, s, f };
        });
        if (best) { used.add(best.s); items.push(best); }
      }
      if (items.length) found.push(shape(items, 10));
    }
    return found.sort((a, b) => a.cost - b.cost).slice(0, 8);
  };

  const steps = clusters.map((c) => ({ ...c, shapes: shapes(c.notes) })).filter((c) => c.shapes.length);
  steps.forEach((step, t) => {
    const prev = steps[t - 1];
    const weight = prev && step.time - prev.time > 1.2 ? 0.35 : 1.25;
    for (const c of step.shapes) {
      c.total = c.cost; c.from = null;
      if (!prev) continue;
      let best = Infinity;
      for (const p of prev.shapes) {
        const single = c.items.length === 1 && p.items.length === 1;
        const cost = p.total + Math.abs(c.hand - p.hand) * weight + Math.abs(c.string - p.string) * (single ? 1.15 : 0.35);
        if (cost < best) { best = cost; c.from = p; }
      }
      c.total += best;
    }
  });
  const out = [];
  let cur = steps.length ? steps.at(-1).shapes.reduce((a, b) => (b.total < a.total ? b : a)) : null;
  for (let t = steps.length - 1; t >= 0; t--, cur = cur.from) {
    for (const { note, s, f } of cur.items) out.push({ ...note, s, f, step: t, chord: cur.items.length > 1 ? t : -1 });
  }
  return out.sort((a, b) => a.start - b.start || a.midi - b.midi);
}

/** Splits long transcribed lines into singable ones, at pauses or after about nine words. */
export function lyricPhrases(lyrics) {
  const out = [];
  for (const line of lyrics || []) {
    if (!line.words?.length) { out.push({ start: line.start, end: line.end, words: [{ start: line.start, end: line.end, word: line.text }] }); continue; }
    let words = [];
    const flush = () => { if (words.length) out.push({ start: words[0].start, end: words.at(-1).end, words }); words = []; };
    line.words.forEach((w, i) => {
      const gap = i ? w.start - line.words[i - 1].end : 0;
      const left = line.words.length - i;
      if (gap > 1.2 || (words.length >= 9 && left > 2) || (words.length >= 5 && /[,.!?;:]$/.test(words.at(-1).word) && left > 2)) flush();
      words.push(w);
    });
    flush();
  }
  return out;
}

// ---------------------------------------------------------------- written rhythm

const VALUES = [16, 12, 8, 6, 4, 3, 2, 1].map((v) => v * 3); // note lengths that have a symbol, in ticks

/**
 * Turns quantized notes into bars of written notes and rests that always add up.
 * Returns bars of { q, len, notes, tied, tri, tuplet }, where notes is null for a rest and q counts from the bar line.
 * tri: part of a triplet, so it is written half as long again as it sounds. tuplet: 'start' or 'stop' of one.
 */
export function writeRhythm(notes, feel, drums = false) {
  const { grid } = feel, size = grid.perBar * BEAT, end = grid.bars * size;
  const bars = Array.from({ length: grid.bars }, () => []);
  const starts = new Map();
  for (const n of notes) (starts.get(n.q0) || starts.set(n.q0, []).get(n.q0)).push(n);
  const onsets = [...starts.keys()].filter((q) => q < end).sort((a, b) => a - b);
  const triplet = (beat) => feel.kind(beat) === TRIPLET;

  /** Writes one length after another from `from` to `to`; pick(place in the bar, room) chooses among straight ones. */
  const fill = (from, to, item, pick) => {
    for (let q = from; q < to;) {
      const beat = Math.floor(q / BEAT), next = (beat + 1) * BEAT, inBar = q % size;
      let len, tri = false;
      if (triplet(beat) && (q % BEAT || to < next)) { tri = true; len = Math.min(to, next) - q; } // 4 or 8 ticks
      else {
        let room = Math.min(to - q, size - inBar);
        for (let b = beat + 1; b * BEAT < q + room; b++) if (triplet(b) && to < (b + 1) * BEAT) room = b * BEAT - q; // stop before a triplet it ends in
        len = pick(inBar, room);
      }
      bars[Math.floor(q / size)].push({ q: inBar, len, ...item(q), ...(tri && { tri }) });
      q += len;
    }
  };
  const rest = (from, to) => fill(from, to, () => ({ notes: null }), (inBar, room) => (
    room === size ? size : inBar % 12 === 0 && room >= 12 ? 12 : inBar % 6 === 0 && room >= 6 ? 6 : 3));

  rest(0, onsets[0] ?? end);
  onsets.forEach((q, i) => {
    const next = onsets[i + 1] ?? end, group = starts.get(q);
    let stop;
    if (drums) stop = Math.min(next, (Math.floor(q / BEAT) + 1) * BEAT);
    else {
      stop = Math.min(next, Math.max(...group.map((n) => n.q1)));
      if (next - stop < 6) stop = next; // a short gap is articulation, not a rest
    }
    fill(q, stop, (p) => ({ notes: group, tied: p > q }), (_, room) => VALUES.find((v) => v <= room));
    rest(stop, next);
  });
  for (const bar of bars) for (let b = 0; b < grid.perBar; b++) {
    const inBeat = (n) => bar.filter((x) => x.tri && Math.floor(x.q / BEAT) === n);
    const group = inBeat(b), next = inBeat(b + 1), two = [...group, ...next];
    // Three notes over two beats are three quarters under one bracket, not one of them split at the beat
    if (two.length === 4 && two.map((x) => x.len).join() === '8,4,4,8' && (next[0].tied || (!group[1].notes && !next[0].notes))) {
      group[1].len = 8;
      bar.splice(bar.indexOf(next[0]), 1);
      group[0].tuplet = 'start'; next[1].tuplet = 'stop';
      b++;
    } else if (group.length) { group[0].tuplet = 'start'; group.at(-1).tuplet = 'stop'; }
  }
  return bars;
}
