/* Changing notes by hand, without any drawing. Lists of notes are never changed in place, so undo can keep old ones. */

const round = (t) => Math.round(t * 1000) / 1000;
const byTime = (a, b) => a.start - b.start || a.midi - b.midi;

/**
 * The saved notes to change when `shown`, a note on screen, is edited. One note on screen can stand for several
 * saved ones (see mergeRepeats). A note edited before is always changed alone, also where it lands on another.
 */
export function targetsOf(shown, picked) {
  return picked?.edited ? [picked] : shown.src.filter((n) => !n.edited);
}

/** The one note that several saved ones make together. */
export function joined(targets) {
  return {
    ...targets[0], edited: true,
    start: Math.min(...targets.map((n) => n.start)), end: Math.max(...targets.map((n) => n.end)),
    velocity: Math.max(...targets.map((n) => n.velocity || 80)),
  };
}

export function removeNotes(notes, targets) {
  return notes.filter((n) => !targets.includes(n));
}

/** Puts one changed note in place of `targets` (none of them to add a note). Returns { notes, note }. */
export function putNote(notes, targets, { midi, start, end, velocity = 90, string }) {
  const note = { midi, start: round(start), end: round(Math.max(start + 0.05, end)), velocity, edited: true };
  if (string != null) note.string = string;
  return { notes: [...removeNotes(notes, targets), note].sort(byTime), note };
}

/**
 * Keeps the TAB as it is around an edit: without this, one changed note could move all others to new frets.
 * `spots` are the places that change, { time, string }: the notes played there and in the steps just before and
 * after get the string they have in `tab`. The fingering of everything further away depends only on those, so it
 * stays too. A note on the very string that the edited one takes is left free to move.
 */
export function holdPlaces(notes, tab, spots) {
  const strings = new Map();
  for (const { time, string } of spots) {
    const before = tab.findLast((n) => n.start < time - 0.045)?.step, after = tab.find((n) => n.start > time + 0.045)?.step;
    for (const n of tab) {
      const here = Math.abs(n.start - time) <= 0.045;
      if (n.step !== before && n.step !== after && !here) continue;
      for (const raw of n.src) strings.set(raw, here && n.s === string ? undefined : n.s);
    }
  }
  return notes.map((n) => (strings.has(n) && n.string !== strings.get(n) ? { ...n, string: strings.get(n) } : n));
}

export const snapTime = (feel, time) => Math.max(0, feel.timeAt(feel.tickAt(time)));

/** Moves a note `steps` divisions of the beat along the song's own beats, or keeps it where it would leave the song. */
export function shiftNote(note, feel, steps, duration) {
  const start = feel.timeAt(feel.step(feel.startOf(note), steps));
  if (start < -0.001 || start > duration - 0.05) return note;
  return moveTo(note, start, duration);
}
export function moveTo(note, start, duration) {
  start = Math.max(0, Math.min(duration - 0.05, start));
  return { ...note, start, end: Math.min(duration, start + note.end - note.start) };
}
export function stretchNote(note, feel, steps, duration) {
  const q = Math.max(feel.step(feel.startOf(note), 1), feel.step(feel.endOf(note), steps));
  return { ...note, end: Math.min(duration, feel.timeAt(q)) };
}
/**
 * Where the notes of one beat go when it becomes a triplet, or straight again. places: their ticks from the beat.
 * Returns a Map from old to new place, or null when they do not fit.
 */
export function redivide(places, triplet) {
  const from = [...new Set(places)].sort((a, b) => a - b), to = triplet ? [0, 4, 8] : [0, 3, 6, 9];
  if (from.at(-1) === 0 || from.length > to.length) return null;
  if (triplet && from.length === 3) return new Map(from.map((p, i) => [p, to[i]]));
  if (triplet && from.length === 2 && from[0] > 0) return new Map([[from[0], 4], [from[1], 8]]);
  return new Map(from.map((p) => [p, to.reduce((a, b) => (Math.abs(b - p) <= Math.abs(a - p) ? b : a))]));
}

export const hitKey = (piece, time) => `${piece} ${time}`;
/** Replaces the drum hit `from` by `to`, each { piece, start } or null. Returns { drums, key } with the key of the new hit. */
export function putHit(drums, from, to) {
  const out = { ...drums };
  if (from) out[from.piece] = out[from.piece].filter((t) => t !== from.start);
  if (!to) return { drums: out, key: null };
  const start = round(Math.max(0, to.start)), there = (out[to.piece] || []).find((t) => Math.abs(t - start) < 0.02);
  if (there == null) out[to.piece] = [...(out[to.piece] || []), start].sort((a, b) => a - b);
  return { drums: out, key: hitKey(to.piece, there ?? start) };
}

/** Writes one chord over whatever is there from `start` to `end`. Equal neighbours become one. */
export function putChord(chords, start, end, chord) {
  const out = [];
  const add = (c) => {
    const last = out.at(-1);
    if (c.end - c.start < 0.02) return;
    if (last?.chord === c.chord && c.start - last.end < 0.02) out[out.length - 1] = { ...last, end: c.end };
    else out.push(c);
  };
  for (const c of chords) if (c.start < start) add({ ...c, end: Math.min(c.end, start) });
  add({ chord, start: round(start), end: round(end) });
  for (const c of chords) if (c.end > end) add({ ...c, start: Math.max(c.start, end) });
  return out;
}
/** Starts chord `i` at another time. The chord before it gives way, or fills the space. */
export function moveChord(chords, i, start) {
  const c = chords[i];
  const list = start > c.start ? putChord(chords, c.start, start, chords[i - 1]?.chord ?? 'N.C.') : chords;
  return putChord(list, start, c.end, c.chord);
}

/** Undo and redo. A step is { part, before, after, pickedBefore, pickedAfter }; part "chords" stands for the chords. */
export class History {
  constructor() { this.clear(); }
  clear() { this.done = []; this.undone = []; }
  /** With `join`, this step and the one before are undone together, as for a held key or a two-digit fret. */
  add(step, join) {
    const last = this.done.at(-1);
    if (join && last?.part === step.part && last.after === step.before) Object.assign(last, { after: step.after, pickedAfter: step.pickedAfter });
    else this.done.push(step);
    this.undone = [];
  }
  undo() { const s = this.done.pop(); if (s) this.undone.push(s); return s; }
  redo() { const s = this.undone.pop(); if (s) this.done.push(s); return s; }
}
