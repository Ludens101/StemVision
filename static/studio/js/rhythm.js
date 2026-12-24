/* How each beat is divided: into sixteenths, into triplets, or into swung eighths. */

export const BEAT = 12; // ticks in a beat: a sixteenth is 3, a triplet eighth 4
export const STRAIGHT = 0, TRIPLET = 1, SWING = 2;
const STEP = { [STRAIGHT]: 3, [TRIPLET]: 4, [SWING]: 6 };

/** The written rhythm of one part: converts between seconds and ticks, following the division of each beat. */
export class Feel {
  /** kinds: one of the above per beat. ratio: where a swung offbeat falls. late: seconds this part runs behind the beats. */
  constructor(grid, { kinds = [], ratio = 2 / 3, swung = false, late = 0 } = {}) { Object.assign(this, { grid, kinds, ratio, swung, late }); }

  kind(beat) { return this.kinds[beat] || STRAIGHT; }
  tickAt(time) {
    const at = this.grid.beatAt(time), beat = Math.floor(at), f = at - beat, kind = this.kind(beat);
    if (kind === TRIPLET) return Math.max(0, beat * BEAT + Math.round(f * 3) * 4);
    if (kind === SWING) return Math.max(0, beat * BEAT + (f < this.ratio / 2 ? 0 : f < (1 + this.ratio) / 2 ? 6 : 12));
    return Math.max(0, Math.round(at * 4) * 3);
  }
  timeAt(tick) {
    const beat = Math.floor(tick / BEAT), f = tick / BEAT - beat, r = this.ratio;
    return this.grid.timeAt(this.kind(beat) !== SWING ? tick / BEAT : beat + (f <= 0.5 ? f * 2 * r : r + (f - 0.5) * 2 * (1 - r)));
  }
  /** Like tickAt, but without rounding: where a moment is in the written music. */
  written(time) {
    const at = this.grid.beatAt(time), beat = Math.floor(at), f = at - beat, r = this.ratio;
    return BEAT * (this.kind(beat) !== SWING ? at : beat + (f <= r ? f / r / 2 : 0.5 + (f - r) / (1 - r) / 2));
  }
  /** The tick `steps` divisions further, or back if negative. */
  step(tick, steps) {
    for (; steps > 0; steps--) tick += STEP[this.kind(Math.floor(tick / BEAT))];
    for (; steps < 0; steps++) tick -= STEP[this.kind(Math.floor((tick - 1) / BEAT))];
    return tick;
  }
  /** Where a note starts and ends. One placed by hand is taken at its word. */
  startOf(note) { return this.tickAt(note.start - (note.edited ? 0 : this.late)); }
  endOf(note) { return Math.max(this.step(this.startOf(note), 1), this.tickAt(note.end - (note.edited ? 0 : this.late))); }
}

/** Attacks of a part, for findFeel: notes that start together count once. sd: how far off the time may be; trust: how likely it is a real attack. */
export function attacks(notes) {
  const out = [];
  for (const n of [...notes].sort((a, b) => a.start - b.start)) {
    const [sd, trust] = n.edited ? [0.004, 0.999] : n.piece ? [0.012, 0.95] : n.sharp >= 2 ? [0.016, 0.9] : n.sharp ? [0.022, 0.75] : [0.032, 0.5];
    const last = out.at(-1);
    if (last && n.start - last.first < 0.03) { if (sd < last.sd) Object.assign(last, { time: n.start, sd, trust, edited: n.edited }); } else out.push({ time: n.start, first: n.start, sd, trust, edited: n.edited });
  }
  return out;
}

/** How usual an attack is at each place of a beat. */
const PLACES = {
  [STRAIGHT]: () => [[0, 0.44], [0.25, 0.1], [0.5, 0.32], [0.75, 0.14]],
  [TRIPLET]: () => [[0, 0.4], [1 / 3, 0.3], [2 / 3, 0.3]],
  [SWING]: (r) => [[0, 0.5], [r, 0.5]],
};
/** Evidence of one part per beat: log-likelihood of `kind` minus that of straight sixteenths. */
function evidence(grid, hits, late, kind, ratio) {
  const out = new Float64Array(grid.beats.length), some = PLACES[kind](ratio), plain = PLACES[STRAIGHT]();
  for (const h of hits) {
    const at = grid.beatAt(h.time - (h.edited ? 0 : late)), beat = Math.floor(at);
    if (beat < 0 || beat >= out.length - 1) continue;
    const length = grid.beats[beat + 1] - grid.beats[beat];
    const fit = (places) => {
      let sum = 0;
      for (const [p, w] of [...places, [1, places[0][1]]]) sum += w * Math.exp(-0.5 * (((at - beat - p) * length) / h.sd) ** 2);
      return 1 - h.trust + h.trust * sum * (length / (h.sd * 2.5066));
    };
    out[beat] += Math.log(fit(some) / fit(plain));
  }
  return out;
}
/** How far a part runs behind (or before) the beats, from its attacks near them. */
function lateness(grid, hits) {
  const off = [];
  for (const h of hits) {
    const at = grid.beatAt(h.time), near = Math.round(at);
    if (Math.abs(at - near) < 0.12) off.push(h.time - grid.timeAt(near));
  }
  off.sort((a, b) => a - b);
  return off.length < 12 ? 0 : Math.max(-0.035, Math.min(0.035, off[off.length >> 1]));
}

const ENTER = 3.2, FROM_SWING = 1.5, LEAVE = 0.8, SHARED = 0.35; // evidence it takes to change the division (less for a triplet among swung beats), and how much other parts count
const clip = (x) => Math.max(-3, Math.min(3, x));

/**
 * Finds the division of every beat for each part. parts: { name: attacks }.
 * how: 'auto', 'plain' (sixteenths only), 'triplets' (no swing) or 'swing'. Returns { name: Feel }.
 */
export function findFeel(grid, parts, how = 'auto') {
  const names = Object.keys(parts), beats = grid.beats.length - 1;
  const late = Object.fromEntries(names.map((p) => [p, lateness(grid, parts[p])]));
  if (how === 'plain') return Object.fromEntries(names.map((p) => [p, new Feel(grid, { late: late[p] })]));
  const total = (list) => names.reduce((sum, p) => sum + list[p].reduce((a, x) => a + x, 0), 0);
  const all = (kind, ratio) => Object.fromEntries(names.map((p) => [p, evidence(grid, parts[p], late[p], kind, ratio)]));

  const thirds = all(TRIPLET);
  let swing = null;
  if (how !== 'triplets') {
    for (const ratio of [0.6, 0.63, 2 / 3, 0.7]) {
      const list = all(SWING, ratio), sum = total(list);
      if (!swing || sum > swing.sum) swing = { list, sum, ratio };
    }
    if (how === 'auto' && (swing.sum < Math.max(12, beats * 0.12) || swing.sum < total(thirds))) swing = null;
  }
  const base = swing ? SWING : STRAIGHT;
  return Object.fromEntries(names.map((p) => {
    const heard = (list) => Array.from({ length: beats }, (_, i) => list[p][i] + SHARED * names.reduce((sum, q) => (q === p ? sum : sum + clip(list[q][i])), 0));
    const score = { [STRAIGHT]: new Array(beats).fill(0), [TRIPLET]: heard(thirds), ...(swing && { [SWING]: heard(swing.list) }) };
    const kinds = likeliest(score, base, beats);
    // Where a part plays nothing between two beats, or no note that tells triplets from swing, keep it simple
    const inside = Array.from({ length: beats }, () => []);
    for (const h of parts[p]) {
      const at = grid.beatAt(h.time - (h.edited ? 0 : late[p])), beat = Math.floor(at), third = Math.round((at - beat) * 3);
      if (inside[beat] && (third === 1 || third === 2)) inside[beat].push(third);
    }
    kinds.forEach((k, i) => { if (k === TRIPLET && (!inside[i].length || (swing && !inside[i].includes(1)))) kinds[i] = base; });
    return [p, new Feel(grid, { kinds, late: late[p], swung: !!swing, ratio: swing?.ratio })];
  }));
}
/** The most likely row of kinds, where leaving `base` costs `enter` and coming back LEAVE. */
function likeliest(score, base, beats) {
  const kinds = Object.keys(score).map(Number), back = [];
  const enter = (kind) => (base === SWING && kind === TRIPLET ? FROM_SWING : ENTER);
  const price = (from, to) => (from === to ? 0 : (to === base ? 0 : enter(to)) + (from === base ? 0 : LEAVE));
  let sums = kinds.map((k) => (k === base ? 0 : -enter(k)) + score[k][0]);
  for (let i = 1; i < beats; i++) {
    const from = kinds.map((k) => kinds.reduce((best, f, j) => (sums[j] - price(f, k) > sums[best] - price(kinds[best], k) ? j : best), 0));
    sums = kinds.map((k, j) => sums[from[j]] - price(kinds[from[j]], k) + score[k][i]);
    back.push(from);
  }
  let j = sums.indexOf(Math.max(...sums));
  const out = [kinds[j]];
  for (const from of back.reverse()) { j = from[j]; out.push(kinds[j]); }
  return out.reverse();
}
