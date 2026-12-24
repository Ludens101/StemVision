/* The full score of one part as SVG systems, for reading along and for printing. */
import { CYMBALS, DRUMS, PARTS, writeRhythm } from './music.js';
import { BEAT } from './rhythm.js';
import { BOTTOM_ROW, CLEF_FONT, DRUM_ROWS, signatureRows } from './live.js';

const RIGHT = 10, GAP = 10; // SVG units; GAP is the distance between staff lines
let W = 1120; // width of one line; smaller on narrow screens so notes stay readable
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
/** The written length of an item in ticks: an eighth is 6, also in a triplet. */
const lengthOf = (it) => (it.tri ? it.len * 1.5 : it.len);
const f1 = (n) => Math.round(n * 10) / 10;

/** Bars per line that keep a busy part readable. */
function comfortableBars(bars) {
  const counts = bars.map((b) => b.filter((i) => i.notes).length).sort((a, b) => a - b);
  return counts[Math.floor(counts.length * 0.8)] > 8 ? 2 : 4;
}

/**
 * o: { width, part, notes, tab, tuning, drums, chords, words, grid, feel, swing, key, labels, staff, showTab, perLine }
 * swing: the word to print above music with swung eighths.
 * Returns { systems: [{ svg, bar, x0, barW, pad }], perLine }, one entry per printed line.
 */
export function buildScore(o) {
  W = o.width;
  const { grid, key } = o, isDrums = o.part === 'drums', clef = PARTS[o.part].clef;
  const size = grid.perBar * BEAT;
  const staves = [];
  if (o.staff) {
    if (isDrums) staves.push({ clef, bars: writeRhythm(o.notes, o.feel, true) });
    else if (clef === 'grand') {
      staves.push({ clef: 'treble', bars: writeRhythm(o.notes.filter((n) => n.midi >= 60), o.feel) });
      staves.push({ clef: 'bass', bars: writeRhythm(o.notes.filter((n) => n.midi < 60), o.feel) });
    } else staves.push({ clef, bars: writeRhythm(o.notes, o.feel) });
  }
  const tabBars = o.showTab ? writeRhythm(o.tab, o.feel) : null;
  const all = (staves[0]?.bars || tabBars);
  const perLine = o.perLine || Math.min(comfortableBars(all), Math.max(1, Math.floor(W / 260)));

  // Leave out silent lines before the first and after the last note
  const used = (i) => [...staves.map((s) => s.bars), tabBars].some((b) => b?.[i]?.some((x) => x.notes));
  let last = grid.bars - 1; while (last > 0 && !used(last)) last--;
  if (!used(last)) return { systems: [], perLine, width: W };

  const systems = [];
  const left = 58 + (o.staff && !isDrums ? Math.abs(key.fifths) * 6 : 0) + (o.staff ? 0 : -8);
  const barW = (W - RIGHT - left) / perLine, pad = 16;
  const xAt = (bar, q) => left + (bar % perLine) * barW + pad + (q / size) * (barW - pad - 4);

  for (let first = 0; first <= last; first += perLine) {
    const out = [];
    let y = 34; // chord names and bar numbers live above this
    const bars = Array.from({ length: perLine }, (_, i) => first + i).filter((b) => b < grid.bars);
    const top = y;
    for (const staff of staves) y = drawStaff(out, o, staff, bars, y, { left, xAt, barW });
    if (o.words) y = drawWords(out, o, bars, y, xAt, size);
    if (tabBars) y = drawTab(out, o, tabBars, bars, y, { left, xAt, barW, rhythm: !o.staff });

    for (const b of bars) out.push(`<text class="barno" x="${f1(left + (b - first) * barW + 2)}" y="${top - 6}">${b + 1}</text>`);
    if (o.swing && o.feel.swung && !first) out.push(`<text class="chord" x="4" y="14" font-style="italic">${esc(o.swing)}</text>`);
    let end = -1e9;
    for (const c of o.chords) {
      const q = o.feel.tickAt(c.start), bar = Math.floor(q / size), label = key.chord(c.chord);
      if (!label || bar < first || bar >= first + perLine) continue;
      const x = xAt(bar, q % size);
      if (x < end + 6) continue;
      out.push(`<text class="chord" x="${f1(x - 5)}" y="14">${esc(label)}</text>`);
      end = x + label.length * 8;
    }
    systems.push({
      bar: first, x0: left, barW, pad, height: y + 4,
      svg: `<svg viewBox="0 0 ${W} ${Math.ceil(y + 4)}" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">${out.join('')}</svg>`,
    });
  }
  return { systems, perLine, width: W };
}

function headsOf(o, clef, notes) {
  if (o.part === 'drums') return DRUMS.filter((p) => notes.some((n) => n.piece === p)).map((piece) => ({ piece, row: DRUM_ROWS[piece] }));
  return notes.map((n) => {
    const s = o.key.spell(n.midi + PARTS[o.part].shift);
    return { ...s, abs: s.row, row: s.row - BOTTOM_ROW[clef], midi: n.midi };
  }).sort((a, b) => a.row - b.row);
}

function drawStaff(out, o, staff, bars, y0, { left, xAt, barW }) {
  const { clef } = staff, drums = clef === 'drums';
  const items = bars.map((b) => (staff.bars[b] || []).map((it) => ({ ...it, bar: b, heads: it.notes && headsOf(o, clef, it.notes) })));
  let hi = 8, lo = 0;
  for (const it of items.flat()) for (const h of it.heads || []) { hi = Math.max(hi, h.row); lo = Math.min(lo, h.row); }
  const above = Math.max(24, (hi - 8) * GAP / 2 + (o.labels || drums ? 34 : 30)) + (items.flat().some((it) => it.tri) ? 22 : 0), below = Math.max(26, -lo * GAP / 2 + 32);
  const base = y0 + above + 4 * GAP;
  const Y = (row) => base - row * GAP / 2;

  for (let i = 0; i < 5; i++) out.push(`<path class="ln" d="M4 ${base - i * GAP}H${W - RIGHT}"/>`);
  if (drums) out.push(`<path class="ink" d="M16 ${base - 30}h4v20h-4zM24 ${base - 30}h4v20h-4z"/>`);
  else {
    out.push(`<text class="clef" x="8" y="${f1(base - GAP * (clef === 'bass' ? 0.72 : 0.1))}" font-size="${GAP * 3.6}">${clef === 'bass' ? '𝄢' : '𝄞'}</text>`);
    signatureRows(o.key, clef).forEach(({ row, alter }, i) => out.push(`<text class="acc" x="${34 + i * 6}" y="${f1(Y(row) + 4.5)}">${alter > 0 ? '♯' : '♭'}</text>`));
  }
  bars.forEach((b, i) => out.push(`<path class="bar" d="M${f1(left + (i + 1) * barW)} ${base - 4 * GAP}V${base}"/>`));
  out.push(`<path class="bar" d="M4 ${base - 4 * GAP}V${base}"/>`);

  let prev = null;
  for (const bar of items) {
    const state = new Map(); // accidentals already written in this bar
    let group = [], triplet = null;
    const flush = () => { if (group.length) drawStems(out, group, Y, drums); group = []; };
    for (const it of bar) {
      const x = xAt(it.bar, it.q);
      if (it.tuplet === 'start') triplet = { x, top: base - 4 * GAP };
      if (it.tri) for (const h of it.heads || []) triplet.top = Math.min(triplet.top, Y(h.row) - (stemUp([it], drums) ? 26 : 0) - (o.labels && !drums ? 14 : 0));
      if (it.tuplet === 'stop') drawTriplet(out, triplet.x - 5, x + 7, triplet.top - 9);
      if (!it.heads) { flush(); drawRest(out, it, x, base, left, barW, bars[0], o.grid.perBar * BEAT); prev = null; continue; }
      const note = { ...it, x };
      for (const h of it.heads) {
        const y = Y(h.row);
        for (let r = -2; r >= h.row; r -= 2) out.push(`<path class="ln" d="M${f1(x - 9)} ${Y(r)}h18"/>`);
        for (let r = 10; r <= h.row; r += 2) out.push(`<path class="ln" d="M${f1(x - 9)} ${Y(r)}h18"/>`);
        if (CYMBALS.includes(h.piece)) out.push(`<path class="x" d="M${f1(x - 4)} ${y - 4}l8 8m0 -8l-8 8"/>`);
        else out.push(`<ellipse class="${lengthOf(it) >= 24 && !drums ? 'open' : 'ink'}" cx="${f1(x)}" cy="${y}" rx="5.8" ry="4.2" transform="rotate(-20 ${f1(x)} ${y})"/>`);
        if ([9, 18, 36].includes(it.len) && !drums) out.push(`<circle class="ink" cx="${f1(x + 10)}" cy="${y - (h.row % 2 ? 0 : 3)}" r="1.6"/>`);
        if (drums) continue;
        const written = state.get(h.abs) ?? o.key.signature[h.step];
        if (h.alter !== written) {
          if (!it.tied) out.push(`<text class="acc" x="${f1(x - 15)}" y="${y + 4.5}">${h.alter > 0 ? '♯' : h.alter < 0 ? '♭' : '♮'}</text>`);
          state.set(h.abs, h.alter);
        }
        if (it.tied) {
          const from = prev ? prev.x + 6 : left + 2, bend = h.row >= 4 ? -7 : 7, ty = y + bend * 0.8;
          out.push(`<path class="tie" d="M${f1(from)} ${ty}Q${f1((from + x) / 2)} ${ty + bend} ${f1(x - 6)} ${ty}"/>`);
        }
      }
      const beat = Math.floor(it.q / BEAT);
      if (lengthOf(it) >= 12 || (group.length && group.at(-1).beat !== beat)) flush();
      note.beat = beat;
      if (lengthOf(it) < 12) group.push(note);
      else if (it.len < 48) drawStems(out, [note], Y, drums);
      if (o.labels && !drums && !it.tied) {
        const h = it.heads.at(-1), up = stemUp([note], drums);
        out.push(`<text class="lbl" x="${f1(x)}" y="${f1(up ? Y(it.heads[0].row) + 15 : Y(h.row) - 8)}">${esc(o.key.note(up ? it.heads[0].midi : h.midi))}</text>`);
      }
      prev = note;
    }
    flush();
  }
  return base + below;
}

function stemUp(group, drums) {
  if (drums) return true;
  const rows = group.flatMap((n) => n.heads.map((h) => h.row));
  return (Math.max(...rows) + Math.min(...rows)) / 2 < 4;
}

/** Stems for one note, or for the notes of one beat joined by beams. */
function drawStems(out, group, Y, drums) {
  const up = stemUp(group, drums), dir = up ? -1 : 1;
  const extremes = group.map((n) => Y(up ? n.heads.at(-1).row : n.heads[0].row));
  if (drums) extremes.forEach((_, i) => { extremes[i] = Y(Math.max(...group[i].heads.map((h) => h.row))); });
  const tip = (up ? Math.min(...extremes) : Math.max(...extremes)) + dir * 28;
  const sx = (n) => f1(n.x + (up ? 5.4 : -5.4));
  for (const n of group) {
    const rows = n.heads.map((h) => Y(h.row)), start = up ? Math.max(...rows) : Math.min(...rows);
    out.push(`<path class="st" d="M${sx(n)} ${f1(start)}V${f1(tip)}"/>`);
  }
  if (group.length === 1) {
    if (lengthOf(group[0]) >= 12) return;
    for (let i = 0; i < (group[0].len === 3 ? 2 : 1); i++) {
      out.push(`<path class="tie" d="M${sx(group[0])} ${f1(tip - dir * i * 6)}q1 ${-dir * 6} 6 ${-dir * 9}"/>`);
    }
    return;
  }
  const beam = (x0, x1, level) => out.push(`<path class="ink" d="M${x0} ${f1(tip - dir * level * 6)}H${x1}v${-dir * 3.6}H${x0}z"/>`);
  beam(sx(group[0]), sx(group.at(-1)), 0);
  group.forEach((n, i) => {
    if (n.len !== 3) return;
    if (group[i + 1]?.len === 3) beam(sx(n), sx(group[i + 1]), 1);
    else if (group[i - 1]?.len !== 3) beam(f1(sx(n) + (i ? -7 : 0)), f1(sx(n) + (i ? 0 : 7)), 1);
  });
}

/** The bracket with a 3 over the notes of a triplet. */
function drawTriplet(out, x0, x1, y, side = 1) {
  const mid = (x0 + x1) / 2;
  out.push(`<path class="tie" d="M${f1(x0)} ${f1(y + 5 * side)}V${f1(y)}H${f1(mid - 6)}M${f1(mid + 6)} ${f1(y)}H${f1(x1)}V${f1(y + 5 * side)}"/><text class="lbl" x="${f1(mid)}" y="${f1(y + 4)}">3</text>`);
}

function drawRest(out, it, x, base, left, barW, first, size) {
  const mid = base - 2 * GAP;
  if (it.len === size) {
    out.push(`<path class="ink" d="M${f1(left + (it.bar - first + 0.5) * barW - 6)} ${base - 3 * GAP}h12v5h-12z"/>`);
  } else if (lengthOf(it) === 12) {
    out.push(`<path class="rest" d="M${f1(x - 2)} ${mid - 13}l5 7q-6 4 1 11q-7 -2 -4 6"/>`);
  } else {
    const hooks = lengthOf(it) === 6 ? 1 : 2;
    out.push(`<path class="tie" d="M${f1(x + 4)} ${mid - 7}l-5 ${10 + hooks * 5}"/>`);
    for (let i = 0; i < hooks; i++) {
      out.push(`<path class="tie" d="M${f1(x - 4 - i * 2)} ${mid - 6 + i * 7}q3 5 ${8 - i} -1"/><circle class="ink" cx="${f1(x - 3.4 - i * 2)}" cy="${mid - 6 + i * 7}" r="2"/>`);
    }
  }
}

function drawWords(out, o, bars, y, xAt, size) {
  let end = -1e9;
  for (const w of o.words) {
    const beat = Math.max(0, o.feel.written(w.start)), bar = Math.floor(beat / size);
    if (bar < bars[0] || bar > bars.at(-1)) continue;
    const x = Math.max(xAt(bar, beat % size) - 5, end + 5);
    if (x > W - 30) continue;
    out.push(`<text class="word" x="${f1(x)}" y="${f1(y + 8)}">${esc(w.word)}</text>`);
    end = x + w.word.length * 6.6;
  }
  return y + 20;
}

function drawTab(out, o, tabBars, bars, y0, { left, xAt, barW, rhythm }) {
  const n = o.tuning.open.length, gap = 13, top = y0 + 8, y = (s) => top + s * gap;
  for (let s = 0; s < n; s++) {
    out.push(`<path class="ln" d="M22 ${y(s)}H${W - RIGHT}"/><text class="string" x="4" y="${y(s) + 3.5}">${esc(o.tuning.names[s])}</text>`);
  }
  out.push(`<path class="bar" d="M22 ${y(0)}V${y(n - 1)}"/>`);
  bars.forEach((b, i) => {
    out.push(`<path class="bar" d="M${f1(left + (i + 1) * barW)} ${y(0)}V${y(n - 1)}"/>`);
    let group = [], triplet = 0;
    const flush = () => { if (group.length && rhythm) tabStems(out, group, y(n - 1) + 7); group = []; };
    for (const it of tabBars[b] || []) {
      if (!it.notes) {
        flush();
        if (it.tuplet === 'start') triplet = xAt(b, it.q);
        if (it.tuplet === 'stop' && rhythm) drawTriplet(out, triplet - 4, xAt(b, it.q) + 4, y(n - 1) + 34, -1);
        continue;
      }
      const x = xAt(b, it.q), beat = Math.floor(it.q / BEAT);
      if (it.tuplet === 'start') triplet = x;
      if (it.tuplet === 'stop' && rhythm) drawTriplet(out, triplet - 4, x + 4, y(n - 1) + 34, -1);
      if (!it.tied) for (const e of it.notes) {
        const w = String(e.f).length * 7 + 4;
        out.push(`<rect class="gap" x="${f1(x - w / 2)}" y="${y(e.s) - 6}" width="${w}" height="12"/><text class="fret" x="${f1(x)}" y="${y(e.s) + 4.5}">${e.f}</text>`);
      }
      if (lengthOf(it) >= 12 || (group.length && group.at(-1).beat !== beat)) flush();
      const item = { ...it, x, beat };
      if (lengthOf(it) < 12) group.push(item); else if (it.len < 48 && rhythm) tabStems(out, [item], y(n - 1) + 7);
    }
    flush();
  });
  return y(n - 1) + (rhythm ? (bars.some((b) => tabBars[b]?.some((it) => it.tri)) ? 44 : 34) : 16);
}

function tabStems(out, group, y) {
  const end = y + 17;
  for (const n of group) out.push(`<path class="st" d="M${f1(n.x)} ${lengthOf(n) >= 24 ? y + 9 : y}V${end}"/>`);
  if (group.length === 1) {
    if (lengthOf(group[0]) < 12) for (let i = 0; i < (group[0].len === 3 ? 2 : 1); i++) out.push(`<path class="tie" d="M${f1(group[0].x)} ${end - i * 5}q1 -5 6 -7"/>`);
    return;
  }
  out.push(`<path class="ink" d="M${f1(group[0].x)} ${end}H${f1(group.at(-1).x)}v-3H${f1(group[0].x)}z"/>`);
  group.forEach((n, i) => {
    if (n.len !== 3) return;
    const to = group[i + 1]?.len === 3 ? group[i + 1].x : group[i - 1]?.len === 3 ? null : n.x + (i ? -7 : 7);
    if (to !== null) out.push(`<path class="ink" d="M${f1(n.x)} ${end - 5}H${f1(to)}v-3H${f1(n.x)}z"/>`);
  });
}
