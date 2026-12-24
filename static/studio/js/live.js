/* The live view: music scrolling past a fixed needle, drawn on one canvas. */
import { CYMBALS, DRUMS, PARTS } from './music.js';

export const NEEDLE = 0.25; // where "now" sits, as a share of the width
const FONT = 'Bahnschrift, "DIN Alternate", "Roboto Condensed", "Arial Narrow", sans-serif';
export const CLEF_FONT = '"Segoe UI Symbol", "Noto Music", "Apple Symbols", "Bravura Text", serif';
const isBlack = (m) => [1, 3, 6, 8, 10].includes(m % 12);

/**
 * Where everything sits on the canvas: x() and y() for drawing, timeAt() and rowAt() to read a position back.
 * A row is a string (0 on top) in TAB, a MIDI pitch in the piano roll and an index into DRUMS among the drum hits.
 */
export function layout(canvas, scene, t, seconds) {
  const W = canvas.clientWidth, H = canvas.clientHeight;
  const left = scene.mode === 'grid' ? 104 : scene.mode === 'staff' ? 74 : 54;
  const top = 52, bottom = H - (scene.phrases.length ? 38 : 14);
  const px = (W - left) / seconds, t0 = t - seconds * NEEDLE;
  const v = { W, H, left, top, bottom, px, t, t0, t1: t0 + seconds, x: (time) => left + (time - t0) * px, timeAt: (x) => t0 + (x - left) / px };
  if (scene.mode === 'tab') {
    const n = scene.tuning.open.length, gap = Math.min(46, (bottom - top - 30) / (n - 1));
    const y0 = top + (bottom - top - gap * (n - 1)) / 2;
    Object.assign(v, { rh: gap, y: (s) => y0 + s * gap, rowAt: (y) => Math.max(0, Math.min(n - 1, Math.round((y - y0) / gap))) });
  } else if (scene.mode === 'roll') {
    const [lo, hi] = scene.range, rh = (bottom - top) / (hi - lo + 1);
    Object.assign(v, { rh, y: (m) => bottom - (m - lo + 1) * rh, rowAt: (y) => Math.max(lo, Math.min(hi, lo + Math.floor((bottom - y) / rh))) });
  }
  else if (scene.mode === 'grid') {
    const rh = (bottom - top) / DRUMS.length;
    Object.assign(v, { rh, y: (i) => top + (i + 0.5) * rh, rowAt: (y) => Math.max(0, Math.min(DRUMS.length - 1, Math.floor((y - top) / rh))) });
  }
  return v;
}

/** The TAB or piano-roll note under a point: { note, end }, where `end` means its right edge. */
export function noteAt(v, scene, x, y) {
  if (scene.mode === 'grid') {
    let best = null;
    if (y < v.top || y > v.bottom) return null;
    for (const note of scene.hits) {
      const far = Math.abs(x - v.x(note.start) - 3);
      if (far < 9 && note.piece === DRUMS[v.rowAt(y)] && !(best?.far <= far)) best = { note, far, end: false };
    }
    return best;
  }
  const tab = scene.mode === 'tab', reach = tab ? 13 : 3;
  let best = null;
  for (const note of tab ? scene.tab : scene.notes) {
    const x0 = v.x(note.start), x1 = Math.max(x0 + (tab ? reach : 5), v.x(note.end));
    if (x < x0 - reach || x > x1 + 3) continue;
    const away = Math.abs(y - (tab ? v.y(note.s) : v.y(note.midi) + v.rh / 2));
    if (away > (tab ? v.rh / 2 : Math.max(v.rh / 2, 6))) continue;
    const far = away * 1000 + Math.abs(x - x0);
    if (!best || far < best.far) best = { note, far, end: x1 - x0 > 32 && x > x1 - 9 };
  }
  return best;
}

/**
 * scene: { mode, part, notes, tab, tuning, drums, hits, chords, phrases, grid, key, labels, drumNames, range,
 *          picked: the selected note, ghost: what it looks like while being dragged }
 * theme: { paper, ink, soft, line, faint, needle, stem, stems }
 */
export function drawLive(canvas, scene, t, seconds, theme) {
  const W = canvas.clientWidth, H = canvas.clientHeight;
  if (W < 60 || H < 60) return;
  const dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  ctx.textBaseline = 'middle';

  const v = {
    ...layout(canvas, scene, t, seconds), ctx, theme, scene,
    visible: (list) => list.filter((n) => n.end >= v.t0 && n.start <= v.t1),
    /** The same, with the note being dragged shown where it would land, and the selected note on top. */
    editable: (list) => {
      const { picked, ghost } = scene, out = v.visible(list);
      return picked ? [...out.filter((n) => n !== picked), ghost || picked] : out;
    },
    font: (size, weight = 600) => { ctx.font = `${weight} ${size}px ${FONT}`; },
  };

  const draw = { roll: drawRoll, tab: drawTab, staff: drawStaff, grid: drawDrumGrid }[scene.mode];
  draw(v);
  drawHeader(v);
  if (scene.phrases.length) drawWords(v);

  const nx = v.left + (W - v.left) * NEEDLE;
  ctx.fillStyle = theme.needle;
  ctx.fillRect(nx - 1, 26, 2, H - 26);
  ctx.beginPath(); ctx.moveTo(nx - 6, 22); ctx.lineTo(nx + 6, 22); ctx.lineTo(nx, 31); ctx.fill();
}

/** Runs `body` with drawing limited to the scrolling area right of the clef or key names. */
function scrolling(v, body) {
  v.ctx.save();
  v.ctx.beginPath(); v.ctx.rect(v.left, 0, v.W - v.left, v.H); v.ctx.clip();
  body();
  v.ctx.restore();
}

function barLines(v, y0, y1, beats = true) {
  const { ctx, scene: { grid }, theme } = v;
  const from = Math.max(0, Math.floor(grid.beatAt(v.t0))), to = Math.min(grid.beats.length - 1, Math.ceil(grid.beatAt(v.t1)));
  for (let i = from; i <= to; i++) {
    const bar = i % grid.perBar === 0;
    if (!bar && !beats) continue;
    ctx.fillStyle = bar ? theme.soft : theme.faint;
    ctx.fillRect(Math.round(v.x(grid.beats[i])), y0, 1, y1 - y0);
  }
}

/** The chord names that fit above the music: { chord, label, x, w }. Leaves ctx.font set for drawing them. */
function chordLabels(v, ctx) {
  const out = [];
  let end = -1e9;
  ctx.font = `700 17px ${FONT}`;
  for (const chord of v.scene.chords) {
    if (chord.end < v.t0 || chord.start > v.t1) continue;
    const label = v.scene.key.chord(chord.chord);
    if (!label) continue;
    const x = Math.max(v.left + 4, v.x(chord.start)), w = ctx.measureText(label).width;
    if (x < end + 8) continue;
    out.push({ chord, label, x, w });
    end = x + w;
  }
  return out;
}
/** The chord whose name is under a point. */
export function chordAt(canvas, v, scene, x, y) {
  if (y > 28) return null;
  return chordLabels({ ...v, scene }, canvas.getContext('2d')).find((c) => x >= c.x - 5 && x <= c.x + c.w + 5)?.chord || null;
}

function drawHeader(v) {
  const { ctx, scene: { grid }, theme } = v;
  scrolling(v, () => {
    const from = Math.max(0, grid.barAt(v.t0)), to = grid.barAt(v.t1);
    v.font(11, 400); ctx.fillStyle = theme.soft; ctx.textAlign = 'left';
    for (let b = from; b <= to; b++) ctx.fillText(b + 1, v.x(grid.barTime(b)) + 4, 43);
    for (const { chord: c, label, x } of chordLabels(v, ctx)) {
      ctx.fillStyle = v.t >= c.start && v.t < c.end ? theme.needle : theme.ink;
      ctx.fillText(label, x, 14);
    }
  });
}

function drawWords(v) {
  const { ctx, scene: { phrases }, theme } = v;
  scrolling(v, () => {
    ctx.fillStyle = theme.faint; ctx.fillRect(v.left, v.H - 32, v.W, 1);
    let end = -1e9;
    ctx.textAlign = 'left';
    for (const p of v.visible(phrases)) for (const w of p.words) {
      const now = v.t >= w.start && v.t <= w.end;
      v.font(15, now ? 700 : 400);
      const x = Math.max(v.x(w.start), end + 5);
      ctx.fillStyle = now ? theme.stems.vocals : v.t > w.end ? theme.soft : theme.ink;
      ctx.fillText(w.word, x, v.H - 15);
      end = x + ctx.measureText(w.word).width;
    }
  });
}

function drawRoll(v) {
  const { ctx, left, top, bottom, rh, y, theme, scene: { notes, range: [lo, hi], key, labels, picked, ghost } } = v;
  const active = new Set(v.visible(notes).filter((n) => v.t >= n.start && v.t <= n.end).map((n) => n.midi));

  for (let m = lo; m <= hi; m++) {
    if (isBlack(m)) { ctx.fillStyle = theme.faint; ctx.fillRect(left, y(m), v.W - left, rh); }
    if (m % 12 === 0) { ctx.fillStyle = theme.line; ctx.fillRect(left, y(m) + rh, v.W - left, 1); }
  }
  scrolling(v, () => {
    barLines(v, top, bottom);
    for (const n of v.editable(notes)) {
      if (n.midi < lo || n.midi > hi) continue;
      const x = v.x(n.start), w = Math.max(4, (n.end - n.start) * v.px - 1), now = active.has(n.midi) && v.t >= n.start && v.t <= n.end;
      const h = Math.max(4, rh - 1);
      const chosen = picked && n === (ghost || picked);
      ctx.globalAlpha = now || chosen ? 1 : v.t > n.end ? 0.35 : 0.72;
      ctx.fillStyle = theme.stem;
      ctx.beginPath(); ctx.roundRect(x, y(n.midi) + (rh - h) / 2, w, h, Math.min(3, h / 3)); ctx.fill();
      ctx.globalAlpha = 1;
      if (chosen) { ctx.strokeStyle = theme.ink; ctx.lineWidth = 2; ctx.stroke(); }
      if (labels && rh >= 11 && w > 24) {
        v.font(Math.min(13, rh - 1)); ctx.fillStyle = theme.paper; ctx.textAlign = 'left';
        ctx.fillText(key.note(n.midi), x + 4, y(n.midi) + rh / 2 + 0.5);
      }
    }
  });
  // Keyboard
  for (let m = lo; m <= hi; m++) {
    ctx.fillStyle = active.has(m) ? theme.stem : isBlack(m) ? theme.ink : theme.paper;
    ctx.fillRect(0, y(m), isBlack(m) ? left * 0.6 : left - 1, rh);
    if (!isBlack(m)) {
      if ([0, 5].includes(m % 12)) { ctx.fillStyle = theme.soft; ctx.fillRect(0, y(m) + rh - 0.5, left - 1, 1); }
      if (m % 12 === 0 || active.has(m)) {
        v.font(11); ctx.textAlign = 'right';
        ctx.fillStyle = active.has(m) ? theme.paper : theme.ink;
        ctx.fillText(key.note(m), left - 5, y(m) + rh / 2 + 0.5);
      }
    }
  }
  ctx.fillStyle = theme.line; ctx.fillRect(left - 1, top, 1, bottom - top);
}

function drawTab(v) {
  const { ctx, left, rh: gap, y, theme, scene: { tab, tuning, picked, ghost } } = v;
  const n = tuning.open.length, chosen = picked && (ghost || picked);
  const size = Math.max(14, Math.min(24, gap * 0.62));

  for (let s = 0; s < n; s++) {
    ctx.fillStyle = theme.line; ctx.fillRect(left, y(s) - 0.5, v.W, 1);
    v.font(15); ctx.fillStyle = theme.soft; ctx.textAlign = 'center';
    ctx.fillText(tuning.names[s], left / 2, y(s) + 1);
  }
  scrolling(v, () => {
    barLines(v, y(0), y(n - 1));
    const list = v.editable(tab);
    for (const e of list) {
      const now = v.t >= e.start && v.t <= e.end;
      ctx.globalAlpha = now || e === chosen ? 0.55 : 0.22; ctx.fillStyle = e === chosen ? theme.ink : theme.stem;
      ctx.beginPath(); ctx.roundRect(v.x(e.start), y(e.s) - 4, Math.max(6, (e.end - e.start) * v.px - 3), 8, 4); ctx.fill();
      ctx.globalAlpha = 1;
    }
    v.font(size, 700); ctx.textAlign = 'center';
    for (const e of list) {
      const now = v.t >= e.start && v.t <= e.end, x = v.x(e.start);
      const w = ctx.measureText(e.f).width + 8, h = size + 3;
      ctx.fillStyle = e === chosen ? theme.ink : now ? theme.stem : theme.paper;
      ctx.beginPath(); ctx.roundRect(x - w / 2, y(e.s) - h / 2, w, h, 4); ctx.fill();
      ctx.fillStyle = now || e === chosen ? theme.paper : v.t > e.end ? theme.soft : theme.ink;
      ctx.fillText(e.f, x, y(e.s) + 1.5);
    }
  });
}

/** One five-line staff. `mid` is the staff row (see Key.spell) of the bottom line. */
function staffLines(v, bottomY, gap, clef) {
  const { ctx, left, theme, scene: { key } } = v;
  for (let i = 0; i < 5; i++) { ctx.fillStyle = theme.line; ctx.fillRect(10, bottomY - i * gap - 0.5, v.W, 1); }
  ctx.fillStyle = theme.ink; ctx.textAlign = 'left';
  if (clef === 'drums') { ctx.fillRect(22, bottomY - gap * 3, 5, gap * 2); ctx.fillRect(32, bottomY - gap * 3, 5, gap * 2); return; }
  drawClef(ctx, clef, 12, bottomY, gap);
  ctx.font = `600 ${gap * 1.35}px ${CLEF_FONT}`;
  signatureRows(key, clef).forEach(({ row, alter }, i) => {
    ctx.fillText(alter > 0 ? '♯' : '♭', 14 + gap * 2 + i * gap * 0.55, bottomY - row * gap / 2);
  });
  ctx.fillStyle = theme.line; ctx.fillRect(left - 1, bottomY - gap * 4, 1, gap * 4);
}

export const BOTTOM_ROW = { treble: 5 * 7 + 2, bass: 3 * 7 + 4 }; // E4 and G2

export function signatureRows(key, clef) {
  const sharps = [8, 5, 9, 6, 3, 7, 4], flats = [4, 7, 3, 6, 2, 5, 1]; // rows above the treble bottom line
  return (key.fifths > 0 ? sharps : flats).slice(0, Math.abs(key.fifths))
    .map((row) => ({ row: row - (clef === 'bass' ? 2 : 0), alter: Math.sign(key.fifths) }));
}

function drawClef(ctx, clef, x, bottomY, gap) {
  ctx.save();
  ctx.textBaseline = 'alphabetic';
  ctx.font = `400 ${gap * 3.6}px ${CLEF_FONT}`;
  ctx.fillText(clef === 'bass' ? '𝄢' : '𝄞', x, bottomY - gap * (clef === 'bass' ? 0.72 : 0.1));
  ctx.restore();
}

function drawStaff(v) {
  const { part, notes } = v.scene, { clef } = PARTS[part];
  const mid = (v.top + v.bottom) / 2, space = v.bottom - v.top;
  if (clef === 'drums') return drawDrumStaff(v, mid, Math.min(24, space / 9));
  if (clef === 'grand') {
    const gap = Math.min(18, space / 17);
    staffNotes(v, notes.filter((n) => n.midi >= 60), 'treble', mid - gap * 2, gap);
    staffNotes(v, notes.filter((n) => n.midi < 60), 'bass', mid + gap * 6, gap);
    return;
  }
  const gap = Math.min(24, space / 11);
  staffNotes(v, notes, clef, mid + gap * 2, gap);
}

function staffNotes(v, notes, clef, bottomY, gap) {
  const { ctx, theme, scene: { key, labels, part } } = v, shift = PARTS[part].shift;
  staffLines(v, bottomY, gap, clef);
  scrolling(v, () => {
    barLines(v, bottomY - gap * 4, bottomY);
    for (const n of v.visible(notes)) {
      const { row: abs, step, alter } = key.spell(n.midi + shift), row = abs - BOTTOM_ROW[clef];
      const x = v.x(n.start), y = bottomY - row * gap / 2, now = v.t >= n.start && v.t <= n.end;
      ctx.fillStyle = theme.soft;
      for (let r = -2; r >= row; r -= 2) ctx.fillRect(x - gap * 0.95, bottomY - r * gap / 2 - 0.5, gap * 1.9, 1);
      for (let r = 10; r <= row; r += 2) ctx.fillRect(x - gap * 0.95, bottomY - r * gap / 2 - 0.5, gap * 1.9, 1);
      ctx.fillStyle = theme.stem; ctx.globalAlpha = now ? 0.5 : 0.2;
      ctx.beginPath(); ctx.roundRect(x, y - gap * 0.2, Math.max(4, (n.end - n.start) * v.px - 3), gap * 0.4, gap * 0.2); ctx.fill();
      ctx.globalAlpha = 1;
      ctx.fillStyle = now ? theme.stem : v.t > n.end ? theme.soft : theme.ink;
      ctx.beginPath(); ctx.ellipse(x, y, gap * 0.62, gap * 0.45, -0.35, 0, Math.PI * 2); ctx.fill();
      if (alter !== key.signature[step]) {
        ctx.font = `600 ${gap * 1.2}px ${CLEF_FONT}`; ctx.textAlign = 'right';
        ctx.fillText(alter > 0 ? '♯' : alter < 0 ? '♭' : '♮', x - gap * 0.75, y);
      }
      if (labels) {
        v.font(12, now ? 700 : 400); ctx.textAlign = 'center';
        ctx.fillText(key.note(n.midi), x, y + (row >= 4 ? -gap * 0.95 : gap));
      }
    }
  });
}

export const DRUM_ROWS = { crash: 10, ride: 8, hihat: 9, toms: 7, snare: 5, kick: 1 }; // staff rows above the bottom line
const HIT = 0.09;

function drawDrumStaff(v, mid, gap) {
  const { ctx, theme, scene: { drums } } = v, bottomY = mid + gap * 2;
  staffLines(v, bottomY, gap, 'drums');
  scrolling(v, () => {
    barLines(v, bottomY - gap * 4, bottomY);
    for (const piece of DRUMS) for (const time of drums[piece]) {
      if (time < v.t0 - 0.2 || time > v.t1 + 0.2) continue;
      const x = v.x(time), y = bottomY - DRUM_ROWS[piece] * gap / 2, now = v.t >= time && v.t - time < HIT;
      ctx.fillStyle = ctx.strokeStyle = now ? theme.stem : time < v.t ? theme.soft : theme.ink;
      if (piece === 'crash') ctx.fillRect(x - gap, y - 1, gap * 2, 1.5); // the ledger line it sits on
      drumHead(ctx, piece, x, y, gap * (now ? 0.62 : 0.5));
      ctx.fillRect(x + gap * 0.5, y - gap * 2.6, 1.5, gap * 2.6);
    }
  });
}

function drumHead(ctx, piece, x, y, r) {
  ctx.beginPath();
  if (CYMBALS.includes(piece)) {
    ctx.lineWidth = Math.max(1.6, r / 4);
    ctx.moveTo(x - r, y - r); ctx.lineTo(x + r, y + r); ctx.moveTo(x + r, y - r); ctx.lineTo(x - r, y + r); ctx.stroke();
  } else { ctx.ellipse(x, y, r * 1.2, r * 0.9, -0.35, 0, Math.PI * 2); ctx.fill(); }
}

function drawDrumGrid(v) {
  const { ctx, left, top, bottom, rh: h, theme, scene: { drumNames, picked, ghost } } = v;
  DRUMS.forEach((piece, i) => {
    if (i % 2 === 0) { ctx.fillStyle = theme.faint; ctx.fillRect(left, top + i * h, v.W, h); }
    v.font(15); ctx.fillStyle = theme.ink; ctx.textAlign = 'left';
    ctx.fillText(drumNames[piece], 12, top + (i + 0.5) * h);
  });
  scrolling(v, () => {
    barLines(v, top, bottom);
    DRUMS.forEach((piece, i) => {
      const y = v.y(i), bar = Math.min(h * 0.62, 44);
      for (const hit of v.editable(v.scene.hits)) {
        if (hit.piece !== piece) continue;
        const time = hit.start, chosen = picked && hit === (ghost || picked);
        const now = v.t >= time && v.t - time < HIT, past = time < v.t - HIT;
        ctx.globalAlpha = past && !chosen ? 0.35 : 1; ctx.fillStyle = theme.stem;
        const w = now ? 13 : 8, hh = now ? bar + 8 : bar;
        ctx.beginPath(); ctx.roundRect(v.x(time) - 1, y - hh / 2, w, hh, 3); ctx.fill();
        ctx.globalAlpha = 1;
        if (chosen) { ctx.strokeStyle = theme.ink; ctx.lineWidth = 2.5; ctx.stroke(); }
      }
    });
  });
}
