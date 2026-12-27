/* StemVision studio: wires the page, the audio engine and the notation together. */
import { History, hitKey, holdPlaces, joined, moveChord, moveTo, putChord, putHit, putNote, redivide, removeNotes, shiftNote, snapTime, stretchNote, targetsOf } from './edit.js';
import { Engine } from './engine.js';
import { lang, setLang, songLanguages, t, translatePage } from './i18n.js';
import { NEEDLE, chordAt, drawLive, layout, noteAt } from './live.js';
import { CHORDS, DRUMS, Grid, Key, MAX_FRET, PARTS, ROOTS, TUNINGS, detectTuning, fingering, lyricPhrases, mergeRepeats, quantize, splitChord, transposeSong } from './music.js';
import { buildMusicXml } from './musicxml.js';
import { TRIPLET, BEAT, Feel, attacks, findFeel } from './rhythm.js';
import { buildScore } from './score.js';

const $ = (id) => document.getElementById(id);
function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === 'data') Object.assign(el.dataset, v);
    else if (k in el) el[k] = v;
    else el.setAttribute(k, v);
  }
  el.append(...children.filter((c) => c != null));
  return el;
}
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
const clockExact = (s) => { const c = Math.round(s * 100); return `${Math.floor(c / 6000)}:${String(Math.floor(c / 100) % 60).padStart(2, '0')}.${String(c % 100).padStart(2, '0')}`; };
const songName = (file) => {
  const name = file.replace(/\.[a-z0-9]{2,5}$/i, '').replace(/_/g, ' ').replace(/\s+/g, ' ').trim();
  return (name.includes(' ') ? name : name.replace(/-/g, ' ').trim()) || file; // "my-song-name" was made for a web address
};
/** What a song is called: the name given by hand, or else one made from the file name. */
const nameOf = (song) => (song.title ? [song.artist, song.title].filter(Boolean).join(' – ') : songName(song.filename));
const PART_ORDER = ['vocals', 'guitar', 'bass', 'drums', 'piano', 'other'];
const LIVE = ['roll', 'tab', 'staff', 'grid'];
const modesOf = (part) => ({ vocals: ['lyrics', 'roll', 'staff'], drums: ['grid', 'staff'], guitar: ['tab', 'staff', 'roll'], bass: ['tab', 'staff', 'roll'] }[part] || ['roll', 'staff']).concat('score', 'list');

// ---------------------------------------------------------------- state

const PREFS = 'stemvision_studio';
const prefs = {
  countIn: false, zoom: 6, labels: true, merge: true, snap: true, dark: false, perLine: 0, scoreKind: 'both', volume: 1, backing: { clicks: 'count', format: 'mp3' },
  trainer: { from: 60, to: 100, step: 5, every: 1 },
  modes: {}, closedFolders: [], tuning: { guitar: 'auto', bass: 'auto' }, position: { guitar: 'auto', bass: 'auto' }, songs: {},
  ...JSON.parse(localStorage.getItem(PREFS) || '{}'),
};
const savePrefs = () => localStorage.setItem(PREFS, JSON.stringify(prefs));

let shift = 0; // semitones that `project` and the sound are above the saved song
let project = null, parts = [], part = 'vocals';
let grid, key, phrases = [], cache = {}, theme = null;
let mix = {}, loop = null, loopOn = false, lastTime = 0;
let editing = false, picked = null, ghost = null; // `picked` is one of project.notes, `ghost` a note while it is dragged
let score = null, drawn = {}; // `drawn` remembers what is on screen, so unchanged things are not touched each frame

const engine = new Engine({ onEnded: () => { refreshPlay(); invalidate(); }, onPeaks: (peaks) => { if (engine.playing) showPeaks(peaks); }, onSpeed: () => showSpeed() });
const mode = () => { const m = modesOf(part); return m.includes(prefs.modes[part]) ? prefs.modes[part] : m[0]; };

async function api(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(typeof body.detail === 'string' ? body.detail : `HTTP ${res.status}`);
  }
  return res.json();
}

let toastTimer;
function toast(text, action, onAction) {
  $('toast').replaceChildren(h('span', {}, text), ...(action ? [h('button', { className: 'btn lit', onclick: () => { $('toast').replaceChildren(); onAction(); } }, action)] : []));
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $('toast').replaceChildren(), action ? 15000 : 5000);
}

// ---------------------------------------------------------------- opening a song

async function openProject(id) {
  let next;
  await saving; // or this could load the song as it was before the latest edit
  try { next = await api(`/api/projects/${id}`); } catch (err) { toast(t('error', { msg: err.message })); return; }
  engine.pause();
  shift = prefs.songs[id]?.shift || 0;
  project = transposeSong(next, shift);
  engine.setPitch(shift); showShift();
  editing = false; picked = null; edits.clear();
  history.replaceState(null, '', `#${id}`);
  parts = PART_ORDER.filter((p) => project.stems.includes(p));
  if (!parts.includes(part)) part = parts[0];
  mix = Object.fromEntries(parts.map((p) => [p, { volume: 1, mute: false, solo: false }]));
  loop = null; loopOn = false; lastTime = 0;
  setTrainer(null);
  $('empty').hidden = true; $('studio').hidden = false;
  showName();
  $('total').textContent = clock(project.duration);
  readSong();
  buildMixer();
  applyMix();
  showLoop();
  showPart();

  $('play').disabled = true;
  const status = (n, total) => { $('barNow').textContent = ''; $('total').textContent = t('loading', { n, total }); };
  status(0, parts.length);
  try {
    await engine.load(project, status);
  } catch (err) {
    if (err.name !== 'AbortError') toast(t('loadFailed', { msg: err.message }));
    return;
  }
  $('total').textContent = clock(project.duration);
  $('play').disabled = false;
  drawn = {};
  invalidate();
}

/** Everything derived from the analysis: call again when the analysis or the bar settings change. */
function readSong() {
  grid = new Grid(project, prefs.songs[project.id]);
  key = new Key(project.key);
  phrases = lyricPhrases(project.lyrics);
  cache = {};
  engine.setBeats(grid.beats.map((time, i) => ({ time, accent: i % grid.perBar === 0 })), grid.perBar);
  $('songFacts').textContent = [key.name, `${project.bpm} BPM`].filter(Boolean).join(' · ');
  drawn = {};
}

const cached = (name, make) => (cache[name] ??= make());
const beatSec = () => 60 / (project.bpm > 40 ? project.bpm : 120);
const notesOf = (p) => cached(`notes ${p}`, () => {
  const raw = project.notes?.[p] || [];
  return prefs.merge ? mergeRepeats(raw, beatSec()) : raw.map((n) => ({ ...n, src: [n] }));
});
/** How each beat is divided in a part: into sixteenths, triplets or swung eighths. Parts share what they hear. */
const HOW = ['auto', 'plain', 'triplets', 'swing']; // the setting is kept as a place in this list
const feelOf = (p) => cached('feel all', () => findFeel(grid, Object.fromEntries(parts
  .map((x) => [x, attacks(x === 'drums' ? hitsOf() : notesOf(x))]).filter(([, a]) => a.length)), HOW[prefs.songs[project.id]?.feel] || 'auto'))[p] || new Feel(grid);
const quantOf = (p) => cached(`quant ${p}`, () => (p === 'drums'
  ? DRUMS.flatMap((piece) => (project.drums?.[piece] || []).map((time) => {
    const q0 = feelOf(p).tickAt(time);
    return { piece, start: time, q0, q1: feelOf(p).step(q0, 1) };
  }))
  : quantize(notesOf(p), feelOf(p), false)));
const autoTuning = (p) => cached(`auto ${p}`, () => detectTuning(p, notesOf(p)));
const tuningOf = (p) => TUNINGS[p][TUNINGS[p][prefs.tuning[p]] ? prefs.tuning[p] : autoTuning(p)];
const tabOf = (p) => cached(`tab ${p}`, () => fingering(quantize(notesOf(p), feelOf(p), prefs.snap), tuningOf(p), prefs.position[p]));
const hitsOf = () => cached('hits drums', () => DRUMS.flatMap((piece) => drumsOf()[piece].map((start) => ({ piece, start, end: start + 0.09, src: [hitKey(piece, start)] }))).sort((a, b) => a.start - b.start));
const drumsOf = () => cached('all drums', () => Object.fromEntries(DRUMS.map((d) => [d, project.drums?.[d] || []])));
/** Keys shown on the piano roll: fixed for the whole song, so the picture never jumps. */
const rangeOf = (p) => cached(`range ${p}`, () => {
  const m = notesOf(p).map((n) => n.midi).sort((a, b) => a - b);
  if (!m.length) return [48, 72];
  let lo = m[Math.floor(m.length * 0.005)] - 1, hi = m[Math.ceil(m.length * 0.995) - 1] + 1;
  for (const n of notesOf(p)) if (n.edited) { lo = Math.min(lo, n.midi - 1); hi = Math.max(hi, n.midi + 1); }
  while (hi - lo < 16) { lo--; hi++; }
  return [lo, hi];
});

// ---------------------------------------------------------------- the sheet

function showPart() {
  if (!canEdit()) { editing = false; picked = null; }
  const m = mode(), live = LIVE.includes(m), fretted = !!PARTS[part].fretted;
  $('parts').replaceChildren(...parts.map((p) => h('button', {
    role: 'tab', 'aria-selected': String(p === part), tabIndex: p === part ? 0 : -1, data: { part: p }, onclick: () => selectPart(p),
  }, t(p))));
  $('paper').dataset.part = part;
  $('modes').replaceChildren(...modesOf(part).map((id) => h('button', {
    'aria-pressed': String(id === m), onclick: () => { prefs.modes[part] = id; savePrefs(); showPart(); },
  }, t(`m_${id}`))));

  $('fretTools').hidden = !fretted;
  if (fretted) {
    $('tuningSel').replaceChildren(
      h('option', { value: 'auto' }, t('auto', { name: TUNINGS[part][autoTuning(part)].label })),
      ...Object.entries(TUNINGS[part]).map(([id, v]) => h('option', { value: id }, v.label)));
    $('tuningSel').value = prefs.tuning[part];
    $('positionSel').replaceChildren(...[['auto', 'posAuto'], ['low', 'posLow'], ['mid', 'posMid']].map(([v, k]) => h('option', { value: v }, t(k))));
    $('positionSel').value = prefs.position[part];
  }
  $('updateBtn').hidden = !grid.approximate && project.chord_version >= 5; // CHORD_VERSION in pipeline.py
  $('editNotesBtn').hidden = editing;
  $('editNotesBtn').textContent = t(part === 'drums' ? 'editHits' : 'editNotes');
  $('editLyricsBtn').hidden = $('hearLyricsBtn').hidden = part !== 'vocals';
  $('printBtn').hidden = m !== 'score';
  for (const el of $('viewMenu').querySelectorAll('[data-for]')) {
    el.hidden = !el.dataset.for.split(' ').every((c) => ({ live, score: m === 'score', fretted }[c]));
  }
  showExports();
  for (const lane of $('stems').children) lane.classList.toggle('open', lane.dataset.part === part);

  $('live').hidden = !live; $('score').hidden = m !== 'score'; $('list').hidden = m !== 'list'; $('lyrics').hidden = m !== 'lyrics';
  $('page').classList.toggle('scrolls', !live);
  $('page').scrollTop = 0;
  score = null;
  let empty = '';
  if (m === 'lyrics') { if (!phrases.length) empty = t(project.warnings?.includes('lyrics_failed') ? 'lyricsFailed' : 'noLyrics'); showLyrics(); }
  else if (!quantOf(part).length) empty = t('noNotes');
  if (m === 'score') showScore();
  if (m === 'list') showList();
  $('nothing').textContent = empty;
  if (editing) $('nothing').textContent = '';
  else if (live && empty) $('live').hidden = true;
  showEditBar();
  drawn = {};
  invalidate();
}
function selectPart(p) { if (p !== part) picked = null; part = p; showPart(); }

/** Saves a file made in the browser. */
function saveFile(blob, name) {
  const url = URL.createObjectURL(blob);
  h('a', { href: url, download: name }).click();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}
/** The parts as they look in the full score, with the same choice of staff and TAB. */
function downloadScore(list) {
  $('exportMenu').open = false;
  const written = list.filter((p) => quantOf(p).length).map((p) => {
    const kind = PARTS[p].fretted ? prefs.scoreKind : 'staff';
    return {
      part: p, name: t(p), feel: feelOf(p), notes: quantOf(p), staff: kind !== 'tab', showTab: kind !== 'staff', ...(kind !== 'staff' && { tab: tabOf(p), tuning: tuningOf(p) }),
      words: p === 'vocals' ? phrases.flatMap((x) => x.words) : null,
    };
  });
  if (!written.length) { toast(t('noNotes')); return; }
  const xml = buildMusicXml({
    title: project.title || songName(project.filename), artist: project.artist, date: new Date().toISOString().slice(0, 10),
    grid, key, swing: t('swing'), bpm: project.bpm, chords: project.chords, sections: project.sections, parts: written,
  });
  saveFile(new Blob([xml], { type: 'application/vnd.recordare.musicxml+xml' }), `${nameOf(project)} - ${list.length > 1 ? t('exScore') : t(part)}.musicxml`.replace(/[<>:"/\\|?*]+/g, '_'));
}

const firstBarLine = () => grid.beats.find((b, i) => b >= 0 && i % grid.perBar === 0);
function showExports() {
  const file = `/api/projects/${project.id}/export`, name = { part: t(part) };
  $('exports').replaceChildren(...[
    h('button', { className: 'btn lit', onclick: openBacking }, t('backingOpen')),
    h('a', { className: 'btn', href: `${file}/wav/${part}`, download: '' }, t('exWav', name)),
    project.midi_files?.includes(part) && h('a', { className: 'btn', href: `${file}/midi/${part}?per_bar=${grid.perBar}&downbeat=${firstBarLine().toFixed(3)}&transpose=${shift}`, download: '' }, t('exMidi', name)),
    quantOf(part).length && h('button', { className: 'btn', onclick: () => downloadScore([part]) }, t('exXml', name)),
    h('button', { className: 'btn', onclick: () => downloadScore(parts) }, t('exXmlAll')),
    project.lyrics?.length && h('a', { className: 'btn', href: `${file}/lrc`, download: '' }, t('exLrc')),
    h('button', { className: 'btn', onclick: () => backUp([project.id]) }, t('backupSong')),
  ].filter(Boolean));
}

function readTheme() {
  const css = getComputedStyle($('paper')), v = (n) => css.getPropertyValue(`--${n}`).trim();
  theme = { paper: v('page'), ink: v('ink'), soft: v('soft'), line: v('line'), faint: v('faint'), needle: v('needle'), stems: Object.fromEntries(PART_ORDER.map((p) => [p, v(p)])) };
}

function liveScene() {
  const m = mode();
  return cached(`scene ${part} ${m}`, () => ({
    mode: m, part, grid, key, labels: prefs.labels,
    notes: part === 'drums' ? [] : notesOf(part),
    tab: m === 'tab' ? tabOf(part) : null, tuning: m === 'tab' ? tuningOf(part) : null,
    range: m === 'roll' ? rangeOf(part) : null, drums: drumsOf(), hits: m === 'grid' ? hitsOf() : null,
    drumNames: Object.fromEntries(DRUMS.map((d) => [d, t(`d_${d}`)])),
    chords: project.chords || [], phrases,
  }));
}

function showLyrics() {
  $('lyrics').replaceChildren(...phrases.map((p) => h('p', {}, ...p.words.flatMap((w) => [
    h('span', { onclick: () => seek(w.start) }, w.word), ' ',
  ]))));
}

const scoreWidth = () => clamp($('page').clientWidth, 400, 1120);
function showScore() {
  const fretted = !!PARTS[part].fretted, kind = fretted ? prefs.scoreKind : 'staff';
  const tab = fretted ? tabOf(part) : null;
  score = buildScore({
    width: scoreWidth(), part, grid, feel: feelOf(part), swing: t('swing'), key, notes: quantOf(part), tab, tuning: fretted ? tuningOf(part) : null,
    staff: kind !== 'tab', showTab: kind !== 'staff', labels: prefs.labels, perLine: prefs.perLine,
    chords: project.chords || [], words: part === 'vocals' && phrases.length ? phrases.flatMap((p) => p.words) : null,
  });
  const cursor = h('div', { className: 'cursor' });
  score.cursor = cursor;
  score.elements = score.systems.map((s) => {
    const el = h('div', { className: 'system' });
    el.innerHTML = s.svg; // built and escaped by score.js
    el.onclick = (e) => {
      const box = el.getBoundingClientRect(), x = ((e.clientX - box.left) / box.width) * score.width - s.x0;
      const bar = clamp(Math.floor(x / s.barW), 0, score.perLine - 1);
      seek(feelOf(part).timeAt((s.bar + bar + clamp((x - bar * s.barW - s.pad) / (s.barW - s.pad - 4), 0, 0.99)) * grid.perBar * BEAT));
    };
    return el;
  });
  $('score').replaceChildren(
    h('header', {}, h('h2', {}, nameOf(project)), h('span', {}, [t(part), key.name, `${project.bpm} BPM`, fretted ? tuningOf(part).label : ''].filter(Boolean).join(' · '))),
    ...score.elements);
}

const place = (time) => { const b = Math.max(0, grid.beatAt(time) + 0.02); return `${Math.floor(b / grid.perBar) + 1}.${Math.floor(b % grid.perBar) + 1}`; };
const placeHit = (time) => { const q = feelOf('drums').tickAt(time), beat = Math.floor(q / BEAT); return `${Math.floor(beat / grid.perBar) + 1}.${(beat % grid.perBar) + 1}${{ 3: '¼', 4: '⅓', 6: '½', 8: '⅔', 9: '¾' }[q % BEAT] || ''}`; };
function showList() {
  const fretted = !!PARTS[part].fretted;
  const rows = part === 'drums'
    ? quantOf('drums').slice().sort((a, b) => a.start - b.start).map((n) => [n.start, t(`d_${n.piece}`)])
    : (fretted ? tabOf(part) : notesOf(part)).map((n) => [n.start, key.note(n.midi), `${(n.end - n.start).toFixed(2)} ${t('sec')}`, ...(fretted ? [tuningOf(part).names[n.s], n.f] : [])]);
  const heads = ['c_bar', 'c_time', ...(part === 'drums' ? ['c_hit'] : ['c_note', 'c_length', ...(fretted ? ['c_string', 'c_fret'] : [])])];
  $('list').replaceChildren(...(rows.length ? [h('table', {},
    h('thead', {}, h('tr', {}, ...heads.map((k) => h('th', { scope: 'col' }, t(k))))),
    h('tbody', { onclick: (e) => { const row = e.target.closest('tr'); if (row) seek(Number(row.dataset.time)); } },
      ...rows.map(([time, name, ...rest]) => h('tr', { data: { time } },
        h('td', {}, place(time)), h('td', {}, clockExact(time)), h('td', {}, h('b', {}, name)), ...rest.map((x) => h('td', {}, String(x)))))))] : []));
}

// ---------------------------------------------------------------- mixer

function buildMixer() {
  $('stems').replaceChildren(...parts.map((p) => {
    const m = mix[p], label = { part: t(p) };
    const toggle = (k, letter) => h('button', {
      className: `ms ${k}`, title: t(k, label), 'aria-label': t(k, label), 'aria-pressed': String(m[k]), onclick: () => { m[k] = !m[k]; applyMix(); },
    }, letter);
    return h('div', { className: 'lane', data: { part: p } },
      h('div', { className: 'strip' },
        h('button', { className: 'name', onclick: () => selectPart(p) }, h('span', {}, t(p)), h('i')),
        toggle('mute', 'M'), toggle('solo', 'S'),
        h('input', { type: 'range', min: 0, max: 150, value: m.volume * 100, 'aria-label': t('volumeOf', label), oninput: (e) => { m.volume = e.target.value / 100; applyMix(); } }),
        h('div', { className: 'meter' }, h('div'))),
      h('div', { className: 'wave', onclick: (e) => seek(timeAtX(e)) }, h('canvas')));
  }));
  drawRuler();
  drawWaves();
}
const laneOf = (p) => $('stems').querySelector(`[data-part="${p}"]`);

function applyMix() {
  const anySolo = parts.some((p) => mix[p].solo);
  for (const p of parts) {
    const m = mix[p], on = !m.mute && (!anySolo || m.solo), lane = laneOf(p);
    engine.setGain(p, on ? m.volume : 0);
    lane.classList.toggle('off', !on);
    lane.querySelector('.mute').setAttribute('aria-pressed', m.mute);
    lane.querySelector('.solo').setAttribute('aria-pressed', m.solo);
  }
}

function showPeaks(peaks) {
  for (const p of parts) {
    const bar = laneOf(p)?.querySelector('.meter div');
    if (bar) bar.style.transform = `scaleY(${clamp(1 + Math.log10((peaks[p] || 0) + 1e-6) / 2.2, 0, 1)})`;
  }
}

function drawWaves() {
  const dpr = window.devicePixelRatio || 1;
  for (const lane of $('stems').children) {
    const cv = lane.querySelector('canvas'), peaks = project.waveforms?.[lane.dataset.part] || [];
    const W = (cv.width = Math.round(cv.clientWidth * dpr)), H = (cv.height = Math.round(cv.clientHeight * dpr));
    if (!W || !peaks.length) continue;
    const ctx = cv.getContext('2d'), w = W / peaks.length;
    ctx.fillStyle = getComputedStyle(lane).getPropertyValue('--stem');
    // Square root keeps quiet parts visible next to loud ones
    peaks.forEach((v, i) => { const y = Math.max(dpr / 2, Math.sqrt(v) * H * 0.46); ctx.fillRect(i * w, H / 2 - y, Math.max(1, w - 0.4), y * 2); });
  }
}

function drawRuler() {
  const every = [1, 2, 4, 8, 16, 32].find((n) => $('ruler').clientWidth / (grid.bars / n) > 34) || 32;
  const marks = [];
  for (let b = 0; b < grid.bars; b += every) {
    const time = grid.barTime(b);
    if (time >= 0 && time < project.duration) marks.push(h('span', { style: `left:${(time / project.duration) * 100}%` }, String(b + 1)));
  }
  $('ruler').replaceChildren(...marks);
  showSections();
}

function timeAtX(e) {
  const box = $('overlay').getBoundingClientRect();
  return clamp((e.clientX - box.left) / box.width, 0, 1) * project.duration;
}

// Drag across the bar numbers to loop those bars; a plain click just jumps there
$('ruler').onpointerdown = (e) => {
  if (e.button) return;
  const from = timeAtX(e), x0 = e.clientX, el = $('ruler');
  let dragged = false;
  el.setPointerCapture(e.pointerId);
  el.onpointermove = (ev) => {
    if (!dragged && Math.abs(ev.clientX - x0) < 5) return;
    dragged = true;
    const to = timeAtX(ev), a = grid.barAt(Math.min(from, to)), b = grid.barAt(Math.max(from, to)) + 1;
    setLoop({ a: Math.max(0, grid.barTime(a)), b: Math.min(project.duration, grid.barTime(b)) }, true);
  };
  el.onpointerup = el.onpointercancel = (ev) => {
    el.onpointermove = el.onpointerup = el.onpointercancel = null;
    if (!dragged && ev.type === 'pointerup') seek(from);
    else if (dragged && (engine.time() < loop.a || engine.time() >= loop.b)) seek(loop.a);
  };
};

// ---------------------------------------------------------------- transport

function refreshPlay() {
  $('play').classList.toggle('playing', engine.playing);
  $('play').title = t(engine.playing ? 'pause' : 'play');
  $('play').setAttribute('aria-label', $('play').title);
  if (!engine.playing) showPeaks({});
}
function togglePlay() {
  if (!project || $('play').disabled) return;
  if (engine.playing) engine.pause();
  else engine.play().catch((err) => { engine.playing = false; refreshPlay(); toast(t('error', { msg: err.message })); });
  refreshPlay();
  invalidate();
}
function seek(time) {
  if (!project) return;
  engine.seek(time);
  invalidate();
}
function stepBar(dir) {
  const now = engine.time(), beat = grid.beatAt(now) / grid.perBar;
  // Shortly after a bar line, "previous" means the bar before, not the same bar again
  const bar = dir > 0 ? Math.floor(beat + 0.02) + 1 : Math.ceil(beat - 0.3) - 1;
  seek(Math.max(0, grid.barTime(clamp(bar, 0, grid.bars - 1))));
}
/** Moves the open song to another key: sound, notes, TAB and chords. The saved song keeps its own key. */
function setShift(semitones) {
  if (!project || Math.abs(semitones) > 7 || semitones === shift) return;
  project = transposeSong(project, semitones - shift);
  shift = semitones;
  (prefs.songs[project.id] ??= {}).shift = shift; savePrefs();
  picked = null; edits.clear(); // the steps in there belong to the other key
  engine.setPitch(shift); showShift();
  const top = $('page').scrollTop;
  refreshSong();
  $('page').scrollTop = top;
}
function showShift() {
  $('keyNow').textContent = shift > 0 ? `+${shift}` : String(shift).replace('-', '−');
  $('keyNow').setAttribute('aria-pressed', shift !== 0);
  $('keyDown').disabled = shift <= -7; $('keyUp').disabled = shift >= 7;
}
function setSpeed(v) {
  engine.setSpeed(clamp(Math.round(v * 20) / 20, 0.3, 1.5));
  showSpeed();
}
function showSpeed() {
  const tr = engine.trainer;
  $('speed').textContent = `${Math.round(engine.speed * 100)}%`;
  $('speed').setAttribute('aria-pressed', engine.speed !== 1);
  $('speedCap').textContent = tr ? t('speedTo', { n: Math.round(tr.to * 100) }) : t('speed');
  $('trainer').setAttribute('aria-pressed', !!tr);
  $('trainer').title = t(tr ? 'trainerStop' : 'trainerTitle');
}

function setLoop(next, on) {
  loop = next; loopOn = !!next && on;
  if (!loopOn && engine.trainer) setTrainer(null);
  engine.setLoop(loopOn ? loop : null);
  showLoop();
}
function showLoop() {
  const area = $('loopArea');
  area.hidden = !loop;
  $('loopOn').setAttribute('aria-pressed', loopOn);
  $('loopOn').disabled = $('loopClear').disabled = !loop;
  $('loopCap').textContent = t('loop');
  if (!loop) return;
  area.classList.toggle('idle', !loopOn);
  area.style.left = `${(loop.a / project.duration) * 100}%`;
  area.style.width = `${((loop.b - loop.a) / project.duration) * 100}%`;
  const a = grid.barAt(loop.a + 0.05) + 1, b = grid.barAt(loop.b - 0.05) + 1;
  $('loopCap').textContent = a === b ? t('loopBar', { a }) : t('loopBars', { a, b });
}
/** Loop edges land on the nearest beat, so the loop keeps time. */
function loopEdge(edge) {
  if (!project) return;
  const time = clamp(grid.timeAt(Math.round(grid.beatAt(engine.time()))), 0, project.duration);
  const bar = grid.perBar * beatSec();
  const next = edge === 'a' ? { a: time, b: loop && loop.b > time + 0.2 ? loop.b : Math.min(project.duration, time + bar) }
    : { a: loop && loop.a < time - 0.2 ? loop.a : Math.max(0, time - bar), b: time };
  if (next.b - next.a > 0.2) setLoop(next, true);
}
// ---------------------------------------------------------------- speed trainer

function setTrainer(trainer) { engine.setTrainer(trainer); showSpeed(); }
/** What the trainer repeats: the loop, or the section or four bars at the playhead. */
function trainerLoop() {
  if (loop) return loop;
  const now = engine.time(), i = sectionAt(now);
  if (i >= 0) return sectionSpan(i);
  const bar = grid.barAt(now + 0.05);
  return { a: Math.max(0, grid.barTime(bar)), b: Math.min(project.duration, grid.barTime(Math.min(grid.bars, bar + 4))) };
}
function toggleTrainer() {
  if (!project || $('play').disabled) return;
  if (engine.trainer) { setTrainer(null); return; }
  const span = trainerLoop(), i = sectionAt(engine.time());
  const what = i >= 0 ? `“${project.sections[i].name}”` : t('trBars', { a: grid.barAt(span.a + 0.05) + 1, b: grid.barAt(span.b - 0.05) + 1 });
  $('trainerHint').textContent = loop ? t('trainerLoop') : t('trainerNoLoop', { what });
  const { from, step, every } = prefs.trainer;
  const fill = (id, values, value, text = (n) => `${n}%`) => {
    $(id).replaceChildren(...values.map((n) => h('option', { value: n }, text(n))));
    $(id).value = values.includes(value) ? value : values[0];
  };
  const speeds = Array.from({ length: 25 }, (_, n) => 30 + n * 5);
  const fillTo = () => fill('trTo', speeds.filter((n) => n > Number($('trFrom').value)), prefs.trainer.to);
  fill('trFrom', speeds.slice(0, -1), from);
  fillTo();
  $('trFrom').onchange = fillTo;
  fill('trStep', [5, 10, 15, 20], step);
  fill('trEvery', [1, 2, 3, 4], every, (n) => (n === 1 ? t('trEach') : t('trEveryN', { n })));
  $('trainerDlg').showModal();
}
$('trainerForm').onsubmit = () => {
  const v = (id) => Number($(id).value);
  prefs.trainer = { from: v('trFrom'), to: v('trTo'), step: v('trStep'), every: v('trEvery') };
  savePrefs();
  const { from, to, step, every } = prefs.trainer;
  setLoop(trainerLoop(), true);
  seek(loop.a);
  setSpeed(from / 100);
  setTrainer({ to: to / 100, step: step / 100, every });
  if (!engine.playing) togglePlay();
};

// ---------------------------------------------------------------- sections

const sectionAt = (time) => (project.sections || []).findLastIndex((s) => s.start <= time + 0.02);
const sectionSpan = (i) => ({ a: project.sections[i].start, b: project.sections[i + 1]?.start ?? project.duration });
function showSections() {
  $('sections').replaceChildren(...(project.sections || []).map((s, i) => {
    const { a, b } = sectionSpan(i);
    return h('button', { title: s.name, onclick: () => goToSection(i), style: `left:${(a / project.duration) * 100}%;width:calc(${((b - a) / project.duration) * 100}% - 1px)` }, s.name);
  }));
  $('sectionEdit').hidden = !project.sections?.length;
  $('sectionFind').hidden = !!project.sections?.length;
  delete drawn.section;
  invalidate();
}
/** Jumps there and moves the loop along, so the Loop button repeats this section. */
function goToSection(i) { setLoop(sectionSpan(i), loopOn); seek(loop.a); }

/** One row of the editor. A row whose bar is not changed keeps its exact start. */
function sectionRow({ start, name }) {
  const bar = grid.barAt(start + 0.05) + 1;
  const barIn = h('input', { type: 'number', min: 1, max: grid.bars, value: bar, required: true, 'aria-label': t('sectionStart') });
  const nameIn = h('input', { type: 'text', maxLength: 40, value: name, placeholder: t('sectionName'), 'aria-label': t('sectionName'), required: true });
  nameIn.setAttribute('list', 'sectionNames');
  const row = h('div', { className: 'section-row' }, h('span', {}, t('c_bar')), barIn, nameIn,
    h('button', { type: 'button', className: 'btn', onclick: () => row.remove() }, t('del')));
  row.read = () => ({ start: Number(barIn.value) === bar ? start : Math.max(0, grid.barTime(Number(barIn.value) - 1)), name: nameIn.value.trim() || t('section') });
  row.nameIn = nameIn;
  return row;
}
function openSections(add) {
  if (!project) return;
  const rows = (project.sections || []).map(sectionRow);
  $('sectionNames').replaceChildren(...t('sectionNames').split(', ').map((value) => h('option', { value })));
  $('sectionsError').textContent = $('sectionsFound').textContent = '';
  guessing(false);
  $('sectionRows').replaceChildren(...rows);
  $('sectionsDlg').showModal();
  if (add) addSection();
}
function guessing(busy) { $('sectionGuess').disabled = busy; $('sectionGuess').textContent = t(busy ? 'sectionGuessing' : 'sectionGuess'); }
/** Fills the editor with what the server hears. Nothing changes before it is saved. */
async function guessSections() {
  const { id } = project;
  guessing(true);
  $('sectionsError').textContent = $('sectionsFound').textContent = '';
  try {
    const { sections } = await api(`/api/projects/${id}/suggest-sections?per_bar=${grid.perBar}&downbeat=${firstBarLine().toFixed(3)}`);
    if (project?.id !== id || !$('sectionsDlg').open) return;
    const count = (kind) => sections.filter((s) => s.kind === kind).length, seen = {};
    const name = ({ kind }) => { seen[kind] = (seen[kind] || 0) + 1; return count(kind) > 1 ? `${t(`se_${kind}`)} ${seen[kind]}` : t(`se_${kind}`); };
    if (sections.length > 1) $('sectionRows').replaceChildren(...sections.map((s) => sectionRow({ start: s.start, name: name(s) })));
    $('sectionsFound').textContent = t(sections.length > 1 ? 'sectionsFound' : 'sectionsNone');
  } catch (err) { $('sectionsError').textContent = t('error', { msg: err.message }); }
  guessing(false);
}
/** A new row for the bar that is playing. If one starts there already: that one, or with `more` a row 8 bars after the last. */
function addSection(more) {
  let start = Math.max(0, grid.barTime(grid.barAt(engine.time() + 0.05)));
  const rows = [...$('sectionRows').children];
  let row = rows.find((r) => Math.abs(r.read().start - start) < 0.05);
  if (row && more) {
    const last = grid.barAt(Math.max(...rows.map((r) => r.read().start)) + 0.05);
    start = Math.max(0, grid.barTime(Math.min(grid.bars - 1, last + 8)));
    row = null;
  }
  if (!row) {
    row = sectionRow({ start, name: '' });
    const next = rows.find((r) => r.read().start > start);
    if (next) next.before(row); else $('sectionRows').append(row);
  }
  row.nameIn.focus();
}
$('sectionsForm').onsubmit = async (e) => {
  e.preventDefault();
  const { id } = project, byStart = new Map([...$('sectionRows').children].map((r) => r.read()).map((s) => [s.start.toFixed(2), s]));
  try {
    const { sections } = await api(`/api/projects/${id}/sections`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ sections: [...byStart.values()] }) });
    if (project?.id === id) { project.sections = sections; showSections(); }
  } catch (err) { $('sectionsError').textContent = t('error', { msg: err.message }); return; }
  $('sectionsDlg').close();
  toast(t('sectionsSaved'));
};

function setCountIn(on) { prefs.countIn = on; savePrefs(); engine.setCountIn(on); $('countIn').setAttribute('aria-pressed', on); }
function setClick(on) { engine.setClick(on); $('click').setAttribute('aria-pressed', on); }

// ---------------------------------------------------------------- drawing each frame

let frame = 0;
function invalidate() { if (!frame) frame = requestAnimationFrame(render); }

/** Writes to the page only when the value changed since the last frame. */
function put(id, value, write) { if (drawn[id] !== value) { drawn[id] = value; write(value); } }

function render() {
  frame = 0;
  if (!project) return;
  const now = engine.time();
  $('played').style.transform = `translateX(${(now / project.duration) * $('overlay').clientWidth}px)`;
  put('now', clock(now), (v) => { $('now').textContent = v; });
  if (engine.ready) {
    const beat = Math.max(0, grid.beatAt(now) + 0.01);
    put('bar', engine.counted !== null ? t('counting', { n: Math.max(1, engine.counted) }) : `${t('bar', { n: Math.floor(beat / grid.perBar) + 1 })}.${Math.floor(beat % grid.perBar) + 1}`, (v) => { $('barNow').textContent = v; });
  }

  put('section', sectionAt(now), (v) => { [...$('sections').children].forEach((el, i) => el.classList.toggle('now', i === v)); });
  const chords = project.chords || [];
  const ci = chords.findIndex((c) => now >= c.start && now < c.end);
  const current = ci >= 0 ? key.chord(chords[ci].chord) : '';
  const upcoming = chords.find((c) => c.start > now && key.chord(c.chord) && key.chord(c.chord) !== current);
  put('chord', current, (v) => { $('chordNow').textContent = v || '–'; });
  put('next', upcoming ? key.chord(upcoming.chord) : '–', (v) => { $('chordNext').textContent = v; });
  for (const p of parts) {
    if (p === 'drums') continue;
    const names = notesOf(p).filter((n) => now >= n.start && now <= n.end).slice(0, 3).map((n) => key.note(n.midi)).join(' ');
    put(`note ${p}`, names, (v) => { laneOf(p).querySelector('i').textContent = v; });
  }

  const m = mode();
  if (LIVE.includes(m) && !$('live').hidden) {
    if (!theme) readTheme();
    drawLive($('live'), { ...liveScene(), picked: shownNote(), ghost }, now, prefs.zoom, { ...theme, stem: theme.stems[part] });
  } else if (m === 'lyrics') followLyrics(now);
  else if (m === 'score' && score?.systems.length) followScore(now);

  lastTime = now;
  if (engine.playing) invalidate();
}

let handsOff = 0; // do not pull the page back while someone is scrolling it themselves
for (const type of ['wheel', 'touchmove', 'pointerdown']) $('page').addEventListener(type, () => { handsOff = performance.now() + 4000; }, { passive: true });
function follow(el) {
  if (!engine.playing && Math.abs(engine.time() - lastTime) < 0.01) return;
  if (performance.now() < handsOff) return;
  const page = $('page'), box = el.getBoundingClientRect(), view = page.getBoundingClientRect();
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
  page.scrollTo({ top: page.scrollTop + box.top - view.top - view.height * 0.22, behavior: calm ? 'auto' : 'smooth' });
}

function followLyrics(now) {
  let i = phrases.findLastIndex((p) => now >= p.start - 0.15);
  if (i >= 0 && now > phrases[i].end + 2.5) i = -1;
  const lines = $('lyrics').children;
  put('line', i, () => {
    for (const el of $('lyrics').querySelectorAll('.on')) el.classList.remove('on');
    if (i >= 0) { lines[i].classList.add('on'); follow(lines[i]); }
  });
  if (i < 0) return;
  const words = phrases[i].words, w = words.findLastIndex((x) => now >= x.start - 0.04);
  put('word', `${i} ${w} ${now > words[w]?.end + 0.1}`, () => {
    [...lines[i].children].forEach((el, j) => { el.className = j < w ? 'sung' : j === w ? (now <= words[w].end + 0.1 ? 'now' : 'sung') : ''; });
  });
}

function followScore(now) {
  const beat = Math.max(0, feelOf(part).written(now) / BEAT), bar = Math.floor(beat / grid.perBar);
  const i = clamp(Math.floor(bar / score.perLine), 0, score.systems.length - 1), s = score.systems[i];
  put('system', i, () => { score.elements[i].append(score.cursor); follow(score.elements[i]); });
  const x = s.x0 + (bar - s.bar) * s.barW + s.pad + (beat / grid.perBar - bar) * (s.barW - s.pad - 4);
  score.cursor.style.left = `${clamp((x / score.width) * 100, 0, 100)}%`;
}

// ---------------------------------------------------------------- note editor

const edits = new History();
const canEdit = () => ['tab', 'roll', 'grid'].includes(mode());
const inGrid = () => mode() === 'grid';
const contentOf = (p) => (p === 'drums' ? drumsOf() : project.notes[p] || []);
const inTab = () => mode() === 'tab';
const shownNotes = () => (inGrid() ? hitsOf() : inTab() ? tabOf(part) : notesOf(part));
/** The selected note as it is on screen now. */
const shownNote = () => (editing && picked && shownNotes().find((n) => n.src.includes(picked))) || null;
const songBusy = () => [...jobs.values()].some((j) => (j.projectId === project.id || j.songs?.includes(project.id)) && !j.failed);

function startEditing() {
  if (!project) return;
  if (songBusy()) { toast(t('eBusy')); return; }
  if (!canEdit()) { prefs.modes[part] = part === 'drums' ? 'grid' : PARTS[part].fretted ? 'tab' : 'roll'; savePrefs(); }
  editing = true;
  showPart();
}
function stopEditing() { editing = false; picked = null; showPart(); }

function showEditBar() {
  $('editBar').hidden = !editing;
  $('page').classList.toggle('editing', editing);
  if (!editing) return;
  const n = shownNote(), tab = inTab();
  const facts = n && (inGrid() ? { drum: t(`d_${n.piece}`), bar: placeHit(n.start) } : { note: key.note(n.midi), bar: place(n.start), string: tab && tuningOf(part).names[n.s], fret: n.f });
  $('editWhat').textContent = n ? t(tab ? 'ePickedTab' : inGrid() ? 'ePickedHit' : 'ePicked', facts) : t(tab ? 'eHintTab' : inGrid() ? 'eHintGrid' : 'eHintRoll');
  $('editTools').hidden = !n;
  $('stringTools').hidden = !tab;
  $('lengthTools').hidden = inGrid();
  $('noteTriplet').setAttribute('aria-pressed', !!n && feelOf(part).kind(Math.floor((inGrid() ? feelOf(part).tickAt(n.start) : feelOf(part).startOf(n)) / BEAT)) === TRIPLET);
  $('pitchCap').textContent = t(tab ? 'c_fret' : inGrid() ? 'c_hit' : 'ePitch');
  $('noteAdd').textContent = t(inGrid() ? 'eAddHit' : 'eAdd');
  $('noteAdd').title = t('eAddHint');
  $('pitchDown').textContent = inGrid() ? '↓' : '−'; $('pitchUp').textContent = inGrid() ? '↑' : '+';
  $('undo').disabled = !edits.done.length; $('redo').disabled = !edits.undone.length;
  showSaveState();
}

function useNotes(p, notes, pick) {
  if (p === 'bass' || p === 'drums') { (prefs.songs[project.id] ??= {}).phase ??= grid.phase; savePrefs(); } // bar 1 was found from these: keep it
  if (p === 'drums') project.drums = notes; else project.notes = { ...project.notes, [p]: notes };
  for (const name of Object.keys(cache)) if (name.split(' ')[1] === p || !/^(notes|auto|range|all|hits) /.test(name)) delete cache[name]; // the rhythm of one part counts for the others
  picked = pick; part = p;
  saveNotes(p);
  showPart();
}
function commit(notes, pick, join) {
  if (songBusy()) { toast(t('eBusy')); return; }
  const before = contentOf(part);
  edits.add({ part, before, after: notes, pickedBefore: picked, pickedAfter: pick }, join);
  useNotes(part, notes, pick);
}
function undo(redo) {
  if (songBusy()) return;
  const step = redo ? edits.redo() : edits.undo();
  if (step?.part === 'chords') useChords(redo ? step.after : step.before);
  else if (step) useNotes(step.part, redo ? step.after : step.before, redo ? step.pickedAfter : step.pickedBefore);
}

/** Changes the selected note. change(note) returns its new values, or nothing when that is not possible. */
function changeNote(change, join) {
  const n = shownNote();
  if (!n) return;
  const targets = targetsOf(n, picked), old = joined(targets);
  if (inTab()) old.string = n.s; // stays on the string it is shown on
  const next = change(old, n);
  if (!next || ['midi', 'start', 'end', 'string'].every((k) => next[k] === old[k])) return;
  if (!inTab() && next.midi !== old.midi) delete next.string;
  const { notes, note } = putNote(project.notes[part], targets, next);
  commit(held(notes, { time: n.start }, note), note, join);
  if (next.midi !== old.midi) hear(next.midi);
}
const held = (notes, was, note) => (inTab()
  ? holdPlaces(notes, tabOf(part), [was, note && { time: prefs.snap ? snapTime(feelOf(part), note.start) : note.start, string: note.string }].filter(Boolean)) : notes);
const hear = (midi) => midi != null && engine.pluck(midi).catch(() => {});
const onString = (note, s) => { const f = note.midi - tuningOf(part).open[s]; return f >= 0 && f <= MAX_FRET; };
/** The same for the selected drum hit: change({ piece, start }) returns where it goes. */
function changeHit(change, join) {
  const n = shownNote(), next = n && change({ piece: n.piece, start: n.start, end: n.start });
  if (!next || (next.piece === n.piece && next.start === n.start)) return;
  const { drums, key: at } = putHit(drumsOf(), n, next);
  commit(drums, at, join);
  if (next.piece !== n.piece) offerRun(n, next.piece, at);
}
/** After one hit went to another drum: the hits played on with it often belong there too. */
function offerRun(hit, to, at) {
  const near = 2.1 * beatSec(), row = drumsOf()[hit.piece], run = [];
  for (let last = hit.start, i = row.findIndex((x) => x > last); i >= 0 && i < row.length && row[i] - last < near; i++) run.push(last = row[i]);
  for (let last = hit.start, i = row.findLastIndex((x) => x < last); i >= 0 && last - row[i] < near; i--) run.push(last = row[i]);
  if (run.length < 2) return;
  const step = edits.done.at(-1);
  toast(t('eRun', { n: run.length, from: t(`d_${hit.piece}`) }), t('eRunDo', { to: t(`d_${to}`) }), () => {
    if (edits.done.at(-1) !== step || part !== 'drums') return; // something else was changed since
    commit(run.reduce((drums, start) => putHit(drums, { piece: hit.piece, start }, { piece: to, start }).drums, drumsOf()), at);
  });
}
const otherDrum = (piece, step) => DRUMS[DRUMS.indexOf(piece) - step]; // the list starts with the top row
const movePitch = (step, join) => (inGrid() ? changeHit((o) => otherDrum(o.piece, step) && { ...o, piece: otherDrum(o.piece, step) }, join) : changeNote((o) => {
  const next = { ...o, midi: o.midi + step };
  return (inTab() ? onString(next, o.string) : next.midi >= 21 && next.midi <= 108) && next;
}, join));
const moveString = (step) => changeNote((o) => {
  for (let s = o.string + step; tuningOf(part).open[s] != null; s += step) if (onString(o, s)) return { ...o, string: s };
});
const moveNote = (step, join) => (inGrid() ? changeHit : changeNote)((o) => shiftNote(o, feelOf(part), step, project.duration), join);
const sizeNote = (step, join) => !inGrid() && changeNote((o) => stretchNote(o, feelOf(part), step, project.duration), join);
function deleteNote() {
  const n = shownNote();
  if (n && inGrid()) commit(putHit(drumsOf(), n, null).drums, null);
  else if (n) commit(held(removeNotes(project.notes[part], targetsOf(n, picked)), { time: n.start }), null);
}

/** Makes the beat of the selected note a triplet, or straight again, by moving its notes. The rhythm is then found from them. */
function toggleTriplet() {
  const n = shownNote();
  if (!n) return;
  const feel = feelOf(part), placed = (x) => (inGrid() ? feel.tickAt(x.start) : feel.startOf(x));
  const from = (inGrid() ? hitsOf() : notesOf(part)).map((x) => ({ x, q: placed(x) })), mine = (from.find(({ x }) => x.src.some((s) => n.src.includes(s))) || from[0]).q;
  const beat = Math.floor(mine / BEAT), here = from.filter(({ q }) => Math.floor(q / BEAT) === beat);
  const places = redivide(here.map(({ q }) => q % BEAT), feel.kind(beat) !== TRIPLET);
  if (!places) { toast(t('eNoTriplet')); return; }
  const ends = [...new Set(places.values()), BEAT], at = (place) => Math.round(grid.timeAt(beat + place / BEAT) * 1000) / 1000;
  let list = contentOf(part), pick = null;
  for (const { x, q } of here) {
    const place = places.get(q % BEAT), start = at(place), next = at(ends.find((p) => p > place));
    if (inGrid()) { const r = putHit(list, x, { piece: x.piece, start }); list = r.drums; if (x.src.includes(picked)) pick = r.key; continue; }
    const old = joined(x.src), long = feel.endOf(x) >= (beat + 1) * BEAT;
    const r = putNote(list, x.src, { ...old, start, end: long ? Math.max(old.end, next) : next });
    list = r.notes; if (x.src.some((s) => n.src.includes(s))) pick = r.note;
  }
  commit(pick && !inGrid() ? held(list, { time: n.start }, { ...pick, string: n.s ?? pick.string }) : list, pick);
}

let typed = null; // the fret digit typed last, in case a second one follows
function typeFret(digit) {
  const two = typed && typed.note === picked && performance.now() - typed.at < 1200 && typed.fret * 10 + digit;
  const join = !!two && two <= MAX_FRET, fret = join ? two : digit;
  const before = picked;
  changeNote((o) => ({ ...o, midi: tuningOf(part).open[o.string] + fret }), join && typed.changed);
  typed = { note: picked, fret, changed: picked !== before, at: performance.now() };
}

/** `spot` is { midi }, in TAB also { string }, and { piece } for drums. A note that is already there is selected instead. */
function addNote(time, spot) {
  time = clamp(prefs.snap ? snapTime(feelOf(part), time) : time, 0, project.duration - 0.05);
  const row = (n) => (inGrid() ? n.piece === spot.piece : inTab() ? n.s === spot.string : n.midi === spot.midi), list = shownNotes().filter(row);
  const there = list.find((n) => Math.abs(n.start - time) < 0.04);
  if (there) { pickNote(there); return; }
  if (inGrid()) { const { drums, key: at } = putHit(drumsOf(), null, { ...spot, start: time }); commit(drums, at); return; }
  const next = list.find((n) => n.start > time);
  const end = Math.min(grid.timeAt(grid.beatAt(time) + 0.5), next?.start ?? Infinity, project.duration);
  const { notes, note } = putNote(project.notes[part] || [], [], { ...spot, start: time, end });
  commit(held(notes, null, note), note);
  hear(note.midi);
}
const nearest = (list, time) => list.reduce((a, b) => (a && Math.abs(a.start - time) <= Math.abs(b.start - time) ? a : b), null);
function addHere() {
  const time = engine.time(), like = shownNote() || nearest(shownNotes(), time);
  engine.pause(); refreshPlay();
  // Next to notes that already sound there: the nearest free string, or the next free pitch up
  const at = prefs.snap ? snapTime(feelOf(part), time) : time, there = shownNotes().filter((n) => Math.abs(n.start - at) < 0.04);
  if (inGrid()) {
    const from = DRUMS.indexOf(like?.piece ?? 'kick'), free = DRUMS.filter((p) => !there.some((n) => n.piece === p));
    const piece = free.sort((a, b) => Math.abs(DRUMS.indexOf(a) - from) - Math.abs(DRUMS.indexOf(b) - from))[0];
    if (piece) addNote(time, { piece });
  } else if (inTab()) {
    const { open } = tuningOf(part), from = like?.s ?? 2;
    const string = open.map((_, s) => s).filter((s) => !there.some((n) => n.s === s)).sort((a, b) => Math.abs(a - from) - Math.abs(b - from))[0];
    if (string != null) addNote(time, { string, midi: open[string] + (like?.f ?? 0) });
  } else {
    let midi = like?.midi ?? Math.round((rangeOf(part)[0] + rangeOf(part)[1]) / 2);
    while (there.some((n) => n.midi === midi)) midi++;
    addNote(time, { midi });
  }
}

function pickNote(n) {
  if (!n?.src.includes(picked)) picked = n && (n.src.find((x) => !x.edited) || n.src[0]);
  if (n) hear(n.midi);
  showEditBar();
  invalidate();
}
function pickNext(step) {
  const list = shownNotes(), now = engine.time(), i = list.indexOf(shownNote());
  const next = i >= 0 ? list[i + step] : step > 0 ? list.find((n) => n.start >= now - 0.01) : list.findLast((n) => n.start < now);
  if (next) { pickNote(next); seek(next.start); }
}

/** A press on a note selects it; dragging moves it, or its end. Returns false when no note is there. */
function dragNote(e, x, y) {
  const cv = $('live'), at = engine.time(), scene = liveScene(), v = layout(cv, scene, at, prefs.zoom), hit = noteAt(v, scene, x, y);
  if (!hit) return false;
  engine.pause(); refreshPlay(); seek(at);
  pickNote(hit.note);
  const n = hit.note, old = inGrid() ? { piece: n.piece, start: n.start, end: n.start } : joined(targetsOf(n, picked)), row0 = v.rowAt(y), tab = inTab();
  let next = null;
  const snap = (time) => (prefs.snap ? snapTime(feelOf(part), time) : time);
  cv.onpointermove = (ev) => {
    const dx = ev.offsetX - x, dy = ev.offsetY - y;
    if (!next && Math.hypot(dx, dy) < 4) return;
    next = { ...old, string: tab ? n.s : old.string };
    if (hit.end) next.end = clamp(snap(old.end + dx / v.px), old.start + 0.05, project.duration);
    else {
      if (Math.abs(dx) > 5) Object.assign(next, moveTo(next, snap(old.start + dx / v.px), project.duration));
      const rows = Math.abs(dy) > Math.min(5, v.rh / 2) ? v.rowAt(ev.offsetY) - row0 : 0;
      if (inGrid()) next.piece = DRUMS[clamp(row0 + rows, 0, DRUMS.length - 1)];
      else if (!tab) next.midi = clamp(old.midi + rows, ...rangeOf(part));
      else if (tuningOf(part).open[n.s + rows] != null && onString(old, n.s + rows)) next.string = n.s + rows; // same pitch, other string
    }
    ghost = inGrid() ? { ...next, end: next.start + 0.09 } : { ...next, s: next.string, f: tab && next.midi - tuningOf(part).open[next.string] };
    if (tab && prefs.snap) { ghost.start = snapTime(feelOf(part), next.start); ghost.end = Math.max(ghost.start + 0.05, snapTime(feelOf(part), next.end)); }
    invalidate();
  };
  cv.onpointerup = cv.onpointercancel = (ev) => {
    cv.onpointermove = cv.onpointerup = cv.onpointercancel = null;
    ghost = null;
    if (next && ev.type === 'pointerup') (inGrid() ? changeHit : changeNote)(() => next);
    invalidate();
  };
  return true;
}

/** The last place in the rhythm that is not after `time`. */
const before = (time) => { const feel = feelOf(part), q = feel.tickAt(time); return feel.timeAt(feel.timeAt(q) > time + 1e-6 ? feel.step(q, -1) : q); };
let pressed = { at: -1e9, x: 0, y: 0 };
/** A click beside the notes: deselects, and the second one of a double-click adds a note. */
function clickEmpty(x, y) {
  const now = performance.now(), twice = now - pressed.at < 450 && Math.hypot(x - pressed.x, y - pressed.y) < 8;
  pressed = { at: twice ? -1e9 : now, x, y };
  if (!twice) { pickNote(null); return; }
  const scene = liveScene(), v = layout($('live'), scene, engine.time(), prefs.zoom), time = v.timeAt(x), row = v.rowAt(y);
  if (x < v.left) return;
  if (inGrid()) { if (y >= v.top && y <= v.bottom) addNote(time, { piece: DRUMS[row] }); return; }
  if (!inTab()) { addNote(prefs.snap ? before(time) : time, { midi: row }); return; }
  addNote(time, { string: row, midi: tuningOf(part).open[row] + (nearest(tabOf(part).filter((n) => n.s === row), time)?.f ?? 0) });
}

/** Returns true when the key did something in the editor. */
function editKey(e) {
  const digit = /^(?:Digit|Numpad)(\d)$/.exec(e.code), step = { ArrowUp: 1, ArrowDown: -1, ArrowRight: 1, ArrowLeft: -1 }[e.code];
  if (digit && inTab()) { typeFret(Number(digit[1])); return true; }
  if (e.code === 'Comma' || e.code === 'Period') { pickNext(e.code === 'Period' ? 1 : -1); return true; }
  if (e.code === 'KeyN') { addHere(); return true; }
  if (!shownNote()) return false;
  if (e.code === 'KeyT') { toggleTriplet(); return true; }
  if (e.code === 'Delete' || e.code === 'Backspace') deleteNote();
  else if (!step) return false;
  else if (e.code === 'ArrowLeft' || e.code === 'ArrowRight') (e.shiftKey ? sizeNote : moveNote)(step, e.repeat);
  else if (e.shiftKey && inTab()) moveString(-step);
  else movePitch(step, e.repeat);
  return true;
}

// ---------------------------------------------------------------- chord editor

function useChords(chords) {
  project.chords = chords;
  for (const name of Object.keys(cache)) if (name.startsWith('scene')) delete cache[name];
  saveChords();
  const top = $('page').scrollTop;
  showPart();
  $('page').scrollTop = top;
}
function commitChords(chords, message) {
  if (songBusy()) { toast(t('eBusy')); return; }
  const before = project.chords || [];
  edits.add({ part: 'chords', before, after: chords });
  useChords(chords);
  const step = edits.done.at(-1);
  toast(message, t('undo'), () => { if (edits.done.at(-1) === step) undo(false); });
}
const placeHalf = (time) => place(time) + ((grid.beatAt(time) + 0.02) % 1 > 0.4 ? '½' : '');
const halfBeat = (time) => Math.max(0, grid.timeAt(Math.round(grid.beatAt(time) * 2) / 2));

/** Opens the editor for one chord, or for a gap between chords. */
function openChord(time) {
  if (!project || $('play').disabled) return;
  if (songBusy()) { toast(t('eBusy')); return; }
  let list = project.chords || [];
  if (!list.some((c) => time >= c.start && time < c.end)) { // a stretch without any chord: treat it as one
    const start = list.findLast((c) => c.end <= time)?.end ?? 0, end = list.find((c) => c.start > time)?.start ?? project.duration;
    list = putChord(list, start, end, 'N.C.');
  }
  const i = list.findIndex((c) => time >= c.start && time < c.end), c = list[i];
  if (!c) return;
  const now = halfBeat(engine.time()), within = now > c.start + 0.1 && now < c.end - 0.1;
  const same = list.filter((x) => x.chord === c.chord).length, old = splitChord(c.chord);
  const types = Object.keys(CHORDS);
  const typeName = (v) => ({ '': t('ch_major'), m: t('ch_minor'), 5: t('ch_power') }[v] ?? v.replace('b5', '♭5'));
  let start = c.start;

  $('chordRoot').replaceChildren(h('option', { value: '' }, t('chordNone')), ...ROOTS.map((r, pc) => h('option', { value: r }, key.pitchClass(pc))));
  $('chordRoot').value = old?.root ?? '';
  const order = ['', 'm', '5', '7', 'm7'], rest = types.filter((v) => !order.includes(v));
  $('chordType').replaceChildren(...[...order, ...rest].map((v) => h('option', { value: v }, typeName(v))));
  $('chordType').value = old?.type ?? '';
  $('chordHere').checked = $('chordAll').checked = false;
  $('chordHere').parentElement.hidden = !within;
  $('chordHereText').textContent = t('chordHere', { bar: placeHalf(now) });
  $('chordAll').parentElement.hidden = same < 2 || !old;
  $('chordAllText').textContent = t('chordAll', { name: key.chord(c.chord), n: same });
  $('chordRemove').hidden = !old;

  const chosen = () => ($('chordRoot').value ? $('chordRoot').value + $('chordType').value : 'N.C.');
  const show = () => {
    const here = $('chordHere').checked;
    $('chordHead').textContent = t('chordHead', { bar: placeHalf(here ? now : start) });
    $('chordPlace').textContent = placeHalf(here ? now : start);
    $('chordType').disabled = !$('chordRoot').value;
    $('chordEarlier').disabled = here || !i || start <= list[i - 1].start + 0.1;
    $('chordLater').disabled = here || start >= halfBeat(c.end - 0.3);
    $('chordAll').disabled = here;
    if (here) $('chordAll').checked = false;
  };
  const listen = () => {
    show();
    const root = ROOTS.indexOf($('chordRoot').value);
    if (root >= 0) engine.pluck(...CHORDS[$('chordType').value].map((n) => 48 + root + n)).catch(() => {});
  };
  const step = (d) => {
    const next = Math.max(0, grid.timeAt((Math.round(grid.beatAt(start) * 2) + d) / 2));
    if (next < c.end - 0.1 && next > (list[i - 1]?.start ?? -1) + 0.05) start = next;
    show();
  };
  $('chordRoot').onchange = $('chordType').onchange = listen;
  $('chordHere').onchange = show;
  $('chordEarlier').onclick = () => step(-1);
  $('chordLater').onclick = () => step(1);
  $('chordRemove').onclick = () => {
    $('chordDlg').close();
    commitChords(putChord(list, c.start, c.end, list[i - 1]?.chord ?? 'N.C.'), t('chordRemoved'));
  };
  $('chordForm').onsubmit = () => {
    const name = chosen(), here = $('chordHere').checked;
    let next = here || Math.abs(start - c.start) < 0.02 ? list : moveChord(list, i, start);
    if ($('chordAll').checked) for (const x of next.filter((x) => x.chord === c.chord)) next = putChord(next, x.start, x.end, name);
    next = putChord(next, here ? now : start, c.end, name);
    if (JSON.stringify(next) !== JSON.stringify(project.chords)) commitChords(next, t('chordSaved', { name: key.chord(name) || t('chordNone') }));
  };
  show();
  $('chordDlg').showModal();
  $('chordRoot').focus();
}

// Every change is saved right away, one request at a time. Only the newest version of a part is sent.
const unsaved = new Map(); // "song/part" -> notes, or "song/chords" -> chords
let saving = null, saveError = '';
// Songs are saved in their own key
function saveNotes(p) { unsaved.set(`${project.id}/${p}`, p === 'drums' ? project.drums : transposeSong({ notes: { [p]: project.notes[p] } }, -shift).notes[p]); sendNotes(); }
function saveChords() { unsaved.set(`${project.id}/chords`, transposeSong({ chords: project.chords }, -shift).chords); sendNotes(); }
function sendNotes() {
  if (!unsaved.size) return;
  if (saveError) $('toast').replaceChildren(); // the message about it
  saveError = '';
  saving ??= sendAll();
  showSaveState();
}
async function sendAll() {
  try {
    while (unsaved.size) {
      const [name, notes] = unsaved.entries().next().value, [id, p] = name.split('/');
      const [path, body] = p === 'chords' || p === 'drums' ? [p, { [p]: notes }] : [`notes/${p}`, { notes }];
      const answer = await api(`/api/projects/${id}/${path}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
      if (unsaved.get(name) === notes) unsaved.delete(name);
      if (project?.id === id) { Object.assign(project, answer); showExports(); }
    }
  } catch (err) {
    saveError = err instanceof TypeError ? t('offline') : err.message;
    toast(t('eSaveFailed', { msg: saveError }), t('retry'), sendNotes);
  }
  saving = null;
  showSaveState();
}
function showSaveState() {
  $('editState').textContent = saveError ? t('eNotSaved') : saving ? t('eSaving') : edits.done.length || edits.undone.length ? t('eSaved') : '';
  $('editState').disabled = !saveError;
}
addEventListener('beforeunload', (e) => { if (unsaved.size) e.preventDefault(); });

// ---------------------------------------------------------------- backing track

let backing = null; // stops the file being created when the window is closed
function openBacking() {
  $('exportMenu').open = false;
  $('backingParts').replaceChildren(...parts.map((p) => h('label', { className: 'check' }, h('input', { type: 'checkbox', value: p, checked: p !== part }), t(p))));
  const speeds = [...new Set([50, 60, 70, 75, 80, 85, 90, 95, 100, 105, 110, 120, Math.round(engine.speed * 100)])].sort((a, b) => a - b);
  $('backingSpeed').replaceChildren(...speeds.map((n) => h('option', { value: n }, `${n}%`)));
  $('backingSpeed').value = Math.round(engine.speed * 100);
  $('backingRange').replaceChildren(h('option', { value: 'all' }, t('backingAll')), ...(loop ? [h('option', { value: 'loop' }, $('loopCap').textContent)] : []));
  $('backingRange').value = loopOn ? 'loop' : 'all';
  $('backingClicks').value = prefs.backing.clicks; $('backingFormat').value = prefs.backing.format;
  $('backingError').textContent = '';
  backingBusy(false);
  $('backingDlg').showModal();
}
function backingBusy(busy) { $('backingGo').disabled = busy; $('backingGo').textContent = t(busy ? 'backingBusy' : 'backingGo'); }
$('backingDlg').onclose = () => backing?.abort();
$('backingForm').onsubmit = async (e) => {
  e.preventDefault();
  const chosen = [...$('backingParts').querySelectorAll('input:checked')].map((x) => x.value);
  if (!chosen.length) { $('backingError').textContent = t('backingNoParts'); return; }
  prefs.backing = { clicks: $('backingClicks').value, format: $('backingFormat').value };
  savePrefs();
  const order = {
    ...prefs.backing, transpose: shift, gains: Object.fromEntries(chosen.map((p) => [p, mix[p].volume])), speed: $('backingSpeed').value / 100,
    per_bar: grid.perBar, downbeat: firstBarLine(), ...($('backingRange').value === 'loop' && loop ? { start: loop.a, end: loop.b } : {}),
  };
  const { signal } = (backing = new AbortController());
  $('backingError').textContent = '';
  backingBusy(true);
  try {
    const res = await fetch(`/api/projects/${project.id}/export/backing`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(order), signal });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || `HTTP ${res.status}`);
    const name = /filename\*=utf-8''([^;]+)/i.exec(res.headers.get('content-disposition'))?.[1], plain = /filename="([^"]+)"/.exec(res.headers.get('content-disposition'))?.[1];
    saveFile(await res.blob(), name ? decodeURIComponent(name) : plain || `track.${order.format}`);
    $('backingDlg').close();
    toast(t('backingDone'));
  } catch (err) {
    if (err.name !== 'AbortError') $('backingError').textContent = err instanceof TypeError ? t('offline') : t('error', { msg: err.message });
  }
  backingBusy(false);
};

// ---------------------------------------------------------------- library

let songs = [], folders = []; // a song's `folder` is the id of one of these, or null
let draggedSong = null;
const megabytes = (bytes) => (bytes >= 1e9 ? t('gb', { n: (bytes / 1e9).toFixed(1) }) : t('mb', { n: Math.round(bytes / 1e6) }));
async function loadSongs() {
  const library = await api('/api/projects');
  songs = library.projects;
  folders = library.folders.sort((a, b) => a.name.localeCompare(b.name, lang, { numeric: true, sensitivity: 'base' }));
  showSongs();
  return songs;
}
/** Buttons of a row in the library. Delete asks once more, in place. */
function rowActions(name, del, sure, buttons) {
  const box = h('div', { className: 'row' });
  const idle = () => box.replaceChildren(...buttons, h('button', { className: 'btn', 'aria-label': `${t('del')}: ${name}`, onclick: ask }, t('del')));
  const ask = () => {
    const keep = h('button', { className: 'btn', onclick: idle }, t('keep'));
    box.replaceChildren(h('button', { className: 'btn danger', onclick: del }, sure), keep);
    keep.focus();
  };
  idle();
  return box;
}
function songRow(s) {
  const name = nameOf(s);
  const row = h('div', { className: `song-row${s.id === project?.id ? ' current' : ''}`, draggable: folders.length > 0 },
    h('button', { className: 'open', title: s.filename, onclick: () => { $('libraryDlg').close(); openProject(s.id); } },
      h('strong', {}, name),
      h('small', {}, [clock(s.duration), `${s.bpm} BPM`, new Key(s.key).name, megabytes(s.size), s.copy && t('copyMark')].filter(Boolean).join(' · '))),
    rowActions(name, () => deleteSong(s.id), t('delSure'), [
      h('button', { className: 'btn', title: t('moveTo'), 'aria-label': `${t('moveTo')}: ${name}`, onclick: () => openMove(s) }, h('span', { className: 'icon-folder' })),
      h('button', { className: 'btn', title: t('again'), 'aria-label': `${t('again')}: ${name}`, onclick: () => openAgain([s.id]) }, h('span', { className: 'icon-again' })),
      h('button', { className: 'btn', 'aria-label': `${t('rename')}: ${name}`, onclick: () => openName(s) }, t('renameShort')),
    ]));
  row.ondragstart = (e) => { draggedSong = s; e.dataTransfer.effectAllowed = 'move'; e.dataTransfer.setData('text/plain', name); row.classList.add('moving'); };
  row.ondragend = () => { draggedSong = null; row.classList.remove('moving'); };
  return row;
}
/** Lets songs be dropped on `el`, to go into the folder `id` (null: out of any folder). */
function takesSongs(el, id) {
  const fits = () => draggedSong && draggedSong.folder !== id;
  el.ondragover = (e) => { if (fits()) { e.preventDefault(); el.classList.add('drop-here'); } };
  el.ondragleave = (e) => { if (!el.contains(e.relatedTarget)) el.classList.remove('drop-here'); };
  el.ondrop = (e) => { if (fits()) { e.preventDefault(); el.classList.remove('drop-here'); moveSong(draggedSong, id); } };
  return el;
}
function showSongs() {
  const q = $('search').value.trim().toLowerCase();
  const found = songs.filter((s) => `${nameOf(s)} ${s.filename}`.toLowerCase().includes(q));
  const groups = folders.map((f) => {
    const all = songs.filter((s) => s.folder === f.id), inside = found.filter((s) => s.folder === f.id);
    if (q && !inside.length) return null;
    const open = !!q || !prefs.closedFolders.includes(f.id); // a search looks into closed folders too
    const toggle = () => {
      prefs.closedFolders = open ? [...prefs.closedFolders, f.id] : prefs.closedFolders.filter((id) => id !== f.id);
      savePrefs(); showSongs();
      $('songs').querySelector(`[data-folder="${f.id}"] .toggle`).focus();
    };
    const el = h('section', { className: 'folder', 'data-folder': f.id },
      h('div', { className: 'folder-head' },
        h('button', { className: 'toggle', 'aria-expanded': open, disabled: !!q, onclick: toggle }, h('strong', {}, f.name), h('small', {}, t('folderSongs', { n: all.length }))),
        rowActions(f.name, () => deleteFolder(f), t('folderDelSure'), [
          h('button', { className: 'btn', 'aria-label': `${t('folderRename')}: ${f.name}`, onclick: () => openFolder(f) }, t('renameShort'))])),
      ...(open ? inside.map(songRow) : []), ...(open && !all.length ? [h('p', {}, t('folderEmpty'))] : []));
    return takesSongs(el, f.id);
  }).filter(Boolean);
  const loose = found.filter((s) => !s.folder).map(songRow);
  $('songs').replaceChildren(...groups, takesSongs(h('section', { className: 'loose' }, ...loose), null));
  const total = (key) => songs.reduce((n, s) => n + s[key], 0), free = total('can_free');
  $('diskUse').textContent = songs.length ? t('diskUse', { size: megabytes(total('size')) }) : '';
  $('backupAllBtn').hidden = !songs.length;
  $('againAllBtn').hidden = songs.length < 2 || [...jobs.values()].some((j) => j.kind === 'again' && !j.failed);
  $('shrinkBtn').hidden = !free || [...jobs.values()].some((j) => j.kind === 'shrink');
  $('shrinkText').textContent = t('shrinkText', { size: megabytes(free) });
  if (!found.length && (q || !folders.length)) $('songs').append(h('p', {}, q ? t('noMatch', { q: $('search').value.trim() }) : t('noSongs')));
}
function showName() {
  $('songTitle').textContent = document.title = nameOf(project);
  $('songTitle').title = project.filename;
}
function openName(song) {
  // A file is often called "Artist - Title"
  const [artist, title] = song.title ? [song.artist, song.title] : /^(.+?) [-–] (.+)$/.exec(songName(song.filename))?.slice(1) || ['', songName(song.filename)];
  $('titleIn').value = title; $('artistIn').value = artist;
  $('nameHint').textContent = t('nameHint', { file: song.filename });
  $('nameError').textContent = '';
  $('nameForm').onsubmit = async (e) => {
    e.preventDefault();
    try {
      const name = await api(`/api/projects/${song.id}/name`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ title: $('titleIn').value, artist: $('artistIn').value }) });
      Object.assign(song, name);
      if (project?.id === song.id) { Object.assign(project, name); showName(); if (mode() === 'score') showPart(); }
    } catch (err) { $('nameError').textContent = t('error', { msg: err.message }); return; }
    $('nameDlg').close();
    showSongs();
    toast(t('renamed'));
  };
  $('nameDlg').showModal();
  $('titleIn').select();
}
const postJson = (path, body) => api(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });

async function moveSong(song, id) {
  try {
    await postJson(`/api/projects/${song.id}/folder`, { folder: id });
    await loadSongs();
    const to = folders.find((f) => f.id === id);
    toast(to ? t('movedTo', { name: to.name }) : t('movedOut'));
  } catch (err) { toast(t('error', { msg: err.message })); }
}
function openMove(song) {
  const choice = (name, id) => h('button', { className: `btn${id === song.folder ? ' lit' : ''}`, 'aria-pressed': id === song.folder, onclick: () => { $('moveDlg').close(); if (id !== song.folder) moveSong(song, id); } }, name);
  if (!folders.length) { openFolder(null, song); return; } // nothing to choose from yet
  $('moveSong').textContent = nameOf(song);
  $('moveChoices').replaceChildren(choice(t('folderNone'), null), ...folders.map((f) => choice(f.name, f.id)),
    h('button', { className: 'btn', onclick: () => { $('moveDlg').close(); openFolder(null, song); } }, `${t('folderNew')}…`));
  $('moveDlg').showModal();
}
/** Asks for the name of a new folder, or of `folder`. A new one gets `song` right away, if given. */
function openFolder(folder, song) {
  $('folderHead').textContent = t(folder ? 'folderRename' : 'folderNew');
  $('folderIn').value = folder?.name || '';
  $('folderError').textContent = '';
  $('folderForm').onsubmit = async (e) => {
    e.preventDefault();
    const name = $('folderIn').value.trim();
    if (!name) return;
    if (folders.some((f) => f.id !== folder?.id && f.name.toLowerCase() === name.toLowerCase())) { $('folderError').textContent = t('folderTaken'); return; }
    let made;
    try {
      made = await postJson(folder ? `/api/folders/${folder.id}` : '/api/folders', { name });
      if (!song) await loadSongs();
    } catch (err) { $('folderError').textContent = t('error', { msg: err.message }); return; }
    $('folderDlg').close();
    if (song) moveSong(song, made.id);
  };
  $('folderDlg').showModal();
  $('folderIn').select();
}
async function deleteFolder(folder) {
  try {
    await api(`/api/folders/${folder.id}`, { method: 'DELETE' });
    prefs.closedFolders = prefs.closedFolders.filter((id) => id !== folder.id); savePrefs();
    await loadSongs();
    toast(t('folderDeleted'));
  } catch (err) { toast(t('error', { msg: err.message })); showSongs(); }
}
async function deleteSong(id) {
  try {
    await api(`/api/projects/${id}`, { method: 'DELETE' });
    delete prefs.songs[id]; savePrefs();
    for (const name of unsaved.keys()) if (name.startsWith(`${id}/`)) unsaved.delete(name);
    if (project?.id === id) closeProject();
    await loadSongs();
    toast(t('deleted'));
  } catch (err) { toast(t('error', { msg: err.message })); showSongs(); }
}
function closeProject() {
  engine.pause();
  engine.abort?.abort();
  project = null;
  history.replaceState(null, '', location.pathname);
  $('songTitle').textContent = document.title = 'StemVision'; $('songFacts').textContent = '';
  $('studio').hidden = true; $('empty').hidden = false;
}
async function openLibrary() {
  $('search').value = '';
  $('libraryDlg').showModal();
  try { await loadSongs(); } catch { toast(t('offline')); }
}

// ---------------------------------------------------------------- adding a song

const jobs = new Map(); // id -> { name, message, progress, failed, el }
let file = null;
function chooseFile(f) { file = f || null; $('fileName').textContent = file ? file.name : t('pickFile'); $('startBtn').disabled = !file; }
function openNew(f) {
  if (isBackup(f)) { restore(f); return; }
  chooseFile(f); $('file').value = '';
  if ($('newDlg').open) return;
  // The best one by itself only where it costs neither a download nor a long wait
  $('whisper').value = prefs.lyricsModel || 'auto';
  $('newForm').elements.demucs.value = prefs.split || (hardware?.best_ready && hardware.cuda_available ? 'bs_roformer' : 'htdemucs_6s');
  $('newFolder').replaceChildren(h('option', { value: '' }, t('folderNone')), ...folders.map((x) => h('option', { value: x.id }, x.name)));
  $('newFolderField').hidden = !folders.length;
  $('newDlg').showModal();
}

const jobName = ({ name, projectId, kind }) => {
  if (kind === 'shrink') return t('shrinkName');
  if (kind === 'again' && !projectId) return t('againAll');
  const song = songs.find((s) => s.id === projectId);
  return song ? nameOf(song) : songName(name);
};
function showJob(id, change) {
  const job = jobs.get(id);
  if (!job) return;
  Object.assign(job, change);
  if (!job.el) {
    job.text = h('span'); job.button = h('button', { className: 'btn' });
    job.el = h('div', { className: 'job' }, h('strong', {}, jobName(job)), job.text, job.button);
    $('jobs').append(job.el);
  }
  job.el.classList.toggle('failed', !!job.failed);
  job.el.style.setProperty('--done', `${job.progress || 0}%`);
  job.text.textContent = job.message;
  job.button.textContent = t(job.failed ? 'dismiss' : job.cancelling ? 'cancelling' : 'cancelJob');
  job.button.disabled = !!job.cancelling && !job.failed;
  job.button.onclick = () => (job.failed ? dropJob(id) : job.cancel());
}
function dropJob(id) { jobs.get(id)?.el?.remove(); jobs.delete(id); }

function analyze(f) {
  const form = new FormData();
  const options = {
    demucs_model: $('newForm').elements.demucs.value, whisper_model: $('whisper').value, language: $('sungIn').value,
    use_gpu: $('gpu').checked && !$('gpu').disabled, ui_lang: lang, folder: $('newFolder').value,
  };
  prefs.split = options.demucs_model; prefs.lyricsModel = options.whisper_model; savePrefs();
  for (const [k, v] of Object.entries(options)) form.append(k, v);
  form.append('file', f);
  upload('/api/analyze', form, f.name, ({ job_id }) => trackJob({ job_id, filename: f.name }));
}
/** Sends a file with its progress shown like that of a job, then calls done(answer). */
function upload(path, form, name, done) {
  const id = `upload-${Date.now()}`, xhr = new XMLHttpRequest();
  jobs.set(id, { name, cancel: () => { xhr.abort(); dropJob(id); } });
  showJob(id, { message: t('uploading', { n: 0 }), progress: 0 });
  xhr.upload.onprogress = (e) => showJob(id, { message: e.loaded < e.total ? t('uploading', { n: Math.round((e.loaded / e.total) * 100) }) : t('opening') });
  xhr.onerror = () => showJob(id, { failed: true, message: t('offline') });
  xhr.onload = () => {
    let answer = {};
    try { answer = JSON.parse(xhr.responseText); } catch { /* not from our server code */ }
    if (xhr.status !== 200) { showJob(id, { failed: true, message: t(path === '/api/analyze' ? 'failed' : 'error', { msg: typeof answer.detail === 'string' ? answer.detail : `HTTP ${xhr.status}` }) }); return; }
    dropJob(id);
    done(answer);
  };
  xhr.open('POST', path);
  xhr.send(form);
}

function trackJob({ job_id: id, filename: name, kind, songs: many = [], project_id }) {
  if (many.length > 1) project_id = ''; // of these, the server tells the one it is at
  jobs.set(id, {
    name, kind, songs: many, projectId: project_id,
    cancel: () => { showJob(id, { cancelling: true }); api(`/api/jobs/${id}/cancel`, { method: 'POST' }).catch(() => showJob(id, { cancelling: false })); },
  });
  showJob(id, { message: '', progress: 2 });
  const poll = async () => {
    let job;
    try {
      const res = await fetch(`/api/jobs/${id}`);
      if (res.status === 404) { showJob(id, { failed: true, message: t('lost') }); return; }
      job = await res.json();
    } catch { showJob(id, { message: t('offline') }); setTimeout(poll, 3000); return; }
    if (job.status === 'done') {
      dropJob(id);
      api('/api/system').then((info) => { hardware = info; showHardware(); }).catch(() => {}); // a model may be there now
      loadSongs().catch(() => {});
      if (kind === 'shrink') toast(job.message);
      else if (kind === 'again') updated(job.songs.includes(project?.id) ? project.id : null, project_id ? t('updated', { name: jobName({ name, projectId: project_id }) }) : job.message);
      else if (kind === 'lyrics') heardAgain(project_id, name);
      else if (!project || !engine.playing) openProject(id);
      else toast(t('ready', { name: songName(name) }), t('open'), () => openProject(id));
    } else if (job.status === 'error') {
      if (job.cancelled) dropJob(id); else showJob(id, { failed: true, message: t('failed', { msg: job.error }) });
    } else { showJob(id, { message: job.message, progress: job.progress }); setTimeout(poll, 700); }
  };
  poll();
}

// ---------------------------------------------------------------- backups

const isBackup = (f) => /\.stemvision$/i.test(f?.name || '');
/** Downloads songs as one file; an empty list means all. */
async function backUp(ids) {
  $('exportMenu').open = false;
  await saving;
  if (unsaved.size) { toast(t('eSaveFailed', { msg: saveError })); return; } // it would miss the latest edits
  // A form post goes straight to disk, however large the file is. Only an error message lands in the frame.
  $('backupFrame').onload = () => {
    const text = $('backupFrame').contentDocument?.body?.textContent;
    if (!text) return;
    let msg = text;
    try { msg = JSON.parse(text).detail; } catch { /* plain text */ }
    toast(t('error', { msg }));
  };
  const form = h('form', { method: 'post', action: '/api/backup', target: 'backupFrame', hidden: true },
    h('input', { name: 'songs', value: JSON.stringify(ids) }), h('input', { name: 'settings', value: JSON.stringify(prefs.songs) }));
  document.body.append(form);
  form.submit();
  form.remove();
  toast(t('backupMaking'));
}
function restore(f) {
  $('libraryDlg').close(); // the progress shows on the main page
  const form = new FormData();
  form.append('file', f);
  upload('/api/restore', form, f.name, ({ token, songs: inside }) => {
    const here = inside.filter((s) => s.exists).length;
    if (!here) { addRestored(token, false); return; }
    let chosen = false;
    const choose = (copies) => () => { chosen = true; $('restoreDlg').close(); addRestored(token, copies); };
    $('restoreText').textContent = t('restoreText', { n: here, all: inside.length });
    $('restoreMissing').textContent = t(here < inside.length ? 'restoreMissing' : 'restoreNone');
    $('restoreMissing').onclick = here < inside.length ? choose(false) : () => $('restoreDlg').close();
    $('restoreCopies').onclick = choose(true);
    $('restoreDlg').onclose = () => { if (!chosen) api(`/api/restore/${token}`, { method: 'DELETE' }).catch(() => {}); };
    $('restoreDlg').showModal();
  });
}
async function addRestored(token, copies) {
  toast(t('restoring'));
  try {
    const { songs: added, failed } = await postJson(`/api/restore/${token}`, { copies });
    for (const s of added) if (Object.keys(s.settings).length) prefs.songs[s.id] = s.settings;
    savePrefs();
    await loadSongs();
    if (failed.length) toast(t('restoreFailed', { names: failed.join(', ') }));
    else if (!added.length) toast(t('restoredNone'));
    else toast(t('restored', { n: added.length }), t('open'), () => openProject(added[0].id));
    if (added.length && !project) openProject(added[0].id);
  } catch (err) { toast(t('error', { msg: err.message })); }
}

// ---------------------------------------------------------------- lyrics editor

/** Reads "1:05.30 words" rows. Keeps word timing wherever the words did not change. */
function parseLyrics(text) {
  const old = [...(project.lyrics || [])], lines = [];
  text.split('\n').forEach((raw, i) => {
    if (!raw.trim()) return;
    const m = /^\s*(\d+):(\d{1,2}(?:[.,]\d+)?)\s+(.*\S)\s*$/.exec(raw);
    if (!m) throw Object.assign(new Error(), { row: i + 1 });
    lines.push({ start: Number(m[1]) * 60 + Number(m[2].replace(',', '.')), text: m[3] });
  });
  lines.sort((a, b) => a.start - b.start);
  return lines.map((line, i) => {
    const at = old.findIndex((o) => Math.abs(o.start - line.start) < 0.006);
    const was = at >= 0 ? old[at] : old.find((o) => o.text === line.text);
    if (was && at >= 0 && was.text === line.text) return was;
    const words = line.text.split(/\s+/), shift = was ? line.start - was.start : 0;
    const limit = Math.min(lines[i + 1]?.start ?? Infinity, project.duration);
    if (was?.words?.length === words.length) {
      return { ...line, end: was.end + shift, words: was.words.map((w, j) => ({ word: words[j], start: w.start + shift, end: w.end + shift })) };
    }
    const end = Math.max(line.start + 0.2, Math.min(limit, was ? was.end + shift : line.start + words.length * 0.45));
    const letters = words.reduce((n, w) => n + w.length + 1, 0);
    let pos = line.start;
    return { ...line, end, words: words.map((word) => { const start = pos; pos += ((word.length + 1) / letters) * (end - line.start); return { word, start, end: pos }; }) };
  });
}
$('editLyricsBtn').onclick = () => {
  $('lyricsText').value = (project.lyrics || []).map((l) => `${clockExact(l.start)} ${l.text}`).join('\n');
  $('lyricsError').textContent = '';
  $('lyricsDlg').showModal();
};
$('lyricsForm').onsubmit = async (e) => {
  e.preventDefault();
  let lyrics;
  try { lyrics = parseLyrics($('lyricsText').value); } catch (err) {
    $('lyricsError').textContent = err.row ? t('lyricsBad', { n: err.row }) : err.message;
    return;
  }
  try {
    await api(`/api/projects/${project.id}/lyrics`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ lyrics }) });
  } catch (err) { $('lyricsError').textContent = t('error', { msg: err.message }); return; }
  project.lyrics = lyrics;
  $('lyricsDlg').close();
  readSong(); showPart();
  toast(t('saved'));
};

// Reading the words once more with another model or language, as a job
$('hearLyricsBtn').onclick = () => {
  if (songBusy()) { toast(t('eBusy')); return; }
  $('hearModel').value = prefs.lyricsModel || 'auto';
  $('hearIn').value = 'auto';
  $('hearDlg').showModal();
};
$('hearForm').onsubmit = async () => {
  const { id, filename } = project;
  prefs.lyricsModel = $('hearModel').value; savePrefs();
  const options = new URLSearchParams({ whisper_model: prefs.lyricsModel, language: $('hearIn').value, use_gpu: !$('gpu').disabled, ui_lang: lang });
  try {
    const { job_id } = await api(`/api/projects/${id}/lyrics/again?${options}`, { method: 'POST' });
    trackJob({ job_id, filename, kind: 'lyrics', project_id: id });
  } catch (err) { toast(t('error', { msg: err.message })); }
};
async function heardAgain(id, name) {
  if (project?.id === id) {
    try {
      const { lyrics, warnings } = await api(`/api/projects/${id}`);
      if (project?.id !== id) return;
      Object.assign(project, { lyrics, warnings });
      readSong(); showPart();
    } catch (err) { toast(t('error', { msg: err.message })); return; }
  }
  toast(t('heardAgain', { name: jobName({ name, projectId: id }) }));
}

/** Recognizes songs once more from their saved parts, as one job, so a song can keep playing. */
function openAgain(ids) {
  $('viewMenu').open = false;
  $('againText').textContent = ids.length > 1 ? t('againMany', { n: ids.length }) : t('againOne', { name: jobName({ projectId: ids[0], name: project?.filename }) });
  for (const id of ['againNotes', 'againLyrics', 'againKeep']) $(id).checked = true;
  $('againGo').disabled = false;
  $('againForm').onsubmit = () => startAgain(ids);
  $('againDlg').showModal();
}
async function startAgain(ids) {
  if (editing && ids.includes(project?.id)) stopEditing();
  await saving;
  if (unsaved.size) { toast(t('eSaveFailed', { msg: saveError })); return; }
  try {
    const job = await postJson('/api/again', {
      songs: ids, notes: $('againNotes').checked, lyrics: $('againLyrics').checked, keep_edited: $('againKeep').checked,
      whisper_model: prefs.lyricsModel || 'auto', ui_lang: lang,
    });
    $('libraryDlg').close();
    trackJob({ ...job, kind: 'again', filename: songs.find((s) => s.id === ids[0])?.filename, project_id: ids.length > 1 ? '' : ids[0] });
  } catch (err) { toast(t('error', { msg: err.message })); }
}
/** Shows new notes in place: the audio is the same, so playback goes on. */
async function updated(id, message) {
  if (project?.id === id) {
    try {
      const next = await api(`/api/projects/${id}`);
      if (project?.id !== id) return;
      // A bar line moved by hand counted the old beats
      if (String(next.beats) !== String(project.beats) && prefs.songs[id]) { delete prefs.songs[id].phase; savePrefs(); }
      project = transposeSong(next, shift);
      picked = null; edits.clear();
      refreshSong();
    } catch (err) { toast(t('error', { msg: err.message })); return; }
  }
  toast(message);
}
function refreshSong() { readSong(); drawRuler(); showLoop(); showPart(); }

// ---------------------------------------------------------------- controls

$('songBtn').onclick = $('libraryBtn').onclick = openLibrary;
$('search').oninput = showSongs;
$('newBtn').onclick = $('emptyBtn').onclick = () => openNew(null);
$('file').onchange = (e) => { const f = e.target.files[0]; if (isBackup(f)) { $('newDlg').close(); restore(f); } else chooseFile(f); };
$('backupAllBtn').onclick = () => backUp([]);
$('restoreBtn').onclick = $('emptyRestoreBtn').onclick = () => $('restoreFile').click();
$('restoreFile').onchange = (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) restore(f); };
$('newForm').onsubmit = () => { $('libraryDlg').close(); analyze(file); }; // the progress shows on the main page
$('librarySongBtn').onclick = () => openNew(null);
$('folderBtn').onclick = () => openFolder(null);
for (const b of document.querySelectorAll('[data-close]')) b.onclick = () => b.closest('dialog').close();
for (const d of document.querySelectorAll('dialog')) d.addEventListener('pointerdown', (e) => {
  const r = d.getBoundingClientRect(); // a press outside the box is on the backdrop
  if (e.target === d && (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) && d.id !== 'lyricsDlg') d.close();
});

const hasFiles = (e) => e.dataTransfer?.types.includes('Files');
let dragDepth = 0;
addEventListener('dragenter', (e) => { if (hasFiles(e)) { dragDepth++; document.body.classList.add('dragging'); } });
addEventListener('dragleave', (e) => { if (hasFiles(e) && --dragDepth <= 0) { dragDepth = 0; document.body.classList.remove('dragging'); } });
addEventListener('dragover', (e) => { if (hasFiles(e)) e.preventDefault(); });
addEventListener('drop', (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  dragDepth = 0; document.body.classList.remove('dragging');
  if (e.dataTransfer.files[0]) openNew(e.dataTransfer.files[0]);
});

$('play').onclick = togglePlay;
$('toStart').onclick = () => seek(0);
$('prevBar').onclick = () => stepBar(-1);
$('nextBar').onclick = () => stepBar(1);
$('slower').onclick = () => setSpeed(engine.speed - 0.05);
$('faster').onclick = () => setSpeed(engine.speed + 0.05);
$('speed').onclick = () => setSpeed(1);
$('keyDown').onclick = () => setShift(shift - 1);
$('keyUp').onclick = () => setShift(shift + 1);
$('keyNow').onclick = () => setShift(0);
$('trainer').onclick = toggleTrainer;
$('sectionAdd').onclick = () => openSections(true);
$('sectionEdit').onclick = () => openSections(false);
$('sectionFind').onclick = () => { openSections(false); guessSections(); };
$('sectionGuess').onclick = guessSections;
$('sectionMore').onclick = () => addSection(true);
$('loopA').onclick = () => loopEdge('a');
$('loopB').onclick = () => loopEdge('b');
$('loopOn').onclick = () => setLoop(loop, !loopOn);
$('loopClear').onclick = () => setLoop(null, false);
$('click').onclick = () => setClick(!engine.clickOn);
$('countIn').onclick = () => setCountIn(!engine.countIn);
$('volume').oninput = (e) => { prefs.volume = e.target.value / 100; engine.setVolume(prefs.volume); savePrefs(); };
$('resetMix').onclick = () => { for (const p of parts) mix[p] = { volume: 1, mute: false, solo: false }; buildMixer(); applyMix(); showPart(); };

const chordUnder = (x, y) => { const scene = liveScene(); return chordAt($('live'), layout($('live'), scene, engine.time(), prefs.zoom), scene, x, y); };
// Drag the live view sideways to scrub, or use the wheel to zoom
$('live').onpointerdown = (e) => {
  if (e.button) return;
  const cv = $('live'), x0 = e.clientX, t0 = engine.time(), x = e.offsetX, y = e.offsetY;
  cv.setPointerCapture(e.pointerId);
  const chord = chordUnder(x, y);
  if (editing && !chord && dragNote(e, x, y)) return;
  let moved = false;
  cv.onpointermove = (ev) => { if (moved || Math.abs(ev.clientX - x0) > 4) { moved = true; seek(t0 - ((ev.clientX - x0) / cv.clientWidth) * prefs.zoom); } };
  cv.onpointerup = cv.onpointercancel = (ev) => {
    cv.onpointermove = cv.onpointerup = cv.onpointercancel = null;
    if (moved || ev.type !== 'pointerup') return;
    if (chord) openChord(chord.start);
    else if (editing) clickEmpty(x, y);
    else { const box = cv.getBoundingClientRect(); seek(t0 + ((ev.clientX - box.left) / box.width - NEEDLE) * prefs.zoom); }
  };
};
$('live').addEventListener('pointermove', (e) => {
  if (e.buttons) return;
  const scene = editing && liveScene(), hit = scene && noteAt(layout($('live'), scene, engine.time(), prefs.zoom), scene, e.offsetX, e.offsetY);
  $('live').style.cursor = chordUnder(e.offsetX, e.offsetY) ? 'pointer' : hit ? (hit.end ? 'ew-resize' : 'pointer') : '';
});
$('live').addEventListener('wheel', (e) => { e.preventDefault(); setZoom(prefs.zoom * (e.deltaY > 0 ? 1.12 : 0.89)); }, { passive: false });
function setZoom(v) {
  prefs.zoom = clamp(v, 2, 16); savePrefs();
  $('zoom').value = prefs.zoom; $('zoomOut').textContent = `${prefs.zoom.toFixed(1)} ${t('sec')}`;
  invalidate();
}
$('zoom').oninput = (e) => setZoom(Number(e.target.value));

const setting = (change) => { change(); savePrefs(); cache = {}; showPart(); };
$('tuningSel').onchange = (e) => setting(() => { prefs.tuning[part] = e.target.value; });
$('positionSel').onchange = (e) => setting(() => { prefs.position[part] = e.target.value; });
$('perLine').onchange = (e) => setting(() => { prefs.perLine = Number(e.target.value); });
for (const id of ['labels', 'merge', 'snap']) $(id).onchange = (e) => setting(() => { prefs[id] = e.target.checked; });
$('dark').onchange = (e) => setting(() => { prefs.dark = e.target.checked; showPaper(); });
$('scoreKind').onclick = (e) => { const v = e.target.dataset.v; if (v) setting(() => { prefs.scoreKind = v; showChoices(); }); };
const barSetting = (change) => { change((prefs.songs[project.id] ??= {})); savePrefs(); refreshSong(); showChoices(); };
$('perBar').onclick = (e) => { const n = Number(e.target.dataset.n); if (n) barSetting((s) => { s.perBar = n; delete s.phase; }); };
$('feelSel').onchange = (e) => barSetting((s) => { s.feel = Math.max(0, HOW.indexOf(e.target.value)); });
$('noteTriplet').onclick = toggleTriplet;
$('barLeft').onclick = () => barSetting((s) => { s.phase = (grid.phase + grid.perBar - 1) % grid.perBar; });
$('barRight').onclick = () => barSetting((s) => { s.phase = (grid.phase + 1) % grid.perBar; });
$('againBtn').onclick = $('updateBtn').onclick = () => { if (songBusy()) toast(t('eBusy')); else openAgain([project.id]); };
$('againAllBtn').onclick = () => openAgain(songs.map((s) => s.id));
$('againNotes').onchange = $('againLyrics').onchange = () => { $('againGo').disabled = !$('againNotes').checked && !$('againLyrics').checked; };
$('shrinkBtn').onclick = () => $('shrinkDlg').showModal();
$('shrinkGo').onclick = async () => {
  $('shrinkDlg').close();
  try { trackJob({ ...(await api(`/api/shrink?ui_lang=${lang}`, { method: 'POST' })), kind: 'shrink' }); showSongs(); } catch (err) { toast(t('error', { msg: err.message })); }
};
$('editNotesBtn').onclick = startEditing;
$('editDone').onclick = stopEditing;
$('pitchDown').onclick = () => movePitch(-1);
$('pitchUp').onclick = () => movePitch(1);
$('stringUp').onclick = () => moveString(-1);
$('stringDown').onclick = () => moveString(1);
$('noteEarlier').onclick = () => moveNote(-1);
$('noteLater').onclick = () => moveNote(1);
$('noteShorter').onclick = () => sizeNote(-1);
$('noteLonger').onclick = () => sizeNote(1);
$('noteDelete').onclick = deleteNote;
$('noteAdd').onclick = addHere;
$('undo').onclick = () => undo(false);
$('redo').onclick = () => undo(true);
$('editState').onclick = sendNotes;
$('chordNow').onclick = () => openChord(engine.time());
$('viewMenu').ontoggle = () => showChoices();

function showPaper() { $('paper').classList.toggle('dark', prefs.dark); $('parts').classList.toggle('dark', prefs.dark); theme = null; }
function showChoices() {
  for (const b of $('scoreKind').children) b.setAttribute('aria-pressed', b.dataset.v === prefs.scoreKind);
  $('feelSel').replaceChildren(...HOW.map((how) => h('option', { value: how }, how === 'auto' && project && feelOf(part).swung ? `${t('fe_auto')}: ${t('swing')}` : t(`fe_${how}`))));
  $('feelSel').value = HOW[prefs.songs[project?.id]?.feel] || 'auto';
  $('perBar').replaceChildren(...[2, 3, 4, 5, 6, 7].map((n) => h('button', { data: { n }, 'aria-pressed': String(grid?.perBar === n) }, String(n))));
}
$('printBtn').onclick = () => print();

async function listDevices(ask) {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  try {
    if (ask) (await navigator.mediaDevices.getUserMedia({ audio: true })).getTracks().forEach((x) => x.stop());
  } catch { /* names stay hidden */ }
  const outputs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'audiooutput' && d.deviceId && d.deviceId !== 'default');
  $('deviceSel').replaceChildren(h('option', { value: '' }, t('systemDefault')), ...outputs.map((d, i) => h('option', { value: d.deviceId }, d.label || t('deviceN', { n: i + 1 }))));
  $('deviceSel').value = engine.sinkId;
}
$('deviceSel').onchange = (e) => engine.setSink(e.target.value).catch((err) => toast(t('error', { msg: err.message })));
$('deviceNamesBtn').onclick = () => listDevices(true);
$('testBtn').onclick = () => engine.testTone().catch((err) => toast(t('error', { msg: err.message })));
$('soundMenu').ontoggle = (e) => { if (e.target.open) listDevices(false); };

addEventListener('pointerdown', (e) => { for (const m of document.querySelectorAll('.menu[open]')) if (!m.contains(e.target)) m.open = false; });

// Tabs move with the arrow keys once one has focus
$('parts').onkeydown = (e) => {
  const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
  if (!step) return;
  e.preventDefault(); e.stopPropagation();
  selectPart(parts[(parts.indexOf(part) + step + parts.length) % parts.length]);
  $('parts').querySelector('[aria-selected="true"]').focus();
};

// By key position (e.code), so the shortcuts also work with a Ukrainian layout
const KEYS = {
  Space: togglePlay, ArrowLeft: () => stepBar(-1), ArrowRight: () => stepBar(1), Home: () => seek(0),
  BracketLeft: () => loopEdge('a'), BracketRight: () => loopEdge('b'), KeyL: () => loop && setLoop(loop, !loopOn),
  KeyM: () => { mix[part].mute = !mix[part].mute; applyMix(); }, KeyS: () => { mix[part].solo = !mix[part].solo; applyMix(); },
  KeyT: toggleTrainer, KeyK: () => openChord(engine.time()),
  KeyE: () => (editing ? stopEditing() : startEditing()),
  KeyC: () => setClick(!engine.clickOn), KeyI: () => setCountIn(!engine.countIn), Minus: () => setSpeed(engine.speed - 0.05), Equal: () => setSpeed(engine.speed + 0.05),
};
addEventListener('keydown', (e) => {
  const dialog = document.querySelector('dialog[open]');
  if (e.key === 'Escape') {
    const menus = document.querySelectorAll('.menu[open]');
    for (const m of menus) { m.open = false; m.querySelector('summary').focus(); }
    if (editing && !menus.length && !dialog) { if (shownNote()) pickNote(null); else stopEditing(); }
    return;
  }
  if (!project || e.altKey || dialog || e.target.closest('input:not([type="range"], [type="checkbox"]), select, textarea')) return;
  if (e.ctrlKey || e.metaKey) {
    const redo = e.code === 'KeyY' || e.shiftKey, next = (redo ? edits.undone : edits.done).at(-1);
    if (!['KeyZ', 'KeyY'].includes(e.code) || !(editing || next?.part === 'chords')) return;
    e.preventDefault();
    undo(redo);
    return;
  }
  if (e.target.closest('input')) return;
  if (e.code === 'Space' && e.target.closest('button, summary, a') && e.target.matches(':focus-visible')) return; // let Space press it
  if (editing && editKey(e)) { e.preventDefault(); return; }
  const digit = /^Digit([1-6])$/.exec(e.code), action = digit ? parts[digit[1] - 1] && (() => selectPart(parts[digit[1] - 1])) : KEYS[e.code];
  if (!action) return;
  e.preventDefault();
  action();
});

function showText() {
  translatePage();
  for (const b of $('langSeg').children) b.setAttribute('aria-pressed', b.dataset.lang === lang);
  for (const el of document.querySelectorAll('.sungIn')) {
    const sung = el.value || 'auto';
    el.replaceChildren(h('option', { value: 'auto' }, t('detect')), ...songLanguages().map(([id, name]) => h('option', { value: id }, name)));
    el.value = sung;
  }
  const model = $('hearModel').value;
  $('hearModel').replaceChildren(...[...$('whisper').children].map((o) => o.cloneNode(true)));
  if (model) $('hearModel').value = model;
  $('perLine').replaceChildren(h('option', { value: 0 }, t('autoLine')), ...[1, 2, 3, 4, 6].map((n) => h('option', { value: n }, String(n))));
  $('perLine').value = prefs.perLine;
  $('keys').replaceChildren(...[
    [t('k_space'), 'k_play'], ['← →', 'k_bars'], ['Home', 'k_start'], [t('k_ruler'), 'k_rulerDo'], ['[  ]', 'k_loop'], ['L', 'k_loopOn'],
    ['1 – 6', 'k_part'], ['M  S', 'k_ms'], ['−  +', 'k_speed'], ['C', 'k_click'], ['I', 'k_countIn'], ['T', 'k_trainer'], ['K', 'k_chord'], ['E', 'k_edit'], null,
    ['↑ ↓', 'k_pitch'], ['0 – 9', 'k_fret'], ['Shift + ↑ ↓', 'k_string'], ['← →', 'k_move'], ['Shift + ← →', 'k_length'], [',  .', 'k_pick'],
    ['N', 'k_add'], ['T', 'k_triplet'], ['Delete', 'k_delete'], ['Ctrl + Z, Y', 'k_undo'],
  ].flatMap((row) => (row ? [h('dt', {}, row[0]), h('dd', {}, t(row[1]))] : [h('dt', { className: 'head' }, t('k_editing'))])));
  chooseFile(file);
  setZoom(prefs.zoom);
  refreshPlay();
  showSpeed();
  showHardware();
  showLoop();
  if (project) {
    key = new Key(project.key); cache = {}; drawn = {};
    buildMixer(); applyMix(); showPart();
  }
}
$('langSeg').onclick = (e) => { if (e.target.dataset.lang) { setLang(e.target.dataset.lang); showText(); } };
$('helpBtn').onclick = () => { $('moreMenu').open = false; $('helpDlg').showModal(); };

let hardware = null;
function showHardware() {
  if (!hardware) return;
  $('hardware').textContent = hardware.cuda_available ? t('hwGpu', { name: hardware.device_name, vram: hardware.vram_gb }) : t('hwCpu');
  if (!hardware.cuda_available) { $('gpu').checked = false; $('gpu').disabled = true; }
  $('bestText').textContent = [t('best'), !hardware.best_ready && t('bestFirst'), !hardware.cuda_available && t('bestSlow')].filter(Boolean).join(' ');
}

let resizeTimer;
new ResizeObserver(() => {
  invalidate();
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { if (!project) return;
    drawRuler(); drawWaves();
    if (mode() === 'score' && score && score.width !== scoreWidth()) { showScore(); drawn = {}; invalidate(); }
  }, 120);
}).observe(document.body);
new ResizeObserver(invalidate).observe($('page'));

// ---------------------------------------------------------------- start

for (const id of ['labels', 'merge', 'snap', 'dark']) $(id).checked = prefs[id];
$('volume').value = prefs.volume * 100;
engine.setVolume(prefs.volume);
setSpeed(1); setClick(false); setCountIn(prefs.countIn);
showPaper();
showText();
api('/api/system').then((info) => { hardware = info; showHardware(); }).catch(() => {});
api('/api/jobs').then(({ jobs: active }) => active.forEach(trackJob)).catch(() => {});
loadSongs().then((list) => {
  const wanted = list.find((s) => s.id === location.hash.slice(1)) || list[0];
  if (wanted) openProject(wanted.id); else $('empty').hidden = false;
}).catch(() => { $('empty').hidden = false; toast(t('offline')); });
