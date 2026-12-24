/* The written score as a MusicXML 4.0 file, for MuseScore, Guitar Pro, Sibelius and others. */
import { CYMBALS, DRUMS, PARTS, ROOTS, splitChord, writeRhythm } from './music.js';
import { BEAT } from './rhythm.js';

const esc = (s) => String(s).replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f]/g, '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const LETTERS = 'CDEFGAB';
const TYPES = { 48: ['whole'], 36: ['half', 1], 24: ['half'], 18: ['quarter', 1], 12: ['quarter'], 9: ['eighth', 1], 6: ['eighth'], 3: ['16th'] };
const CLEFS = { treble: ['G', 2], bass: ['F', 4], drums: ['percussion'], tab: ['TAB', 5] };
const KINDS = {
  '': 'major', m: 'minor', 5: 'power', 7: 'dominant', m7: 'minor-seventh', maj7: 'major-seventh', sus2: 'suspended-second', sus4: 'suspended-fourth',
  6: 'major-sixth', m6: 'minor-sixth', add9: 'major', dim: 'diminished', aug: 'augmented', m7b5: 'half-diminished',
};
const PROGRAMS = { vocals: 53, guitar: 30, bass: 34, piano: 1, other: 81 }; // General MIDI, counted from 1
const DRUM_KIT = { // where each piece is written, and its General MIDI note
  crash: ['Crash', 'A', 5, 49], ride: ['Ride', 'F', 5, 51], hihat: ['Hi-hat', 'G', 5, 42], toms: ['Tom', 'E', 5, 45], snare: ['Snare', 'C', 5, 38], kick: ['Kick', 'F', 4, 36],
};

/**
 * o: { title, artist, date, grid, key, chords, sections, bpm, swing, parts: [{ part, name, notes, tab, tuning, feel, staff, showTab, words }] }
 * `notes` and `tab` are quantized, as for buildScore. One division is one tick, so a quarter note is 12.
 */
export function buildMusicXml(o) {
  const parts = o.parts.map((p) => ({ ...p, staves: stavesOf(p) }));
  let last = o.grid.bars - 1;
  while (last > 0 && !parts.some((p) => p.staves.some((s) => s.bars[last].some((x) => x.notes)))) last--;
  const list = parts.map((p, i) => scorePart(p, `P${i + 1}`)).join('');
  const music = parts.map((p, i) => `<part id="P${i + 1}">${measures(o, p, `P${i + 1}`, last, i === 0)}</part>`).join('');
  return `<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="4.0"><work><work-title>${esc(o.title)}</work-title></work><identification>${o.artist ? `<creator type="composer">${esc(o.artist)}</creator>` : ''}<encoding><software>StemVision</software><encoding-date>${o.date}</encoding-date></encoding></identification><part-list>${list}</part-list>${music}</score-partwise>
`;
}

function stavesOf(p) {
  const { clef } = PARTS[p.part], out = [];
  if (p.staff) {
    if (clef === 'grand') {
      out.push({ clef: 'treble', bars: writeRhythm(p.notes.filter((n) => n.midi >= 60), p.feel) }, { clef: 'bass', bars: writeRhythm(p.notes.filter((n) => n.midi < 60), p.feel) });
    } else out.push({ clef, bars: writeRhythm(p.notes, p.feel, clef === 'drums') });
  }
  if (p.showTab) out.push({ clef: 'tab', bars: writeRhythm(p.tab, p.feel) });
  for (const s of out) markTies(s.bars);
  return out;
}

/** A held note is written as several; marks the ones that go on into the next. */
function markTies(bars) {
  let before = null;
  for (const item of bars.flat()) {
    if (item.tied && before) before.goesOn = true;
    before = item;
  }
}

function scorePart(p, id) {
  const instruments = p.part === 'drums'
    ? DRUMS.map((d) => [`${id}-${d}`, DRUM_KIT[d][0], `<midi-channel>10</midi-channel><midi-program>1</midi-program><midi-unpitched>${DRUM_KIT[d][3] + 1}</midi-unpitched>`])
    : [[`${id}-I1`, p.name, `<midi-program>${PROGRAMS[p.part]}</midi-program>`]];
  return `<score-part id="${id}"><part-name>${esc(p.name)}</part-name>${instruments.map(([i, name]) => `<score-instrument id="${i}"><instrument-name>${esc(name)}</instrument-name></score-instrument>`).join('')}${instruments.map(([i, , midi]) => `<midi-instrument id="${i}">${midi}</midi-instrument>`).join('')}</score-part>`;
}

function measures(o, p, id, last, first) {
  const { grid } = o, size = grid.perBar * BEAT, count = p.staves.length;
  const words = placeWords(o, p);
  const above = first ? chordsAndSections(o) : []; // [{ q, xml }] in the order they are written, only above the top part
  let tempo = 0, out = '';
  for (let b = 0; b <= last; b++) {
    out += `<measure number="${b + 1}">`;
    if (b === 0) out += attributes(o, p);
    // The song's own pace, bar by bar, without printing a tempo mark each time
    const now = Math.round((600 * grid.perBar) / (grid.barTime(b + 1) - grid.barTime(b))) / 10;
    if (first && b === 0) out += `<direction placement="above"><direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>${Math.round(o.bpm)}</per-minute></metronome></direction-type><sound tempo="${now}"/></direction>`;
    else if (first && Math.abs(now - tempo) >= 0.5) out += `<sound tempo="${now}"/>`;
    if (b === 0 || Math.abs(now - tempo) >= 0.5) tempo = now;
    if (first && b === 0 && o.parts.some((x) => x.feel.swung)) out += `<direction placement="above"><direction-type><words>${esc(o.swing || 'Swing')}</words></direction-type><sound><swing><first>2</first><second>1</second><swing-type>eighth</swing-type></swing></sound></direction>`;

    p.staves.forEach((staff, s) => {
      if (s) out += `<backup><duration>${size}</duration></backup>`;
      const items = staff.bars[b];
      items.forEach((item, i) => {
        const from = b * size + item.q, until = i + 1 < items.length ? b * size + items[i + 1].q : (b + 1) * size;
        if (s === 0) for (const x of above) if (x.q >= from && x.q < until) out += x.xml(x.q - from, count);
        const text = s === 0 ? words.at(item) : null;
        if (s === 0) for (const x of words.loose) if (x.q >= from && x.q < until) out += `<direction placement="below"><direction-type><words>${esc(x.word)}</words></direction-type>${offset(x.q - from)}${count > 1 ? '<staff>1</staff>' : ''}</direction>`;
        out += notesXml(o, p, id, staff, item, size, s, count, text);
      });
    });
    out += '</measure>\n';
  }
  return out;
}

const offset = (q) => (q ? `<offset>${q}</offset>` : '');

function attributes(o, p) {
  const { key, grid } = o, count = p.staves.length;
  const each = (f) => p.staves.map((s, i) => f(s, count > 1 ? ` number="${i + 1}"` : '')).join('');
  return `<attributes><divisions>${BEAT}</divisions><key><fifths>${p.part === 'drums' ? 0 : key.fifths}</fifths>${key.known && p.part !== 'drums' ? `<mode>${key.minor ? 'minor' : 'major'}</mode>` : ''}</key><time><beats>${grid.perBar}</beats><beat-type>4</beat-type></time>${count > 1 ? `<staves>${count}</staves>` : ''}${each((s, n) => {
    const [sign, line] = CLEFS[s.clef];
    // Guitar and bass sound an octave lower than a plain clef says. The little 8 below the clef says so.
    const octave = s.clef !== 'tab' && PARTS[p.part].shift ? '<clef-octave-change>-1</clef-octave-change>' : '';
    return `<clef${n}><sign>${sign}</sign>${line ? `<line>${line}</line>` : ''}${octave}</clef>`;
  })}${each((s, n) => {
    if (s.clef !== 'tab') return '';
    const strings = [...p.tuning.open].reverse(); // from the lowest line up
    return `<staff-details${n}><staff-lines>${strings.length}</staff-lines>${strings.map((midi, i) => {
      const { step, alter, octave } = pitch(key, midi);
      return `<staff-tuning line="${i + 1}"><tuning-step>${step}</tuning-step>${alter ? `<tuning-alter>${alter}</tuning-alter>` : ''}<tuning-octave>${octave}</tuning-octave></staff-tuning>`;
    }).join('')}</staff-details>`;
  })}</attributes>`;
}

function pitch(key, midi) {
  const s = key.spell(midi);
  return { step: LETTERS[s.step], alter: s.alter, octave: Math.floor(s.row / 7) - 1 };
}

/** One rest, or the notes that start together. */
function notesXml(o, p, id, staff, item, size, s, count, text) {
  const where = `<voice>${s * 4 + 1}</voice>`, on = count > 1 ? `<staff>${s + 1}</staff>` : '';
  const [type, dot] = TYPES[item.tri ? item.len * 1.5 : item.len] || [];
  const length = `${type ? `<type>${type}</type>` : ''}${dot ? '<dot/>' : ''}${item.tri ? '<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>' : ''}`;
  const tuplet = item.tuplet ? `<tuplet type="${item.tuplet}" bracket="yes"/>` : '';
  if (!item.notes) {
    return item.len === size ? `<note><rest measure="yes"/><duration>${size}</duration>${where}${on}</note>` : `<note><rest/><duration>${item.len}</duration>${where}${length}${on}${tuplet && `<notations>${tuplet}</notations>`}</note>`;
  }
  const seen = new Set();
  const heads = staff.clef === 'drums' ? DRUMS.filter((d) => item.notes.some((n) => n.piece === d)) : item.notes.filter((n) => !seen.has(n.midi) && seen.add(n.midi)).sort((a, b) => a.midi - b.midi);
  return heads.map((n, i) => {
    const chord = i ? '<chord/>' : '', lyric = !i && text ? `<lyric number="1"><syllabic>single</syllabic><text>${esc(text)}</text></lyric>` : '';
    if (staff.clef === 'drums') {
      const [, step, octave] = DRUM_KIT[n];
      return `<note>${chord}<unpitched><display-step>${step}</display-step><display-octave>${octave}</display-octave></unpitched><duration>${item.len}</duration><instrument id="${id}-${n}"/>${where}${length}<stem>up</stem>${CYMBALS.includes(n) ? '<notehead>x</notehead>' : ''}${on}${!i && tuplet ? `<notations>${tuplet}</notations>` : ''}</note>`;
    }
    const { step, alter, octave } = pitch(o.key, n.midi);
    const ties = [item.tied && 'stop', item.goesOn && 'start'].filter(Boolean);
    const notations = ties.map((v) => `<tied type="${v}"/>`).join('') + (i ? '' : tuplet) + (staff.clef === 'tab' ? `<technical><string>${n.s + 1}</string><fret>${n.f}</fret></technical>` : '');
    return `<note>${chord}<pitch><step>${step}</step>${alter ? `<alter>${alter}</alter>` : ''}<octave>${octave}</octave></pitch><duration>${item.len}</duration>${ties.map((v) => `<tie type="${v}"/>`).join('')}${where}${length}${on}${notations ? `<notations>${notations}</notations>` : ''}${lyric}</note>`;
  }).join('');
}

const sixteenth = (grid, time) => Math.max(0, Math.round(grid.beatAt(time) * 4) * 3);

function chordsAndSections(o) {
  const out = [], at = new Map();
  for (const s of o.sections || []) {
    out.push({ q: sixteenth(o.grid, s.start), xml: (d, count) => `<direction placement="above"><direction-type><rehearsal>${esc(s.name)}</rehearsal></direction-type>${offset(d)}${count > 1 ? '<staff>1</staff>' : ''}</direction>` });
  }
  for (const c of o.chords || []) at.set(sixteenth(o.grid, c.start), c);
  for (const [q, c] of at) {
    const parsed = splitChord(c.chord);
    if (!parsed || !(parsed.type in KINDS)) continue;
    const { step, alter } = o.key.table[ROOTS.indexOf(parsed.root)], text = parsed.type.replace('b5', '♭5');
    const degree = parsed.type === 'add9' ? '<degree><degree-value>9</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree>' : '';
    out.push({ q, xml: (d, count) => `<harmony><root><root-step>${LETTERS[step]}</root-step>${alter ? `<root-alter>${alter}</root-alter>` : ''}</root><kind text="${text}">${KINDS[parsed.type]}</kind>${degree}${offset(d)}${count > 1 ? '<staff>1</staff>' : ''}</harmony>` });
  }
  return out.sort((a, b) => a.q - b.q);
}

/** Gives each word to the note it is sung on. Words with no note near them are written as plain text below the staff. */
function placeWords(o, p) {
  const texts = new Map(), loose = [], size = o.grid.perBar * BEAT;
  const starts = (p.staves[0]?.bars || []).flatMap((bar, b) => bar.filter((x) => x.notes && !x.tied).map((item) => ({ q: b * size + item.q, item })));
  for (const w of p.words || []) {
    const q = p.feel.written(w.start);
    const near = starts.reduce((a, b) => (a && Math.abs(a.q - q) <= Math.abs(b.q - q) ? a : b), null);
    if (near && Math.abs(near.q - q) <= BEAT) texts.set(near.item, [texts.get(near.item), w.word].filter(Boolean).join(' '));
    else loose.push({ q: Math.max(0, Math.round(q)), word: w.word });
  }
  return { at: (item) => texts.get(item), loose };
}
