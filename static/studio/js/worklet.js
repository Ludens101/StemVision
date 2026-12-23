/*
 * Plays all stems from one clock, so they can never drift apart.
 *
 * Slowing down keeps the original pitch (WSOLA): short grains are read at normal speed while the read
 * position moves at `speed`. Each new grain is nudged to where it lines up best with the previous one.
 * Transposing reads the grains faster or slower than normal; drums always keep their own pitch.
 * Drums use short grains so hits stay single; everything else uses long ones so bass notes stay clean.
 */
const DECIMATE = 4;

class Group {
  constructor(hop, overlap, search) {
    Object.assign(this, { hop, overlap, search, start: 0, prev: -hop, n: 0, stems: [] });
    this.ratio = this.prevRatio = this.nextRatio = 1; // reading speed of this grain, the one before and the ones to come
    this.fade = Float32Array.from({ length: overlap }, (_, i) => 0.5 - 0.5 * Math.cos((Math.PI * (i + 0.5)) / overlap));
    this.ref = new Float32Array(overlap / DECIMATE);
    this.area = new Float32Array((2 * search + overlap) / DECIMATE);
  }

  /** Mono, gain-weighted, decimated copy of the source from `from` on. */
  sample(out, from) {
    out.fill(0);
    for (const s of this.stems) {
      if (s.gain === 0) continue;
      const d = s.data;
      for (let i = 0; i < out.length; i++) {
        const p = (from + i * DECIMATE) * 2;
        if (p < 0 || p + 7 >= d.length) continue;
        out[i] += s.gain * (d[p] + d[p + 1] + d[p + 2] + d[p + 3] + d[p + 4] + d[p + 5] + d[p + 6] + d[p + 7]);
      }
    }
  }

  bestOffset(target) {
    const { ref, area } = this;
    this.sample(ref, Math.round(this.start + this.hop * this.ratio));
    this.sample(area, target - this.search);
    const n = ref.length;
    let energy = 1;
    for (let i = 0; i < n; i++) energy += area[i] * area[i];
    let best = this.search / DECIMATE, bestScore = 0;
    for (let c = 0; c + n <= area.length; c++) {
      let dot = 0;
      for (let i = 0; i < n; i++) dot += ref[i] * area[c + i];
      const score = dot / Math.sqrt(energy);
      if (score > bestScore) { bestScore = score; best = c; }
      energy = Math.max(1, energy + area[c + n] * area[c + n] - area[c] * area[c]);
    }
    return best * DECIMATE - this.search;
  }

  nextGrain(pos, speed) {
    const plain = speed === 1 && this.ratio === 1 && this.nextRatio === 1;
    // A grain is not read at the speed of the song. Centered on its moment, it runs equally late and early.
    const target = Math.round(plain ? pos : pos - (this.nextRatio - speed) * (this.hop + this.overlap) / 2);
    const start = plain ? target : target + this.bestOffset(target);
    this.prev = this.start; this.prevRatio = this.ratio; this.ratio = this.nextRatio;
    this.start = start;
    this.n = 0;
  }

  /** Begin at `pos` out of silence. */
  place(pos) {
    this.start = Math.round(pos);
    this.ratio = this.prevRatio = this.nextRatio;
    this.prev = this.start - this.hop * this.ratio; // the opening crossfade blends the spot with itself
    this.n = 0;
  }

  /** Move elsewhere, crossfading out of whatever is sounding now. */
  jump(pos) {
    this.prev = this.start + (this.n - this.hop) * this.ratio; this.prevRatio = this.ratio;
    this.start = Math.round(pos); this.ratio = this.nextRatio;
    this.n = 0;
  }
}

/** One channel of interleaved audio at a point between samples (cubic). */
function between(d, at, channel) {
  const i = Math.floor(at), f = at - i, p = i * 2 + channel;
  if (i < 1 || p + 4 >= d.length) return 0;
  const a = d[p - 2], b = d[p], c = d[p + 2], e = d[p + 4];
  return b + 0.5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - e + f * (3 * (b - c) + e - a)));
}

class StemPlayer extends AudioWorkletProcessor {
  constructor() {
    super();
    this.drums = new Group(640, 192, 256);
    this.melodic = new Group(2304, 640, 704);
    this.groups = [this.drums, this.melodic];
    this.stems = [];
    this.pos = 0; this.length = 0; this.speed = 1;
    this.playing = false; this.env = 0;
    this.loop = null; // { a, b, speed and count for the next pass }
    this.count = null; // running count-in: { pos: where the music starts, clicks, total, now, next }
    this.beats = null; this.nextBeat = 0; this.clickOn = false; this.clickAge = 1e9; this.clickAccent = false;
    this.epoch = 0; this.sinceReport = 0;
    this.port.onmessage = (e) => this[e.data.type](e.data);
  }

  load({ stems, length }) {
    this.stems = stems.map((s) => ({ name: s.name, data: s.data, gain: s.gain, now: s.gain, peak: 0 }));
    this.drums.stems = this.stems.filter((s) => s.name === 'drums');
    this.melodic.stems = this.stems.filter((s) => s.name !== 'drums');
    this.length = length;
    this.playing = false; this.env = 0; this.loop = null; this.count = null;
  }
  gain({ name, value }) { const s = this.stems.find((x) => x.name === name); if (s) s.gain = value; }
  play({ count }) { this.playing = true; this.count = null; if (count) this.startCount(this.pos, count); }
  pause() { this.playing = false; this.count = null; }
  rate({ value }) { this.speed = value; }
  pitch({ ratio }) { this.melodic.nextRatio = ratio; }
  region({ value }) { this.loop = value; }
  click({ on }) { this.clickOn = on; }
  grid({ beats }) { this.beats = beats; this.findBeat(); }
  seek({ pos, epoch }) { this.epoch = epoch; this.count = null; this.jump(pos); this.report(); }

  jump(pos) {
    this.pos = pos;
    for (const g of this.groups) g.jump(pos);
    this.findBeat();
  }
  /** Clicks alone for a while, then the music from `pos`. */
  startCount(pos, { clicks, total }) {
    this.count = { pos, clicks, total, now: 0, next: 0 };
    this.report();
  }
  runCount() {
    const c = this.count;
    if (c.next < c.clicks.length && c.now >= c.clicks[c.next].at) {
      this.clickAge = 0; this.clickAccent = c.clicks[c.next].accent; c.next++;
    }
    if (++c.now < c.total) return;
    this.count = null;
    this.pos = c.pos; this.env = 0;
    for (const g of this.groups) g.place(c.pos);
    this.findBeat();
  }
  findBeat() {
    this.nextBeat = 0;
    if (this.beats) while (this.nextBeat < this.beats.length && this.beats[this.nextBeat].pos < this.pos - 1) this.nextBeat++;
  }

  report() {
    const peaks = {};
    for (const s of this.stems) { peaks[s.name] = s.peak; s.peak = 0; }
    const c = this.count;
    this.port.postMessage({
      pos: c ? c.pos : this.pos, at: currentTime + (c ? (c.total - c.now) / sampleRate : 0),
      counted: c && c.next, epoch: this.epoch, peaks,
    });
    this.sinceReport = 0;
  }

  process(_, outputs) {
    const left = outputs[0][0], right = outputs[0][1] || left;
    const step = 1 / (0.006 * sampleRate);
    for (let i = 0; i < left.length; i++) {
      if (this.count) this.runCount();
      this.env = this.playing && !this.count ? Math.min(1, this.env + step) : Math.max(0, this.env - step);
      let l = 0, r = 0;
      if (this.env > 0) {
        for (const g of this.groups) {
          if (g.n >= g.hop) g.nextGrain(this.pos, this.speed);
          const mix = g.n < g.overlap ? g.fade[g.n] : 1;
          const shifted = g.ratio !== 1 || g.prevRatio !== 1;
          const a = shifted ? g.start + g.n * g.ratio : (g.start + g.n) * 2, b = shifted ? g.prev + (g.hop + g.n) * g.prevRatio : (g.prev + g.hop + g.n) * 2;
          for (const s of g.stems) {
            s.now += (s.gain - s.now) * 0.003;
            if (s.now < 1e-4) continue;
            const d = s.data;
            let x = 0, y = 0;
            if (shifted) {
              x = between(d, a, 0) * mix; y = between(d, a, 1) * mix;
              if (mix < 1) { x += between(d, b, 0) * (1 - mix); y += between(d, b, 1) * (1 - mix); }
            } else {
              if (a >= 0 && a + 1 < d.length) { x = d[a] * mix; y = d[a + 1] * mix; }
              if (mix < 1 && b >= 0 && b + 1 < d.length) { x += d[b] * (1 - mix); y += d[b + 1] * (1 - mix); }
            }
            x *= s.now / 32768; y *= s.now / 32768;
            l += x; r += y;
            const p = Math.abs(x) > Math.abs(y) ? Math.abs(x) : Math.abs(y);
            if (p > s.peak) s.peak = p;
          }
          g.n++;
        }

        if (!this.count && this.beats && this.nextBeat < this.beats.length && this.pos >= this.beats[this.nextBeat].pos) {
          if (this.clickOn) { this.clickAge = 0; this.clickAccent = this.beats[this.nextBeat].accent; }
          this.nextBeat++;
        }
        l *= this.env; r *= this.env;
        const before = this.pos;
        this.pos += this.speed;
        if (this.count) { /* fading out under the count; it sets the position when it ends */ }
        else if (this.loop && before < this.loop.b && this.pos >= this.loop.b) {
          this.speed = this.loop.speed;
          this.port.postMessage({ looped: true, speed: this.speed });
          if (this.loop.count) this.startCount(this.loop.a, this.loop.count);
          else this.jump(this.loop.a + (this.pos - this.loop.b));
        } else if (this.pos >= this.length) {
          this.playing = false; this.env = 0;
          this.jump(0);
          this.port.postMessage({ ended: true });
        }
      }
      if (this.clickAge < 0.05 * sampleRate) {
        const t = this.clickAge++ / sampleRate;
        const c = Math.sin(2 * Math.PI * (this.clickAccent ? 1760 : 1175) * t) * Math.exp(-t * 90) * 0.5;
        l += c; r += c;
      }
      left[i] = l; right[i] = r;
    }
    this.sinceReport += left.length;
    if ((this.env > 0 || this.count) && this.sinceReport >= 1024) this.report();
    return true;
  }
}

registerProcessor('stem-player', StemPlayer);
