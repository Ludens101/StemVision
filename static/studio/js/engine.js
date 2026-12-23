/* Audio engine: loads the stem files, and drives the worklet that plays them. */
const RATE = 44100;

/** Raw 16-bit stereo samples of a WAV file, without decoding or copying. */
function wavSamples(buf) {
  const v = new DataView(buf);
  if (v.getUint32(0) !== 0x52494646) return null; // "RIFF"
  let ok = false;
  for (let p = 12; p + 8 <= buf.byteLength;) {
    const id = v.getUint32(p), size = v.getUint32(p + 4, true);
    if (id === 0x666d7420) { // "fmt "
      ok = v.getUint16(p + 8, true) === 1 && v.getUint16(p + 10, true) === 2
        && v.getUint32(p + 12, true) === RATE && v.getUint16(p + 22, true) === 16;
    } else if (id === 0x64617461) { // "data"
      if (!ok || (p + 8) % 2) return null;
      return new Int16Array(buf, p + 8, Math.floor(Math.min(size, buf.byteLength - p - 8) / 4) * 2);
    }
    p += 8 + size + (size % 2);
  }
  return null;
}

async function decodeSamples(buf) {
  const audio = await new OfflineAudioContext(2, 1, RATE).decodeAudioData(buf);
  const l = audio.getChannelData(0), r = audio.getChannelData(audio.numberOfChannels > 1 ? 1 : 0);
  const out = new Int16Array(l.length * 2);
  for (let i = 0; i < l.length; i++) {
    out[2 * i] = Math.max(-1, Math.min(1, l[i])) * 32767;
    out[2 * i + 1] = Math.max(-1, Math.min(1, r[i])) * 32767;
  }
  return out;
}

export class Engine {
  constructor({ onEnded, onPeaks, onSpeed }) {
    Object.assign(this, { onEnded, onPeaks, onSpeed });
    this.ctx = null; this.node = null;
    this.ready = false; this.playing = false;
    this.speed = 1; this.semitones = 0; this.volume = 1; this.sinkId = '';
    this.gains = {}; this.loop = null; this.beats = []; this.perBar = 4; this.clickOn = false;
    this.countIn = false; this.counted = null; // clicks heard so far of a running count-in, else null
    this.trainer = null; this.passes = 0; // speed trainer { to, step, every }, and loop passes played with it
    this.duration = 0;
    this.base = { pos: 0, at: 0 }; this.epoch = 0;
    this.pending = null; this.abort = null;
  }

  async load(project, onProgress) {
    this.pause();
    this.abort?.abort();
    const { signal } = (this.abort = new AbortController());
    this.ready = false; this.pending = null; this.loop = null;
    this.duration = project.duration;
    this.base = { pos: 0, at: 0 };
    this.node?.port.postMessage({ type: 'load', stems: [], length: 0 }); // free the previous song first

    let done = 0;
    const url = `/api/projects/${project.id}`;
    const stems = await Promise.all(project.stems.map(async (name) => {
      let data = null;
      const wav = await fetch(`${url}/export/wav/${name}`, { signal });
      if (wav.ok) {
        const buf = await wav.arrayBuffer();
        data = wavSamples(buf) || await decodeSamples(buf);
      } else {
        const mp3 = await fetch(`${url}/audio/${name}`, { signal });
        if (!mp3.ok) throw new Error(`${name}: HTTP ${mp3.status}`);
        data = await decodeSamples(await mp3.arrayBuffer());
      }
      signal.throwIfAborted();
      onProgress(++done, project.stems.length);
      return { name, data };
    }));
    signal.throwIfAborted();
    this.pending = stems;
    this.ready = true;
    if (this.node) this.#handOver();
  }

  #handOver() {
    const stems = this.pending.map((s) => ({ ...s, gain: this.gains[s.name] ?? 1 }));
    this.pending = null;
    this.#send({ type: 'load', stems, length: Math.floor(this.duration * RATE) }, stems.map((s) => s.data.buffer));
    this.#sendGrid();
    this.#sendLoop();
    this.#sendSeek(this.base.pos);
  }

  #send(msg, transfer = []) { this.node?.port.postMessage(msg, transfer); }
  /** Tells the player the loop, and ahead of time how its next pass goes: how fast, and the count-in for that. */
  #sendLoop() {
    const speed = this.#nextSpeed();
    this.#send({ type: 'region', value: this.loop && { a: this.loop.a * RATE, b: this.loop.b * RATE, speed, count: this.#countTo(this.loop.a, speed) } });
  }
  #nextSpeed() {
    const { trainer: tr, speed } = this;
    if (!tr || speed >= tr.to || (this.passes + 1) % tr.every) return speed;
    return Math.min(tr.to, Math.round((speed + tr.step) * 100) / 100);
  }
  #sendGrid() { this.#send({ type: 'grid', beats: this.beats.map((b) => ({ pos: b.time * RATE, accent: b.accent })) }); }
  #sendSeek(t) { this.#send({ type: 'seek', pos: t * RATE, epoch: ++this.epoch }); }

  /**
   * One bar of clicks leading to `time`, at the current speed. They sit on the song's own beats, so starting
   * in the middle of a bar still counts the right beats.
   */
  #countTo(time, speed = this.speed) {
    const b = this.beats;
    if (!this.countIn || b.length < 2) return null;
    let i = b.findLastIndex((x) => x.time <= time);
    i = Math.max(0, Math.min(b.length - 2, i));
    const beat = b[i + 1].time - b[i].time, x = i + (time - b[i].time) / beat;
    const step = (beat / speed) * RATE, first = Math.ceil(x - this.perBar - 0.03);
    const clicks = [];
    for (let n = first; n < x - 0.03; n++) clicks.push({ at: Math.max(0, Math.round((n - first) * step)), accent: n % this.perBar === 0 });
    return { clicks, total: Math.round((x - first) * step) };
  }
  #sendPlay() {
    const count = this.#countTo(this.base.pos);
    const now = this.ctx.currentTime;
    this.counted = count ? 0 : null;
    this.base = { pos: this.base.pos, at: now + (count ? count.total / RATE : 0) };
    this.#send({ type: 'play', count });
  }

  /** Browsers only allow sound after a click or key press, so this runs on the first one that needs it. */
  async start() {
    this.starting ??= (async () => {
      this.ctx = new AudioContext({ sampleRate: RATE, latencyHint: 'interactive' });
      await this.ctx.audioWorklet.addModule('/static/studio/js/worklet.js');
      this.node = new AudioWorkletNode(this.ctx, 'stem-player', { numberOfInputs: 0, outputChannelCount: [2] });
      this.master = new GainNode(this.ctx, { gain: this.volume });
      this.node.connect(this.master).connect(this.ctx.destination);
      this.node.port.onmessage = ({ data }) => {
        if (data.ended) { this.playing = false; this.counted = null; this.base = { pos: 0, at: 0 }; this.onEnded(); return; }
        if (data.looped) {
          this.passes++;
          if (data.speed !== this.speed) { this.speed = data.speed; this.onSpeed(); }
          this.#sendLoop();
          return;
        }
        if (data.epoch !== this.epoch) return; // sent before the latest seek
        this.base = { pos: data.pos / RATE, at: data.at };
        if (this.playing) this.counted = data.counted;
        this.onPeaks(data.peaks);
      };
      this.#send({ type: 'rate', value: this.speed });
      this.setPitch(this.semitones);
      this.#send({ type: 'click', on: this.clickOn });
      if (this.sinkId) await this.setSink(this.sinkId).catch(() => {});
    })();
    await this.starting;
    if (this.ctx.state === 'suspended') await this.ctx.resume();
    if (this.pending) this.#handOver();
  }

  async play() {
    if (!this.ready || this.playing) return;
    this.playing = true;
    await this.start();
    if (!this.playing) return; // paused again while starting
    this.#sendPlay();
  }

  pause() {
    if (!this.playing) return;
    const t = this.time();
    this.playing = false; this.counted = null;
    this.#send({ type: 'pause' });
    this.base = { pos: t, at: 0 };
    this.#sendSeek(t);
  }

  seek(t) {
    t = Math.max(0, Math.min(this.duration - 0.05, t));
    this.base = { pos: t, at: this.ctx?.currentTime ?? 0 };
    this.#sendSeek(t);
    if (this.counted !== null) this.#sendPlay(); // moved during a count-in: count again from here
  }

  /** Position that is audible right now, in seconds of the song. */
  time() {
    if (!this.playing || !this.ctx || this.counted !== null) return this.base.pos;
    const latency = this.ctx.outputLatency || this.ctx.baseLatency || 0;
    let t = this.base.pos + (this.ctx.currentTime - this.base.at - latency) * this.speed;
    if (this.loop && this.base.pos < this.loop.b && t >= this.loop.b) t = this.countIn ? this.loop.a : t - (this.loop.b - this.loop.a);
    return Math.max(0, Math.min(this.duration, t));
  }

  setSpeed(v) {
    if (this.playing && this.counted === null) this.base = { pos: this.base.pos + (this.ctx.currentTime - this.base.at) * this.speed, at: this.ctx.currentTime };
    this.speed = v;
    this.#send({ type: 'rate', value: v });
    this.#sendLoop(); // its count-in follows the speed
  }
  /** Plays everything but the drums higher or lower. */
  setPitch(semitones) { this.semitones = semitones; this.#send({ type: 'pitch', ratio: 2 ** (semitones / 12) }); }
  setGain(name, value) { this.gains[name] = value; this.#send({ type: 'gain', name, value }); }
  setVolume(v) { this.volume = v; this.master?.gain.setTargetAtTime(v, this.ctx.currentTime, 0.015); }
  setLoop(loop) { this.loop = loop; this.passes = 0; this.#sendLoop(); }
  /** Plays the loop a `step` faster after `every` passes, until the speed `to`. */
  setTrainer(trainer) { this.trainer = trainer; this.passes = 0; this.#sendLoop(); }
  setBeats(beats, perBar) { this.beats = beats; this.perBar = perBar; this.#sendGrid(); this.#sendLoop(); }
  setCountIn(on) { this.countIn = on; this.#sendLoop(); }
  setClick(on) { this.clickOn = on; this.#send({ type: 'click', on }); }
  async setSink(id) { this.sinkId = id; await this.ctx?.setSinkId?.(id); }

  /** Short plucked notes, to hear the note or chord being edited. */
  async pluck(...midis) {
    await this.start();
    const now = this.ctx.currentTime;
    this.plucked?.gain.cancelScheduledValues(now).setTargetAtTime(0, now, 0.01);
    this.plucked = new GainNode(this.ctx, { gain: 0 });
    this.plucked.gain.setTargetAtTime(0.35 / Math.sqrt(midis.length), now, 0.004);
    this.plucked.gain.setTargetAtTime(0, now + 0.05, 0.18);
    this.plucked.connect(this.master);
    for (const midi of midis) {
      const osc = new OscillatorNode(this.ctx, { type: 'triangle', frequency: 440 * 2 ** ((midi - 69) / 12) });
      osc.connect(this.plucked);
      osc.start(now); osc.stop(now + 1);
    }
  }

  async testTone() {
    await this.start();
    const now = this.ctx.currentTime;
    [440, 554.37, 659.25].forEach((frequency, i) => {
      const osc = new OscillatorNode(this.ctx, { type: 'triangle', frequency });
      const gain = new GainNode(this.ctx, { gain: 0 });
      const t = now + i * 0.12;
      gain.gain.setValueAtTime(0.0001, t);
      gain.gain.exponentialRampToValueAtTime(0.25, t + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.5);
      osc.connect(gain).connect(this.master);
      osc.start(t); osc.stop(t + 0.55);
    });
  }
}
