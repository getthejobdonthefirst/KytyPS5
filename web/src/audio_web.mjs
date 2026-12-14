// Plays what a guest outputs through sceAudioOut (kyty.takeAudio()) with WebAudio.
//
// Each port's samples are scheduled back to back on the AudioContext's clock, a little ahead of
// the current time. The emulator paces the guest's outputs by the port's sample clock, so the
// queue stays short. When the guest falls behind (an underrun), the port starts again a little
// ahead of now; samples that would start too far ahead are dropped, so latency stays bounded.

export class AudioWeb {
	constructor({ lead = 0.06, maxLead = 0.3 } = {}) {
		this.ctx = null;
		this.gain = null;
		this.volume = 1;
		this.lead = lead;       // seconds scheduled ahead at a start or after an underrun
		this.maxLead = maxLead; // samples starting further ahead than this are dropped
		this.next = new Map();  // port -> context time where its next samples start
		this.stats = { frames: 0, seconds: 0, chunks: 0, underruns: 0, dropped: 0 };
	}

	// Creates or resumes the AudioContext. Browsers let it start only after a click or a key
	// press, so call this from one.
	resume() {
		const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
		if (!AC) return false;
		if (!this.ctx) {
			this.ctx = new AC({ latencyHint: 'interactive' });
			this.gain = this.ctx.createGain();
			this.gain.gain.value = this.volume;
			this.gain.connect(this.ctx.destination);
		}
		if (this.ctx.state === 'suspended') this.ctx.resume();
		return true;
	}

	get running() {
		return !!this.ctx && this.ctx.state === 'running';
	}

	setVolume(v) {
		this.volume = v;
		if (this.gain) this.gain.gain.value = v;
	}

	// A new program: forget the ports' timelines and counts.
	reset() {
		this.next.clear();
		this.stats = { frames: 0, seconds: 0, chunks: 0, underruns: 0, dropped: 0 };
	}

	// Schedules [{port, rate, samples: Float32Array of interleaved stereo}] from kyty.takeAudio().
	play(chunks) {
		for (const c of chunks) {
			const frames = c.samples.length >> 1;
			if (frames === 0) continue;
			if (!this.running || c.rate < 3000 || c.rate > 768000) {
				this.stats.dropped += frames;
				continue;
			}
			const now = this.ctx.currentTime;
			let t = this.next.get(c.port);
			if (t === undefined || t < now + 0.005) {
				if (t !== undefined) this.stats.underruns++;
				t = now + this.lead;
			}
			if (t - now > this.maxLead) {
				this.stats.dropped += frames;
				continue;
			}
			const buffer = this.ctx.createBuffer(2, frames, c.rate);
			const left = buffer.getChannelData(0), right = buffer.getChannelData(1);
			for (let i = 0; i < frames; i++) {
				left[i] = c.samples[2 * i];
				right[i] = c.samples[2 * i + 1];
			}
			const source = this.ctx.createBufferSource();
			source.buffer = buffer;
			source.connect(this.gain);
			source.start(t);
			this.next.set(c.port, t + frames / c.rate);
			this.stats.frames += frames;
			this.stats.seconds += frames / c.rate;
			this.stats.chunks++;
		}
	}
}
