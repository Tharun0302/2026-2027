class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    // Keep recording on the audio thread even while the UI is busy drawing.
    this.samples = new Float32Array(30 * sampleRate);
    this.used = 0;
    this.port.onmessage = () => this.finish();
  }

  finish() {
    if (!this.samples) return;
    const clip = this.samples.subarray(0, this.used);
    this.samples = null;
    this.port.postMessage(clip, [clip.buffer]);
  }

  process(inputs) {
    if (!this.samples) return false;
    const frame = inputs[0]?.[0];
    if (!frame) {
      if (this.used) throw Error("Microphone input interrupted");
      return true;
    }
    const n = Math.min(frame.length, this.samples.length - this.used);
    this.samples.set(
      n === frame.length ? frame : frame.subarray(0, n),
      this.used,
    );
    this.used += n;
    if (this.used === this.samples.length) this.finish();
    return !!this.samples;
  }
}
registerProcessor("capture", Capture);
