// Realtime tap on the shared capture bus (shared/audio.ts): the same
// downmix-and-decimate AudioWorklet approach as captions, in a processor of
// its own. No second AudioContext or MediaElementSource is made; the shared
// graph rebinds the bus to whatever <video> the player has.
//
// The AudioContext can only be started inside a user gesture, so start()
// either runs at once (a context is already running, e.g. captions started
// it) or waits for the viewer's next click/key press.
import { cbAudio } from "../shared/audio.ts";
import { getLogger } from "../shared/logtape.ts";

const logger = getLogger(["live-caught", "tap"]);
const SR = 16000;
const CHUNK = 1600; // worklet chunk, 100 ms
const BATCH = 5; // chunks per message, 0.5 s

const WORKLET_SRC = `
class CbLcTap extends AudioWorkletProcessor {
  constructor() { super(); this.ratio = sampleRate / ${SR}; this.acc = 0; this.n = 0; this.pos = 0; this.buf = new Float32Array(${CHUNK}); this.len = 0; }
  process(inputs) {
    const ch = inputs[0];
    if (!ch || !ch.length) return true;
    const frames = ch[0].length;
    for (let i = 0; i < frames; i++) {
      let s = 0; for (let c = 0; c < ch.length; c++) s += ch[c][i];
      this.acc += s / ch.length; this.n++; this.pos += 1;
      if (this.pos >= this.ratio) {
        this.pos -= this.ratio;
        this.buf[this.len++] = this.acc / this.n; this.acc = 0; this.n = 0;
        if (this.len === this.buf.length) { this.port.postMessage(this.buf, [this.buf.buffer]); this.buf = new Float32Array(${CHUNK}); this.len = 0; }
      }
    }
    return true;
  }
}
registerProcessor('cb-lc-tap', CbLcTap);`;

export interface Tap {
    /** Starts now if a context is running, else on the next gesture. */
    start(): void;
    stop(): void;
    /** Next PCM starts at media/capture second `base`. */
    reset(base: number): void;
    readonly active: boolean;
    /** True while start() waits for a gesture. */
    readonly waiting: boolean;
}

export function createTap(onPcm: (t0: number, pcm: Float32Array) => void, onState: () => void): Tap {
    let node: AudioWorkletNode | null = null;
    let tapped: GainNode | null = null;
    let waiting = false;
    let base = 0;
    let samples = 0;
    let pending: Float32Array[] = [];
    const gestures = ["pointerdown", "keydown", "touchend"] as const;

    const flush = () => {
        if (!pending.length) return;
        const out = new Float32Array(pending.length * CHUNK);
        pending.forEach((c, i) => out.set(c, i * CHUNK));
        const t0 = base + (samples - out.length) / SR;
        pending = [];
        onPcm(t0, out);
    };
    async function begin() {
        const ctx = await cbAudio.context();
        if (!ctx) return false;
        if (!node || node.context !== ctx) {
            const url = URL.createObjectURL(new Blob([WORKLET_SRC], { type: "text/javascript" }));
            await ctx.audioWorklet.addModule(url);
            URL.revokeObjectURL(url);
            node = new AudioWorkletNode(ctx, "cb-lc-tap", { numberOfOutputs: 0 });
            node.port.onmessage = (ev: MessageEvent<Float32Array>) => {
                if (!tapped) return;
                pending.push(ev.data);
                samples += ev.data.length;
                if (pending.length >= BATCH) flush();
            };
        }
        if (!tapped) {
            const bus = cbAudio.openCapture();
            if (!bus) return false;
            bus.connect(node);
            tapped = bus;
            logger.info("tapped capture bus");
        }
        return true;
    }
    const onGesture = () => {
        disarm();
        void begin().then((ok) => {
            if (!ok) arm();
            onState();
        });
    };
    function arm() {
        if (waiting) return;
        waiting = true;
        for (const e of gestures) document.addEventListener(e, onGesture, true);
    }
    function disarm() {
        waiting = false;
        for (const e of gestures) document.removeEventListener(e, onGesture, true);
    }
    return {
        start() {
            if (tapped || waiting) return;
            if (cbAudio.running()) {
                void begin().then((ok) => {
                    if (!ok) arm();
                    onState();
                });
            } else arm();
            onState();
        },
        stop() {
            disarm();
            if (tapped && node) {
                try {
                    tapped.disconnect(node);
                } catch {
                    // already disconnected
                }
                cbAudio.closeCapture();
            }
            tapped = null;
            pending = [];
        },
        reset(b) {
            base = b;
            samples = 0;
            pending = [];
        },
        get active() {
            return !!tapped;
        },
        get waiting() {
            return waiting;
        },
    };
}
