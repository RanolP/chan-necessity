// Streaming orchestration of the live-caught v0.6.0 pipeline: PCM -> CQT -> shingles ->
// encoder -> Stage-1 -> three context trackers (8/16/24 s) -> finalize -> timeline.
import type { Segment, TimelineMessage } from "../protocol.ts";
import { CqtStream, SAMPLE_RATE, FPS } from "./cqt.ts";
import { type Encoder, EMB_DIM, HOP_F, shingleCount, shingleInput } from "./encoder.ts";
import { type Lcvt1Db, SONG_AID_STRIDE, displayArtist, displayTitle } from "./lcvt1.ts";
import { extractMultisignal } from "./signals.ts";
import { finalTimeline, smoothSinging, type SongRange } from "./singing.ts";
import {
    type Candidate,
    FinalizeCache,
    type Observation,
    type SongSpan,
    Stage3Tracker,
    V060_CONFIG,
    finalizeSegments,
} from "./tracker.ts";
import { round } from "./util.ts";

/** Context length (s) and shingles per window, shortest first (the pick order). */
const CTX = [
    [8, 1],
    [16, 5],
    [24, 9],
] as const;
const HOP_S = 2;
/** Audio before the all-contexts frontier that a later step may still change. */
const SETTLE_MARGIN_S = 10;

interface Stepped {
    o: Observation;
    locked: boolean;
}

export interface PipelineOptions {
    db: Lcvt1Db;
    encoder: Encoder;
    artists: Map<string, string>;
}

export class Pipeline {
    private readonly db: Lcvt1Db;
    private readonly encoder: Encoder;
    private readonly artists: Map<string, string>;
    private readonly cqt = new CqtStream();
    private embs: Float32Array[] = [];
    private sing: number[] = [];
    private readonly trackers = CTX.map(() => new Stage3Tracker(this.dbRef()));
    private stepped: Stepped[][] = CTX.map(() => []);
    private chosen: Observation[] = [];
    private cache = new FinalizeCache();
    private flushed = false;
    private input = new Float32Array(144 * 200);

    constructor(opts: PipelineOptions) {
        this.db = opts.db;
        this.encoder = opts.encoder;
        this.artists = opts.artists;
    }

    private dbRef() {
        return { track: (a: number) => this.db.track(a), arrangements: (u: string, f: number) => this.db.arrangements(u, f) };
    }

    /** Seconds of audio received so far. */
    get processed(): number {
        return this.cqt.samples / SAMPLE_RATE;
    }

    reset(): void {
        this.cqt.reset();
        this.embs = [];
        this.sing = [];
        this.trackers.forEach((t) => t.reset());
        this.stepped = CTX.map(() => []);
        this.chosen = [];
        this.cache.clear();
        this.flushed = false;
    }

    /** Feeds PCM and advances every step whose window is complete. */
    async push(pcm: Float32Array): Promise<void> {
        this.cqt.push(pcm);
        await this.advance(false);
    }

    /** No more audio: run the steps whose windows are cut short by the end. */
    async flush(): Promise<void> {
        this.flushed = true;
        await this.advance(true);
    }

    private async advance(end: boolean): Promise<void> {
        const n = shingleCount(this.cqt.frames);
        while (this.embs.length < n) {
            const k = this.embs.length;
            const e = await this.encoder.encode(shingleInput(this.cqt.data, k, this.input));
            if (e.emb.length !== EMB_DIM) throw new Error(`encoder returned ${e.emb.length} dims`);
            this.embs.push(e.emb);
            this.sing.push(e.p);
        }
        for (let k = 0; k < CTX.length; k++) {
            const [c, M] = CTX[k]!;
            const st = this.stepped[k]!;
            for (let i = st.length; end ? i < n : i + M - 1 < n; i++) st.push(await this.step(k, i, c, M, n));
        }
        const all = Math.min(...this.stepped.map((s) => s.length));
        while (this.chosen.length < all) {
            const i = this.chosen.length;
            this.chosen.push(structuredClone(this.pick(i)));
        }
    }

    private pick(i: number): Observation {
        for (let k = 0; k < CTX.length; k++) {
            const s = this.stepped[k]![i];
            if (s?.locked) return s.o;
        }
        return this.stepped[CTX.length - 1]![i]!.o;
    }

    private async step(k: number, i: number, c: number, M: number, n: number): Promise<Stepped> {
        const hits = this.db.searchStage1(i, this.embs.slice(i, Math.min(i + M, n)));
        const prev = this.stepped[k]![i - 1]?.o;
        const want = hits.map((h) => h.songIdx);
        if (prev && this.trackers[k]!.locked) want.push(Math.floor(prev.aid / SONG_AID_STRIDE));
        await this.db.ensureSongs(want);
        const cands: Candidate[] = [];
        for (const h of hits) {
            const w = this.db.work(h.songIdx);
            if (w) cands.push([w.id, h.songIdx * SONG_AID_STRIDE + h.arrLocal, h.coarseOffsetS, h.rawScore]);
        }
        const q = extractMultisignal(this.cqt.data, this.cqt.frames, i * HOP_F, c * FPS);
        const o = this.trackers[k]!.step(i * HOP_S, i * HOP_S + c, q, cands);
        return { o, locked: this.trackers[k]!.locked && o.tracked };
    }

    /** The whole timeline so far; the tail beyond the all-contexts frontier is provisional. */
    async timeline(): Promise<TimelineMessage> {
        const dur = this.processed;
        const obs = this.chosen.map((o) => structuredClone(o));
        if (!this.flushed) {
            for (let i = this.chosen.length; ; i++) {
                const avail = CTX.map((_, k) => this.stepped[k]![i]).filter((s) => s !== undefined);
                if (!avail.length) break;
                obs.push(structuredClone((avail.find((s) => s.locked) ?? avail[avail.length - 1]!).o));
            }
        }
        const cfg = V060_CONFIG;
        const songs = new Set<number>();
        for (const o of obs)
            if (o.tracked || (o.peakZ >= cfg.confirmLockPeakZ && o.score >= cfg.confirmLockScore)) songs.add(Math.floor(o.aid / SONG_AID_STRIDE));
        await this.db.ensureSongs(songs);
        const spans = finalizeSegments(obs, this.dbRef(), this.cqt.data, this.cqt.frames, this.cache);
        const ranges = finalTimeline(
            spans.map((s): SongRange => ({ startS: s.startS, endS: s.endS, songId: s.songId })),
            smoothSinging(this.sing),
            dur,
        );
        const bySpan = new Map<string, SongSpan>(spans.map((s) => [`${s.songId}@${s.startS}`, s]));
        const segments = ranges.map((r): Segment => {
            const start_s = round(r.start, 1);
            const end_s = round(r.end, 1);
            if (!r.song) return { start_s, end_s, label: r.label === "not_singing" ? "not_singing" : "unknown_song" };
            const span = bySpan.get(`${r.label}@${r.start}`);
            const idx = this.db.songIdxOf(r.label);
            const w = idx === undefined ? undefined : this.db.work(idx);
            return {
                start_s,
                end_s,
                label: "song",
                songId: r.label,
                title: w ? displayTitle(w) : undefined,
                artist: w ? displayArtist(w, this.artists) : undefined,
                songPos_s: span?.songPosS,
                semitone: span?.semitone,
            };
        });
        const settledUntil = this.flushed ? dur : Math.max(0, HOP_S * this.chosen.length - SETTLE_MARGIN_S);
        return { type: "timeline", segments, settledUntil, processed: dur, final: this.flushed };
    }
}
