// Streaming orchestration of the live-caught v0.7.0 pipeline: PCM -> CQT -> shingles ->
// encoder -> Stage-1 -> three context trackers (8/16/24 s) -> finalize -> timeline.
import type { Segment, TimelineMessage } from "../protocol.ts";
import { CqtStream, SAMPLE_RATE, FPS } from "./cqt.ts";
import { type Encoder, EMB_DIM, HOP_F, shingleCount, shingleInput } from "./encoder.ts";
import { type Lcvt1Db, SONG_AID_STRIDE, displayArtist, displayTitle } from "./lcvt1.ts";
import { FeatureStore } from "./features.ts";
import { NOT_SINGING, type Piece, UNKNOWN, refineBatch } from "./refine.ts";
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
/** Seconds of compact per-frame features (not raw CQT) kept for boundary refinement; a song is at most about 10 minutes. */
export const FEATURE_S = 600;
/** Seconds of recent state a pipeline keeps by default; a song is at most about 10 minutes, a lock needs about 12 s. */
export const HORIZON_S = 60;

/** An array addressed by absolute index whose head can be dropped. */
class Rolling<T> {
    off = 0;
    items: T[] = [];
    /** Absolute length: one past the newest index. */
    get length(): number {
        return this.off + this.items.length;
    }
    get(i: number): T | undefined {
        return this.items[i - this.off];
    }
    push(x: T): void {
        this.items.push(x);
    }
    slice(from: number, to: number): T[] {
        return this.items.slice(from - this.off, to - this.off);
    }
    trimTo(cut: number): void {
        const d = Math.min(cut, this.length) - this.off;
        if (d > 0) {
            this.items.splice(0, d);
            this.off += d;
        }
    }
    clear(): void {
        this.off = 0;
        this.items = [];
    }
}

interface Stepped {
    o: Observation;
    locked: boolean;
}

export interface PipelineOptions {
    db: Lcvt1Db;
    encoder: Encoder;
    artists: Map<string, string>;
    /** Seconds of recent audio whose state is kept; Infinity keeps everything. Default ${HORIZON_S}. */
    horizonS?: number;
}

export class Pipeline {
    private readonly db: Lcvt1Db;
    private readonly encoder: Encoder;
    private readonly artists: Map<string, string>;
    private readonly cqt = new CqtStream();
    private readonly horizonS: number;
    private readonly features: FeatureStore;
    private embs = new Rolling<Float32Array>();
    private sing = new Rolling<number>();
    private readonly trackers = CTX.map(() => new Stage3Tracker(this.dbRef()));
    private stepped = CTX.map(() => new Rolling<Stepped>());
    private chosen = new Rolling<Observation>();
    /** Segments before `committedS`: frozen and boundary-refined, never reported again differently. */
    private committed: Segment[] = [];
    private committedS = 0;
    /** The last timeline's segments after `committedS`; the part before the window is frozen from it. */
    private out: Segment[] = [];
    private cache = new FinalizeCache();
    private flushed = false;
    private input = new Float32Array(144 * 200);

    constructor(opts: PipelineOptions) {
        this.db = opts.db;
        this.encoder = opts.encoder;
        this.artists = opts.artists;
        this.horizonS = opts.horizonS ?? HORIZON_S;
        this.features = new FeatureStore(Number.isFinite(this.horizonS) ? FEATURE_S : Infinity);
    }

    /** Bytes the compact refinement features hold. */
    get featureBytes(): number {
        return this.features.bytes;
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
        this.embs.clear();
        this.sing.clear();
        this.trackers.forEach((t) => t.reset());
        this.stepped.forEach((r) => r.clear());
        this.chosen.clear();
        this.out = [];
        this.committed = [];
        this.committedS = 0;
        this.features.reset();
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
        this.features.push(this.cqt.data, this.cqt.base, this.cqt.frames);
        const n = shingleCount(this.cqt.frames);
        while (this.embs.length < n) {
            const k = this.embs.length;
            const e = await this.encoder.encode(shingleInput(this.cqt.data, k, this.input, this.cqt.base));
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
        this.trim();
    }

    /** Drops everything older than the horizon behind the newest processed time. */
    private trim(): void {
        if (!Number.isFinite(this.horizonS)) return;
        const floor = Math.min(...this.stepped.map((s) => s.length)) - 1;
        const cut = Math.min(Math.floor((this.processed - this.horizonS) / HOP_S), floor, this.embs.length);
        if (cut <= 0) return;
        this.embs.trimTo(cut);
        // A singing step covers [2i+3, 2i+5): two older ones still reach into the window.
        this.sing.trimTo(cut - 2);
        this.stepped.forEach((r) => r.trimTo(cut));
        this.chosen.trimTo(cut);
        this.cqt.trim(cut * HOP_F);
        this.cache.prune(cut * HOP_F);
    }

    private pick(i: number): Observation {
        for (let k = 0; k < CTX.length; k++) {
            const s = this.stepped[k]!.get(i);
            if (s?.locked) return s.o;
        }
        return this.stepped[CTX.length - 1]!.get(i)!.o;
    }

    private async step(k: number, i: number, c: number, M: number, n: number): Promise<Stepped> {
        const hits = this.db.searchStage1(i, this.embs.slice(i, Math.min(i + M, n)));
        const prev = this.stepped[k]!.get(i - 1)?.o;
        const want = hits.map((h) => h.songIdx);
        if (prev && this.trackers[k]!.locked) want.push(Math.floor(prev.aid / SONG_AID_STRIDE));
        await this.db.ensureSongs(want);
        const cands: Candidate[] = [];
        for (const h of hits) {
            const w = this.db.work(h.songIdx);
            if (w) cands.push([w.id, h.songIdx * SONG_AID_STRIDE + h.arrLocal, h.coarseOffsetS, h.rawScore]);
        }
        const q = extractMultisignal(this.cqt.data, this.cqt.frames, i * HOP_F, c * FPS, this.cqt.base);
        const o = this.trackers[k]!.step(i * HOP_S, i * HOP_S + c, q, cands);
        return { o, locked: this.trackers[k]!.locked && o.tracked };
    }

    /**
     * Refines and commits the leading finished segments of `out`: those ending before `freeze`, up to the last
     * one with a song or an Unknown Song in it (a Not Singing stretch may still be eaten by the next piece's start).
     * Everything when the stream is flushed.
     */
    private async commit(freeze: number, dur: number): Promise<void> {
        const out = this.out;
        let n = 0;
        if (this.flushed) n = out.length;
        else {
            for (let i = 0; i < out.length && out[i]!.end_s <= freeze + 1e-6; i++) if (out[i]!.label !== "not_singing") n = i + 1;
        }
        if (n === 0) return;
        const piece = (s: Segment): Piece => ({ start: s.start_s, end: s.end_s, label: s.label === "song" ? s.songId! : s.label, song: s.label === "song", src: s });
        const batch = out.slice(0, n).map(piece);
        const rest = out.slice(n).map(piece);
        const songIds = batch.filter((p) => p.song).map((p) => p.label);
        const idxs = songIds.map((u) => this.db.songIdxOf(u)).filter((i): i is number => i !== undefined);
        await this.db.ensureSongs(idxs);
        const lastOf = (pred: (s: Segment) => boolean) => this.committed.reduce((m, s) => (pred(s) ? Math.max(m, s.end_s) : m), 0);
        const refined = refineBatch(batch, {
            q: this.features.rows5(),
            sig: this.features.activity(),
            refs: (u) => {
                const aids = this.db.arrangements(u, 0).filter((a) => this.db.track(a) !== null);
                return { aids, tracks: aids.map((a) => this.db.track(a)!) };
            },
            prevSongEndS: lastOf((s) => s.label === "song"),
            prevActiveEndS: lastOf((s) => s.label !== "not_singing"),
            nextSongStartS: rest.find((p) => p.song)?.start ?? Infinity,
            nextActiveStartS: rest.find((p) => p.label !== NOT_SINGING)?.start ?? dur,
        });
        const done: Segment[] = refined.map((p) => {
            const start_s = round(p.start, 1);
            const end_s = round(p.end, 1);
            const src = p.src as Segment | undefined;
            if (p.song && src) return { ...src, start_s, end_s, songPos_s: src.songPos_s === undefined ? undefined : round(src.songPos_s + start_s - src.start_s, 1) };
            return { start_s, end_s, label: p.label === UNKNOWN ? "unknown_song" : "not_singing" };
        });
        for (const seg of done) {
            const last = this.committed[this.committed.length - 1];
            if (last && last.label === seg.label && last.songId === seg.songId && Math.abs(last.end_s - seg.start_s) < 0.05) last.end_s = seg.end_s;
            else this.committed.push(seg);
        }
        this.committedS = this.committed[this.committed.length - 1]?.end_s ?? 0;
        // a refined piece may have grown into the pending part: it starts where the committed part ends
        this.out = out.slice(n).flatMap((s): Segment[] => {
            if (s.end_s <= this.committedS + 1e-6) return [];
            if (s.start_s >= this.committedS) return [s];
            return [{ ...s, start_s: this.committedS, songPos_s: s.songPos_s === undefined ? undefined : round(s.songPos_s + this.committedS - s.start_s, 1) }];
        });
    }

    /**
     * The whole timeline so far; the tail beyond the all-contexts frontier is provisional.
     * Only the window is finalized again: what ended before it is carried over from the last call.
     */
    async timeline(): Promise<Omit<TimelineMessage, "epoch">> {
        const dur = this.processed;
        const first = this.chosen.off;
        const from = first * HOP_S;
        const obs = this.chosen.items.map((o) => structuredClone(o));
        if (!this.flushed) {
            for (let i = this.chosen.length; ; i++) {
                const avail = CTX.map((_, k) => this.stepped[k]!.get(i)).filter((s) => s !== undefined);
                if (!avail.length) break;
                obs.push(structuredClone((avail.find((s) => s.locked) ?? avail[avail.length - 1]!).o));
            }
        }
        const cfg = V060_CONFIG;
        const songs = new Set<number>();
        for (const o of obs)
            if (o.tracked || (o.peakZ >= cfg.confirmLockPeakZ && o.score >= cfg.confirmLockScore)) songs.add(Math.floor(o.aid / SONG_AID_STRIDE));
        await this.db.ensureSongs(songs);
        const spans = finalizeSegments(obs, this.dbRef(), this.cqt.data, this.cqt.frames, this.cache, cfg, this.cqt.base);
        // The window's oldest half is only context for the spans and the singing states (a lock needs
        // a dozen seconds of hits); what is before `freeze` stays as the last call reported it.
        const freeze = first > 0 ? from + Math.floor(this.horizonS / 2 / HOP_S) * HOP_S : 0;
        const frozen: Segment[] = [];
        for (const s of this.out) {
            if (s.start_s >= freeze) break;
            frozen.push({ ...s, end_s: Math.min(s.end_s, freeze) });
        }
        const ranges = finalTimeline(
            spans.map((s): SongRange => ({ startS: s.startS, endS: s.endS, songId: s.songId })),
            smoothSinging(this.sing.items),
            dur,
            undefined,
            this.sing.off,
            from,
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
        // Join the frozen part to the fresh one; a song cut by the window keeps its earlier start and position.
        const tail = frozen;
        const fresh: Segment[] = [];
        for (const seg of segments) {
            if (seg.end_s <= freeze) continue;
            if (seg.start_s >= freeze) fresh.push(seg);
            else
                // cut by the freeze point: same song, so the position moves with the start
                fresh.push({ ...seg, start_s: freeze, songPos_s: seg.songPos_s === undefined ? undefined : round(seg.songPos_s + freeze - seg.start_s, 1) });
        }
        fresh.forEach((seg, i) => {
            const last = tail[tail.length - 1];
            if (i === 0 && last && last.label === seg.label && last.songId === seg.songId && Math.abs(last.end_s - seg.start_s) < 0.05) last.end_s = seg.end_s;
            else tail.push(seg);
        });
        this.out = tail;
        await this.commit(freeze, dur);
        const all = [...this.committed, ...this.out];
        const settledUntil = this.flushed ? dur : Math.max(0, HOP_S * this.chosen.length - SETTLE_MARGIN_S);
        return { type: "timeline", segments: all, settledUntil, processed: dur, final: this.flushed };
    }
}
