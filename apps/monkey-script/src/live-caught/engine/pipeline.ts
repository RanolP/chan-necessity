// Streaming orchestration of the live-caught v0.7.0 pipeline: PCM -> CQT -> shingles ->
// encoder -> Stage-1 -> three context trackers (8/16/24 s) -> finalize -> timeline.
import type { Segment, TimelineMessage } from "../protocol.ts";
import { CqtStream, N_BINS, SAMPLE_RATE, FPS } from "./cqt.ts";
import { type Encoder, EMB_DIM, HOP_F, SHINGLE_F, shingleCount, shingleInput } from "./encoder.ts";
import { type AlignJob, type Aligner, scoreAt } from "./gpu-align.ts";
import type { AlignmentScore } from "./stage2.ts";
import { type Lcvt1Db, SONG_AID_STRIDE, allTitles, displayArtist, displayTitle } from "./lcvt1.ts";
import { FeatureStore } from "./features.ts";
import { NOT_SINGING, type Piece, UNKNOWN, refineBatch } from "./refine.ts";
import { type Track, extractMultisignal } from "./signals.ts";
import { finalTimeline, HOP_S as SING_HOP_S, STEP_SHIFT_S, smoothSinging, type SongRange } from "./singing.ts";
import {
    type Candidate,
    FinalizeCache,
    type Observation,
    type SongSpan,
    Stage3Tracker,
    V060_CONFIG,
    finalizeSegments,
} from "./tracker.ts";
import { median, round } from "./util.ts";

/** Context length (s) and shingles per window, shortest first (the pick order). */
const CTX = [
    [8, 1],
    [16, 5],
    [24, 9],
] as const;
const HOP_S = 2;
/** Most shingles handed to the encoder in one call. */
const ENCODE_BATCH = 64;
/** Audio before the all-contexts frontier that a later step may still change. */
const SETTLE_MARGIN_S = 10;
/** Seconds of compact per-frame features (not raw CQT) kept for boundary refinement; a song is at most about 10 minutes. */
export const FEATURE_S = 600;
/** Seconds of recent state a pipeline keeps by default; a song is at most about 10 minutes, a lock needs about 12 s. */
export const HORIZON_S = 60;
/** A take's position samples stop carrying over after this long without an observation of the same arrangement. */
const POS_TAKE_GAP_S = 20;
/** The singing-onset hint is only meaningful when the segment starts this close to the song's start (s). */
const VOCAL_HINT_MAX_POS_S = 15;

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
    /** Computes the candidate alignments of a chunk of steps in one go (the GPU); the CPU only replays the tracker over the table. */
    aligner?: Aligner;
    /** Called when the aligner fails and the pipeline continues with CPU alignments. */
    onAlignerError?: (error: unknown) => void;
}

/** Tracker steps whose candidate alignments are asked for together. */
const CHUNK = 16;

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
    /** `t - offsetS` samples per song arrangement for the take being heard, kept across the window trim. */
    private posHist = new Map<string, { firstT: number; t: number; samples: number[] }>();
    /** What a hop-by-hop run would have seen of the audio at the hop being replayed (bulk mode). */
    private view: { samples: number; frames: number } | null = null;
    /** Steps of each context a hop-by-hop run would have finished by now; the rest are computed ahead. */
    private vis: number[] = CTX.map(() => Infinity);
    /** Singing probabilities encoded ahead of their hop. */
    private singAhead: number[] = [];
    /** Null: every alignment runs on the CPU. */
    aligner: Aligner | null;
    private readonly onAlignerError: ((error: unknown) => void) | undefined;

    constructor(opts: PipelineOptions) {
        this.aligner = opts.aligner ?? null;
        this.onAlignerError = opts.onAlignerError;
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
        return (this.view?.samples ?? this.cqt.samples) / SAMPLE_RATE;
    }

    private visLen(k: number): number {
        return Math.min(this.stepped[k]!.length, this.vis[k]!);
    }

    reset(): void {
        this.db.resetStream();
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
        this.posHist.clear();
        this.flushed = false;
        this.view = null;
        this.vis = CTX.map(() => Infinity);
        this.singAhead = [];
    }

    /**
     * Feeds a long piece of PCM: the CQT, the encoder and the tracker steps (whose alignments the aligner computes
     * in chunks) run ahead over all of it, then the hops are replayed one by one, each followed by `onHop` (the
     * timeline), so the reported timelines are those of a hop-by-hop run.
     */
    async pushBulk(pcm: Float32Array, onHop: () => Promise<void>): Promise<void> {
        const hop = HOP_S * SAMPLE_RATE;
        const marks: { samples: number; frames: number }[] = [];
        for (let at = 0; at < pcm.length; at += hop) {
            this.cqt.push(pcm.subarray(at, at + hop));
            marks.push({ samples: this.cqt.samples, frames: this.cqt.frames });
        }
        await this.encodeNew((e) => {
            this.embs.push(e.emb);
            this.singAhead.push(e.p);
        });
        const n = shingleCount(this.cqt.frames);
        for (let k = 0; k < CTX.length; k++) {
            const [c, M] = CTX[k]!;
            await this.stepChunked(k, c, M, n, n - M + 1);
        }
        try {
            for (const m of marks) {
                this.view = m;
                this.features.push(this.cqt.data, this.cqt.base, m.frames);
                const nh = shingleCount(m.frames);
                while (this.sing.length < nh && this.singAhead.length) this.sing.push(this.singAhead.shift()!);
                CTX.forEach(([, M], k) => (this.vis[k] = Math.max(0, nh - M + 1)));
                this.pickNew();
                this.trim();
                await onHop();
            }
        } finally {
            this.view = null;
            this.vis = CTX.map(() => Infinity);
        }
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
        await this.encodeNew((e) => {
            this.embs.push(e.emb);
            this.sing.push(e.p);
        });
        for (let k = 0; k < CTX.length; k++) {
            const [c, M] = CTX[k]!;
            const st = this.stepped[k]!;
            if (this.aligner) await this.stepChunked(k, c, M, n, end ? n : n - M + 1);
            else for (let i = st.length; end ? i < n : i + M - 1 < n; i++) st.push(await this.step(k, i, c, M, n));
        }
        this.pickNew();
        this.trim();
    }

    /** Every shingle this push completed goes to the encoder together. */
    private async encodeNew(sink: (e: { emb: Float32Array; p: number }) => void): Promise<void> {
        const n = shingleCount(this.cqt.frames);
        let have = this.embs.length;
        while (have < n) {
            const inputs: Float32Array[] = [];
            for (let k = have; k < Math.min(n, have + ENCODE_BATCH); k++) inputs.push(shingleInput(this.cqt.data, k, new Float32Array(N_BINS * SHINGLE_F), this.cqt.base));
            for (const e of await this.encoder.encodeMany(inputs)) {
                if (e.emb.length !== EMB_DIM) throw new Error(`encoder returned ${e.emb.length} dims`);
                sink(e);
                have++;
            }
        }
    }

    private pickNew(): void {
        const all = Math.min(...CTX.map((_, k) => this.visLen(k)));
        while (this.chosen.length < all) {
            const i = this.chosen.length;
            const o = this.pick(i);
            this.notePos(o);
            this.chosen.push(structuredClone(o));
        }
    }

    /** Keeps the position samples of the ongoing take; a new take starts after a gap. */
    private notePos(o: Observation): void {
        if (!o.songId || o.offsetS < V060_CONFIG.interiorMinOffsetS || o.peakZ < V060_CONFIG.interiorMinPeakZ) return;
        const key = `${o.songId}:${o.aid}`;
        const h = this.posHist.get(key);
        if (h && o.startS - h.t <= POS_TAKE_GAP_S) {
            h.t = o.startS;
            h.samples.push(o.startS - o.offsetS);
        } else this.posHist.set(key, { firstT: o.startS, t: o.startS, samples: [o.startS - o.offsetS] });
    }

    /** The take's median position offset (`t - offsetS`) when its history overlaps `[startS, endS]`. */
    private takeTZero(songId: string, startS: number, endS: number): number | null {
        let best: { n: number; tz: number } | null = null;
        for (const [key, h] of this.posHist) {
            if (!key.startsWith(`${songId}:`)) continue;
            if (h.t < startS - 30 || h.firstT > endS + 10) continue;
            if (!best || h.samples.length > best.n) best = { n: h.samples.length, tz: median(h.samples) };
        }
        return best ? best.tz : null;
    }

    /** Drops everything older than the horizon behind the newest processed time. */
    private trim(): void {
        if (!Number.isFinite(this.horizonS)) return;
        const floor = Math.min(...CTX.map((_, k) => this.visLen(k))) - 1;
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

    /** The steps of context `k` up to `limit`, with their candidate alignments computed in chunks by the aligner. */
    private async stepChunked(k: number, c: number, M: number, n: number, limit: number): Promise<void> {
        const st = this.stepped[k]!;
        const tr = this.trackers[k]!;
        const radius = V060_CONFIG.stage2SearchRadiusS;
        while (st.length < limit) {
            const i0 = st.length;
            const i1 = Math.min(limit, i0 + CHUNK);
            const pre: { i: number; want: number[]; hits: ReturnType<Lcvt1Db["searchStage1"]>; q: Track }[] = [];
            const songs = new Set<number>();
            for (let i = i0; i < i1; i++) {
                const hits = this.db.searchStage1(i, this.embs.slice(i, Math.min(i + M, n)));
                const want = hits.map((h) => h.songIdx);
                want.forEach((x) => songs.add(x));
                pre.push({ i, want, hits, q: extractMultisignal(this.cqt.data, this.cqt.frames, i * HOP_F, c * FPS, this.cqt.base) });
            }
            await this.db.ensureSongs(songs);
            const followed = tr.activeSong;
            const jobs: AlignJob[] = [];
            const owner: number[] = [];
            const keys: string[] = [];
            const cands = pre.map((p, qi): Candidate[] => {
                const out: Candidate[] = [];
                for (const h of p.hits) {
                    const w = this.db.work(h.songIdx);
                    if (!w) continue;
                    const aid = h.songIdx * SONG_AID_STRIDE + h.arrLocal;
                    out.push([w.id, aid, h.coarseOffsetS, h.rawScore]);
                    if (w.id === followed) continue;
                    for (const a of this.db.arrangements(w.id, aid)) {
                        if (!this.db.track(a)) continue;
                        const coarse = a === aid ? h.coarseOffsetS : null;
                        jobs.push({ q: qi, aid: a, coarse, radius });
                        owner.push(qi);
                        keys.push(`${a}:${coarse}`);
                    }
                }
                return out;
            });
            // a failed aligner is dropped: this chunk and every later one align on the CPU (all table misses)
            let res: Float32Array = new Float32Array(jobs.length * 4).fill(NaN);
            if (this.aligner && jobs.length) {
                try {
                    res = await this.aligner.align(pre.map((p) => p.q), jobs);
                } catch (error) {
                    this.aligner = null;
                    this.onAlignerError?.(error);
                }
            }
            const tables = pre.map(() => new Map<string, AlignmentScore>());
            for (let j = 0; j < jobs.length; j++) if (!Number.isNaN(res[4 * j]!)) tables[owner[j]!]!.set(keys[j]!, scoreAt(res, j));
            for (let qi = 0; qi < pre.length; qi++) {
                const p = pre[qi]!;
                const prev = st.get(p.i - 1)?.o;
                if (prev && tr.locked) await this.db.ensureSongs([Math.floor(prev.aid / SONG_AID_STRIDE)]);
                const table = tables[qi]!;
                tr.lookup = (a, co, rad) => (rad === radius ? (table.get(`${a}:${co}`) ?? null) : null);
                const o = tr.step(p.i * HOP_S, p.i * HOP_S + c, p.q, cands[qi]!);
                st.push({ o, locked: tr.locked && o.tracked });
            }
            tr.lookup = null;
        }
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
                const avail = CTX.map((_, k) => (i < this.visLen(k) ? this.stepped[k]!.get(i) : undefined)).filter((s) => s !== undefined);
                if (!avail.length) break;
                obs.push(structuredClone((avail.find((s) => s.locked) ?? avail[avail.length - 1]!).o));
            }
        }
        const cfg = V060_CONFIG;
        const songs = new Set<number>();
        for (const o of obs)
            if (o.tracked || (o.peakZ >= cfg.confirmLockPeakZ && o.score >= cfg.confirmLockScore)) songs.add(Math.floor(o.aid / SONG_AID_STRIDE));
        await this.db.ensureSongs(songs);
        const spans = finalizeSegments(obs, this.dbRef(), this.cqt.data, this.view?.frames ?? this.cqt.frames, this.cache, cfg, this.cqt.base, {
            samples: (songId, aid) => this.posHist.get(`${songId}:${aid}`)?.samples,
        });
        // The window's oldest half is only context for the spans and the singing states (a lock needs
        // a dozen seconds of hits); what is before `freeze` stays as the last call reported it.
        const freeze = first > 0 ? from + Math.floor(this.horizonS / 2 / HOP_S) * HOP_S : 0;
        const frozen: Segment[] = [];
        for (const s of this.out) {
            if (s.start_s >= freeze) break;
            frozen.push({ ...s, end_s: Math.min(s.end_s, freeze) });
        }
        const sung = smoothSinging(this.sing.items);
        const ranges = finalTimeline(
            spans.map((s): SongRange => ({ startS: s.startS, endS: s.endS, songId: s.songId })),
            sung,
            dur,
            undefined,
            this.sing.off,
            from,
        );
        /** Arrangement position where the singing starts, for a segment that starts near the song's start. */
        const vocalPosAt = (span: SongSpan | undefined, startS: number, endS: number): number | undefined => {
            if (!span || span.songPosS === undefined || span.songPosS > VOCAL_HINT_MAX_POS_S) return undefined;
            for (let i = 0; i < sung.length; i++) {
                const t = (i + this.sing.off) * SING_HOP_S + STEP_SHIFT_S;
                if (t < startS) continue;
                if (t > endS) break;
                if (sung[i]) return round(span.songPosS + (t - startS), 1);
            }
            return undefined;
        };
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
                refDur_s: span?.arrDurS,
                titles: w ? allTitles(w) : undefined,
                vocalPos_s: vocalPosAt(span, start_s, end_s),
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
        // A song's position is recomputed from its take's history, so a segment
        // frozen while the take was still ambiguous moves onto the diagonal
        // the later observations settle on (the full-history pipeline's median).
        for (const seg of all) {
            if (seg.label !== "song" || seg.songId === undefined || seg.songPos_s === undefined) continue;
            const tz = this.takeTZero(seg.songId, seg.start_s, seg.end_s);
            if (tz !== null) seg.songPos_s = Math.max(0, round(seg.start_s - tz, 1));
        }
        const settledUntil = this.flushed ? dur : Math.max(0, HOP_S * this.chosen.length - SETTLE_MARGIN_S);
        return { type: "timeline", segments: all, settledUntil, processed: dur, final: this.flushed };
    }
}
