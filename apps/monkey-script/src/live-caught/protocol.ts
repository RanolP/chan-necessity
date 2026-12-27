// Messages between the page (index.ts) and the song detection worker
// (worker/main.ts), which runs the live-caught v0.7.2 pipeline on the CPU:
// 16 kHz PCM -> log-CQT -> INT8 encoder + singing head (onnxruntime-web WASM)
// -> Stage-1 retrieval -> Stage-2 alignment -> Stage-3 tracker -> timeline.
//
// One worker serves one timeline. Live and VOD differ only in how PCM
// arrives: live pushes the realtime capture as it plays, VOD pushes the
// whole recording as fast as it decodes. Times are media seconds of the
// <video> (VOD) or seconds since the capture started (live).
import type { LogLevel } from "@logtape/logtape";

export interface LoadMessage {
    type: "load";
    /** INT8 ONNX with outputs `embedding` [N,128] and `singing` [N]. */
    model?: ArrayBuffer;
    /** Instead of `model`: the encoder lives in the GPU worker, reached through this port (worker/gpu.ts). */
    gpuPort?: MessagePort;
    /** The GPU align worker (worker/align.ts): the lane only replays the tracker over its Stage-2 tables, and takes audio in bulk. */
    alignPort?: MessagePort;
    /**
     * Base URL of the live-caught lcvt1 HTTP DB (manifest.json, s1_meta.bin,
     * leaf/stage-2 packs), e.g. https://ranolp.github.io/live-caught/db/.
     * The worker reads it itself with fetch and Range requests (CORS *).
     */
    dbBase: string;
    /**
     * URL of the catalog's artists.jsonl ({id, name:{original,ko,..}} per
     * line); the worker fetches it itself (CORS *) and resolves a song's
     * artist uuids to names.
     */
    artistsUrl: string;
    /** Base URL of the onnxruntime-web .wasm files. */
    wasmBase: string;
    logLevel?: LogLevel;
}
/** Contiguous 16 kHz mono PCM starting at `t0`; a gap or seek is a `reset`. */
export interface PcmMessage {
    type: "pcm";
    t0: number;
    pcm: Float32Array;
}
/** Forget all audio and state, e.g. on seek or a new video. */
export interface ResetMessage {
    type: "reset";
    /** The worker now follows playback: drop the GPU aligner and the bulk audio buffering. */
    live?: boolean;
}
/** No more audio will come; settle the tail and send a final timeline. */
export interface FlushMessage {
    type: "flush";
}
export type ToWorker = LoadMessage | PcmMessage | ResetMessage | FlushMessage;

export type SegmentLabel = "song" | "unknown_song" | "not_singing";
export interface Segment {
    start_s: number;
    end_s: number;
    label: SegmentLabel;
    /** Canonical UUIDv4 from catalog/works.jsonl, only for "song". */
    songId?: string;
    title?: string;
    artist?: string;
    /**
     * Position in the reference song at `start_s`, in seconds (the slope-1
     * alignment offset), only for "song". At time t inside the segment the
     * song is at songPos_s + (t - start_s).
     */
    songPos_s?: number;
    /** Key shift against the reference, in semitones. */
    semitone?: number;
    /** Length of the reference arrangement `songPos_s` is measured on, seconds. */
    refDur_s?: number;
    /** Every title the work is known by (original first, then translations). */
    titles?: string[];
    /**
     * Position in the reference arrangement where the singing starts, when the
     * segment begins near the song's start (seconds). Picks the lyric version
     * whose first line is timed to this recording's intro.
     */
    vocalPos_s?: number;
}
export interface ReadyMessage {
    type: "ready";
    songs: number;
}
/**
 * The whole timeline so far. Segments before `settledUntil` no longer
 * change; the ones after it may still be relabelled as more audio arrives.
 */
export interface TimelineMessage {
    type: "timeline";
    segments: Segment[];
    settledUntil: number;
    /** Seconds of audio processed so far. */
    processed: number;
    final: boolean;
    /** Counts the resets the worker has seen; a timeline of an older epoch is stale. */
    epoch: number;
}
export interface ErrorMessage {
    type: "error";
    message: string;
}
export interface LogMessage {
    type: "log";
    level: LogLevel;
    message: string;
    props?: Record<string, unknown>;
}
export type FromWorker = ReadyMessage | TimelineMessage | ErrorMessage | LogMessage;
