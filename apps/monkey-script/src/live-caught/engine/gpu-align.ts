// Stage-2 alignments computed on the GPU for a whole batch of tracker steps at once (worker/align.ts).
// A lane asks for every candidate alignment its next steps may need and gets a table back; the tracker
// reads the table and only falls back to the CPU `align` for what was not asked for.
import { CH, TRACK_FPS, type Track } from "./signals.ts";
import type { AlignmentScore } from "./stage2.ts";

/** One alignment: query `q` (index into the request's queries) against reference track `aid`. */
export interface AlignJob {
    q: number;
    aid: number;
    /** null: the whole reference */
    coarse: number | null;
    radius: number;
}

export interface AlignRequest {
    id: number;
    /** the queries' frames back to back, `CH` floats each */
    queries: Float32Array;
    /** frames per query */
    qT: Int32Array;
    qIdx: Int32Array;
    aid: Int32Array;
    /** NaN: null */
    coarse: Float64Array;
    radius: Float32Array;
}
export interface AlignReply {
    id: number;
    /** per job: combinedScore, peakZ, offset (frames), semitone; NaN when the reference track is not in the DB */
    res: Float32Array;
    error?: string;
}

export interface Aligner {
    align(queries: Track[], jobs: AlignJob[]): Promise<Float32Array>;
}

/** An aligner that lives in the GPU align worker, reached over a MessagePort. */
export function createRemoteAligner(port: MessagePort): Aligner {
    let next = 0;
    const waiting = new Map<number, { resolve: (r: Float32Array) => void; reject: (e: Error) => void }>();
    port.onmessage = (ev: MessageEvent<AlignReply>) => {
        const w = waiting.get(ev.data.id);
        if (!w) return;
        waiting.delete(ev.data.id);
        if (ev.data.error) w.reject(new Error(ev.data.error));
        else w.resolve(ev.data.res);
    };
    return {
        align(queries, jobs) {
            if (!jobs.length) return Promise.resolve(new Float32Array(0));
            let total = 0;
            for (const q of queries) total += q.t * CH;
            const data = new Float32Array(total);
            const qT = new Int32Array(queries.length);
            let at = 0;
            queries.forEach((q, i) => {
                data.set(q.data.subarray(0, q.t * CH), at);
                at += q.t * CH;
                qT[i] = q.t;
            });
            const req: AlignRequest = {
                id: next++,
                queries: data,
                qT,
                qIdx: Int32Array.from(jobs, (j) => j.q),
                aid: Int32Array.from(jobs, (j) => j.aid),
                coarse: Float64Array.from(jobs, (j) => j.coarse ?? NaN),
                radius: Float32Array.from(jobs, (j) => j.radius),
            };
            const reply = new Promise<Float32Array>((resolve, reject) => waiting.set(req.id, { resolve, reject }));
            port.postMessage(req, [data.buffer]);
            return reply;
        },
    };
}

export const scoreAt = (res: Float32Array, i: number): AlignmentScore => ({
    combinedScore: res[4 * i]!,
    peakZ: res[4 * i + 1]!,
    offsetS: res[4 * i + 2]! / TRACK_FPS,
    semitone: res[4 * i + 3]!,
});
