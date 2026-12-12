// Puts the timelines of several analysis workers, each of which saw one chunk of
// a recording (plus lead-in), back into one timeline in media time.
import type { Segment } from "./protocol.ts";

export interface LaneTimeline {
    /** Media time of the worker's second 0. */
    origin: number;
    /** The chunk this worker answers for, in media seconds. */
    keepStart: number;
    keepEnd: number;
    /** The worker's latest timeline, in its own time. */
    segments: Segment[];
    /** Segments of earlier audio the worker has since forgotten (a reset), already in media time. */
    frozen: Segment[];
}

const round1 = (x: number) => Math.round(x * 10) / 10;
/** Boundary joins this far apart still count as adjacent (segment times are rounded to 0.1 s). */
const JOIN_EPS = 0.25;
/** A worker's last segment can be a sliver of the final hop it saw; one this short at a chunk edge is the next chunk's to say. */
const SLIVER_S = 1;

export function shift(seg: Segment, by: number): Segment {
    return { ...seg, start_s: round1(seg.start_s + by), end_s: round1(seg.end_s + by) };
}

/** `seg` cut to [from, to]; the position in the song follows the start. */
function clip(seg: Segment, from: number, to: number): Segment | null {
    const start_s = Math.max(seg.start_s, from);
    const end_s = Math.min(seg.end_s, to);
    if (end_s - start_s < 0.05) return null;
    if (start_s === seg.start_s && end_s === seg.end_s) return seg;
    return { ...seg, start_s, end_s, songPos_s: seg.songPos_s === undefined ? undefined : round1(seg.songPos_s + start_s - seg.start_s) };
}

export function stitch(lanes: LaneTimeline[]): Segment[] {
    const out: Segment[] = [];
    for (const lane of lanes) {
        const laneStart = out.length;
        const abs = [...lane.frozen, ...lane.segments.map((s) => shift(s, lane.origin))];
        for (const seg of abs) {
            const c0 = clip(seg, lane.keepStart, lane.keepEnd);
            if (!c0) continue;
            const c = { ...c0 };
            let last = out[out.length - 1];
            let from = c.start_s;
            if (last && last.label !== c.label && last.end_s - last.start_s < SLIVER_S && Math.abs(last.end_s - c.start_s) <= JOIN_EPS && out.length === laneStart && out.length > 1) {
                out.pop();
                from = last.start_s;
                last = out[out.length - 1];
            }
            if (from !== c.start_s) {
                if (c.songPos_s !== undefined) c.songPos_s = round1(c.songPos_s - (c.start_s - from));
                c.start_s = from;
            }
            // A song (or silence) cut at a chunk edge continues in the next chunk: one segment, with the earlier start and position.
            if (last && last.label === c.label && last.songId === c.songId && Math.abs(last.end_s - c.start_s) <= JOIN_EPS) out[out.length - 1] = { ...last, end_s: c.end_s };
            else out.push(c);
        }
    }
    return out;
}
