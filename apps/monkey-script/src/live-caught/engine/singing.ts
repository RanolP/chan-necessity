// Singing-state smoothing and the final timeline of live-caught v0.7.0
// (`smooth_singing`, `final_timeline` of range_eval.py).

export interface Range {
    start: number;
    end: number;
    /** a song id, or one of the two states */
    label: string;
    song: boolean;
}

export const UNKNOWN = "unknown_song";
export const NOT_SINGING = "not_singing";

const STEP_SHIFT_S = 3.0;
const HOP_S = 2.0;
const SING_THRESHOLD = 0.5;

/** Two-state Viterbi over logit(p) - bias with a switch cost of `penalty`. */
export function smoothSinging(p: ArrayLike<number>, bias = 1.0, penalty = 10.0): boolean[] {
    const n = p.length;
    const back = new Uint8Array(n * 2);
    let s0 = 0;
    let s1 = 0;
    for (let i = 0; i < n; i++) {
        const pi = Math.min(1, Math.max(1e-9, p[i]!));
        const q = Math.max(1e-7, 1 - p[i]!);
        const x = Math.min(6, Math.max(-6, Math.log(pi / q) - bias));
        const other = Math.max(s0, s1) - penalty;
        const am = s1 > s0 ? 1 : 0;
        back[i * 2] = s0 >= other ? 0 : am;
        back[i * 2 + 1] = s1 >= other ? 1 : am;
        s0 = Math.max(s0, other) - x / 2;
        s1 = Math.max(s1, other) + x / 2;
    }
    const out = new Array<boolean>(n);
    let state = s1 > s0 ? 1 : 0;
    for (let i = n - 1; i >= 0; i--) {
        out[i] = state === 1;
        state = back[i * 2 + state]!;
    }
    return out;
}

function mergeAdjacent(rs: Range[]): Range[] {
    const out: Range[] = [];
    for (const r of rs) {
        const last = out[out.length - 1];
        if (last && last.label === r.label && Math.abs(last.end - r.start) < 1e-6) last.end = r.end;
        else out.push({ ...r });
    }
    return out;
}

function foldStates(input: Range[], minS: number): Range[] {
    let rs = [...input];
    for (let changed = true; changed; ) {
        changed = false;
        for (let i = 0; i < rs.length; i++) {
            const r = rs[i]!;
            if (r.song || r.end - r.start >= minS) continue;
            const nb = [rs[i - 1], rs[i + 1]].filter((x): x is Range => !!x && !x.song);
            if (nb.length) {
                let tgt = nb[0]!;
                for (const x of nb) if (x.end - x.start > tgt.end - tgt.start) tgt = x;
                tgt.start = Math.min(tgt.start, r.start);
                tgt.end = Math.max(tgt.end, r.end);
            }
            rs.splice(i, 1);
            rs = mergeAdjacent(rs);
            changed = true;
            break;
        }
    }
    return rs;
}

function fillGaps(rs: Range[], dur: number, from: number): Range[] {
    const out: Range[] = [];
    let t = from;
    for (const r of [...rs].sort((a, b) => a.start - b.start)) {
        if (r.start > t + 1e-6) out.push({ start: t, end: r.start, label: NOT_SINGING, song: false });
        out.push(r);
        t = Math.max(t, r.end);
    }
    if (dur > t + 1e-6) out.push({ start: t, end: dur, label: NOT_SINGING, song: false });
    return out;
}

export interface SongRange {
    startS: number;
    endS: number;
    songId: string;
}

/** Song segments, and elsewhere the singing state; states shorter than `minStateS` fold into their larger neighbour. */
export function finalTimeline(
    songSegs: SongRange[],
    sung: boolean[],
    dur: number,
    minStateS = 10,
    /** absolute index of `sung[0]` and the time the timeline starts at, for a rolling window */
    firstIdx = 0,
    from = 0,
): Range[] {
    const songs: Range[] = [...songSegs]
        .sort((a, b) => a.startS - b.startS)
        .map((s) => ({ start: s.startS, end: Math.min(s.endS, dur), label: s.songId, song: true }));
    const states: Range[] = [];
    for (let i = 0; i < sung.length; i++) {
        const a0 = (i + firstIdx) * HOP_S + STEP_SHIFT_S;
        const label = sung[i] ? UNKNOWN : NOT_SINGING;
        const a = Math.max(from, a0);
        const b = Math.min(a0 + HOP_S, dur);
        if (b <= a) continue;
        let cur = a;
        for (const s of songs) {
            if (s.end <= cur || s.start >= b) continue;
            if (s.start > cur) states.push({ start: cur, end: s.start, label, song: false });
            cur = Math.max(cur, s.end);
        }
        if (cur < b) states.push({ start: cur, end: b, label, song: false });
    }
    let rs = mergeAdjacent([...songs, ...states].sort((a, b) => a.start - b.start));
    if (minStateS > 0) rs = foldStates(rs, minStateS);
    return fillGaps(rs, dur, from);
}

export { SING_THRESHOLD, STEP_SHIFT_S, HOP_S };
