// LRC timings: the `[mm:ss.xx]` lines a lyric file carries, and the lookup
// from a position in the song to the line being sung and how far into it.
//
// Times are seconds from the start of the recording. The detector's
// `songPos_s` is a position in the same reference recording, so a line's
// time is compared with it directly.
export interface LyricLine {
    /** Seconds from the start of the recording. */
    t: number;
    /** Empty for an instrumental gap. */
    text: string;
}

const TIME = /\[(\d{1,3}):(\d{1,2}(?:[.:]\d{1,3})?)\]/g;
/** Enhanced-LRC word timing, e.g. `<00:12.34>`: not used, but not shown either. */
const WORD = /<\d{1,3}:\d{1,2}(?:[.:]\d{1,3})?>/g;
const OFFSET = /\[offset:\s*([+-]?\d+)\s*\]/i;

/** A line runs to the next timed line, but a long instrumental would crawl: clamp the fill. */
export const MIN_LINE_S = 0.4;
export const MAX_LINE_S = 12;
/** The last line has no next one; assume this much. */
export const DEFAULT_LINE_S = 4;

const round2 = (x: number) => Math.round(x * 100) / 100;

export function parseLrc(raw: string): LyricLine[] {
    // `[offset:]` adjusts every timestamp: + shifts time up, so lines come later.
    const offset = Number(OFFSET.exec(raw)?.[1] ?? 0) / 1000;
    const out: LyricLine[] = [];
    for (const row of raw.split(/\r?\n/)) {
        TIME.lastIndex = 0;
        const times: number[] = [];
        for (let m = TIME.exec(row); m; m = TIME.exec(row)) times.push(Number(m[1]) * 60 + Number(m[2].replace(":", ".")));
        if (!times.length) continue;
        const text = row.replace(TIME, "").replace(WORD, "").trim();
        for (const t of times) out.push({ t: Math.max(0, round2(t + offset)), text });
    }
    out.sort((a, b) => a.t - b.t);
    // Two lines at one timestamp (a translation under its original) are one line.
    const merged: LyricLine[] = [];
    for (const line of out) {
        const last = merged[merged.length - 1];
        if (last && Math.abs(last.t - line.t) < 0.05 && last.text && line.text) merged[merged.length - 1] = { t: last.t, text: `${last.text} ${line.text}` };
        else merged.push(line);
    }
    return merged;
}

/** Index of the line being sung at `pos`: the last line at or before it, -1 before the first. */
export function lineIndexAt(lines: readonly LyricLine[], pos: number): number {
    let lo = 0;
    let hi = lines.length - 1;
    let found = -1;
    while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        if (lines[mid].t <= pos) {
            found = mid;
            lo = mid + 1;
        } else hi = mid - 1;
    }
    return found;
}

/** How long `lines[i]` is shown for: to the next line, clamped. */
export function lineSpan(lines: readonly LyricLine[], i: number): number {
    const line = lines[i];
    if (!line) return DEFAULT_LINE_S;
    const next = lines[i + 1]?.t ?? line.t + DEFAULT_LINE_S;
    return Math.min(Math.max(next - line.t, MIN_LINE_S), MAX_LINE_S);
}

/** How far into `lines[i]` `pos` is, 0..1. */
export function lineProgress(lines: readonly LyricLine[], i: number, pos: number): number {
    const line = lines[i];
    if (!line) return 0;
    return Math.min(1, Math.max(0, (pos - line.t) / lineSpan(lines, i)));
}

/** The nearest timed line with text after `i`, or -1. */
export function nextTextIndex(lines: readonly LyricLine[], i: number): number {
    for (let j = i + 1; j < lines.length; j++) if (lines[j].text) return j;
    return -1;
}

/** The nearest timed line with text before `i`, or -1. */
export function prevTextIndex(lines: readonly LyricLine[], i: number): number {
    for (let j = i - 1; j >= 0; j--) if (lines[j].text) return j;
    return -1;
}
