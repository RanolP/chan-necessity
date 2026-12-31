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

/** Uploads mark an instrumental with a lone note; that is a gap, not words to sing. */
const NOTES_ONLY = /^[♪♫♬♩\s]+$/;
/** `original^translation` on one row. */
const INLINE_TRANSLATION = "^";
/** A file is a translated one when at least this share of its lines carry a second text; fewer are a `(^ω^)` or two singers at once. */
const TRANSLATED_SHARE = 1 / 3;
/** Staff rows some uploads open with (`作词 : ...`, `Lyrics: ...`), in the languages LRCLIB has them in. */
const CREDIT =
    /^(作[词詞曲]|[词詞曲]|[词詞]曲|[编編]曲|制作人|監製|监制|弦[乐樂]|[录錄]音|混音|母[带帶]|鼓|吉他|[贝貝]斯|lyrics(?: by)?|lyricist|music|compos(?:ition|er|ed by)|arrange(?:ment|r|d by)|produce(?:r|d by)|guitar|bass|drums|mix(?:ing)?|master(?:ing)?|lời|nhạc(?: dây)?|phối khí|biên soạn|(?:nhà )?sản xuất|thu âm|trống)\s*[:：]/i;
/** Credits are looked for only in this many rows at the top. */
const CREDIT_ROWS = 30;

const round2 = (x: number) => Math.round(x * 100) / 100;

/** Drops the title and staff rows above the song: everything down to the last credit. */
function withoutCredits(rows: LyricLine[]): LyricLine[] {
    return rows.slice(rows.slice(0, CREDIT_ROWS).findLastIndex((l) => CREDIT.test(l.text)) + 1);
}

/** Cuts `original^translation` rows down to the original. */
function withoutInlineTranslation(rows: LyricLine[]): LyricLine[] {
    const sung = rows.filter((l) => l.text);
    const marked = sung.filter((l) => l.text.indexOf(INLINE_TRANSLATION) > 0);
    if (!marked.length || marked.length < sung.length * TRANSLATED_SHARE) return rows;
    return rows.map((l) => {
        const at = l.text.indexOf(INLINE_TRANSLATION);
        return at > 0 ? { t: l.t, text: l.text.slice(0, at).trim() } : l;
    });
}

/**
 * One line per timestamp. A file that times most lines twice carries a
 * translation or a romanization: the original is kept, which comes first
 * unless it is the one not in brackets. Now and then two rows share a time
 * because two singers do, and both are shown.
 */
function onePerTime(rows: LyricLine[]): LyricLine[] {
    const groups: LyricLine[][] = [];
    for (const line of rows) {
        const last = groups[groups.length - 1];
        if (last && Math.abs(last[0].t - line.t) < 0.05 && last[0].text && line.text) last.push(line);
        else groups.push([line]);
    }
    const sung = groups.filter((g) => g[0].text).length;
    const translated = groups.filter((g) => g.length > 1).length >= sung * TRANSLATED_SHARE;
    return groups.map((g) => {
        if (g.length === 1) return g[0];
        const text = translated ? (g.find((l) => !/^[(（].*[)）]$/.test(l.text)) ?? g[0]).text : g.map((l) => l.text).join(" ");
        return { t: g[0].t, text };
    });
}

/** The timed lines of an LRC file, with only the words that are sung. */
export function parseLrc(raw: string): LyricLine[] {
    // `[offset:]` adjusts every timestamp: + shifts time up, so lines come later.
    const offset = Number(OFFSET.exec(raw)?.[1] ?? 0) / 1000;
    const out: LyricLine[] = [];
    for (const row of raw.split(/\r?\n/)) {
        TIME.lastIndex = 0;
        const times: number[] = [];
        for (let m = TIME.exec(row); m; m = TIME.exec(row)) times.push(Number(m[1]) * 60 + Number(m[2].replace(":", ".")));
        if (!times.length) continue;
        const text = row.replace(TIME, "").replace(WORD, "").replace(NOTES_ONLY, "").trim();
        for (const t of times) out.push({ t: Math.max(0, round2(t + offset)), text });
    }
    out.sort((a, b) => a.t - b.t);
    return onePerTime(withoutInlineTranslation(withoutCredits(out)));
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
