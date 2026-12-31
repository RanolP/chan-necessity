// Run: node src/lyrics/lrc.check.ts
// Catches an LRC read that puts the karaoke fill on the wrong line, lets it
// crawl through an instrumental, or shows a translation or staff credits.
import { lineIndexAt, lineProgress, lineSpan, nextTextIndex, parseLrc, prevTextIndex, MAX_LINE_S } from "./lrc.ts";

const eq = (got: unknown, want: unknown, why: string) => {
    if (JSON.stringify(got) !== JSON.stringify(want)) throw new Error(`${why}\n  got  ${JSON.stringify(got)}\n  want ${JSON.stringify(want)}`);
};

// A plain file, a line carrying two timestamps (a repeated chorus), metadata
// tags and an empty line for the instrumental gap.
const lrc = [
    "[ti:테스트]",
    "[ar:아티스트]",
    "[offset:+500]",
    "[00:01.00]첫 줄",
    "[00:03.50][00:09.00]후렴",
    "[00:05.25]둘째 줄",
    "[00:12.00]",
    "[00:30.00]마지막",
].join("\n");
const lines = parseLrc(lrc);
eq(
    lines,
    [
        { t: 1.5, text: "첫 줄" },
        { t: 4, text: "후렴" },
        { t: 5.75, text: "둘째 줄" },
        { t: 9.5, text: "후렴" },
        { t: 12.5, text: "" },
        { t: 30.5, text: "마지막" },
    ],
    "offset, repeated timestamps and the gap line",
);

// Lookup at and around a boundary: a position before the first line has no line.
eq(lineIndexAt(lines, 0), -1, "before the first line");
eq(lineIndexAt(lines, 1.49), -1, "just before the first line");
eq(lineIndexAt(lines, 1.5), 0, "on the first line");
eq(lineIndexAt(lines, 5.74), 1, "up to the next line");
eq(lineIndexAt(lines, 99), lines.length - 1, "after the last line");

// The fill runs line to line, and an instrumental gap is capped rather than
// crawling for its 8 s.
eq(lineProgress(lines, 1, 4), 0, "line start");
eq(lineProgress(lines, 1, 4.875), 0.5, "halfway to the next line");
eq(lineProgress(lines, 1, 9.5), 1, "the next line starts, so this one is full");
eq(lineSpan(lines, 4), MAX_LINE_S, "a long gap is capped");

// Preview lines skip the empty gap.
eq(nextTextIndex(lines, 4), 5, "the next line with text after the gap");
eq(prevTextIndex(lines, 4), 3, "the previous line with text before the gap");
eq(nextTextIndex(lines, 5), -1, "nothing after the last line");

// Enhanced LRC word timing is dropped from the text, not shown.
eq(parseLrc("[00:01.00]<00:01.00>가<00:01.50>사"), [{ t: 1, text: "가사" }], "word timing");

/** The texts of a file with one row per item, items sharing a time given as an array. */
const texts = (rows: (string | string[])[]) =>
    parseLrc(rows.flatMap((r, i) => [r].flat().map((x) => `[00:${String(i * 3).padStart(2, "0")}.00]${x}`)).join("\n")).map((l) => l.text);

// `original^translation` uploads; the same mark in an emoticon is part of the lyric.
eq(texts(["하나^one", "둘^two", "la la la"]), ["하나", "둘", "la la la"], "a translation after ^");
eq(texts(["하나", "둘(^ω^)", "셋", "넷"]), ["하나", "둘(^ω^)", "셋", "넷"], "an emoticon is not a translation");

// A translation at the original's time, on either side of it; two singers at one time.
eq(texts([["하나", "one"], ["둘", "two"], "셋"]), ["하나", "둘", "셋"], "a translation under each line");
eq(texts([["(one)", "하나"], ["둘", "(two)"]]), ["하나", "둘"], "the bracketed row is the translation");
eq(texts(["하나", "둘", ["셋", "(셋!)"], "넷", "다섯"]), ["하나", "둘", "셋 (셋!)", "넷", "다섯"], "two voices at one time");

// Staff rows above the song, with the title and a translation of them; a colon in the lyric stays.
eq(texts([["作词 : A", "作曲 : A", "노래 - A", "Lời: A"], "编曲：B", "하나", "8:00 약속"]), ["하나", "8:00 약속"], "credits");
eq(texts(["♪", "하나", "♪ 둘 ♪"]), ["", "하나", "♪ 둘 ♪"], "a lone note is a gap");

// A file with only tags has no timed lines.
eq(parseLrc("[ti:x]\n[ar:y]"), [], "metadata only");
