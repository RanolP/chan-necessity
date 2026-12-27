// Run: node src/lyrics/lrc.check.ts
// Catches an LRC read that puts the karaoke fill on the wrong line or lets it
// crawl through an instrumental.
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

// A file with only tags has no timed lines.
eq(parseLrc("[ti:x]\n[ar:y]"), [], "metadata only");
