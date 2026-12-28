// Run: node src/lyrics/source.check.ts
// Catches the lyric choice taking an upload whose line times drift partway
// through only because its length matches the arrangement best.
import { lookupLyrics } from "./source.ts";

const stamp = (t: number) => `[${String(Math.floor(t / 60)).padStart(2, "0")}:${(t % 60).toFixed(2).padStart(5, "0")}]`;
/** Twenty lines 10 s apart, shifted by `shift` and by `late` more from the 13th on. */
const lrc = (shift: number, late = 0) =>
    Array.from({ length: 20 }, (_, i) => `${stamp(20 + i * 10 + shift + (i >= 12 ? late : 0))}line number ${String.fromCharCode(97 + i)}`).join("\n");
const entry = (id: number, duration: number, syncedLyrics: string) => ({ id, trackName: "Song", artistName: "Artist", duration, syncedLyrics });

async function firstAndLast(entries: unknown[], title: string): Promise<string> {
    globalThis.fetch = async () => new Response(JSON.stringify(entries));
    const found = await lookupLyrics({ titles: [title], artist: "Artist", refDur: 242 }, new AbortController().signal);
    return `${found?.lines[0].t}..${found?.lines[19].t}`;
}
const eq = (got: string, want: string, why: string) => {
    if (got !== want) throw new Error(`${why}\n  got  ${got}\n  want ${want}`);
};

eq(await firstAndLast([entry(1, 242, lrc(0, 3)), entry(2, 240, lrc(-0.5)), entry(3, 236, lrc(0.4))], "Song"), "19.5..209.5", "an upload that drifts against its peers loses to one that does not");
eq(await firstAndLast([entry(1, 242, lrc(12)), entry(2, 225, lrc(0)), entry(3, 226, lrc(0.5))], "Song B"), "32..222", "a longer intro is one constant shift, not a drift");
eq(await firstAndLast([entry(1, 242, lrc(0, 3))], "Song C"), "20..213", "a lone upload is still used");
console.log("source.check ok");
