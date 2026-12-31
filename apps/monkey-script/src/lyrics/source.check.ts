// Run: node src/lyrics/source.check.ts
// Catches the lyric choice taking an upload whose line times drift partway
// through only because its length matches the arrangement best, and single
// late lines of the chosen upload being shown as they are, and a romanized
// upload shown when the original is there. Also a provider
// being down hiding the others or being remembered as "no lyric".
import type { LyricProvider } from "./provider.ts";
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

/** Every line time of the lyric chosen for `entries`. */
async function times(entries: unknown[], title: string): Promise<number[]> {
    globalThis.fetch = async () => new Response(JSON.stringify(entries));
    const found = await lookupLyrics({ titles: [title], artist: "Artist", refDur: 242 }, new AbortController().signal);
    return found?.lines.map((l) => l.t) ?? [];
}
const late = (raw: string, line: string, by: number) =>
    raw.replace(new RegExp(`\\[(\\d+):([\\d.]+)\\](?=${line}$)`, "m"), (_, m, s) => stamp(Number(m) * 60 + Number(s) + by));
const albums = [entry(2, 225, lrc(0)), entry(3, 226, lrc(0.4)), entry(4, 227, lrc(-0.4))];
const oneLate = await times([entry(1, 242, late(lrc(12), "line number f", 2.3)), ...albums], "Song D");
eq(`${oneLate[4]} ${oneLate[5]} ${oneLate[6]}`, "72 82 92", "a single late line moves to where the other uploads put it");
const fewPeers = await times([entry(1, 242, late(lrc(12), "line number f", 2.3)), ...albums.slice(0, 2)], "Song E");
eq(`${fewPeers[5]}`, "84.3", "two other uploads are too few to overrule a line");
/** A version whose interlude is 15 s longer from the 17th line on. */
const interlude = Array.from({ length: 20 }, (_, i) => `${stamp(32 + i * 10 + (i >= 16 ? 15 : 0))}line number ${String.fromCharCode(97 + i)}`).join("\n");
const longer = await times([entry(1, 242, interlude), ...albums.map((e) => ({ ...e, duration: 205 }))], "Song F");
eq(`${longer[15]} ${longer[16]} ${longer[19]}`, "182 207 237", "a longer interlude is kept");

/** Twenty lines in `words`, unevenly spaced so that another rhythm does not match by chance. */
const sung = (words: string, gap = 7) => Array.from({ length: 20 }, (_, i) => `${stamp(20 + i * gap + (i % 3))}${words}`).join("\n");
const named = (id: number, trackName: string, artistName: string, duration: number, syncedLyrics: string) => ({ id, trackName, artistName, duration, syncedLyrics });
async function shown(title: string, entries: unknown[]): Promise<string> {
    globalThis.fetch = async () => new Response(JSON.stringify(entries));
    return String((await lookupLyrics({ titles: [title], artist: "Artist", refDur: 242 }, new AbortController().signal))?.lines[0].text);
}
const romaji = "gitaa motteru kimi ga ita";
const kana = "ギター持ってる君がいた";
eq(await shown("うた", [named(1, "うた", "Artist", 242, sung(romaji)), named(2, "うた", "Singer", 242, sung(kana))]), kana, "the original script of the same recording wins over a romanization");
eq(await shown("Uta", [named(1, "Uta", "Artist", 242, sung(romaji)), named(2, "Uta", "Singer", 242, sung(kana))]), kana, "a romanization is known by its words when the title is Latin");
eq(await shown("うたう", [named(1, "うたう", "Artist", 242, sung(romaji)), named(2, "うたう", "Singer", 242, sung(kana, 9.3))]), romaji, "another song of the same name is not the original");
eq(await shown("The Light", [named(1, "The Light", "Artist", 242, sung("and at last I see the light")), named(2, "The Light", "Singer", 242, sung(kana))]), "and at last I see the light", "a dub does not replace an English song");

const lines = [{ t: 1, text: "hello" }];
let asked = 0;
const has = (id: string, duration?: number): LyricProvider => ({
    id,
    searches: (title, artist) => [async () => (asked++, [{ id: "1", title, artist, duration, lines }])],
});
const empty: LyricProvider = { id: "empty", searches: () => [async () => []] };
const down: LyricProvider = { id: "down", searches: () => [() => Promise.reject(new Error("HTTP 503"))] };
const from = async (title: string, providers: LyricProvider[]) =>
    String((await lookupLyrics({ titles: [title], artist: "Artist", refDur: 242 }, new AbortController().signal, providers))?.source);
eq(await from("Song G", [down, has("b")]), "b", "a provider that is down leaves the next one to answer");
eq(await from("Song H", [down]), "undefined", "nothing found while the only provider is down");
eq(await from("Song H", [has("b")]), "b", "an outage is not remembered as a missing lyric");
eq(await from("Song I", [empty]), "undefined", "no provider has the song");
eq(await from("Song I", [has("b")]), "undefined", "a missing lyric is remembered");
asked = 0;
eq(await from("Song J", [has("a", 242), has("b", 242)]), "a", "the first provider with a fitting lyric wins");
eq(String(asked), "1", "a later provider is not asked once a lyric fits");
console.log("source.check ok");
