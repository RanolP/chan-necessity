// What song detection is playing, as the rest of the page sees it. index.ts
// dispatches it on the window on every render (and when it stops); the
// lyrics overlay (src/lyrics/) listens, so nothing reaches into the
// detector's session state.
import type { Segment } from "./protocol.ts";

export const NOW_PLAYING_EVENT = "cb-live-caught-now-playing";

export interface NowPlayingSong {
    songId?: string;
    title?: string;
    artist?: string;
    /** Key shift against the reference recording, in semitones. */
    semitone?: number;
    /** Length of the reference arrangement `songPos_s` is measured on, seconds. */
    refDur_s?: number;
    /** Every title the work is known by (original first, then translations). */
    titles?: string[];
    /** Arrangement position where the singing starts, when the segment begins near the song's start. */
    vocalPos_s?: number;
    /** Media/capture second the segment starts at. */
    start_s: number;
    /** Position in the reference recording at `start_s`, seconds. */
    songPos_s: number;
}

export interface NowPlaying {
    /** "live" counts capture seconds; "vod" counts the <video>'s media seconds. */
    route: "live" | "vod";
    /** null while nothing is recognised (talk, silence, an unknown song). */
    song: NowPlayingSong | null;
    /** Position in the reference recording at `at`, seconds. */
    pos: number;
    /** The media/capture second `pos` was measured at. */
    at: number;
    /** `performance.now()` when `at` was the current second; live audio arrives in blocks, so this is before the dispatch. */
    atMono: number;
}

/** The song a segment is, or null for talk, silence and an unknown song. */
export function songOf(seg: Segment | undefined): NowPlayingSong | null {
    if (!seg || seg.label !== "song" || seg.songPos_s === undefined) return null;
    return {
        songId: seg.songId,
        title: seg.title,
        artist: seg.artist,
        semitone: seg.semitone,
        refDur_s: seg.refDur_s,
        titles: seg.titles,
        vocalPos_s: seg.vocalPos_s,
        start_s: seg.start_s,
        songPos_s: seg.songPos_s,
    };
}

/** Where in the song the segment is at media/capture second `at`. */
export function posOf(seg: Segment | undefined, at: number): number {
    if (!seg || seg.songPos_s === undefined) return 0;
    return Math.max(0, seg.songPos_s + at - seg.start_s);
}

export function dispatchNowPlaying(detail: NowPlaying) {
    window.dispatchEvent(new CustomEvent<NowPlaying>(NOW_PLAYING_EVENT, { detail }));
}
