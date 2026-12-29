// What a lyric database has to offer to be used for karaoke lyrics. A provider
// only finds candidates; which one is shown, how its lines are retimed and how
// long it is kept is decided in source.ts, the same way for every provider.
import type { LyricLine } from "./lrc.ts";

export interface LyricCandidate {
    /** Unique within the provider. */
    id: string;
    title: string;
    artist: string;
    /** Length of the recording the lines are timed on, seconds, when the provider says. */
    duration?: number;
    lines: LyricLine[];
}

/** One request for candidates. Resolves to [] when nothing matches; rejects when the provider could not answer. */
export type LyricSearch = (signal: AbortSignal) => Promise<LyricCandidate[]>;

export interface LyricProvider {
    readonly id: string;
    /**
     * The searches worth trying for one name of a song, narrowest first. They
     * run in order and stop once a candidate fits. `artist` is "" when unknown.
     */
    searches(title: string, artist: string): LyricSearch[];
}
