// The position the karaoke fill is drawn at. The detector keeps refining where
// in the song the stream is, so each report is a little off the last one;
// jumping to it would pull the fill back mid-line. Small corrections are made
// up by running slower or faster, and only a real move (a seek, another part
// of the song) jumps. On live the detector can take one chorus for another and
// back within seconds, so there a jump waits until the new place has held.

/** A correction larger than this (s) is another place in the song, not a refinement. */
export const SNAP_S = 3;
/** How long (s) live reports must agree on another place before the fill goes there. */
export const LIVE_HOLD_S = 8;
/** The clock moving more than this (s) between two frames is a seek or a tab that was in the background. */
const SKIP_S = 1;
/** A media clock may step back this much (s) without a seek. */
const JITTER_S = 0.25;
/** The fill runs at 1 ± this times the song's speed while it makes up a correction. */
const SLEW = 0.5;

export interface SongClock {
    /**
     * The position to draw. `clock` is a running clock in seconds (the
     * video's time, or played time on live) and `target` is the reported
     * position at that moment. A jump without a seek waits `hold` seconds.
     */
    at(clock: number, target: number, hold?: number): number;
    /** The next position is taken as reported: another song or another recording's times. */
    reset(): void;
}

export function createSongClock(): SongClock {
    let last: { clock: number; pos: number } | null = null;
    /** The other place being reported, as position minus clock, and since when. */
    let move: { offset: number; since: number } | null = null;
    return {
        at(clock, target, hold = 0) {
            if (!last || clock - last.clock > SKIP_S || clock - last.clock < -JITTER_S) {
                last = { clock, pos: target };
                move = null;
                return target;
            }
            const ran = clock - last.clock;
            if (ran <= 0) return last.pos;
            const off = target - (last.pos + ran);
            let pos = last.pos + ran;
            if (Math.abs(off) <= SNAP_S) {
                pos += Math.min(SLEW * ran, Math.max(-SLEW * ran, off));
                move = null;
            } else {
                const offset = target - clock;
                if (!move || Math.abs(move.offset - offset) > SNAP_S) move = { offset, since: clock };
                if (clock - move.since >= hold) {
                    pos = target;
                    move = null;
                }
            }
            last = { clock, pos };
            return pos;
        },
        reset() {
            last = null;
            move = null;
        },
    };
}
