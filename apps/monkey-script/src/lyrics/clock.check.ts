// Run: node src/lyrics/clock.check.ts
// Catches the karaoke fill running backwards when the detector's position is
// reported late or corrected, and a seek being smoothed over.
import { createSongClock, LIVE_HOLD_S, SNAP_S } from "./clock.ts";

const ok = (cond: boolean, why: string) => {
    if (!cond) throw new Error(why);
};
const FRAME = 1 / 60;
/** Draws 60 s of frames; returns the largest step back and the last error. */
function play(target: (t: number) => number, clockOf = (t: number) => t) {
    const clock = createSongClock();
    let prev = -Infinity;
    let back = 0;
    let err = 0;
    for (let t = 0; t < 60; t += FRAME) {
        const pos = clock.at(clockOf(t), target(t));
        back = Math.max(back, prev - pos);
        prev = pos;
        err = pos - target(t);
    }
    return { back, err };
}

// Each second's report is up to half a second old, as with 0.5 s audio blocks.
ok(play((t) => t - ((Math.floor(t) * 0.37) % 0.5)).back <= 0, "late reports do not pull the fill back");
// A refinement in either direction is caught up with.
for (const by of [-2, -0.3, 0.3, 2]) {
    const r = play((t) => t + 100 + (t > 20 ? by : 0));
    ok(r.back <= 0, `a correction of ${by} s does not rewind`);
    ok(Math.abs(r.err) < 0.01, `a correction of ${by} s is made up`);
}
// Another place in the song, and the viewer's seek, move at once.
const clock = createSongClock();
clock.at(10, 50);
ok(clock.at(10.02, 50.02 - SNAP_S - 1) === 50.02 - SNAP_S - 1, "a large correction jumps");
ok(clock.at(5, 41) === 41, "a seek back jumps");
ok(clock.at(95, 131) === 131, "a seek forward jumps");
// A paused clock holds the fill, whatever is reported.
ok(clock.at(95, 130.5) === 131, "a pause holds the fill");
clock.reset();
ok(clock.at(95, 130.5) === 130.5, "a new song starts where it is reported");
// Live: the offsets reported over the first 18 s of a detected song, which took
// one chorus for another (seconds since detection, position minus clock).
const reports = [[0, 12.4], [4, 40], [6.1, 12.4], [8, 40], [10, 67.6], [16, 40], [18, 12.4]];
const live = createSongClock();
for (let t = 0; t < 30; t += FRAME) {
    const offset = reports.findLast(([from]) => from! <= t)![1]!;
    ok(Math.abs(live.at(t, t + offset, LIVE_HOLD_S) - (t + 12.4)) < 0.01, `a passing mix-up at ${t.toFixed(1)} s is not followed`);
}
// One that lasts is, and a song found again after a gap starts where it is reported.
for (let t = 30; t < 30 + LIVE_HOLD_S + 0.1; t += FRAME) live.at(t, t + 40, LIVE_HOLD_S);
ok(Math.abs(live.at(38.2, 78.2, LIVE_HOLD_S) - 78.2) < 0.01, "a lasting move is followed");
ok(live.at(60, 5, LIVE_HOLD_S) === 5, "a song found again after a gap is not held");
console.log("clock.check ok");
