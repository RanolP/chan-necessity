// Karaoke lyrics for the song detection is playing: the current line fills
// as it is sung, timed from LRC line times mapped onto the detector's
// position in the reference recording (live-caught's `songPos_s`), and the
// lyric itself comes from the providers source.ts asks (LRCLIB for now).
//
// Song detection dispatches NOW_PLAYING_EVENT every second; this module
// anchors on it and moves the position itself in between, so the fill runs
// at frame rate while the chip still updates once a second. clock.ts keeps
// the fill from running backwards when a report corrects the position.
import { cbAudio } from "../shared/audio.ts";
import { getLogger } from "../shared/logtape.ts";
import { NOW_PLAYING_EVENT, type NowPlaying, type NowPlayingSong } from "../live-caught/now-playing.ts";
import { createSongClock, LIVE_HOLD_S } from "./clock.ts";
import { createOverlay } from "./overlay.ts";
import { isEnabled, SETTING_EVENT } from "./setting.ts";
import { lookupLyrics } from "./source.ts";

(() => {
    "use strict";
    const logger = getLogger(["lyrics"]);
    const overlay = createOverlay();
    const songKey = (s: NowPlayingSong) => s.songId ?? `${s.title ?? ""}|${s.artist ?? ""}`;
    /** Detection is gone (a pause, a page change, the feature turned off) after this long without a dispatch. */
    const STALE_MS = 6000;
    /** How long "가사를 찾지 못했어요" stays after a miss. */
    const MISS_STATUS_MS = 4000;

    interface Anchor {
        song: NowPlayingSong;
        /** Position in the song at `atMono`. */
        pos: number;
        atMono: number;
        route: NowPlaying["route"];
    }

    let anchor: Anchor | null = null;
    let heardAt = 0;
    const clock = createSongClock();
    /** Seconds played while live, the clock its position runs on. */
    let played = 0;
    let frameAt = performance.now();
    let lyricsKey: string | null = null;
    let pending: AbortController | null = null;
    let missTimer = 0;
    let enabled = isEnabled();
    let mountedAt = 0;

    function setStatus(text: string | null) {
        overlay.status(text);
    }

    function onNowPlaying(event: Event) {
        const n = (event as CustomEvent<NowPlaying>).detail;
        heardAt = performance.now();
        if (!n.song) {
            anchor = null;
            return;
        }
        anchor = { song: n.song, pos: n.pos, atMono: n.atMono, route: n.route };
        const key = songKey(n.song);
        if (key === lyricsKey) return;
        lyricsKey = key;
        pending?.abort();
        pending = null;
        overlay.setLines(null);
        clock.reset();
        clearTimeout(missTimer);
        const title = n.song.title?.trim() ?? "";
        const titles = (n.song.titles?.length ? n.song.titles : [title]).map((t) => t.trim()).filter(Boolean);
        if (!titles.length) {
            setStatus(null);
            return;
        }
        const ctrl = new AbortController();
        pending = ctrl;
        setStatus("가사 찾는 중");
        void lookupLyrics({ titles, artist: n.song.artist, refDur: n.song.refDur_s, vocalPos: n.song.vocalPos_s }, ctrl.signal).then((found) => {
            if (lyricsKey !== key || ctrl.signal.aborted) return;
            overlay.setLines(found?.lines ?? null);
            if (found) {
                setStatus(null);
                logger.info("showing {title} - {artist} ({n} lines)", { title: found.title, artist: found.artist, n: found.lines.length });
            } else {
                setStatus("가사를 찾지 못했어요");
                missTimer = window.setTimeout(() => {
                    if (lyricsKey === key) setStatus(null);
                }, MISS_STATUS_MS);
            }
        });
    }

    const playRate = (video: HTMLVideoElement | null) => (video?.paused ? 0 : video?.playbackRate || 1);

    /**
     * Where the song is now. A VOD follows the <video>'s own clock, so a seek
     * moves the lyric at once; live counts capture seconds, which no media
     * time exposes, so the anchor advances by wall time (frozen while paused).
     */
    function positionAt(a: Anchor, now: number): number {
        const video = cbAudio.playerVideo();
        if (a.route === "vod" && video) return Math.max(0, clock.at(video.currentTime, a.song.songPos_s + (video.currentTime - a.song.start_s)));
        return Math.max(0, clock.at(played, a.pos + ((now - a.atMono) / 1000) * playRate(video), LIVE_HOLD_S));
    }

    function frame() {
        requestAnimationFrame(frame);
        if (!enabled) {
            overlay.hide();
            return;
        }
        const now = performance.now();
        played += ((now - frameAt) / 1000) * playRate(cbAudio.playerVideo());
        frameAt = now;
        if (!anchor || now - heardAt > STALE_MS) {
            overlay.hide();
            return;
        }
        if (now - mountedAt > 1000) {
            mountedAt = now;
            overlay.mount();
        }
        overlay.show();
        overlay.draw(positionAt(anchor, now));
    }

    window.addEventListener(NOW_PLAYING_EVENT, onNowPlaying);
    window.addEventListener(SETTING_EVENT, () => {
        enabled = isEnabled();
    });
    // The switch is in the player's settings menu, which on a live page is
    // inside the column frame; a frame gets no SETTING_EVENT from another
    // one, so the storage value is re-read as the fallback.
    window.setInterval(() => {
        enabled = isEnabled();
    }, 1000);
    overlay.mount();
    requestAnimationFrame(frame);
})();
