// Provisional UI on the player: a small chip centred at the bottom of the
// video, above the control bar (status or progress, and the current song with
// its position in the song), and song marks on the seek bar of a VOD.
// Nothing here takes a click except a mark.
import type { Segment } from "./protocol.ts";

const ROOT = "cb-lc";
const STYLE = `
    .${ROOT}-chip { position: absolute; bottom: 72px; left: 50%; transform: translateX(-50%); z-index: 20; display: flex; flex-direction: column; gap: 4px; align-items: center; pointer-events: none; }
    .${ROOT}-chip > div { padding: 4px 10px; border-radius: 6px; font-size: 13px; line-height: 18px; color: #fff; background: rgba(0, 0, 0, .6); backdrop-filter: blur(6px); max-width: 60vw; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .${ROOT}-chip > div[data-kind="status"] { color: rgba(255, 255, 255, .8); font-size: 12px; }
    .${ROOT}-marks { position: absolute; left: 0; right: 0; bottom: 0; height: 100%; pointer-events: none; z-index: 3; }
    .${ROOT}-mark { position: absolute; bottom: 0; height: 100%; min-width: 3px; pointer-events: auto; cursor: pointer; background: #00ffa3; opacity: .75; border-radius: 1px; }
    .${ROOT}-mark[data-label="unknown_song"] { background: #ffd24a; }
    .${ROOT}-mark:hover { opacity: 1; }
`;
const PLAYER = ".pzp-pc";
// The slider the seek bar is drawn in; probed against the live player.
const SEEK = ".pzp-pc__progress-slider";

const fmt = (s: number) => {
    const t = Math.floor(s);
    const h = Math.floor(t / 3600);
    const m = String(Math.floor((t % 3600) / 60)).padStart(h ? 2 : 1, "0");
    return `${h ? `${h}:` : ""}${m}:${String(t % 60).padStart(2, "0")}`;
};
/** With `at` (media/capture seconds), a known song also gets its position. */
export const segmentLabel = (seg: Segment | undefined, at?: number): string | null => {
    if (!seg || seg.label === "not_singing") return null;
    if (seg.label === "unknown_song") return "♪ 모르는 노래";
    const pos = at !== undefined && seg.songPos_s !== undefined ? ` · ${fmt(Math.max(0, seg.songPos_s + at - seg.start_s))}` : "";
    return `♪ ${seg.title ?? "?"}${seg.artist ? ` - ${seg.artist}` : ""}${pos}`;
};

export function createUi() {
    let timer = 0;
    let statusText: string | null = null;
    let labelText: string | null = null;
    let marks: { segments: Segment[]; duration: number; onSeek: (t: number) => void } | null = null;
    const chip = document.createElement("div");
    chip.className = `${ROOT}-chip`;
    const statusEl = document.createElement("div");
    statusEl.dataset.kind = "status";
    const labelEl = document.createElement("div");
    labelEl.dataset.kind = "label";
    chip.append(statusEl, labelEl);
    const markEl = document.createElement("div");
    markEl.className = `${ROOT}-marks`;
    let drawn: Segment[] | null = null;
    let drawnDuration = 0;

    function draw() {
        statusEl.hidden = !statusText;
        statusEl.textContent = statusText ?? "";
        labelEl.hidden = !labelText;
        labelEl.textContent = labelText ?? "";
        chip.hidden = !statusText && !labelText;
        if (marks && (drawn !== marks.segments || drawnDuration !== marks.duration)) {
            drawn = marks.segments;
            drawnDuration = marks.duration;
            markEl.replaceChildren();
            if (marks.duration > 0)
                for (const seg of marks.segments) {
                    if (seg.label === "not_singing") continue;
                    const el = document.createElement("div");
                    el.className = `${ROOT}-mark`;
                    el.dataset.label = seg.label;
                    el.style.left = `${(seg.start_s / marks.duration) * 100}%`;
                    el.style.width = `${Math.max(((seg.end_s - seg.start_s) / marks.duration) * 100, 0)}%`;
                    el.title = `${segmentLabel(seg)} (${fmt(seg.start_s)})`;
                    const seek = marks.onSeek;
                    const stop = (e: Event) => e.stopPropagation();
                    el.addEventListener("pointerdown", stop);
                    el.addEventListener("mousedown", stop);
                    el.addEventListener("click", (e) => {
                        e.stopPropagation();
                        seek(seg.start_s);
                    });
                    markEl.append(el);
                }
        }
    }
    // The player re-renders its own DOM, so the nodes are put back as needed.
    function attach() {
        if (!document.getElementById(`${ROOT}-style`) && document.head) {
            const style = document.createElement("style");
            style.id = `${ROOT}-style`;
            style.textContent = STYLE;
            document.head.append(style);
        }
        const player = document.querySelector(PLAYER);
        if (player && chip.parentElement !== player) player.append(chip);
        const seek = document.querySelector(SEEK);
        if (marks && seek && markEl.parentElement !== seek) seek.append(markEl);
        if ((!marks || !seek) && markEl.parentElement) markEl.remove();
        draw();
    }
    return {
        start() {
            if (!timer) timer = window.setInterval(attach, 1000);
            attach();
        },
        status(text: string | null) {
            statusText = text;
            attach();
        },
        label(text: string | null) {
            labelText = text;
            attach();
        },
        marks(segments: Segment[], duration: number, onSeek: (t: number) => void) {
            marks = { segments, duration, onSeek };
            attach();
        },
        clearMarks() {
            marks = null;
            drawn = null;
            attach();
        },
        clear() {
            clearInterval(timer);
            timer = 0;
            statusText = labelText = null;
            marks = null;
            drawn = null;
            chip.remove();
            markEl.remove();
        },
    };
}
