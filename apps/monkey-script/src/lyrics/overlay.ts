// The karaoke overlay: three lines over the player, the current one filling
// left to right as it is sung. The fill is the line's text drawn twice — a
// dim base and a bright copy clipped to the sung width — so the highlight
// lands on the syllable, not between words.
//
// LRC only times lines, so the fill spreads over the line's characters
// (spaces weigh less) for the line's span. That is the approximation every
// line-timed karaoke uses; word timings would need a source that has them.
import { lineIndexAt, lineProgress, nextTextIndex, prevTextIndex, type LyricLine } from "./lrc.ts";

const ROOT = "cb-lyr";
const PLAYER = ".pzp-pc";
/** Space between characters counts for less of the line's time than a syllable. */
const SPACE_WEIGHT = 0.35;
/** Below this the fit gets too small to read; the line is clipped instead. */
const MIN_FIT_PX = 11;

const STYLE = `
    .${ROOT} { position: absolute; left: 50%; transform: translateX(-50%); bottom: 132px; z-index: 25; width: min(94%, 1200px); display: flex; flex-direction: column; align-items: center; gap: 1px; pointer-events: none; text-align: center; --${ROOT}-size: clamp(15px, 2vw, 32px); }
    .${ROOT}[hidden] { display: none; }
    .${ROOT}-row { position: relative; display: inline-block; max-width: 100%; overflow: hidden; white-space: pre; font: 700 var(--${ROOT}-size)/1.32 "Pretendard", "Noto Sans KR", system-ui, sans-serif; letter-spacing: -.01em; color: #fff; text-shadow: 0 0 2px #000, 0 1px 3px rgba(0, 0, 0, .9); }
    .${ROOT}-row[data-rel="-1"], .${ROOT}-row[data-rel="1"] { font-size: calc(var(--${ROOT}-size) * .78); opacity: .34; }
    .${ROOT}-row:empty { display: none; }
    .${ROOT}-base { color: rgba(255, 255, 255, .4); }
    .${ROOT}-fill { position: absolute; left: 0; top: 0; color: #fff; clip-path: inset(0 100% 0 0); }
    .${ROOT}-measure { position: absolute; left: 0; top: 0; visibility: hidden; white-space: pre; pointer-events: none; }
    .${ROOT}-status { margin-top: 4px; font: 500 12px/1.4 system-ui, sans-serif; color: #fff; background: rgba(0, 0, 0, .62); padding: 2px 9px; border-radius: 999px; }
    .${ROOT}-status:empty { display: none; }
`;

export interface Overlay {
    /** Puts the overlay back into the player after the player rebuilt its DOM. */
    mount(): void;
    /** The lines to show, or null to clear them. */
    setLines(lines: LyricLine[] | null): void;
    /** Draws the line at `pos` (seconds into the reference recording). */
    draw(pos: number): void;
    status(text: string | null): void;
    show(): void;
    hide(): void;
}

export function createOverlay(): Overlay {
    const row = (rel: string) => {
        const el = document.createElement("div");
        el.className = `${ROOT}-row`;
        el.dataset.rel = rel;
        return el;
    };
    const prevRow = row("-1");
    const curRow = row("0");
    const nextRow = row("1");
    const base = document.createElement("span");
    base.className = `${ROOT}-base`;
    const fill = document.createElement("span");
    fill.className = `${ROOT}-fill`;
    const measureEl = document.createElement("span");
    measureEl.className = `${ROOT}-measure`;
    curRow.append(base, fill, measureEl);
    const statusEl = document.createElement("div");
    statusEl.className = `${ROOT}-status`;
    const root = document.createElement("div");
    root.className = ROOT;
    root.hidden = true;
    root.append(prevRow, curRow, nextRow, statusEl);

    let lines: LyricLine[] | null = null;
    let curIndex = -2;
    /** Pixel offset of every UTF-16 boundary of the current line. */
    let widths: number[] = [0];
    /** Cumulative time weight up to each code point. */
    let weights: number[] = [0];
    /** UTF-16 index of each code point. */
    let u16At: number[] = [0];
    let totalW = 0;
    let curText = "";
    /** The container width the current line was fitted to. */
    let fittedWidth = -1;

    function measure(text: string) {
        measureEl.textContent = text;
        const node = measureEl.firstChild;
        const n = text.length;
        if (!node) {
            widths = [0];
            weights = [0];
            u16At = [0];
            totalW = 0;
            return;
        }
        const range = document.createRange();
        const w = new Array<number>(n + 1);
        for (let i = 0; i <= n; i++) {
            range.setStart(node, 0);
            range.setEnd(node, i);
            w[i] = range.getBoundingClientRect().width;
        }
        widths = w;
        totalW = w[n];
        const weight = [0];
        const at = [0];
        let u = 0;
        for (const ch of Array.from(text)) {
            u += ch.length;
            at.push(u);
            weight.push(weight[weight.length - 1] + (ch.trim() ? 1 : SPACE_WEIGHT));
        }
        weights = weight;
        u16At = at;
    }

    /** Fits the current line to the container by shrinking its font, then measures it. */
    function fit() {
        fittedWidth = root.clientWidth;
        curRow.style.fontSize = "";
        measure(curText);
        if (fittedWidth > 0 && totalW > fittedWidth) {
            const size = parseFloat(getComputedStyle(curRow).fontSize) || 0;
            if (size > 0) {
                curRow.style.fontSize = `${Math.max(MIN_FIT_PX, (size * fittedWidth) / totalW)}px`;
                measure(curText);
            }
        }
    }

    /** Pixel width the fill should reach at `progress` (0..1), interpolated between characters. */
    function fillAt(progress: number): number {
        if (totalW <= 0 || weights.length < 2) return 0;
        const target = progress * weights[weights.length - 1];
        let lo = 0;
        let hi = weights.length - 1;
        while (lo < hi) {
            const mid = (lo + hi + 1) >> 1;
            if (weights[mid] <= target) lo = mid;
            else hi = mid - 1;
        }
        const i = Math.min(lo, weights.length - 2);
        const span = weights[i + 1] - weights[i];
        const frac = span > 0 ? Math.min(1, Math.max(0, (target - weights[i]) / span)) : 0;
        const a = widths[u16At[i]] ?? 0;
        const b = widths[u16At[i + 1]] ?? a;
        return a + (b - a) * frac;
    }

    function setIndex(i: number) {
        if (!lines || i === curIndex) return;
        curIndex = i;
        prevRow.textContent = i >= 0 ? (lines[prevTextIndex(lines, i)]?.text ?? "") : "";
        nextRow.textContent = lines[nextTextIndex(lines, i)]?.text ?? "";
        curRow.style.fontSize = "";
        const text = i >= 0 ? lines[i].text : "";
        if (!text) {
            // A gap (the instrumental) keeps the slot with a music mark; the next line stays a preview.
            base.textContent = i >= 0 ? "♪" : "";
            fill.textContent = "";
            fill.style.clipPath = "inset(0 100% 0 0)";
            widths = [0];
            weights = [0];
            u16At = [0];
            totalW = 0;
            curText = "";
            fittedWidth = -1;
            return;
        }
        base.textContent = text;
        fill.textContent = text;
        curText = text;
        fit();
    }

    return {
        mount() {
            if (!document.getElementById(`${ROOT}-style`) && document.head) {
                const style = document.createElement("style");
                style.id = `${ROOT}-style`;
                style.textContent = STYLE;
                document.head.append(style);
            }
            const player = document.querySelector(PLAYER);
            if (player) {
                if (root.parentElement !== player) player.append(root);
            } else if (root.parentElement) root.remove();
        },
        setLines(next) {
            lines = next && next.length ? next : null;
            curIndex = -2;
            if (!lines) {
                prevRow.textContent = "";
                nextRow.textContent = "";
                base.textContent = "";
                fill.textContent = "";
                fill.style.clipPath = "inset(0 100% 0 0)";
                widths = [0];
                weights = [0];
                u16At = [0];
                totalW = 0;
                curText = "";
                fittedWidth = -1;
            }
        },
        draw(pos) {
            if (!lines || root.hidden) return;
            const i = lineIndexAt(lines, pos);
            setIndex(i);
            if (i < 0 || !lines[i].text) {
                fill.style.clipPath = "inset(0 100% 0 0)";
                return;
            }
            if (root.clientWidth !== fittedWidth) fit();
            const x = fillAt(lineProgress(lines, i, pos));
            fill.style.clipPath = `inset(0 ${Math.max(0, 100 - (x / totalW) * 100).toFixed(2)}% 0 0)`;
        },
        status(text) {
            statusEl.textContent = text ?? "";
        },
        show() {
            root.hidden = false;
        },
        hide() {
            root.hidden = true;
        },
    };
}
