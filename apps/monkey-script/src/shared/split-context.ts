// ---- 스플릿 뷰: where this copy of the script runs -----------------------
// A top-level live page (/live/<id>, or the old /cbsplit link) loads as the
// split host: split-view boots Chzzk's player-less shell there and hosts up
// to three /live/<id> iframes, and the script runs again inside each. A column frame learns its place from the
// dataset of its <iframe> element (same origin): cbCol (channel id), cbPan
// (the position's starting pan), cbPanMin/cbPanMax (the range the column's
// slider may move in), cbStt ("1" in the one column that may run
// subtitles) and cbCols (how many columns the host shows). The host may rewrite these at any time; readers poll them.
// Published by captions/index.ts on the top window; the captions module
// owns the full shape.
export interface SttHub<Reply = unknown, Request extends object = object> {
    drop(col: string): void;
    stats(): { workersCreated: number; alive: boolean; model: string; clients: (string | null)[] };
    connect(col: string | null, name: string, fn: (m: Reply) => void): { postMessage(m: Request, transfer?: Transferable[]): void; terminate(): void };
}
declare global {
    interface Window {
        ChzzkBestSttHub?: SttHub;
    }
}

export interface PanRange {
    min: number;
    max: number;
    def: number;
}

export interface SplitContext {
    HOST_PATH: string;
    frame: boolean;
    col: string | null;
    isHost(): boolean;
    enterHost(): void;
    panRange(): PanRange | null;
    sttHere(): boolean;
    /** Columns on screen: 1 outside split view and in a lone column. */
    columns(): number;
    hub(): SttHub | null;
}

export const cbSplit: SplitContext = (() => {
    "use strict";
    const HOST_PATH = "/cbsplit";
    const LIVE_RE = /^\/live\/[0-9a-f]{32}/i;
    let el: HTMLElement | null = null;
    try {
        el = window.frameElement as HTMLElement | null;
    } catch {
        el = null;
    }
    const frame = !!el?.dataset?.cbCol;
    const onSplitPath = () => LIVE_RE.test(location.pathname) || location.pathname === HOST_PATH;
    // Decided at document-start, before split-view rewrites the address to
    // boot the shell, or later when split-view boots it in place (enterHost).
    // Leaving for another page through Chzzk's router ends it.
    let booted = !frame && window.top === window && onSplitPath();
    return {
        HOST_PATH,
        frame,
        col: frame ? (el?.dataset.cbCol ?? null) : null,
        isHost: () => booted && onSplitPath(),
        enterHost: () => {
            booted = !frame && window.top === window;
        },
        panRange: () => {
            if (!frame || !el) return null;
            const num = (v: string | undefined, fallback: number) => {
                const n = Number(v);
                return v !== undefined && v !== "" && Number.isFinite(n) ? n : fallback;
            };
            const min = num(el.dataset.cbPanMin, -1);
            const max = Math.max(min, num(el.dataset.cbPanMax, 1));
            return { min, max, def: Math.max(min, Math.min(max, num(el.dataset.cbPan, 0))) };
        },
        // The host shell has no player; subtitles run in a column frame.
        sttHere: () => (frame ? el?.dataset.cbStt === "1" : !(booted && onSplitPath())),
        columns: () => (frame ? Math.max(1, Number(el?.dataset.cbCols) || 1) : 1),
        hub: () => {
            try {
                return window.top?.ChzzkBestSttHub ?? null;
            } catch {
                return null;
            }
        },
    };
})();
