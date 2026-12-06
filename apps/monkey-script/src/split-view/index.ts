import { getLogger } from "../shared/logtape.ts";
import { cbSplit } from "../shared/split-context.ts";

type Pos = "L" | "C" | "R";
interface MenuAction {
    label: string;
    cols: string[];
}
interface SplitStats {
    cols: string[];
    frames: { id: string; pos: string | undefined; live: boolean; pan: string | undefined; stt: string | undefined }[];
}
interface SplitApi {
    gesture(col: string | null): void;
    navigated(col: string, href: string): void;
    stats(): SplitStats;
    set(cols: string[]): void;
    menuActions(cols: string[], id: string): MenuAction[];
    loadLayout(): string[];
}
declare global {
    interface Window {
        ChzzkBestSplit?: SplitApi;
    }
}
interface StoredLayout {
    cols?: unknown;
}
interface ChannelContent {
    channelId?: string;
    channelName: string;
    channelImageUrl: string | null;
    openLive: boolean;
}
interface ChannelInfo {
    id: string;
    exists: boolean;
    name: string;
    image: string | null;
    live: boolean | null;
}
interface LiveNode {
    channel?: LiveNode;
    channelId?: unknown;
    channelName?: string;
    channelImageUrl?: string | null;
    liveInfo?: LiveNode;
    liveTitle?: string;
    concurrentUserCount?: number;
    openLive?: boolean;
    streamer?: { openLive?: boolean };
}
interface LiveItem {
    id: string;
    name: string;
    image: string | null | undefined;
    title: string;
    viewers: number | null;
    open: boolean;
}
interface Column {
    id: string;
    el: HTMLElement;
    head: HTMLDivElement;
    body: HTMLDivElement;
    frame: HTMLIFrameElement | null;
    poll: number;
    pos: HTMLSpanElement;
    avatar: HTMLImageElement;
    name: HTMLAnchorElement;
    stat: HTMLSpanElement;
    live: HTMLSpanElement;
    stt: HTMLSpanElement;
    close: HTMLButtonElement;
    chips: HTMLDivElement[];
}
interface OpenMenu {
    el: HTMLDivElement;
    btn: HTMLButtonElement;
    outside: (event: PointerEvent) => void;
    key: (event: KeyboardEvent) => unknown;
}

const logger = getLogger(["split-view"]);

// ---- 스플릿 뷰: 최대 세 채널을 칸으로 나눠 보기 ---------------------------
// A top-level live page becomes the split page: Chzzk boots its own shell at
// /cbsplit (see the boot below), its header and sidebar stay, and a grid
// over #layout-body holds one same-origin /live/<id> iframe per column. The
// address names the columns: /live/<id1>?cb-split=<id2>,<id3>. The script
// runs again inside each frame (see cbSplit at the top): the frame restyles
// itself to the player and its chat, takes its pan range from its position
// (L -1..0 starting at -1, C -0.5..0.5 starting at 0, R 0..1 starting at
// +1; the column's slider moves freely inside it until the position
// changes), and only the leftmost column may run subtitles, through the top page's one model.
// Columns are reordered with CSS order, never by moving nodes, because a
// moved iframe reloads.
(() => {
    "use strict";
    const pageWindow = typeof unsafeWindow === "undefined" ? window : unsafeWindow;
    const LIVE_RE = /^\/live\/([0-9a-f]{32})/i;
    const ID_RE = /([0-9a-f]{32})/i;
    const KEY_LAYOUT = "split.layout";
    const MAX = 3;
    const FRAME_WIDE = 900;
    const HEAD_H = 38;
    const SPLIT_PARAM = "cb-split";
    const POS: Record<number, Pos[]> = { 1: ["C"], 2: ["L", "R"], 3: ["L", "C", "R"] };
    const PAN = { L: { min: -1, max: 0, def: -1 }, C: { min: -0.5, max: 0.5, def: 0 }, R: { min: 0, max: 1, def: 1 } };
    function writePan(frame: HTMLIFrameElement, p: Pos) {
        const { min, max, def } = PAN[p];
        frame.dataset.cbPan = String(def);
        frame.dataset.cbPanMin = String(min);
        frame.dataset.cbPanMax = String(max);
    }
    const positions = (n: number) => POS[n] ?? [];
    const currentId = () => location.pathname.match(LIVE_RE)?.[1]?.toLowerCase() ?? null;
    const ICON =
        '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><rect x="3" y="5" width="18" height="14" rx="2"/><path d="M9 5v14M15 5v14"/></svg>';

    function addStyle(css: string) {
        const style = document.createElement("style");
        style.textContent = css;
        if (document.head) return document.head.append(style);
        // At document-start <head> may not exist yet. A style parked on <html>
        // meanwhile gets dropped once Chzzk's page loads, so wait for <head>.
        new MutationObserver((_, observer) => {
            if (!document.head) return;
            observer.disconnect();
            document.head.append(style);
        }).observe(document, { childList: true, subtree: true });
    }

    // ---- inside a column frame -----------------------------------------
    if (cbSplit.frame) {
        // Chzzk keeps its 950px desktop layout at any width, so the frame
        // restyles it: no header or sidebar and the player alone from
        // <main>. A narrow frame puts the chat panel under the player; a wide
        // one keeps Chzzk's chat column (353px) beside it, which from
        // FRAME_WIDE on still leaves the player over 540px wide.
        addStyle(`
            html, body { min-width: 0 !important; overflow: hidden !important; }
            #header, #sidebar { display: none !important; }
            div:has(> #layout-body) { min-width: 0 !important; }
            #layout-body { min-width: 0 !important; height: 100vh !important; padding: 0 !important; margin: 0 !important; }
            #layout-body > section, #layout-body > section > div {
                flex-direction: column !important; width: 100% !important; height: 100% !important;
                min-width: 0 !important; margin: 0 !important; padding: 0 !important;
            }
            #layout-body > section > div > main {
                flex: none !important; width: 100% !important; height: auto !important; min-height: 0 !important;
                max-width: none !important; min-width: 0 !important; overflow: hidden !important; padding: 0 !important; margin: 0 !important;
            }
            /* main's second child is the channel row with Chzzk's follow, subscribe and gift-subscription buttons. */
            #layout-body main > :not(:first-child, [class*="_details_"]), #layout-body main > :first-child > :not(:first-child, [class*="_details_"]) { display: none !important; }
            /* The column header already shows the avatar, name and follower count, so the row keeps only the buttons,
               right-aligned like Chzzk's own. Chzzk's title block (stream title, category, tags) stays under the picture. */
            #layout-body main > [class*="_details_"] { padding: 16px 16px 16px min(30px, 4vw) !important; }
            /* The column header's tag carries the live state (and the 타임머신 delay), so the player's own LIVE badge goes. */
            .player_header em[class*="_live_"] { display: none !important; }
            /* The header shows the viewer count; the block's count and stream time go (still read by restat). */
            #layout-body main > :first-child > [class*="_details_"] [class*="_data_"] { display: none !important; }
            /* The stream title keeps one line; a longer one drifts to its end and back (driftTitle). */
            #layout-body main > :first-child > [class*="_details_"] [class*="_row_"]:has(> h2[class*="_title_"]) { overflow: hidden !important; }
            #layout-body main > :first-child > [class*="_details_"] h2[class*="_title_"] {
                flex: none !important; display: inline-block !important; max-width: none !important; white-space: nowrap !important;
                overflow: visible !important; -webkit-line-clamp: none !important;
                text-shadow: 0 0 8px rgb(0 0 0 / 0.8), 0 1px 2px rgb(0 0 0 / 0.6) !important;
            }
            /* The title block's tags: the host draws each chip over its tag (drawChips), since a blend mode cannot
               reach the ambient light behind this frame. The tag itself keeps its box, link and a 25% black fill,
               which the host's text then divides into. */
            #layout-body main > :first-child > [class*="_details_"] [class*="_information_"] [class*="_item_"] {
                border-color: transparent !important; background: rgb(0 0 0 / 0.25) !important; font-weight: 500 !important;
            }
            #layout-body main > :first-child > [class*="_details_"] [class*="_information_"] [class*="_item_"][data-cb-knock] { color: transparent !important; }
            @media (prefers-reduced-motion: reduce) {
                #layout-body main > :first-child > [class*="_details_"] h2[class*="_title_"] {
                    max-width: 100% !important; overflow: hidden !important; text-overflow: ellipsis;
                }
            }
            #layout-body main > [class*="_details_"] :is([class*="_thumbnail_"], [class*="_channel_"], [class*="_nudge_"]:empty) { display: none !important; }
            /* Chzzk turns this row into a column below some width, hence both axes. */
            #layout-body main > [class*="_details_"] [class*="_inner_"] { flex: 1 1 auto !important; justify-content: flex-end !important; align-items: flex-end !important; }
            /* Two rows: 팔로잉, 알림, 더보기 over 구독 중, 구독 선물. 팔로잉 and 구독 중 share the first column at one
               width; 구독 선물 spans the other two. The middle column is the bell's 34px, so the spanning 구독 선물
               cannot widen it and every gap stays 8px; row 1 may end short of row 2. */
            #layout-body main > [class*="_details_"] [class*="_control_"] {
                display: grid !important; grid-template-columns: auto 34px auto !important; justify-content: end !important;
                grid-template-areas: "follow alarm more" "sub gift gift" !important; gap: 8px !important;
            }
            #layout-body main > [class*="_details_"] [class*="_control_"] > :first-child { grid-area: follow; }
            #layout-body main > [class*="_details_"] [class*="_control_"] > :first-child > button { width: 100% !important; }
            #layout-body main > [class*="_details_"] [class*="_control_"] > [class*="_alarm_"] { grid-area: alarm; justify-self: start; }
            #layout-body main > [class*="_details_"] [class*="_control_"] > :last-child { grid-area: more; justify-self: start; }
            #layout-body main > [class*="_details_"] [class*="_control_"] > button[class*="_solid_"]:not([class*="_purple_"]) { grid-area: sub; width: auto !important; }
            #layout-body main > [class*="_details_"] [class*="_control_"] > [class*="_purple_"] { grid-area: gift; width: auto !important; padding-inline: 11px 13px !important; }
            /* 구독 선물 reads 선물: the label's own text shrinks to nothing (it stays the button's accessible name) and ::after draws 선물. */
            #layout-body main > [class*="_details_"] [class*="_control_"] > [class*="_purple_"] > span { font-size: 0 !important; }
            #layout-body main > [class*="_details_"] [class*="_control_"] > [class*="_purple_"] > span::after { content: "선물"; font-size: 14px; position: relative; top: 2.5px; }
            /* A toggle that is on (팔로잉, 구독중, 알림; marked by markPressed) sits sunk into the row like the header's
               search box: 30% black glass, inset shadows and a 1px rim, drawn inside so the button keeps its size. */
            #layout-body main > [class*="_details_"] button[data-cb-pressed] {
                background-color: rgb(0 0 0 / 0.3) !important;
                backdrop-filter: blur(12px) !important;
                box-shadow: inset 0 2px 6px rgb(0 0 0 / 0.6), inset 0 -1px 0 rgb(255 255 255 / 0.06), inset 0 0 0 1px var(--sem-color-border-neutral-weak) !important;
            }
            /* Chzzk's title block on the left, the channel row's buttons on its right, under the picture. */
            #layout-body main { display: grid !important; grid-template-columns: minmax(0, 1fr) auto !important; align-items: start !important; }
            #layout-body main > :first-child { display: contents !important; }
            #layout-body main > :first-child > :first-child { grid-column: 1 / -1 !important; }
            /* Both start at the row's top, and the title's first line centres on the 팔로잉 row: the button row's 16px
               padding plus half a 34px button, less half the title's 28px line. */
            #layout-body main > :first-child > [class*="_details_"] { grid-column: 1 !important; min-width: 0 !important; padding-top: 19px !important; padding-left: 16px !important; }
            #layout-body main > [class*="_details_"] { grid-column: 2 !important; }
            #layout-body main > [class*="_details_"] button { white-space: nowrap !important; }
            #layout-body main > :first-child, #layout-body main > :first-child > :first-child { width: 100% !important; max-width: none !important; }
            /* Chzzk's wide view mode makes the player box 100vh tall: the video letterboxes inside it while the
               controls and captions anchor to the box, off the picture. The 16:9 box keeps them on it. */
            #layout-body main > :first-child > :first-child { height: auto !important; }
            #aside-chatting {
                position: relative !important; flex: 1 1 auto !important; width: 100% !important; max-width: none !important;
                height: auto !important; min-height: 0 !important; top: auto !important; right: auto !important; border-left: 0 !important;
            }
            @media (min-width: ${FRAME_WIDE}px) {
                #layout-body > section > div { flex-direction: row !important; }
                /* The player's row starts 16:9 and gives up only the height the title and button row needs, so that row
                   sits right under the picture and main centres the two together; the player is the largest 16:9 box left. */
                #layout-body > section > div > main {
                    flex: 1 1 0 !important; height: 100% !important;
                    grid-template-rows: ${HEAD_H}px minmax(0, max-content) auto !important; align-content: center !important; background: #000 !important;
                }
                #layout-body main > :first-child > :first-child {
                    aspect-ratio: 16 / 9 !important; height: 100% !important; min-height: 0 !important; container-type: size !important;
                    display: flex !important; flex-direction: column !important; justify-content: center !important;
                }
                #layout-body main > :first-child > :first-child > :first-child { width: min(100cqw, 100cqh * 16 / 9) !important; height: auto !important; margin: 0 auto !important; }
                /* The column header's slot, centred with the picture and the row: the host lays the header over it (floatHeads). */
                #layout-body main::before { content: "" !important; display: block !important; grid-column: 1 / -1 !important; height: ${HEAD_H}px !important; }
                #aside-chatting { flex: none !important; width: 353px !important; height: 100% !important; }
            }
        `);
        // Chzzk links inside the frame (a channel name in chat, a raid) move
        // it off its column; the host turns that into a column change or a
        // top-level navigation.
        const own = `/live/${cbSplit.col}`;
        let reported = "";
        setInterval(() => {
            if (location.pathname.toLowerCase().startsWith(own) || location.href === reported) return;
            reported = location.href;
            try {
                window.top!.ChzzkBestSplit?.navigated(cbSplit.col!, location.href);
            } catch (error) {
                logger.error`navigation report failed ${cbSplit.col} ${location.href} ${error}`;
            }
        }, 500);
        // A click in one frame activates only that frame and the top page,
        // not its sibling columns; the top page re-dispatches it so every
        // column's audio context can start from the same gesture.
        const relay = (event: Event) => {
            if (!event.isTrusted) return;
            try {
                window.top!.ChzzkBestSplit?.gesture(cbSplit.col);
            } catch (error) {
                logger.error`gesture relay failed ${cbSplit.col} ${error}`;
            }
        };
        window.addEventListener("pointerdown", relay, true);
        window.addEventListener("keydown", relay, true);
        // A stream title wider than its row drifts to its end and back at
        // one speed whatever its length, resting at each end; one that fits
        // stays still. Re-measured as the title or the column width changes.
        const DRIFT_PX_S = 30;
        const DRIFT_REST_S = 3;
        const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
        let drift: { title: Element; overflow: number; anim: Animation | null } | null = null;
        setInterval(() => {
            const title = document.querySelector('#layout-body main > :first-child > [class*="_details_"] h2[class*="_title_"]');
            const row = title?.parentElement;
            const overflow = title && row && !reducedMotion.matches ? Math.max(0, Math.round(title.scrollWidth - row.clientWidth)) : 0;
            if (drift?.title === title && drift.overflow === overflow) return;
            drift?.anim?.cancel();
            const total = (overflow / DRIFT_PX_S + 2 * DRIFT_REST_S) * 1000;
            const rest = (DRIFT_REST_S * 1000) / total;
            const end = `translateX(${-overflow}px)`;
            drift = {
                title: title!,
                overflow,
                anim:
                    title && overflow > 0
                        ? title.animate(
                              [
                                  { offset: 0, transform: "translateX(0)" },
                                  { offset: rest, transform: "translateX(0)", easing: "ease-in-out" },
                                  { offset: 1 - rest, transform: end },
                                  { offset: 1, transform: end },
                              ],
                              { duration: total, iterations: Infinity, direction: "alternate" },
                          )
                        : null,
            };
        }, 500);
        // The channel row's toggles that are on get data-cb-pressed for the
        // sunken style: 팔로잉 and 구독중 are _secondary_ while on, and the
        // bell differs only in its hidden label ("알림 끄기" while on).
        const markPressed = () => {
            const row = document.querySelector('#layout-body main > [class*="_details_"] [class*="_control_"]');
            if (!row) return;
            const on = new Set<Element>(row.querySelectorAll(':scope > :first-child > button[class*="_secondary_"], :scope > button[class*="_solid_"][class*="_secondary_"]'));
            const bell = row.querySelector('[class*="_alarm_"]');
            if (bell?.querySelector(".blind")?.textContent?.trim() === "알림 끄기") on.add(bell);
            for (const button of row.querySelectorAll("button")) button.toggleAttribute("data-cb-pressed", on.has(button));
        };
        setInterval(markPressed, 500);
        // The host draws each tag as one layer shaped like the tag's text.
        // The shape is an SVG mask built here, where the tag's
        // box and text are measured, and handed over as data-cb-chip.
        // textLength pins the glyphs to the measured width,
        // since a data-URL SVG cannot load Chzzk's web font and falls back to
        // a system one; the fallback fonts stop at bold, so a stroke thickens them.
        const knockTags = () => {
            for (const item of document.querySelectorAll<HTMLElement>('#layout-body main > :first-child > [class*="_details_"] [class*="_information_"] [class*="_item_"]')) {
                const box = item.getBoundingClientRect();
                const text = item.textContent?.trim() ?? "";
                const key = `${text}|${box.width}|${box.height}`;
                if (!text || !box.width || item.dataset.cbKnock === key) continue;
                const range = document.createRange();
                range.selectNodeContents(item);
                const glyphs = range.getBoundingClientRect();
                const style = getComputedStyle(item);
                const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;");
                const glyph = (fill: string) => `<text x="${glyphs.left - box.left}" y="${glyphs.top - box.top + glyphs.height / 2 + 1}" dominant-baseline="central"`
                    + ` textLength="${glyphs.width}" lengthAdjust="spacingAndGlyphs" fill="${fill}" stroke="${fill}" stroke-width="0" stroke-linejoin="round"`
                    + ` font-family="${esc(style.fontFamily)}" font-size="${style.fontSize}" font-weight="${style.fontWeight}">${esc(text)}</text>`;
                const open = `<svg xmlns="http://www.w3.org/2000/svg" width="${box.width}" height="${box.height}">`;
                const url = (svg: string) => `url("data:image/svg+xml,${encodeURIComponent(svg)}")`;
                item.dataset.cbChip = url(`${open}${glyph("#fff")}</svg>`);
                // The tag's box with its text cut out, for the background layers.
                item.dataset.cbChipBg = url(`${open}<mask id="m"><rect width="100%" height="100%" fill="#fff"/>${glyph("#000")}</mask>`
                    + `<rect width="100%" height="100%" fill="#fff" mask="url(#m)"/></svg>`);
                item.dataset.cbKnock = key;
            }
        };
        setInterval(knockTags, 500);
        // Chzzk's player answers a refused autoplay by muting itself, and its
        // volume listener saves that as player-volume-muted, which every
        // column and every later visit starts from. A mute from a frame the
        // viewer never touched is that fallback, not their choice: unsaved.
        const setItem = Storage.prototype.setItem;
        Storage.prototype.setItem = function (this: Storage, key: string, value: string) {
            if (key === "player-volume-muted" && value === "true" && !navigator.userActivation?.hasBeenActive) {
                logger.info`kept the autoplay fallback mute of ${cbSplit.col} unsaved`;
                return;
            }
            return setItem.call(this, key, value);
        };
        rulesButton();
        return;
    }

    // ---- 칸 채팅: 헤더 대신 채팅 버튼 왼쪽의 규칙 버튼 -----------------------
    // A column's chat drops Chzzk's header (title, 채팅 접기, the ⋮ 더보기
    // 메뉴). The header stays in the DOM, only out of sight, because the one
    // item of its ⋮ menu kept is 채팅 규칙: a button left of the 채팅 send
    // button opens it the way a viewer would, through ⋮ and the item, so
    // Chzzk's own rules popup (role=alertdialog) shows. The menu renders
    // inside the hidden header, so it never shows meanwhile.
    function rulesButton() {
        const HEAD = '#aside-chatting > div:has(> div > button[aria-label="채팅 접기"], > div > button[aria-label="더보기 메뉴"])';
        const SEND = "#aside-chatting #send_chat_or_donate";
        const RULES = "채팅 규칙";
        // Lucide "send-horizontal" (lucide-static 1.73.0, ISC); Chzzk ships no paper plane of its own.
        const SEND_ICON = `data:image/svg+xml,${encodeURIComponent(
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#000" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3.714 3.048a.498.498 0 0 0-.683.627l2.843 7.627a2 2 0 0 1 0 1.396l-2.842 7.627a.498.498 0 0 0 .682.627l18-8.5a.5.5 0 0 0 0-.904z"/><path d="M6 12h16"/></svg>',
        )}`;
        addStyle(`
            ${HEAD} { position: absolute !important; width: 1px !important; height: 1px !important; overflow: hidden !important;
                clip-path: inset(50%) !important; opacity: 0 !important; pointer-events: none !important; }
            /* The send button's margin-left: auto now pushes the pair; the gap and colour are the donation icons'
               (5px apart, content-neutral-cool-strong from their ._action_ group). */
            #aside-chatting .cb-chat-rules { flex: none; margin-left: auto; margin-right: 5px; color: var(--sem-color-content-neutral-cool-strong, #c9cedc); }
            .cb-chat-rules + * { margin-left: 0 !important; }
            .cb-chat-rules svg { display: block; margin: auto; }
            /* Chzzk anchors the rules dialog 99px above the panel's bottom and lets it grow upward; a column's
               panel is short, so a long rule text would run past its top. Capped, its contents scroll. */
            #aside-chatting > [role="alertdialog"] { max-height: calc(100% - 109px); display: flex; flex-direction: column; }
            #aside-chatting > [role="alertdialog"] > [class*="_contents_"] { min-height: 0; overflow-y: auto; }
            /* 채팅 itself becomes a bare paper plane the rules button's size: green while it can send,
               Chzzk's disabled grey while it holds it disabled (empty input). Its text node stays React's, only
               out of sight, so it still reads "채팅" to a screen reader. */
            ${SEND} { flex: none; width: 28px !important; height: 28px !important; min-width: 0 !important; padding: 0 !important;
                font-size: 0 !important; background: none !important; border-radius: 6px;
                color: var(--sem-color-content-brand-strong, #00ffa3) !important; }
            /* Only the colour of Chzzk's own disabled send button (its ._solid._primary:disabled rule). */
            ${SEND}:disabled { color: var(--sem-color-content-neutral-warm-base, #6d6e70) !important; }
            /* Hover as the row's icon buttons: a 5% white wash (measured on 후원하기's icons). */
            ${SEND}:hover:not(:disabled) { background: rgba(255, 255, 255, 0.05) !important; }
            ${SEND}::before { content: ""; display: block; width: 20px; height: 20px; margin: auto; background-color: currentColor;
                -webkit-mask: url("${SEND_ICON}") center / contain no-repeat; mask: url("${SEND_ICON}") center / contain no-repeat; }
        `);
        // Chzzk's megaphone from its ⋮ menu item 채팅 규칙; the mask id is
        // made unique since the icon sits beside the menu's own copy.
        const maskId = `cb-chat-rules-mask-${Math.random().toString(36).slice(2)}`;
        const ICON = `<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 20 20" fill="none" aria-hidden="true"><mask id="${maskId}" width="20" height="20" x="0" y="0" maskUnits="userSpaceOnUse" style="mask-type: alpha;"><path fill="#0E0F10" d="M7.764 13.823v.25a1.94 1.94 0 0 0 3.585 1.031l1.352.484a3.357 3.357 0 0 1-6.353-1.514v-.758l1.416.507Z"></path><path fill="#0E0F10" fill-rule="evenodd" d="m4.516 9.737 10.965 3.935V4.097L4.516 7.807v1.93Zm-1.417-4.01a.7.7 0 1 1 1.4 0v.59l11.129-3.765a.962.962 0 0 1 1.27.91V14.32a.962.962 0 0 1-1.287.905L4.5 11.236v.843a.699.699 0 1 1-1.4 0V5.728Z" clip-rule="evenodd"></path></mask><g mask="url(#${maskId})"><path fill="currentColor" d="M0 0h20v20H0z"></path></g></svg>`;
        const findItem = (head: Element) => [...head.querySelectorAll("button")].find((b) => b.textContent?.trim() === RULES);
        const open = async () => {
            const head = document.querySelector(HEAD);
            const more = head?.querySelector<HTMLButtonElement>('button[aria-label="더보기 메뉴"]');
            if (!head || !more) return logger.warn`chat rules: no ⋮ menu in the chat header`;
            if (more.getAttribute("aria-expanded") !== "true") more.click();
            let item = findItem(head);
            for (let i = 0; !item && i < 20; i++) {
                await new Promise((r) => setTimeout(r, 50));
                item = findItem(head);
            }
            if (!item) return logger.warn`chat rules: no ${RULES} item in the ⋮ menu`;
            item.click();
            // The rules dialog belongs to the open menu: ⋮ again would close
            // both (Esc closes neither), so the menu stays open, out of sight
            // in the hidden header, until the dialog is gone.
            const aside = document.getElementById("aside-chatting");
            if (!aside) return;
            let shown = !!aside.querySelector('[role="alertdialog"]');
            const closeMenu = new MutationObserver(() => {
                if (aside.querySelector('[role="alertdialog"]')) return void (shown = true);
                if (!shown) return;
                closeMenu.disconnect();
                if (more.getAttribute("aria-expanded") === "true") more.click();
            });
            closeMenu.observe(aside, { childList: true, subtree: true });
        };
        const place = () => {
            const send = document.querySelector<HTMLElement>(SEND);
            if (!send || send.previousElementSibling?.classList.contains("cb-chat-rules")) return;
            const button = document.createElement("button");
            button.type = "button";
            // Drawn like the icon buttons of the same row (후원하기's two).
            const twin = send.parentElement?.querySelector<HTMLButtonElement>('button[aria-haspopup="true"][style*="28px"]');
            button.className = `${twin?.className ?? ""} cb-chat-rules`;
            button.style.cssText = "width: 28px; height: 28px;";
            button.setAttribute("aria-label", RULES);
            button.title = RULES;
            button.innerHTML = ICON;
            button.addEventListener("click", () => void open());
            send.before(button);
        };
        place();
        new MutationObserver(place).observe(document, { childList: true, subtree: true });
    }
    if (window.top !== window) return;

    function colsFromUrl(url: URL | Location): string[] {
        if (url.pathname === cbSplit.HOST_PATH) return loadLayout();
        const first = url.pathname.match(LIVE_RE)?.[1];
        if (!first) return [];
        const rest = new URLSearchParams(url.search).get(SPLIT_PARAM)?.split(",") ?? [];
        return [...new Set([first, ...rest].map((id) => id.trim().toLowerCase()).filter((id) => /^[0-9a-f]{32}$/.test(id)))].slice(0, MAX);
    }
    const splitUrl = (cols: string[]) => (cols.length ? `/live/${cols[0]}${cols.length > 1 ? `?${SPLIT_PARAM}=${cols.slice(1).join(",")}` : ""}` : cbSplit.HOST_PATH);
    const here = () => location.pathname + location.search;

    // ---- booting a live page as the split host ---------------------------
    // Chzzk's router reads the address once at boot, then only on its own
    // navigations and popstate. Booted at /cbsplit it renders just the
    // header and sidebar; once #layout-body exists the real address comes
    // back through replaceState, keeping the router's history state.
    const rawPush = history.pushState.bind(history);
    const rawReplace = history.replaceState.bind(history);
    const boot = { active: cbSplit.isHost(), ready: false };
    if (boot.active) {
        const url = location.pathname === cbSplit.HOST_PATH ? splitUrl(loadLayout()) : location.pathname + location.search + location.hash;
        rawReplace(history.state, "", cbSplit.HOST_PATH);
        const restore = () => {
            if (!document.getElementById("layout-body")) return false;
            rawReplace(history.state, "", url);
            boot.ready = true;
            logger.info`booted the shell for ${url}`;
            return true;
        };
        new MutationObserver((_, observer) => restore() && observer.disconnect()).observe(document, { childList: true, subtree: true });
    }
    // The same boot without a reload, for a split address entered from
    // another page of the tab: a popstate sends the router to /cbsplit, and
    // the router reads the address while handling it, so the real one can
    // come back at once.
    function enterInPlace() {
        const url = here() + location.hash;
        cbSplit.enterHost();
        boot.active = true;
        boot.ready = false;
        rawReplace(history.state, "", cbSplit.HOST_PATH);
        dispatchEvent(new PopStateEvent("popstate", { state: history.state }));
        rawReplace(history.state, "", url);
        boot.ready = true;
        logger.info`booted the shell in place for ${url}`;
        if (host.mounted()) host.set(colsFromUrl(location), "none");
        else tick();
    }
    // A live page the router reaches by itself would render a player in
    // the top page, so the router is sent back to the shell right after
    // its own navigation finishes. Not while a boot is still pending.
    for (const [name, raw] of [
        ["pushState", rawPush],
        ["replaceState", rawReplace],
    ] as const) {
        history[name] = (state: unknown, unused: string, url?: string | URL | null) => {
            if (url != null && (!boot.active || boot.ready)) {
                const next = new URL(url, location.href);
                // The router still believes it sits at /cbsplit.
                if (boot.ready && next.pathname === cbSplit.HOST_PATH) return raw(state, unused, here());
                if (next.origin === location.origin && LIVE_RE.test(next.pathname) && next.pathname + next.search !== here()) {
                    logger.info`router ${name} ${next.href}: entering as a split host`;
                    raw(state, unused, url);
                    queueMicrotask(enterInPlace);
                    return;
                }
            }
            return raw(state, unused, url);
        };
    }
    // Back and forward between split addresses change columns in place; the
    // router would render a player page for them.
    window.addEventListener(
        "popstate",
        (event) => {
            if (!boot.ready || !cbSplit.isHost()) return;
            event.stopImmediatePropagation();
            if (host.mounted()) host.set(colsFromUrl(location), "none");
            else enterInPlace();
        },
        true,
    );
    // A live link in the shell (sidebar, search, header) opens as columns
    // without leaving the page; modified clicks and new tabs stay native.
    window.addEventListener(
        "click",
        (event) => {
            if (!host.mounted() || event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
            const a = (event.target as Element | null)?.closest?.<HTMLAnchorElement>("a[href]");
            if (!a || (a.target && a.target !== "_self")) return;
            const url = new URL(a.href);
            if (url.origin !== location.origin || !LIVE_RE.test(url.pathname)) return;
            event.preventDefault();
            event.stopPropagation();
            host.set(colsFromUrl(url));
        },
        true,
    );

    function loadLayout(): string[] {
        try {
            const saved = GM_getValue<StoredLayout | null>(KEY_LAYOUT, null);
            const cols = Array.isArray(saved?.cols) ? (saved!.cols as unknown[]).filter((id): id is string => typeof id === "string" && /^[0-9a-f]{32}$/.test(id)) : [];
            return [...new Set(cols)].slice(0, MAX);
        } catch (error) {
            logger.error`layout load failed ${error}`;
            return [];
        }
    }
    const saveLayout = (cols: string[]) => GM_setValue(KEY_LAYOUT, { cols: cols.slice(0, MAX) });

    async function getJson(url: string): Promise<unknown> {
        const response = await fetch(url, { credentials: "include" });
        if (!response.ok) {
            const error: Error & { status?: number } = new Error(`HTTP ${response.status} ${url} ${(await response.text().catch(() => "")).slice(0, 200)}`);
            error.status = response.status;
            throw error;
        }
        return response.json();
    }
    const infoCache = new Map<string, { at: number; promise: Promise<ChannelInfo> }>(); // id -> { at, promise }
    function channelInfo(id: string, maxAge = 60000): Promise<ChannelInfo> {
        const hit = infoCache.get(id);
        if (hit && Date.now() - hit.at < maxAge) return hit.promise;
        const promise = getJson(`https://api.chzzk.naver.com/service/v1/channels/${id}`)
            .then((json): ChannelInfo => {
                const c = (json as { content?: ChannelContent } | null)?.content ?? ({} as ChannelContent);
                if (!c.channelId) return { id, exists: false, name: "알 수 없는 채널", image: null, live: false };
                return { id, exists: true, name: c.channelName, image: c.channelImageUrl, live: !!c.openLive };
            })
            .catch((error: unknown) => {
                logger.error`channel info failed ${id} ${error}`;
                infoCache.delete(id);
                return { id, exists: true, name: id.slice(0, 8), image: null, live: null };
            });
        infoCache.set(id, { at: Date.now(), promise });
        return promise;
    }
    // Live lists come in a few shapes (lives, followings); take every
    // object that names a channel, with the live fields beside it.
    function liveItems(json: unknown): LiveItem[] {
        const out: LiveItem[] = [];
        const seen = new Set<string>();
        const walk = (node: unknown): void => {
            if (!node || typeof node !== "object") return;
            if (Array.isArray(node)) return node.forEach(walk);
            const n = node as LiveNode;
            const ch = n.channel ?? n;
            const id = ch?.channelId;
            if (typeof id === "string" && /^[0-9a-f]{32}$/i.test(id) && ch.channelName) {
                if (seen.has(id)) return;
                seen.add(id);
                const live = n.liveInfo ?? n;
                const open = n.streamer?.openLive ?? live.openLive ?? ch.openLive;
                out.push({ id: id.toLowerCase(), name: ch.channelName, image: ch.channelImageUrl, title: live.liveTitle ?? "", viewers: live.concurrentUserCount ?? null, open: open !== false });
                return;
            }
            for (const value of Object.values(node)) walk(value);
        };
        walk((json as { content?: unknown } | null)?.content ?? json);
        return out;
    }

    // <pure> the sidebar menu: what each action does to the column list.
    // Positions: 1 column C; 2 columns L R; 3 columns L C R.
    function swapInto(cols: string[], i: number, id: string) {
        const next = [...cols];
        const j = next.indexOf(id);
        if (j >= 0) [next[i], next[j]] = [next[j], next[i]];
        else next[i] = id;
        return next;
    }
    function menuActions(cols: string[], id: string): MenuAction[] {
        const out: MenuAction[] = [];
        const at = cols.indexOf(id);
        positions(cols.length).forEach((p, i) => {
            if (i !== at) out.push({ label: `swap with ${p}`, cols: swapInto(cols, i, id) });
        });
        if (at < 0 && cols.length < MAX) {
            const adds: [string, number][] = cols.length === 0 ? [["center", 0]] : cols.length === 1 ? [["left", 0], ["right", 1]] : [["left", 0], ["center", 1], ["right", 2]];
            for (const [name, i] of adds) out.push({ label: `add ${name}`, cols: [...cols.slice(0, i), id, ...cols.slice(i)] });
        }
        return out;
    }
    // </pure>

    // Under a second in ms, under a minute in tenths of a second, then "00m 00s".
    const delayText = (ms: number) => {
        if (ms < 999.5) return `${Math.round(ms)}ms`;
        if (ms < 59_950) return `${(ms / 1000).toFixed(1)}s`;
        const s = Math.floor(ms / 1000);
        return `${String(Math.floor(s / 60)).padStart(2, "0")}m ${String(s % 60).padStart(2, "0")}s`;
    };

    addStyle(`
        .cb-split-root, .cb-split-menu, .cb-split-dialog {
            --cbs-bg: #f5f6f8; --cbs-panel: #ffffff; --cbs-raised: #eef0f3; --cbs-line: #dfe1e6;
            --cbs-text: #141517; --cbs-sub: #697183; --cbs-accent: #00c785; --cbs-accent-ink: #ffffff; --cbs-live: #ff3b45;
            font-family: -apple-system, BlinkMacSystemFont, "Malgun Gothic", "맑은 고딕", Helvetica, Arial, sans-serif;
            color: var(--cbs-text); box-sizing: border-box;
        }
        html.theme_dark .cb-split-root, html.theme_dark .cb-split-menu, html.theme_dark .cb-split-dialog {
            --cbs-bg: #141517; --cbs-panel: #1d1e21; --cbs-raised: #2a2c30; --cbs-line: #2e3033;
            --cbs-text: #fbfbfe; --cbs-sub: #9da5b6; --cbs-accent: #00ffa3; --cbs-accent-ink: #141517; --cbs-live: #ff4a55;
        }
        .cb-split-root *, .cb-split-menu *, .cb-split-dialog * { box-sizing: border-box; }
        .cb-split-root [hidden] { display: none !important; }
        html.cb-split-on #layout-body > * { visibility: hidden !important; }
        .cb-split-root { position: fixed; right: 0; bottom: 0; z-index: 50; display: flex; flex-direction: column; background: var(--cbs-bg); min-width: 0; }
        .cb-split-btn { appearance: none; border: 0; border-radius: 8px; height: 32px; padding: 0 12px; font: inherit; font-size: 13px; font-weight: 600;
            background: var(--cbs-raised); color: var(--cbs-text); cursor: pointer; display: inline-flex; align-items: center; gap: 4px; white-space: nowrap; }
        .cb-split-btn:hover:not(:disabled) { filter: brightness(1.15); }
        .cb-split-btn:disabled { opacity: .4; cursor: default; }
        .cb-split-btn--primary { background: var(--cbs-accent); color: var(--cbs-accent-ink); }
        .cb-split-grid { flex: 1; min-height: 0; display: flex; gap: 8px; padding: 8px; overflow-x: auto; scroll-snap-type: x mandatory; }
        .cb-split-col { flex: 1 1 0; min-width: min(100%, 320px); scroll-snap-align: start; display: flex; flex-direction: column; background: var(--cbs-panel); border-radius: 10px; overflow: hidden; }
        .cb-split-head { flex: none; display: flex; align-items: center; gap: 8px; height: ${HEAD_H}px; padding: 0 6px 0 8px; border-bottom: 1px solid var(--cbs-line); }
        .cb-split-col { position: relative; }
        .cb-split-col--float > .cb-split-head { position: absolute; z-index: 1; background: var(--cbs-panel); border-bottom: 0; }
        .cb-split-pos { flex: none; width: 22px; height: 22px; border-radius: 6px; display: grid; place-items: center; font-size: 11px; font-weight: 800; background: var(--cbs-raised); color: var(--cbs-sub); }
        .cb-split-avatar { flex: none; width: 24px; height: 24px; border-radius: 50%; object-fit: cover; background: var(--cbs-raised); }
        .cb-split-name { flex: 0 1 auto; min-width: 0; font-size: 13px; font-weight: 700; color: inherit; text-decoration: none; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .cb-split-name:hover { text-decoration: underline; }
        /* Zero basis: the stats take only what the name leaves, and still push the tags right when empty. */
        .cb-split-stat { flex: 1 1 0; min-width: 0; font-size: 12px; color: var(--cbs-sub); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .cb-split-tag { flex: none; font-size: 11px; font-weight: 700; padding: 2px 6px; border-radius: 5px; background: var(--cbs-raised); color: var(--cbs-sub); }
        .cb-split-tag--stt { color: var(--cbs-accent); }
        .cb-split-tag--live { background: var(--cbs-live); color: #fff; }
        .cb-split-icon { appearance: none; border: 0; background: none; color: var(--cbs-sub); width: 28px; height: 28px; border-radius: 6px; cursor: pointer; display: grid; place-items: center; font-size: 16px; line-height: 1; }
        .cb-split-icon:hover { background: var(--cbs-raised); color: var(--cbs-text); }
        .cb-split-body { flex: 1; min-height: 0; position: relative; }
        /* A frame tag's chip (drawChips): its text, as gray divided into the light behind it
           (color-dodge, CSS's nearest to divide). */
        /* They sit on body, outside the root: a fixed element always isolates its blending, so inside the root
           the plate would see only the root's transparent backdrop and never the ambient light. Above the root
           (50), under the menus. */
        .cb-split-chip {
            position: fixed; z-index: 51; pointer-events: none; -webkit-mask-size: 100% 100%; mask-size: 100% 100%;
            background: #c0c0c0; mix-blend-mode: color-dodge;
        }
        /* The chip's background, around its text: divided twice as hard as the text (8x), then inverted by the
           layer above it. At the text's 4x a dim spot of light divided to mid gray and inverted to mid gray, as
           dim as the text: one tag measured 3.0:1 between text and background, at 8x 6.4:1. The inversion
           stops at 85% so the chip is not a solid black; the dimmest tag still measured 5.0:1. */
        .cb-split-chip.cb-split-chip-bg { background: #e0e0e0; }
        .cb-split-chip.cb-split-chip-invert { background: #fff; mix-blend-mode: difference; opacity: 0.85; }
        /* Then partly desaturated: gray's saturation, at this opacity's share. */
        .cb-split-chip.cb-split-chip-gray { background: #808080; mix-blend-mode: saturation; opacity: 0.4; }
        .cb-split-body > iframe { position: absolute; inset: 0; width: 100%; height: 100%; border: 0; display: block; }
        .cb-split-off { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 10px; padding: 16px; text-align: center; color: var(--cbs-sub); font-size: 13px; }
        .cb-split-off img { width: 72px; height: 72px; border-radius: 50%; object-fit: cover; filter: grayscale(1); opacity: .7; }
        .cb-split-off strong { color: var(--cbs-text); font-size: 15px; }
        .cb-split-empty { flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 12px; color: var(--cbs-sub); font-size: 14px; }
        .cb-split-more { position: absolute; right: 4px; top: 50%; transform: translateY(-50%); z-index: 3; width: 24px; height: 24px; border: 0; border-radius: 6px;
            display: grid; place-items: center; padding: 0; cursor: pointer; background: #2a2c30; color: #fbfbfe; opacity: 0; transition: opacity .12s; }
        html:not(.theme_dark) .cb-split-more { background: #eef0f3; color: #141517; }
        .cb-split-more svg { width: 16px; height: 16px; }
        :hover > .cb-split-more, .cb-split-more:focus-visible, .cb-split-more[aria-expanded="true"] { opacity: 1; }
        .cb-split-more:disabled { cursor: not-allowed; }
        :hover > .cb-split-more:disabled { opacity: .35; }
        .cb-split-menu { position: fixed; z-index: 10000; min-width: 168px; padding: 6px; border-radius: 10px; background: var(--cbs-panel); border: 1px solid var(--cbs-line);
            box-shadow: 0 8px 28px rgba(0,0,0,.35); display: flex; flex-direction: column; gap: 2px; }
        .cb-split-menu-head { padding: 6px 8px 8px; font-size: 12px; color: var(--cbs-sub); border-bottom: 1px solid var(--cbs-line); margin-bottom: 4px; max-width: 220px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .cb-split-menu button { appearance: none; border: 0; background: none; color: var(--cbs-text); font: inherit; font-size: 13px; font-weight: 600; text-align: left; padding: 8px 10px; border-radius: 6px; cursor: pointer; }
        .cb-split-menu button:hover, .cb-split-menu button:focus-visible { background: var(--cbs-raised); outline: none; }
        .cb-split-menu-note { padding: 8px 10px; font-size: 12px; color: var(--cbs-sub); }
        .cb-split-scrim { position: fixed; inset: 0; z-index: 10000; background: rgba(0,0,0,.5); display: grid; place-items: center; padding: 16px; }
        .cb-split-dialog { width: min(480px, 100%); max-height: min(640px, 100%); display: flex; flex-direction: column; background: var(--cbs-panel); border: 1px solid var(--cbs-line); border-radius: 14px; overflow: hidden; }
        .cb-split-dialog h3 { margin: 0; padding: 16px 16px 0; font-size: 16px; font-weight: 700; }
        .cb-split-dialog form { display: flex; gap: 8px; padding: 12px 16px 4px; }
        .cb-split-dialog input { flex: 1; min-width: 0; height: 36px; border-radius: 8px; border: 1px solid var(--cbs-line); background: var(--cbs-bg); color: var(--cbs-text); padding: 0 10px; font: inherit; font-size: 13px; }
        .cb-split-dialog input:focus { outline: 2px solid var(--cbs-accent); outline-offset: -1px; }
        .cb-split-error { min-height: 18px; padding: 0 16px; font-size: 12px; color: var(--cbs-live); }
        .cb-split-lists { overflow: auto; padding: 0 8px 12px; }
        .cb-split-lists h4 { margin: 10px 8px 4px; font-size: 12px; color: var(--cbs-sub); font-weight: 600; }
        .cb-split-item { width: 100%; appearance: none; border: 0; background: none; color: inherit; font: inherit; display: flex; align-items: center; gap: 10px; padding: 8px; border-radius: 8px; cursor: pointer; text-align: left; }
        .cb-split-item:hover:not(:disabled) { background: var(--cbs-raised); }
        .cb-split-item:disabled { opacity: .45; cursor: default; }
        .cb-split-item img { flex: none; width: 32px; height: 32px; border-radius: 50%; object-fit: cover; background: var(--cbs-raised); }
        .cb-split-item span { min-width: 0; display: flex; flex-direction: column; }
        .cb-split-item b { font-size: 13px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .cb-split-item small { font-size: 12px; color: var(--cbs-sub); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .cb-split-hint { padding: 4px 8px; font-size: 12px; color: var(--cbs-sub); }
    `);

    const el = <K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] => {
        const node = document.createElement(tag);
        if (cls) node.className = cls;
        if (text !== undefined) node.textContent = text;
        return node;
    };

    // ---- the split page --------------------------------------------------
    const host = (() => {
        let cols: string[] = [];
        let root: HTMLDivElement | null = null;
        let grid: HTMLDivElement | null = null;
        let emptyEl: HTMLDivElement | null = null;
        const columns = new Map<string, Column>(); // id -> { id, el, body, frame, poll, ... }

        function mount() {
            cols = colsFromUrl(location);
            if (splitUrl(cols) !== here()) rawReplace(history.state, "", splitUrl(cols));
            root = el("div", "cb-split-root");
            grid = el("div", "cb-split-grid");
            emptyEl = el("div", "cb-split-empty");
            emptyEl.append(el("div", "", "보고 싶은 채널을 최대 세 개까지 추가하세요."));
            const emptyAdd = el("button", "cb-split-btn cb-split-btn--primary", "+ 채널 추가");
            emptyAdd.type = "button";
            emptyAdd.addEventListener("click", openDialog);
            emptyEl.append(emptyAdd);
            root.append(grid, emptyEl);
            document.body.append(root);
            document.documentElement.classList.add("cb-split-on");
            place();
            render();
            floatHeads();
            logger.info`mounted ${cols}`;
        }
        // A wide column frame centres the picture with a header-high slot
        // above it (the frame's main::before); the header leaves the column's
        // flow and sits on that slot, as wide as the picture. Measured every
        // frame, since the picture moves with any resize inside the frame.
        let floatLoop = 0;
        function floatHeads() {
            cancelAnimationFrame(floatLoop);
            if (!root) return;
            for (const c of columns.values()) {
                let box: DOMRect | null = null;
                try {
                    if (c.frame && c.body.clientWidth >= FRAME_WIDE) {
                        box = c.frame.contentDocument?.querySelector("#layout-body main > :first-child > :first-child > :first-child")?.getBoundingClientRect() ?? null;
                    }
                } catch (error) {
                    logger.error`header placement failed ${c.id} ${error}`;
                }
                const float = !!box?.width && box.top >= HEAD_H;
                c.el.classList.toggle("cb-split-col--float", float);
                const s = c.head.style;
                if (!float || !box) {
                    s.top = s.left = s.width = "";
                    continue;
                }
                s.top = `${c.body.offsetTop + box.top - HEAD_H}px`;
                s.left = `${c.body.offsetLeft + box.left}px`;
                s.width = `${box.width}px`;
            }
            for (const c of columns.values()) drawChips(c);
            floatLoop = requestAnimationFrame(floatHeads);
        }
        // The frame's tags carry their masks (knockTags); a blend mode inside
        // the frame cannot reach the ambient light behind it, so each chip is
        // drawn here, over the tag, as one layer of its text.
        function drawChips(c: Column) {
            let items: HTMLElement[] = [];
            try {
                items = [...(c.frame?.contentDocument?.querySelectorAll<HTMLElement>("[data-cb-knock]") ?? [])];
            } catch (error) {
                logger.error`chip read failed ${c.id} ${error}`;
            }
            // Four layers per tag, in paint order: the text divided, the
            // background divided, inverted, desaturated. The masks do not
            // overlap, yet with the text layer on top Chrome painted the
            // text's insides white, so it goes first.
            const LAYERS = ["cb-split-chip", "cb-split-chip cb-split-chip-bg", "cb-split-chip cb-split-chip-invert", "cb-split-chip cb-split-chip-gray"];
            while (c.chips.length < LAYERS.length * items.length) {
                const kind = c.chips.length % LAYERS.length;
                const chip = el("div", LAYERS[kind]!);
                if (kind > 0) chip.dataset.bg = "";
                document.body.append(chip);
                c.chips.push(chip);
            }
            const frame = c.frame?.getBoundingClientRect();
            const col = c.el.getBoundingClientRect();
            for (const [n, chip] of c.chips.entries()) {
                const item = items[Math.floor(n / LAYERS.length)];
                const s = chip.style;
                const box = item?.getBoundingClientRect();
                const left = (frame?.left ?? 0) + (box?.left ?? 0);
                const top = (frame?.top ?? 0) + (box?.top ?? 0);
                // A column scrolled out of the grid clips its tags; the chips, outside it, hide instead.
                if (!item || !box || left < col.left || left + box.width > col.right || top < col.top || top + box.height > col.bottom) {
                    s.display = "none";
                    continue;
                }
                const mask = (chip.dataset.bg === undefined ? item.dataset.cbChip : item.dataset.cbChipBg) ?? "";
                s.display = "";
                s.left = `${left}px`;
                s.top = `${top}px`;
                s.width = `${box.width}px`;
                s.height = `${box.height}px`;
                s.borderRadius = getComputedStyle(item).borderTopLeftRadius;
                if (chip.dataset.mask !== mask) {
                    chip.dataset.mask = mask;
                    s.setProperty("-webkit-mask-image", mask);
                    s.setProperty("mask-image", mask);
                }
            }
        }
        function unmount() {
            for (const id of [...columns.keys()]) dispose(id);
            root?.remove();
            root = null;
            document.documentElement.classList.remove("cb-split-on");
            logger.info("unmounted");
        }
        function place() {
            if (!root) return;
            const header = document.querySelector("#header");
            const sidebar = document.querySelector("#sidebar");
            const top = header ? Math.max(0, header.getBoundingClientRect().bottom) : 0;
            const sr = sidebar?.getBoundingClientRect();
            const left = sr && sr.width > 0 && getComputedStyle(sidebar!).display !== "none" ? Math.max(0, sr.right) : 0;
            root.style.top = `${top}px`;
            root.style.left = `${left}px`;
        }
        // Every change is a history entry unless it came from one.
        function set(next: string[], entry: "push" | "none" = "push") {
            cols = [...new Set(next)].slice(0, MAX);
            saveLayout(cols);
            if (entry === "push" && splitUrl(cols) !== here()) rawPush(history.state, "", splitUrl(cols));
            render();
        }
        // The follower and viewer counts come as Chzzk words them from the
        // frame's own channel row and (hidden) title block, which Chzzk keeps
        // refreshing while live, so the header needs no request of its own.
        function restat() {
            for (const c of columns.values()) {
                let text = "";
                try {
                    const main = c.frame?.contentDocument?.querySelector("#layout-body main");
                    const counts = [main?.querySelector(':scope > [class*="_details_"] [class*="_channel_"] > [class*="_count_"]'), main?.querySelector('[class*="_data_"] > [class*="_count_"]')];
                    text = counts.map((e) => e?.textContent?.trim()).filter(Boolean).join(" · ");
                } catch (error) {
                    logger.error`stats read failed ${c.id} ${error}`;
                }
                if (c.stat.textContent !== text) {
                    c.stat.textContent = text;
                    c.stat.title = text;
                }
                if (c.frame) relive(c);
            }
        }
        // 타임머신 (Chzzk's rewind on a live player): the player carries
        // timemachine_mode whenever rewind is available, even at the live
        // edge; its 실시간 button loses .on (red dot) once the viewer is
        // behind. The tag then loses its red too and shows how far behind
        // the live edge (the end of the seekable range) the playhead sits.
        function relive(c: Column) {
            let behind: number | null = null;
            try {
                const doc = c.frame?.contentDocument;
                if (doc?.querySelector(".chzzk_player.timemachine_mode .live_time_button:not(.on)")) {
                    const video = doc.querySelector<HTMLVideoElement>("#layout-body main video");
                    const range = video && (video.seekable.length ? video.seekable : video.buffered);
                    const edge = range?.length ? range.end(range.length - 1) : NaN;
                    behind = video && Number.isFinite(edge) ? Math.max(0, edge - video.currentTime) * 1000 : NaN;
                }
            } catch (error) {
                logger.error`live delay read failed ${c.id} ${error}`;
            }
            const text = behind === null ? "LIVE" : Number.isNaN(behind) ? "LIVE ?" : `LIVE ${delayText(behind)}`;
            const cls = behind === null ? "cb-split-tag cb-split-tag--live" : "cb-split-tag";
            if (c.live.textContent !== text) c.live.textContent = text;
            if (c.live.className !== cls) c.live.className = cls;
            c.live.title = behind === null ? "" : "타임머신: 라이브보다 늦게 보는 중";
        }
        function retitle() {
            const names = cols.map((id) => columns.get(id)?.name.textContent ?? id.slice(0, 8));
            document.title = `${names.length ? names.join(" · ") : "스플릿 뷰"} - CHZZK`;
        }
        // A column frame left its channel: another channel takes its
        // column, anything else is a page for the whole tab.
        function navigated(col: string, href: string) {
            if (!cols.includes(col)) return;
            const url = new URL(href, location.href);
            const id = url.origin === location.origin ? url.pathname.match(LIVE_RE)?.[1]?.toLowerCase() : undefined;
            logger.info`column ${col} went to ${href}`;
            if (id) return set(cols.map((x) => (x === col ? id : x)));
            location.assign(url.href);
        }
        function render() {
            if (!root) return;
            const pos = positions(cols.length);
            for (const id of [...columns.keys()]) if (!cols.includes(id)) dispose(id);
            cols.forEach((id, i) => {
                const c = columns.get(id) ?? create(id);
                const p = pos[i];
                c.el.style.order = String(i);
                c.el.dataset.pos = p;
                c.pos.textContent = p;
                c.pos.title = { L: "왼쪽 귀", C: "가운데", R: "오른쪽 귀" }[p];
                c.stt.hidden = i !== 0;
                c.close.hidden = cols.length < 2;
                if (c.frame) syncFrame(c, p, i === 0);
            });
            retitle();
            grid!.hidden = cols.length === 0;
            emptyEl!.hidden = cols.length > 0;
        }
        function syncFrame(c: Column, p: Pos, stt: boolean) {
            c.frame!.dataset.cbStt = stt ? "1" : "0";
            // Re-renders keep the column's own pan; only a new position
            // resets it, pushed now rather than on the frame's next tick.
            if (c.frame!.dataset.cbPanMin === String(PAN[p].min) && c.frame!.dataset.cbPanMax === String(PAN[p].max)) return;
            writePan(c.frame!, p);
            try {
                c.frame!.contentWindow?.ChzzkBestPan?.set(PAN[p].def);
            } catch (error) {
                logger.error`pan push failed ${c.id} ${error}`;
            }
        }
        function create(id: string) {
            const c = { id, el: el("section", "cb-split-col"), body: el("div", "cb-split-body"), frame: null, poll: 0, chips: [] as HTMLDivElement[] } as Column;
            c.el.dataset.id = id;
            const head = (c.head = el("div", "cb-split-head"));
            c.pos = el("span", "cb-split-pos");
            c.avatar = el("img", "cb-split-avatar");
            c.avatar.alt = "";
            c.name = el("a", "cb-split-name", id.slice(0, 8));
            c.name.href = `/live/${id}`;
            c.name.target = "_blank";
            c.name.rel = "noopener";
            c.name.title = "새 탭에서 열기";
            c.stat = el("span", "cb-split-stat");
            c.live = el("span", "cb-split-tag", "확인 중");
            c.stt = el("span", "cb-split-tag cb-split-tag--stt", "자막");
            c.stt.title = "실시간 자막은 왼쪽 칸에서 돌아요";
            c.close = el("button", "cb-split-icon", "×");
            c.close.type = "button";
            c.close.title = "칸 닫기";
            c.close.setAttribute("aria-label", "칸 닫기");
            c.close.addEventListener("click", () => set(cols.filter((x) => x !== id)));
            head.append(c.pos, c.avatar, c.name, c.stat, c.live, c.stt, c.close);
            c.el.append(head, c.body);
            columns.set(id, c);
            grid!.append(c.el);
            check(c);
            return c;
        }
        async function check(c: Column) {
            const info = await channelInfo(c.id, 0);
            if (columns.get(c.id) !== c) return;
            c.name.textContent = info.name;
            retitle();
            if (info.image) c.avatar.src = info.image;
            if (!info.exists) return offline(c, "존재하지 않는 채널이에요", "주소나 ID를 다시 확인해 주세요.", false);
            if (info.live === false) return offline(c, "오프라인", "방송이 시작되면 이 칸에서 자동으로 열려요.", true, info);
            c.live.textContent = "LIVE";
            c.live.className = "cb-split-tag cb-split-tag--live";
            if (!c.frame) attach(c);
        }
        function offline(c: Column, title: string, text: string, poll: boolean, info?: ChannelInfo) {
            c.live.textContent = title === "오프라인" ? "OFF" : "없음";
            c.live.className = "cb-split-tag";
            c.body.textContent = "";
            const card = el("div", "cb-split-off");
            if (info?.image) {
                const img = el("img");
                img.src = info.image;
                img.alt = "";
                card.append(img);
            }
            card.append(el("strong", "", title), el("div", "", text));
            c.body.append(card);
            clearInterval(c.poll);
            if (poll) c.poll = setInterval(() => check(c), 30000);
        }
        function attach(c: Column) {
            clearInterval(c.poll);
            c.body.textContent = "";
            const frame = el("iframe");
            frame.dataset.cbCol = c.id;
            const i = cols.indexOf(c.id);
            const p = positions(cols.length)[i] ?? "C";
            writePan(frame, p);
            frame.dataset.cbStt = i === 0 ? "1" : "0";
            frame.allow = "autoplay; fullscreen; picture-in-picture; clipboard-write";
            frame.allowFullscreen = true;
            frame.title = c.name.textContent ?? "";
            frame.src = `/live/${c.id}`;
            c.frame = frame;
            c.body.append(frame);
        }
        // Frees the column's player before its frame goes: media detached,
        // its subtitle state dropped from the shared worker.
        function dispose(id: string) {
            const c = columns.get(id);
            if (!c) return;
            columns.delete(id);
            clearInterval(c.poll);
            if (c.frame) {
                try {
                    for (const media of c.frame.contentDocument?.querySelectorAll<HTMLMediaElement>("video, audio") ?? []) {
                        media.pause();
                        media.removeAttribute("src");
                        media.load();
                    }
                } catch (error) {
                    logger.error`media release failed ${id} ${error}`;
                }
                pageWindow.ChzzkBestSttHub?.drop(id);
                c.frame.src = "about:blank";
                c.frame = null;
            }
            for (const chip of c.chips) chip.remove();
            c.el.remove();
        }
        function gesture(fromCol: string | null) {
            for (const c of columns.values()) {
                if (!c.frame || c.id === fromCol) continue;
                try {
                    const w = c.frame.contentWindow as Window & typeof globalThis;
                    w.dispatchEvent(new w.PointerEvent("pointerdown"));
                } catch (error) {
                    logger.error`gesture forward failed ${c.id} ${error}`;
                }
            }
        }

        // ---- add dialog ----
        function openDialog() {
            if (cols.length >= MAX || document.querySelector(".cb-split-scrim")) return;
            const scrim = el("div", "cb-split-scrim");
            const dialog = el("div", "cb-split-dialog");
            dialog.setAttribute("role", "dialog");
            dialog.setAttribute("aria-label", "채널 추가");
            const form = el("form");
            const input = el("input");
            input.placeholder = "채널 주소 또는 ID 붙여넣기";
            input.spellcheck = false;
            const submit = el("button", "cb-split-btn cb-split-btn--primary", "추가");
            submit.type = "submit";
            form.append(input, submit);
            const error = el("div", "cb-split-error");
            const lists = el("div", "cb-split-lists");
            dialog.append(el("h3", "", "채널 추가"), form, error, lists);
            scrim.append(dialog);
            document.body.append(scrim);
            input.focus();
            const close = () => {
                scrim.remove();
                document.removeEventListener("keydown", onKey, true);
            };
            const onKey = (event: KeyboardEvent) => {
                if (event.key === "Escape") close();
            };
            document.addEventListener("keydown", onKey, true);
            scrim.addEventListener("click", (event) => event.target === scrim && close());
            const add = (id: string) => {
                if (cols.includes(id)) return (error.textContent = "이미 열려 있는 채널이에요.");
                if (cols.length >= MAX) return (error.textContent = "칸은 세 개까지예요.");
                close();
                set([...cols, id]);
            };
            form.addEventListener("submit", async (event) => {
                event.preventDefault();
                const id = input.value.match(ID_RE)?.[1]?.toLowerCase();
                if (!id) return (error.textContent = "chzzk.naver.com/live/… 주소나 32자리 채널 ID를 넣어 주세요.");
                submit.disabled = true;
                const info = await channelInfo(id);
                submit.disabled = false;
                if (!info.exists) return (error.textContent = "존재하지 않는 채널이에요.");
                add(id);
            });
            const section = (title: string) => {
                lists.append(el("h4", "", title));
                const box = el("div");
                box.append(el("div", "cb-split-hint", "불러오는 중…"));
                lists.append(box);
                return box;
            };
            const fill = (box: HTMLDivElement, items: LiveItem[], emptyText: string) => {
                box.textContent = "";
                if (!items.length) return box.append(el("div", "cb-split-hint", emptyText));
                for (const item of items) {
                    const row = el("button", "cb-split-item");
                    row.type = "button";
                    const img = el("img");
                    img.alt = "";
                    if (item.image) img.src = item.image;
                    const text = el("span");
                    text.append(el("b", "", item.name));
                    const viewers = item.viewers != null ? `${Number(item.viewers).toLocaleString()}명 · ` : "";
                    text.append(el("small", "", cols.includes(item.id) ? "이미 열려 있어요" : `${viewers}${item.title}`));
                    row.append(img, text);
                    row.disabled = cols.includes(item.id);
                    row.addEventListener("click", () => add(item.id));
                    box.append(row);
                }
            };
            const following = section("팔로잉 라이브");
            getJson("https://api.chzzk.naver.com/service/v1/channels/followings/live")
                .then((json) => fill(following, liveItems(json).filter((x) => x.open), "지금 방송 중인 팔로잉 채널이 없어요."))
                .catch((err: Error & { status?: number }) => {
                    following.textContent = "";
                    following.append(el("div", "cb-split-hint", err.status === 401 ? "로그인하면 팔로잉 라이브가 여기에 나와요." : "팔로잉 목록을 불러오지 못했어요."));
                    if (err.status !== 401) logger.error`followings failed ${err}`;
                });
            const popular = section("인기 라이브");
            getJson("https://api.chzzk.naver.com/service/v1/lives?size=20&sortType=POPULAR")
                .then((json) => fill(popular, liveItems(json), "목록이 비어 있어요."))
                .catch((err: unknown) => {
                    popular.textContent = "";
                    popular.append(el("div", "cb-split-hint", "인기 라이브를 불러오지 못했어요."));
                    logger.error`popular failed ${err}`;
                });
        }

        window.addEventListener("pointerdown", (event) => event.isTrusted && gesture(null), true);
        window.addEventListener("keydown", (event) => event.isTrusted && gesture(null), true);
        window.addEventListener("resize", place);
        return {
            mount,
            unmount,
            place,
            restat,
            set,
            gesture,
            navigated,
            mounted: () => !!root,
            cols: () => [...cols],
            stats: () => ({ cols: [...cols], frames: [...columns.values()].map((c) => ({ id: c.id, pos: c.el.dataset.pos, live: !!c.frame, pan: c.frame?.dataset.cbPan, stt: c.frame?.dataset.cbStt })) }),
        };
    })();

    // ---- the sidebar menu ----------------------------------------------
    let menu: OpenMenu | null = null;
    function menuContext(): { where: "host" | "live" | "other"; cols: string[] } {
        if (cbSplit.isHost()) return { where: "host", cols: host.cols() };
        const cur = currentId();
        if (cur) return { where: "live", cols: [cur] };
        return { where: "other", cols: loadLayout() };
    }
    function commit(where: "host" | "live" | "other", cols: string[]) {
        if (where === "host") return host.set(cols);
        saveLayout(cols);
        rawPush(history.state, "", splitUrl(cols));
        enterInPlace();
    }
    function closeMenu() {
        if (!menu) return;
        menu.el.remove();
        menu.btn.setAttribute("aria-expanded", "false");
        document.removeEventListener("pointerdown", menu.outside, true);
        document.removeEventListener("keydown", menu.key, true);
        menu = null;
    }
    function openMenu(btn: HTMLButtonElement, id: string) {
        if (menu?.btn === btn) return closeMenu();
        closeMenu();
        const ctx = menuContext();
        const box = el("div", "cb-split-menu");
        box.setAttribute("role", "menu");
        const head = el("div", "cb-split-menu-head", "스플릿 뷰");
        box.append(head);
        channelInfo(id).then((info) => {
            if (box.isConnected) head.textContent = `${info.name} · 스플릿 뷰`;
        });
        const actions = menuActions(ctx.cols, id);
        for (const action of actions) {
            const item = el("button", "", action.label);
            item.type = "button";
            item.setAttribute("role", "menuitem");
            item.addEventListener("click", (event) => {
                event.preventDefault();
                event.stopPropagation();
                closeMenu();
                commit(ctx.where, action.cols);
            });
            box.append(item);
        }
        if (!actions.length) box.append(el("div", "cb-split-menu-note", "이미 이 자리에 있어요."));
        document.body.append(box);
        const anchor = btn.parentElement!.getBoundingClientRect();
        const r = box.getBoundingClientRect();
        box.style.left = `${Math.min(anchor.right + 6, innerWidth - r.width - 8)}px`;
        box.style.top = `${Math.max(8, Math.min(anchor.top, innerHeight - r.height - 8))}px`;
        btn.setAttribute("aria-expanded", "true");
        const outside = (event: PointerEvent) => {
            if (!box.contains(event.target as Node | null) && event.target !== btn && !btn.contains(event.target as Node | null)) closeMenu();
        };
        const key = (event: KeyboardEvent) => event.key === "Escape" && closeMenu();
        document.addEventListener("pointerdown", outside, true);
        document.addEventListener("keydown", key, true);
        menu = { el: box, btn, outside, key };
        box.querySelector("button")?.focus();
    }
    function decorateSidebar() {
        for (const link of document.querySelectorAll<HTMLAnchorElement>('#sidebar a[href^="/live/"]')) {
            const item = link.parentElement;
            const id = link.getAttribute("href")!.match(ID_RE)?.[1]?.toLowerCase();
            if (!item || !id) continue;
            const live = !!item.querySelector('[class*="_is_live_"]');
            let btn = item.querySelector<HTMLButtonElement>(":scope > .cb-split-more");
            if (!btn) {
                btn = el("button", "cb-split-more");
                btn.type = "button";
                btn.innerHTML = ICON;
                btn.setAttribute("aria-haspopup", "menu");
                btn.setAttribute("aria-expanded", "false");
                for (const type of ["pointerdown", "mousedown", "mouseup"]) btn.addEventListener(type, (event) => event.stopPropagation());
                btn.addEventListener("click", (event) => {
                    event.preventDefault();
                    event.stopPropagation();
                    if (!btn!.disabled) openMenu(btn!, btn!.dataset.id!);
                });
                if (getComputedStyle(item).position === "static") item.style.position = "relative";
                item.append(btn);
            }
            if (btn.dataset.id !== id && menu?.btn === btn) closeMenu();
            btn.dataset.id = id;
            btn.disabled = !live;
            const label = live ? "스플릿 뷰 메뉴" : "오프라인 채널은 스플릿 뷰에 넣을 수 없어요";
            btn.title = label;
            btn.setAttribute("aria-label", label);
        }
    }

    function tick() {
        try {
            const isHost = cbSplit.isHost();
            if (isHost && boot.ready && !host.mounted() && document.body) host.mount();
            else if (!isHost && host.mounted()) host.unmount();
            if (isHost) {
                host.place();
                host.restat();
            }
            decorateSidebar();
        } catch (error) {
            logger.error`tick failed ${location.href} ${error}`;
        }
    }
    pageWindow.ChzzkBestSplit = { gesture: (col: string | null) => host.gesture(col), navigated: (col: string, href: string) => host.navigated(col, href), stats: () => host.stats(), set: (cols: string[]) => host.set(cols), menuActions, loadLayout };
    setInterval(tick, 700);
    let scheduled = false;
    new MutationObserver(() => {
        if (scheduled) return;
        scheduled = true;
        setTimeout(() => {
            scheduled = false;
            tick();
        }, 200);
    }).observe(document, { subtree: true, childList: true });
})();
