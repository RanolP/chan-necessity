import { cbSplit } from "../shared/split-context.ts";
import { getLogger } from "../shared/logtape.ts";
import { isEnabled as songDetectionOn, setEnabled as setSongDetection } from "../live-caught/setting.ts";

const logger = getLogger(["settings"]);

// ---- 설정: 치지직 로고의 × 배지와 chan-necessity 설정 드롭다운 -------------
// A bare × glyph sits on the logo's top-right corner in Chzzk's header:
// brand green, Pretendard 700 at 2.5x the TFT badge's 10px/12px text, its
// ink centred on the logo image's right edge, its ink top level with the
// image's top.
// It lives in a box beside the logo link inside its <h1>, so a click never
// follows the link. Clicking toggles a non-modal dropdown under the glyph,
// drawn like the popover layer of Chzzk's header toolbar; the page stays
// usable, and Esc or a pointerdown anywhere outside closes it.
//
// The dropdown lists options, each a row with a switch drawn like Chzzk's
// design-system switch (._switch_1afos_3, h20 size). The first ones hide a
// section of Chzzk's sidebar (#sidebar, on every page that has one; split
// columns hide the whole sidebar already). Each switch sets a
// data-cb-hide-<key> attribute on <html>, read from GM storage at
// document-start, and one stylesheet hides a section while its attribute is
// there, so a hidden section never flashes and stays hidden across Chzzk's
// in-app navigation. Only 인기 카테고리 carries an aria-label; the other
// sections are found by their heading text and tagged data-cb-section.
(() => {
    "use strict";
    if (cbSplit.frame || window.top !== window) return;

    const ROOT = "cb-settings";
    const LOGO = '#header h1 > a[href="/"]';
    const KEY_HIDE = "settings.hide";
    // key: [row label, the section's aria-label, or its heading text when it has none]
    const HIDE = {
        "popular-categories": ["인기 카테고리 숨기기", { aria: "인기 카테고리" }],
        "upcoming-schedule": ["다가오는 방송 일정 숨기기", { heading: "다가오는 방송 일정" }],
        "partner-streamers": ["파트너 스트리머 숨기기", { heading: "파트너 스트리머" }],
        "service-shortcuts": ["서비스 바로가기 숨기기", { heading: "서비스 바로가기" }],
        "cheesefarm-ad": ["치즈팜 광고 숨기기", { css: '#sidebar li:has(> a[href="/cheezefarm"])' }],
        // The N-CONNECT banner in the sidebar's top menu, linking out to Nexon.
        "nconnect-ad": ["N-CONNECT 광고 숨기기", { css: '#sidebar li:has(> div > a[href^="https://ncon.nexon.com"])' }],
        // The header's topic tabs (게임, e스포츠, 스포츠, 엔터+).
        "genre-explore": ["내비게이션 바 장르 탐색 숨기기", { css: '#header nav[aria-label="주제 탭"]' }],
    } as const satisfies Record<string, readonly [string, { aria: string } | { heading: string } | { css: string }]>;
    type HideKey = keyof typeof HIDE;
    const hideKeys = Object.keys(HIDE) as HideKey[];
    const stored = GM_getValue<Partial<Record<HideKey, boolean>>>(KEY_HIDE, {});
    const hide: Record<HideKey, boolean> = Object.fromEntries(hideKeys.map((k) => [k, stored?.[k] === true])) as Record<HideKey, boolean>;
    const applyHide = () => {
        for (const key of hideKeys) document.documentElement.toggleAttribute(`data-cb-hide-${key}`, hide[key]);
    };
    applyHide();
    const sectionRule = (key: HideKey) => {
        const anchor = HIDE[key][1];
        if ("aria" in anchor) return `#sidebar nav[aria-label="${anchor.aria}"]`;
        if ("css" in anchor) return anchor.css;
        return `#sidebar nav[data-cb-section="${key}"]`;
    };

    // 팔로잉 채널 더보기 항상 펴기: Chzzk's sidebar fetches a section's whole
    // list up front and 더보기 only renders more of it (인기 카테고리 on the
    // live page fetches size=6, shows 3, and its 더보기 shows 6 with no new
    // request; the snapshot's followings/live response holds all 16 channels
    // while 5 show), so the option clicks Chzzk's own 더보기 until it is gone,
    // again after every re-render. A button is clicked again only once the
    // list grew since its last click, so a 더보기 that does nothing is not
    // clicked in a loop. Turning the option off clicks the button back only
    // when it reads 접기 (인기 카테고리's expanded button reads 전체보기 with
    // aria-label 접기 and a click left it expanded); otherwise the list stays
    // open until Chzzk re-renders it, e.g. on a full reload.
    const KEY_EXPAND = "settings.expand";
    const EXPAND = { "following-more": "팔로잉 채널 더보기 항상 펴기" } as const;
    type ExpandKey = keyof typeof EXPAND;
    const expandKeys = Object.keys(EXPAND) as ExpandKey[];
    const expandStored = GM_getValue<Partial<Record<ExpandKey, boolean>>>(KEY_EXPAND, {});
    const expand: Record<ExpandKey, boolean> = Object.fromEntries(expandKeys.map((k) => [k, expandStored?.[k] === true])) as Record<ExpandKey, boolean>;
    const FOLLOW = '#sidebar nav[aria-label="팔로우"]';
    const clickedAt = new WeakMap<HTMLElement, number>();
    const expandFollowing = () => {
        if (!expand["following-more"]) return;
        const nav = document.querySelector(FOLLOW);
        const more = nav?.querySelector<HTMLButtonElement>('button[aria-label="더보기"][aria-expanded="false"]');
        if (!nav || !more) return;
        const count = nav.querySelectorAll("li").length;
        if (clickedAt.get(more) === count) return;
        clickedAt.set(more, count);
        more.click();
        logger.debug("following 더보기 clicked at {count} channels", { count });
    };
    const collapseFollowing = () => {
        const less = document.querySelector<HTMLButtonElement>(`${FOLLOW} button[aria-expanded="true"][aria-label="접기"]`);
        if (less?.textContent?.trim() === "접기") less.click();
    };
    // Tags the sidebar sections that only their heading text identifies.
    const tagSections = () => {
        for (const nav of document.querySelectorAll<HTMLElement>("#sidebar nav:not([data-cb-section])")) {
            const heading = nav.querySelector(":scope > div > strong")?.textContent?.trim();
            if (!heading) continue;
            const key = hideKeys.find((k) => {
                const anchor = HIDE[k][1];
                return "heading" in anchor && heading.startsWith(anchor.heading);
            });
            nav.dataset.cbSection = key ?? "";
        }
    };

    const style = document.createElement("style");
    style.textContent = `
        #header h1:has(> .${ROOT}) { position: relative; }
        /* Nudge here: left from the logo <h1>'s right edge (the image ends
           2px inside it), top from the image's top (50% - 13.5px). The × ink
           starts 11.5px below its 30px line box's top and is 12px wide from
           2px right of the box's left, so -11.5px puts the ink's top level
           with the image's and -10px centres the ink on the image's right
           edge: the × straddles the image's top-right corner. */
        .${ROOT} { position: absolute; left: calc(100% - 10px); top: calc(50% - 13.5px - 11.5px); }
        .${ROOT}-badge {
            all: unset; display: block; cursor: pointer; white-space: nowrap; border-radius: 4px;
            color: var(--sem-color-content-brand-strong, #00ffa3);
            font-family: var(--sem-typography-label-pretendard-10-700-font-family, Pretendard, -apple-system, sans-serif);
            font-weight: var(--sem-typography-label-pretendard-10-700-font-weight, 700);
            font-size: calc(var(--sem-typography-label-pretendard-10-700-font-size, 10px) * 2.5);
            line-height: calc(var(--sem-typography-label-pretendard-10-700-line-height, 12px) * 2.5);
        }
        .${ROOT}-badge:focus-visible { outline: 2px solid var(--sem-color-content-brand-strong, #00ffa3); outline-offset: 1px; }
        /* Chzzk's header toolbar popover (._layer_mzph5_159). */
        .${ROOT}-panel {
            position: absolute; top: calc(100% + 8px); left: 0; z-index: 100; box-sizing: border-box;
            width: 320px; max-height: calc(100vh - 87px); overflow: auto; padding: 16px;
            background-color: var(--sem-color-surface-neutral-weaker, #1c1d1f); border-radius: 12px;
            box-shadow: 0 6px 6px 0 var(--sem-color-shadow-strong, #0000004d), 0 6px 18px 6px var(--sem-color-shadow-base, #0003);
            color: var(--sem-color-content-neutral-cool-stronger, #fbfbfe); text-align: left; cursor: auto;
        }
        .${ROOT}-panel h3 { margin: 0 0 8px; font-size: 15px; line-height: 19px; font-weight: 700; }
        /* Row: Chzzk's sidebar menu row (._menu_qz74s_1) at 14px. */
        .${ROOT}-row {
            all: unset; box-sizing: border-box; display: flex; align-items: center; justify-content: space-between; gap: 12px;
            width: 100%; min-height: 38px; padding: 7px 8px; border-radius: 8px; cursor: pointer;
            color: var(--sem-color-content-neutral-cool-stronger, #dfe2ea); font-size: 14px; line-height: 19px;
        }
        .${ROOT}-row:hover { background: var(--sem-color-surface-interaction-lighten-hovered, #ffffff0d); }
        .${ROOT}-row:focus-visible { outline: 2px solid var(--sem-color-content-brand-strong, #00ffa3); outline-offset: -2px; }
        /* Switch: Chzzk's ._switch_1afos_3 at its h20 size. */
        .${ROOT}-switch { flex: none; position: relative; width: 38px; height: 20px; }
        .${ROOT}-track {
            position: absolute; left: 0; top: 3px; width: 38px; height: 14px; border-radius: var(--sem-radius-circular, 9999px);
            background: var(--sem-color-surface-neutral-strong, #4d4d4d); transition: background .2s;
        }
        .${ROOT}-handle {
            position: absolute; top: 0; left: 0; box-sizing: border-box; width: 20px; height: 20px; border-radius: var(--sem-radius-circular, 9999px);
            background: var(--sem-color-surface-neutral-white-static, #fff);
            box-shadow: var(--sem-elevation-style-1, 0 1px 3px 1px #0003, 0 1px 1px 0 #0000004d);
            border: var(--sem-stroke-width-10-only-light, 0px) solid var(--sem-color-border-neutral-weak, #2e3033); transition: left .2s;
        }
        .${ROOT}-row[aria-checked="true"] .${ROOT}-track { background: var(--sem-color-surface-brand-strong, #49c28f); }
        .${ROOT}-row[aria-checked="true"] .${ROOT}-handle { left: 18px; }
        ${hideKeys.map((key) => `html[data-cb-hide-${key}] ${sectionRule(key)}`).join(",\n        ")} { display: none !important; }
    `;
    if (document.head) document.head.append(style);
    else
        // At document-start <head> may not exist yet, and a style parked on
        // <html> is dropped once Chzzk's page loads (as in split-view).
        new MutationObserver((_, observer) => {
            if (!document.head) return;
            observer.disconnect();
            document.head.append(style);
        }).observe(document, { childList: true, subtree: true });

    function make() {
        const root = document.createElement("div");
        root.className = ROOT;
        const badge = document.createElement("button");
        badge.type = "button";
        badge.className = `${ROOT}-badge`;
        badge.textContent = "×";
        badge.setAttribute("aria-label", "chan-necessity 설정");
        badge.setAttribute("aria-expanded", "false");
        badge.setAttribute("aria-controls", `${ROOT}-panel`);
        const panel = document.createElement("div");
        panel.className = `${ROOT}-panel`;
        panel.id = `${ROOT}-panel`;
        panel.hidden = true;
        panel.setAttribute("role", "dialog");
        panel.setAttribute("aria-label", "chan-necessity 설정");
        const title = document.createElement("h3");
        title.textContent = "chan-necessity 설정";
        panel.append(title);
        // A switch row; toggle flips the option and returns its new state.
        const addRow = (text: string, on: boolean, toggle: () => boolean) => {
            const row = document.createElement("button");
            row.type = "button";
            row.className = `${ROOT}-row`;
            row.setAttribute("role", "switch");
            row.setAttribute("aria-checked", String(on));
            const label = document.createElement("span");
            label.textContent = text;
            const sw = document.createElement("span");
            sw.className = `${ROOT}-switch`;
            sw.setAttribute("aria-hidden", "true");
            sw.innerHTML = `<span class="${ROOT}-track"></span><span class="${ROOT}-handle"></span>`;
            row.append(label, sw);
            row.addEventListener("click", () => row.setAttribute("aria-checked", String(toggle())));
            panel.append(row);
        };
        const hideRow = (key: HideKey) =>
            addRow(HIDE[key][0], hide[key], () => {
                hide[key] = !hide[key];
                applyHide();
                GM_setValue(KEY_HIDE, hide);
                logger.info("hide {key} {on}", { key, on: hide[key] });
                return hide[key];
            });
        for (const key of hideKeys) if (key !== "cheesefarm-ad" && key !== "nconnect-ad" && key !== "genre-explore") hideRow(key);
        for (const key of expandKeys)
            addRow(EXPAND[key], expand[key], () => {
                expand[key] = !expand[key];
                GM_setValue(KEY_EXPAND, expand);
                if (expand[key]) expandFollowing();
                else collapseFollowing();
                logger.info("expand {key} {on}", { key, on: expand[key] });
                return expand[key];
            });
        // 곡 자동 인식 (실험): off by default; downloads ~18 MB and runs CPU inference.
        addRow("곡 자동 인식 (실험, 약 18MB 다운로드)", songDetectionOn(), () => {
            setSongDetection(!songDetectionOn());
            logger.info("song detection {on}", { on: songDetectionOn() });
            return songDetectionOn();
        });
        hideRow("cheesefarm-ad");
        hideRow("nconnect-ad");
        hideRow("genre-explore");
        root.append(badge, panel);

        const onKey = (event: KeyboardEvent) => {
            if (event.key === "Escape") setOpen(false);
        };
        const onPointer = (event: PointerEvent) => {
            if (!root.contains(event.target as Node)) setOpen(false);
        };
        const onFrame = () => setOpen(false);
        // A pointerdown inside a split column's iframe never reaches this
        // document, so while open the panel also listens in every
        // same-origin frame's document (cross-origin ones throw and are
        // skipped).
        let frameDocs: Document[] = [];
        const setOpen = (open: boolean) => {
            panel.hidden = !open;
            badge.setAttribute("aria-expanded", String(open));
            for (const doc of frameDocs) doc.removeEventListener("pointerdown", onFrame, true);
            frameDocs = [];
            document.removeEventListener("keydown", onKey, true);
            document.removeEventListener("pointerdown", onPointer, true);
            if (!open) return;
            document.addEventListener("keydown", onKey, true);
            document.addEventListener("pointerdown", onPointer, true);
            for (const frame of document.querySelectorAll("iframe")) {
                try {
                    const doc = frame.contentDocument;
                    if (!doc) continue;
                    doc.addEventListener("pointerdown", onFrame, true);
                    frameDocs.push(doc);
                } catch {
                    // cross-origin frame
                }
            }
        };
        badge.addEventListener("click", (event) => {
            event.preventDefault();
            event.stopPropagation();
            setOpen(panel.hidden === true);
        });
        return root;
    }

    // Chzzk renders (and may re-render) its header and sidebar after the
    // script starts. Mutation callbacks run before the next paint, so a
    // section is tagged (and hidden) before it first shows.
    const update = () => {
        tagSections();
        expandFollowing();
        const logo = document.querySelector(LOGO)?.parentElement;
        if (!logo || logo.querySelector(`:scope > .${ROOT}`)) return;
        logo.append(make());
        logger.debug("badge placed");
    };
    update();
    new MutationObserver(update).observe(document, { childList: true, subtree: true });
})();
