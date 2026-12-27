import { isEnabled, setEnabled, SETTING_EVENT } from "./setting.ts";

// ---- 노래방 가사: 플레이어 설정 메뉴의 스위치 행 ------------------------
// The row sits right below 곡 자동 인식's, built the same way from the
// markup of the player's native switch rows, so it takes the player's
// styling and fullscreen rules. The player rebuilds its menu, so a mutation
// observer puts the row back. A live page's player lives in a split column
// frame, so the row goes wherever the player's settings menu is; the host
// shell has no player, and nothing is added there.
(() => {
    "use strict";

    const ROW = "cb-lyr-intro";
    const LABEL = "노래방 가사 (곡 자동 인식 필요, lrclib.net)";

    function make() {
        const row = document.createElement("div");
        row.setAttribute("role", "menuitemcheckbox");
        row.tabIndex = 0;
        row.className = `pzp-ui-setting-home-item ${ROW}`;
        row.setAttribute("label", LABEL);
        row.innerHTML =
            '<div class="pzp-ui-setting-home-item__top"><div class="pzp-ui-setting-home-item__left"><span class="pzp-ui-setting-home-item__label"></span></div>' +
            '<div class="pzp-ui-setting-home-item__right"><div role="switch" class="pzp-ui-toggle"><input type="checkbox" tabindex="-1" class="pzp-ui-toggle__checkbox"> <div class="pzp-ui-toggle__handle"></div></div></div></div>';
        row.querySelector(".pzp-ui-setting-home-item__label")!.textContent = LABEL;
        const flip = (event: Event) => {
            // The player reads clicks under its menu as its own commands.
            event.preventDefault();
            event.stopPropagation();
            setEnabled(!isEnabled());
        };
        row.addEventListener("click", flip);
        row.addEventListener("keydown", (event) => (event.key === "Enter" || event.key === " ") && flip(event));
        return row;
    }
    function sync(row: Element) {
        const on = isEnabled();
        row.setAttribute("aria-checked", String(on));
        row.querySelector<HTMLInputElement>(".pzp-ui-toggle__checkbox")!.checked = on;
    }
    const update = () => {
        const menu = document.querySelector(".pzp-pc > .pzp-pc__settings");
        if (!menu || menu.querySelector(`:scope > .${ROW}`)) return;
        const row = make();
        sync(row);
        const anchor = menu.querySelector(":scope > .cb-lc-intro") ?? menu.querySelector(":scope > .setting-radio-mode") ?? menu.querySelector(":scope > .pzp-setting-intro-filter");
        anchor ? anchor.after(row) : menu.append(row);
    };
    // Chat and the player mutate the page constantly; the menu is put back on
    // a coalesced tick rather than once per mutation.
    let scheduled = 0;
    const schedule = () => {
        if (scheduled) return;
        scheduled = window.setTimeout(() => {
            scheduled = 0;
            update();
        }, 250);
    };
    window.addEventListener(SETTING_EVENT, () => document.querySelectorAll(`.${ROW}`).forEach(sync));
    update();
    new MutationObserver(schedule).observe(document, { childList: true, subtree: true });
})();
