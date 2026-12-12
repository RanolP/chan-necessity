// The on/off switch of song detection. Default off: it downloads ~18 MB of
// assets and runs CPU inference, so the viewer opts in from the player's
// settings menu (menu.ts), which flips this and tells the feature through SETTING_EVENT.
export const KEY_ENABLED = "live-caught.enabled";
export const SETTING_EVENT = "cb-live-caught-setting";

export const isEnabled = (): boolean => GM_getValue<boolean>(KEY_ENABLED, false) === true;

export function setEnabled(on: boolean) {
    GM_setValue(KEY_ENABLED, on);
    window.dispatchEvent(new CustomEvent(SETTING_EVENT, { detail: { on } }));
}
