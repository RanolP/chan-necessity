// The karaoke lyrics overlay's on/off switch. On by default: it shows only
// while song detection (itself opt-in) recognises a song, and costs one
// lookup per song on lrclib.net.
export const KEY_ENABLED = "lyrics.enabled";
export const SETTING_EVENT = "cb-lyrics-setting";

export const isEnabled = (): boolean => GM_getValue<boolean>(KEY_ENABLED, true) === true;

export function setEnabled(on: boolean) {
    GM_setValue(KEY_ENABLED, on);
    window.dispatchEvent(new CustomEvent(SETTING_EVENT, { detail: { on } }));
}
