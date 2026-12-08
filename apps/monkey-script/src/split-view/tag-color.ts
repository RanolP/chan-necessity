// ---- 태그 색: 빛 위에 읽히는 글자와 반투명 바탕 ------------------------
// A split column's title tags sit on the ambient light. From the light's
// average under a tag (sRGB 0..255) this picks the tag's text colour and a
// translucent background tint so the text reads against what actually shows
// behind it, while the tag stays mostly light.
//
// Text: the light's own hue in OKLCH (Björn Ottosson, "A perceptual color
// space for image processing", https://bottosson.github.io/posts/oklab/),
// pushed to the far end of lightness from the light (bright on dim light,
// dark on bright light) with a little more chroma, capped so it stays a tint.
// Background: the same hue at the near end of lightness, laid over the light
// at the lowest alpha whose composite gives the text WCAG contrast
// TAG_CONTRAST (https://www.w3.org/TR/WCAG21/#dfn-contrast-ratio), never
// under TAG_MIN_ALPHA so the tag keeps a visible box. The tag is drawn as
// glass (index.ts paintTags): a white sheen of up to TAG_SHEEN over its top
// half, so the contrast must hold both with and without it.

export type Rgb = readonly [number, number, number];
export interface TagColors {
    text: Rgb;
    tint: Rgb;
    alpha: number;
    contrast: number;
}

export const TAG_CONTRAST = 4.5;
export const TAG_MIN_ALPHA = 0.12;
export const TAG_SHEEN = 0.1;
// Light under this OKLab lightness gets bright text; at or over it, dark text.
const SPLIT_L = 0.62;

const lin = (v: number) => {
    const c = v / 255;
    return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
};
const gam = (v: number) => 255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055);

function toOklch([r, g, b]: Rgb): [number, number, number] {
    const [lr, lg, lb] = [lin(r), lin(g), lin(b)];
    const l = Math.cbrt(0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb);
    const m = Math.cbrt(0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb);
    const s = Math.cbrt(0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb);
    const L = 0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s;
    const a = 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s;
    const bb = 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s;
    return [L, Math.hypot(a, bb), Math.atan2(bb, a)];
}

// Linear sRGB of an OKLCH colour, possibly out of gamut.
function oklchLin(L: number, C: number, h: number): [number, number, number] {
    const a = C * Math.cos(h);
    const b = C * Math.sin(h);
    const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
    const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
    const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
    return [
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s,
    ];
}

// The colour at lightness L and hue h, its chroma lowered until it fits sRGB.
function fromOklch(L: number, C: number, h: number): Rgb {
    const fits = (c: number) => oklchLin(L, c, h).every((v) => v >= -1e-4 && v <= 1 + 1e-4);
    let lo = 0;
    let hi = C;
    if (!fits(hi)) for (let i = 0; i < 20; i++) fits((lo + hi) / 2) ? (lo = (lo + hi) / 2) : (hi = (lo + hi) / 2);
    else lo = hi;
    const [r, g, b] = oklchLin(L, lo, h).map((v) => Math.round(gam(Math.min(1, Math.max(0, v)))));
    return [r!, g!, b!];
}

const luminance = ([r, g, b]: Rgb) => 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
export function contrast(x: Rgb, y: Rgb) {
    const [a, b] = [luminance(x), luminance(y)];
    return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
}
// What the page paints for tint at alpha over light: a blend in sRGB.
const over = (light: Rgb, tint: Rgb, alpha: number): Rgb => [
    light[0] + (tint[0] - light[0]) * alpha,
    light[1] + (tint[1] - light[1]) * alpha,
    light[2] + (tint[2] - light[2]) * alpha,
];

// The lower of the text's contrast against the tag bare and under the full sheen.
const worst = (light: Rgb, tint: Rgb, al: number, text: Rgb) => {
    const base = over(light, tint, al);
    return Math.min(contrast(text, base), contrast(text, over(base, [255, 255, 255], TAG_SHEEN)));
};

// The lowest alpha in [TAG_MIN_ALPHA, 1] whose composite reaches TAG_CONTRAST with text, or 1.
function leastAlpha(light: Rgb, tint: Rgb, text: Rgb) {
    const ok = (al: number) => worst(light, tint, al, text) >= TAG_CONTRAST;
    if (ok(TAG_MIN_ALPHA) || !ok(1)) return ok(TAG_MIN_ALPHA) ? TAG_MIN_ALPHA : 1;
    let lo = TAG_MIN_ALPHA;
    let hi = 1;
    for (let i = 0; i < 16; i++) ok((lo + hi) / 2) ? (hi = (lo + hi) / 2) : (lo = (lo + hi) / 2);
    return hi;
}

export function tagColors(light: Rgb): TagColors {
    const [L, C, h] = toOklch(light);
    const bright = L < SPLIT_L;
    const chroma = Math.min(C * 1.25, bright ? 0.09 : 0.12);
    const tint = fromOklch(bright ? 0.2 : 0.96, Math.min(C, 0.05), h);
    // A first pass at the softened end; if even a solid tint cannot carry it, the text goes to the extreme.
    for (const tl of bright ? [Math.min(0.97, Math.max(0.9, L + 0.3)), 1] : [Math.max(0.18, Math.min(0.28, L - 0.45)), 0]) {
        const text = fromOklch(tl, tl === 0 || tl === 1 ? 0 : chroma, h);
        const alpha = leastAlpha(light, tint, text);
        const c = worst(light, tint, alpha, text);
        if (c >= TAG_CONTRAST || tl === 0 || tl === 1) return { text, tint, alpha, contrast: c };
    }
    throw new Error("unreachable");
}

// ---- sidebar text on the light (ambient-light.ts paintSide) ----
// Pure black or pure white, whichever contrasts more with the light, and
// the other one as the glow that lifts the text off the light without a
// box. A glow in the light's hue (the tag tint's formula) looked the same
// on green and pink stand-in light, so the glow stays neutral.
export interface SideColors {
    text: Rgb;
    glow: Rgb;
    contrast: number;
}
const BLACK: Rgb = [0, 0, 0];
const WHITE: Rgb = [255, 255, 255];
export function sideColors(light: Rgb): SideColors {
    const dark = contrast(BLACK, light) >= contrast(WHITE, light);
    const text = dark ? BLACK : WHITE;
    return { text, glow: dark ? WHITE : BLACK, contrast: contrast(text, light) };
}
