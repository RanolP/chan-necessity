import { cbSplit } from "../shared/split-context.ts";
import { getLogger } from "../shared/logtape.ts";
import { videoRect } from "../shared/video-rect.ts";
import { buildGeo, fillCum, type Geo, type GeoModel } from "./ambient-geo.ts";
import { sideColors } from "./tag-color.ts";

const logger = getLogger(["split-view", "ambient-light"]);

// ---- 앰비언트 라이트: 칸의 빈 여백을 영상 색으로 채우기 ------------------
// One canvas behind the whole split page carries every column's light.
// Each column's video (up to three, same-origin frames) is a light source
// whose box is its picture's on-screen rect. Inside its picture a source is
// at full opacity with the frame pixel under the point. Outside it, every
// pixel on the frame's border is an emitter that sends light forward from
// its edge, strongest along the edge's outward normal and fading as a
// Gaussian in the angle off it (width ambientParams.spread), and weaker
// with distance (ambientParams.k, normalised by the viewport's shorter
// side). Near a corner the normals fan out toward its diagonal as on a
// rounded rectangle (ambientParams.cornerRadius), so the light spreads
// round the corner too. Every source emits the same total. By default
// (ambientParams.model "distance") the opacity outside a picture is set by
// its distance to the picture alone, as at an edge's middle; the emitters
// then only weigh the colours. A point receives the sum of
// the light its emitters send it: the source's opacity there is
// proportional to that sum (ambientParams.norm), its colour the emitters'
// colours weighted by what each sends. So light thins smoothly away from a
// picture and off to an edge's side, and a corner mixes its row and column.
// Where lights meet, the nearest picture's wins and the two blend over
// ambientParams.blendPx around the line where they are equally near (see
// render); where none reaches the canvas stays transparent. The playground can
// saturate and brighten the mix (ambientParams.saturation, gain; 1 = off).
// A source that stops playing fades out over ambientParams.fadeMs.
// The canvas is drawn at a fraction of the viewport and stretched by CSS.
// While it is on, the columns and the frames' pages behind the player turn
// transparent to let it through, as does Chzzk's sidebar, and every other
// panel over the light (Chzzk's header, the split bar, the column headers,
// each frame's chat panel) keeps 30% of its own background. A row in the player settings
// menu turns it off for every column (saved, default on).
declare global {
    interface Window {
        ChzzkBestAmbient?: { stats(): { on: boolean; shown: boolean; fps: number; draws: number; ms: number } };
    }
}

// The light as it shows over a viewport rect: the eased canvas's cells under
// it, averaged with their alpha and composited over the page's ground, in
// sRGB 0..255. Null while there is no light. The split view colours each
// column's title tags from it (tag-color.ts).
export let lightAt: (rect: { left: number; top: number; right: number; bottom: number }) => [number, number, number] | null = () => null;

// The numbers the design leaves open, read on every draw so a change shows
// on the next beat. The playground exposes this object as window.ambient.
export const ambientParams = {
    // An emitter's light at distance r is times 1 / (1 + r / (k * svmin)): at r = k * svmin it is at half.
    k: 0.5,
    // Opacity per unit of received light; at 1 a point just outside an edge's middle is at α ≈ 1.
    norm: 1,
    // How long a source that stops playing takes to fade from full to none.
    fadeMs: 1500,
    // Canvas pixels per CSS pixel; CSS stretches the canvas over the viewport with smoothing.
    scale: 1 / 16,
    // The downscaled copy of each frame; its outermost rows and columns are the emitters.
    sampleWidth: 32,
    sampleHeight: 18,
    // σ, in degrees, of a border pixel's Gaussian falloff with the angle off its edge's outward normal.
    spread: 30,
    // Border pixels this far from a corner (times svmin, held to half the picture's shorter side) have
    // their normals turned toward the corner's diagonal, as on a rounded rectangle; 0 leaves them square.
    cornerRadius: 0.1,
    // "angle": opacity from the light the border emitters send a point. "distance": opacity from the
    // point's distance to the picture alone (rounded-rectangle isophotes); the colours mix the same way.
    model: "distance" as GeoModel,
    // The mixed colour's chroma around its luma, as CSS saturate(); 1 leaves it.
    saturation: 1,
    // The mixed colour times this, as CSS brightness() (clamped to 255); 1 leaves it.
    gain: 1,
    // Width, in CSS px, over which two pictures' light blends where it meets; 0 cuts it hard at the midline.
    blendPx: 48,
    // Floor on the lit page's relative luminance (light over the page's ground); null: the ground's own.
    minLum: null as number | null,
    // Ceiling on that luminance, 0..1, so no light reaches white.
    maxLum: 0.85,
    // How long, in ms, the shown light takes to move in a straight line from where it is to each new
    // draw; 0 snaps. One draw interval (1000 / 15) arrives just as the next draw lands, so the light
    // flows without trailing the picture by more than that one interval.
    smoothMs: 67,
};

const KEY_ON = "split.ambient";
const FPS = 15;
const FPS_REDUCED = 2;
const MAX_SOURCES = 3;
// How often a page with nothing to draw (hidden, paused, off) looks again.
const IDLE_MS = 1000;
const pageWindow = typeof unsafeWindow === "undefined" ? window : unsafeWindow;
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const readOn = () => {
    try {
        return GM_getValue<boolean>(KEY_ON, true) !== false;
    } catch (error) {
        logger.error`setting load failed ${error}`;
        return true;
    }
};
const playing = (video: HTMLVideoElement) => !video.paused && !video.ended && video.readyState >= 2;

// ---- the split page: every column's light on one canvas -----------------
(() => {
    "use strict";
    if (cbSplit.frame || window.top !== window) return;
    const STYLE = `
        .cb-ambient-layer { position: fixed; inset: 0; width: 100%; height: 100%; z-index: -1; pointer-events: none; }
        html.cb-ambient-on .cb-split-root, html.cb-ambient-on .cb-split-col { background: transparent; }
        html.cb-ambient-on .cb-split-head { background: color-mix(in srgb, var(--cbs-panel) 30%, transparent); }
        html.cb-ambient-on #sidebar > div { background-color: transparent !important; }
        /* The header as two powerline segments of raised frosted glass, |||) round the logo
           group and (||| round the right-hand buttons, with the light showing between them
           (the search box is the sunken glass). Chzzk's header is a fixed 60px tall with 20px
           side padding: caps of radius 30px, starting 20px past the last control. A z-index -1
           ::before paints below the header's content, in the header's stacking context (the
           logo group's in its own); neither is a backdrop root, so the blur takes the light. */
        html.cb-ambient-on #header { background-color: transparent !important; }
        html.cb-ambient-on #header > :first-child::before,
        html.cb-ambient-on #header > :last-child > :last-child::before {
            content: ""; position: absolute; z-index: -1; top: calc(50% - 30px); bottom: calc(50% - 30px);
            background-color: color-mix(in srgb, var(--sem-color-background-neutral-base) 45%, transparent);
            backdrop-filter: blur(16px) saturate(140%);
            box-shadow: inset 0 1px 0 rgb(255 255 255 / 0.28), inset 0 -1px 0 rgb(0 0 0 / 0.25), inset 0 0 0 1px rgb(255 255 255 / 0.16), 0 4px 16px rgb(0 0 0 / 0.35);
            pointer-events: none;
        }
        html.cb-ambient-on #header > :first-child::before { left: -20px; right: -50px; border-radius: 0 30px 30px 0; }
        html.cb-ambient-on #header > :last-child > :last-child { position: relative; }
        html.cb-ambient-on #header > :last-child > :last-child::before { left: -50px; right: -20px; border-radius: 30px 0 0 30px; }
        /* While the topic tabs (게임 … 엔터+) show, the left segment runs on through them, its
           cap 20px past 엔터+. The tabs sit in the header's middle group, not the logo group, so
           the segment moves to the header's own ::before and finds the tabs' right edge by
           anchor positioning; settings' "genre-explore" hide (data-cb-hide-genre-explore on
           <html>) brings back the logo group's segment above. */
        @supports (anchor-name: --a) {
            html.cb-ambient-on:not([data-cb-hide-genre-explore]) #header nav[aria-label="주제 탭"] { anchor-name: --cb-topic-tabs; }
            html.cb-ambient-on:not([data-cb-hide-genre-explore]) #header:has(nav[aria-label="주제 탭"])::before {
                content: ""; position: absolute; z-index: -1; top: calc(50% - 30px); bottom: calc(50% - 30px);
                left: 0; right: calc(anchor(--cb-topic-tabs right) - 50px); border-radius: 0 30px 30px 0;
                background-color: color-mix(in srgb, var(--sem-color-background-neutral-base) 45%, transparent);
                backdrop-filter: blur(16px) saturate(140%);
                box-shadow: inset 0 1px 0 rgb(255 255 255 / 0.28), inset 0 -1px 0 rgb(0 0 0 / 0.25), inset 0 0 0 1px rgb(255 255 255 / 0.16), 0 4px 16px rgb(0 0 0 / 0.35);
                pointer-events: none;
            }
            html.cb-ambient-on:not([data-cb-hide-genre-explore]) #header:has(nav[aria-label="주제 탭"]) > :first-child::before { content: none; }
        }
        /* The search box, frosted glass sunk into the header: its own background is
           transparent, so 30% black over the blurred header and light behind it
           darkens that by 30%. The wrapper's class is hashed; the form's role is not. */
        html.cb-ambient-on #header form[role="search"] > div {
            background-color: rgb(0 0 0 / 0.3);
            backdrop-filter: blur(12px);
            box-shadow: inset 0 2px 6px rgb(0 0 0 / 0.6), inset 0 -1px 0 rgb(255 255 255 / 0.06);
        }
        /* Its text one or two steps whiter on Chzzk's own ladders, to read on the darker glass.
           Typed text is already content-neutral-primary (#fff) and stays. The icon rule is kept
           weaker than Chzzk's focused-box rule, which turns the icon #fff while typing. */
        html.cb-ambient-on #search-input::placeholder { color: var(--sem-color-content-neutral-cool-base); }
        :where(html.cb-ambient-on) [id="search-input"] + button { color: var(--sem-color-content-neutral-warm-strong); }
    `;
    type Source = {
        // The picture's rect in viewport coordinates, kept from the last
        // measurement while the source fades after its column is gone.
        left: number;
        top: number;
        right: number;
        bottom: number;
        level: number;
        px: Uint8ClampedArray | null;
        pw: number;
        ph: number;
        // The frame's border pixels, the emitters, as RGB triplets: the top
        // row, bottom row, left column, right column, each in order of
        // increasing x or y.
        edges: Uint8ClampedArray;
        // Every canvas cell's share of this source's light, from geometry alone.
        geo: Geo | null;
        // The halving steps between the frame and the copy, largest first (see sample).
        mids: CanvasRenderingContext2D[];
        sample: CanvasRenderingContext2D;
        tainted: boolean;
    };
    let on = readOn();
    let draws = 0;
    let since = performance.now();
    let fps = 0;
    let drawMs = 0;
    let msSum = 0;
    let last = performance.now();
    let canvas: HTMLCanvasElement | null = null;
    let ctx: CanvasRenderingContext2D | null = null;
    let image: ImageData | null = null;
    // Draws land in target; from that moment shown moves linearly from
    // where it was (from) to target over smoothMs and paints view, so the
    // light flows between the draws instead of stepping. All three hold
    // premultiplied RGBA, so a cell fading in or out keeps its hue.
    let view: ImageData | null = null;
    let target: Float32Array | null = null;
    let shown: Float32Array | null = null;
    let from: Float32Array | null = null;
    let drawnAt = 0;
    let blank = true;
    const sources = new Map<HTMLIFrameElement, Source>();
    let lastBack = [20, 21, 23];
    lightAt = (rect) => {
        if (!canvas || !shown || blank) return null;
        const w = canvas.width;
        const h = canvas.height;
        const x0 = Math.max(0, Math.floor((rect.left / innerWidth) * w));
        const x1 = Math.min(w - 1, Math.floor((rect.right / innerWidth) * w));
        const y0 = Math.max(0, Math.floor((rect.top / innerHeight) * h));
        const y1 = Math.min(h - 1, Math.floor((rect.bottom / innerHeight) * h));
        if (x1 < x0 || y1 < y0) return null;
        const sum = [0, 0, 0, 0];
        for (let y = y0; y <= y1; y++)
            for (let x = x0; x <= x1; x++) for (let c = 0; c < 4; c++) sum[c]! += shown[(y * w + x) * 4 + c]!;
        const n = (x1 - x0 + 1) * (y1 - y0 + 1);
        // shown is premultiplied: rgb already carries alpha/255, so the ground fills what alpha leaves.
        const al = sum[3]! / n / 255;
        return [0, 1, 2].map((c) => sum[c]! / n + (1 - al) * lastBack[c]!) as [number, number, number];
    };
    // The eased light is painted when a column's picture shows a new frame
    // (the first playing column's video, the clock), so the light changes
    // in step with the picture: 30 paints a second for a 30 fps stream, not
    // the display's 143. Each paint makes every backdrop-filter over the
    // light blur again. With no playing column (every source fading out)
    // it falls back to display frames.
    let clock: HTMLVideoElement | null = null;
    let raf = 0;
    let vfc: { video: HTMLVideoElement; id: number } | null = null;
    // A stream that stalls while still "playing" sends no frames; past this the light moves on display frames.
    const STALL_MS = 100;
    let stall = 0;
    function unschedule() {
        cancelAnimationFrame(raf);
        if (vfc) vfc.video.cancelVideoFrameCallback(vfc.id);
        clearTimeout(stall);
        raf = stall = 0;
        vfc = null;
    }
    function schedule() {
        if (raf || vfc) return;
        // The callback's own timestamp is on the column frame's clock; ease reads the page's.
        const tick = () => {
            unschedule();
            ease(performance.now());
        };
        if (clock && playing(clock)) {
            vfc = { video: clock, id: clock.requestVideoFrameCallback(tick) };
            stall = setTimeout(() => {
                if (vfc) vfc.video.cancelVideoFrameCallback(vfc.id);
                vfc = null;
                raf = requestAnimationFrame(tick);
            }, STALL_MS);
        } else raf = requestAnimationFrame(tick);
    }
    function resetEase() {
        unschedule();
        target = shown = from = null;
    }
    // The sidebar's text sits on the light with no panel of its own. Each
    // text element turns black or white by the light under it, with a glow
    // of the other one round the glyphs instead of a box (tag-color.ts
    // sideColors), so the light shows right up to the letters. The glow
    // thickens as the bare text's contrast falls: SIDE_GLOW_MIN opacity at
    // SIDE_EASY contrast or more, full at SIDE_HARD or less. Elements on their own
    // opaque or image background (badges, avatars) keep Chzzk's colours.
    // The element list is rescanned at most every SIDE_SCAN_MS.
    const SIDE_SCAN_MS = 1000;
    const SIDE_GLOW_MIN = 0.6;
    const SIDE_EASY = 7;
    const SIDE_HARD = 4.5;
    let sideItems: HTMLElement[] = [];
    let sideScanned = -Infinity;
    function scanSide(now: number) {
        if (now - sideScanned < SIDE_SCAN_MS) return;
        sideScanned = now;
        const kept = new Set<HTMLElement>();
        for (const n of document.querySelectorAll<HTMLElement>("#sidebar *")) {
            if (![...n.childNodes].some((t) => t.nodeType === Node.TEXT_NODE && t.textContent?.trim())) continue;
            let own = false;
            for (let p: HTMLElement | null = n; p && p.id !== "sidebar"; p = p.parentElement) {
                const cs = getComputedStyle(p);
                const a = cs.backgroundColor.match(/[0-9.]+/g);
                if (cs.backgroundImage !== "none" || (a && Number(a[3] ?? 1) > 0.5)) {
                    own = true;
                    break;
                }
            }
            if (!own) kept.add(n);
        }
        for (const n of sideItems) if (!kept.has(n)) unpaintSide(n);
        sideItems = [...kept];
    }
    function unpaintSide(n: HTMLElement) {
        if (!n.dataset.cbSide) return;
        n.style.removeProperty("color");
        n.style.removeProperty("text-shadow");
        delete n.dataset.cbSide;
    }
    function clearSide() {
        for (const n of sideItems) unpaintSide(n);
        sideItems = [];
        sideScanned = -Infinity;
    }
    function paintSide(now: number) {
        scanSide(now);
        for (const n of sideItems) {
            const b = n.getBoundingClientRect();
            const light = b.width && b.height ? lightAt(b) : null;
            if (!light) {
                unpaintSide(n);
                continue;
            }
            const t = sideColors(light);
            const hard = Math.min(1, Math.max(0, (SIDE_EASY - t.contrast) / (SIDE_EASY - SIDE_HARD)));
            const a = (SIDE_GLOW_MIN + (1 - SIDE_GLOW_MIN) * hard).toFixed(2);
            const key = `${t.text}|${t.glow}|${a}`;
            if (n.dataset.cbSide === key) continue;
            n.dataset.cbSide = key;
            const g = `rgb(${t.glow.join(" ")} / ${a})`;
            n.style.setProperty("color", `rgb(${t.text.join(" ")})`, "important");
            n.style.setProperty("text-shadow", `0 0 1px ${g}, 0 0 4px ${g}, 0 0 10px ${g}`, "important");
        }
    }
    function ease(t: number) {
        if (!ctx || !view || !target || !shown || !from) return;
        const span = Math.max(0, ambientParams.smoothMs);
        const k = span > 0 ? Math.min(1, Math.max(0, t - drawnAt) / span) : 1;
        const d = view.data;
        const moving = k < 1;
        for (let i = 0; i < d.length; i += 4) {
            for (let c = 0; c < 4; c++) shown[i + c] = from[i + c]! + (target[i + c]! - from[i + c]!) * k;
            const a = shown[i + 3]!;
            d[i] = a > 0 ? (shown[i]! * 255) / a : 0;
            d[i + 1] = a > 0 ? (shown[i + 1]! * 255) / a : 0;
            d[i + 2] = a > 0 ? (shown[i + 2]! * 255) / a : 0;
            d[i + 3] = a;
        }
        ctx.putImageData(view, 0, 0);
        try {
            paintSide(t);
        } catch (error) {
            logger.error`sidebar paint failed ${error}`;
        }
        if (moving) schedule();
    }
    function drop() {
        canvas?.remove();
        canvas = ctx = image = view = null;
        resetEase();
        blank = true;
        clearSide();
        sources.clear();
        document.documentElement.classList.remove("cb-ambient-on");
    }
    function ensureStyle() {
        if (document.getElementById("cb-ambient-style") || !document.head) return;
        const style = document.createElement("style");
        style.id = "cb-ambient-style";
        style.textContent = STYLE;
        document.head.append(style);
    }
    function newSource(): Source {
        const sample = document.createElement("canvas").getContext("2d", { willReadFrequently: true })!;
        return { left: 0, top: 0, right: 0, bottom: 0, level: 0, px: null, pw: 0, ph: 0, edges: new Uint8ClampedArray(0), geo: null, mids: [], sample, tainted: false };
    }
    // Reads a downscaled copy of the frame for the colours. The frame shrinks
    // by halves on accelerated canvases until it is within 2x of the copy,
    // then lands in the readable copy, since a full-size frame drawn straight
    // into the readable canvas cost Chrome ~5 ms per column. Halving keeps
    // every pixel in the average: one big shrink point-samples (Firefox
    // ignores imageSmoothingQuality), and a 3px white bar in a 1920px frame
    // was missed at 18 of 20 positions and at the other two filled its cell
    // at half white, 8x its area's share. A cross-origin picture taints the
    // copy and cannot be read; that source then gives no light.
    function sample(s: Source, video: HTMLVideoElement) {
        const w = Math.max(1, Math.round(ambientParams.sampleWidth));
        const h = Math.max(1, Math.round(ambientParams.sampleHeight));
        const c = s.sample.canvas;
        if (c.width !== w || c.height !== h) Object.assign(c, { width: w, height: h });
        let from: CanvasImageSource = video;
        let fw = video.videoWidth || w;
        let fh = video.videoHeight || h;
        let step = 0;
        while (fw > 2 * w || fh > 2 * h) {
            fw = Math.max(w, Math.ceil(fw / 2));
            fh = Math.max(h, Math.ceil(fh / 2));
            const m = (s.mids[step] ??= document.createElement("canvas").getContext("2d")!);
            if (m.canvas.width !== fw || m.canvas.height !== fh) Object.assign(m.canvas, { width: fw, height: fh });
            m.drawImage(from, 0, 0, fw, fh);
            from = m.canvas;
            step++;
        }
        s.mids.length = step;
        s.sample.drawImage(from, 0, 0, w, h);
        let data: Uint8ClampedArray;
        try {
            data = s.sample.getImageData(0, 0, w, h).data;
        } catch (error) {
            if (!s.tainted) logger.error`frame pixels unreadable ${video.currentSrc} ${error}`;
            s.tainted = true;
            return false;
        }
        s.px = data;
        s.pw = w;
        s.ph = h;
        const index = [(i: number) => i, (i: number) => (h - 1) * w + i, (i: number) => i * w, (i: number) => i * w + w - 1];
        if (s.edges.length !== (2 * w + 2 * h) * 3) s.edges = new Uint8ClampedArray((2 * w + 2 * h) * 3);
        let e = 0;
        for (const [edge, at] of index.entries()) {
            const n = edge < 2 ? w : h;
            for (let i = 0; i < n; i++, e++) for (let c = 0; c < 3; c++) s.edges[e * 3 + c] = data[at(i) * 4 + c]!;
        }
        return true;
    }

    // Mixing: weighted blended order-independent transparency with unit
    // weights (McGuire & Bavoil, "Weighted Blended Order-Independent
    // Transparency", JCGT 2(2), 2013, https://jcgt.org/published/0002/02/09/):
    // colour = Σ αᵢcᵢ / Σ αᵢ, coverage = 1 − Π(1 − αᵢ), over a transparent base.
    // Outside every picture the light collides instead: it leaves every border at
    // once at one speed, so a point is lit mainly by the picture nearest to it
    // (distance d_min), and where the fronts meet they blend. Source i weighs
    // wᵢ = exp(−(dᵢ − d_min) / blendPx), normalised to Σ w = 1; the point gets
    // colour Σ wᵢαᵢcᵢ / Σ wᵢαᵢ and coverage min(1, Σ wᵢαᵢ).
    function render(list: Source[]) {
        const vw = innerWidth;
        const vh = innerHeight;
        const w = Math.max(1, Math.round(vw * ambientParams.scale));
        const h = Math.max(1, Math.round(vh * ambientParams.scale));
        if (canvas!.width !== w || canvas!.height !== h || !image) {
            Object.assign(canvas!, { width: w, height: h });
            image = ctx!.createImageData(w, h);
            view = ctx!.createImageData(w, h);
            resetEase();
        }
        const out = image.data;
        const cw = vw / w;
        const ch = vh / h;
        const reach = Math.max(1e-6, ambientParams.k * Math.min(vw, vh));
        const gain = Math.max(0, ambientParams.gain);
        const sat = Math.max(0, ambientParams.saturation);
        const sigma = Math.max(0.1, ambientParams.spread);
        const norm = Math.max(0, ambientParams.norm);
        fillCum(sigma);
        // Emitters past the angle where the density drops under 1% are skipped.
        const maxAngle = sigma * Math.sqrt(2 * Math.log(100));
        const reachTan = maxAngle >= 90 ? Infinity : Math.tan((maxAngle * Math.PI) / 180);
        const fan = Math.max(0, ambientParams.cornerRadius) * Math.min(vw, vh);
        const model: GeoModel = ambientParams.model === "distance" ? "distance" : "angle";
        const geoBase = `${w},${h},${vw},${vh},${reach},${sigma},${fan},${model}`;
        for (const s of list) {
            const key = `${geoBase},${s.left},${s.top},${s.right},${s.bottom},${s.pw},${s.ph}`;
            if (s.geo?.key !== key) s.geo = buildGeo(s, key, w, h, cw, ch, reach, reachTan, fan, model);
        }
        const blendPx = Math.max(0, ambientParams.blendPx);
        // The page's ground under the light: body's background (html is transparent), else Chzzk's base colour.
        const ground = getComputedStyle(document.body).backgroundColor;
        const gn = ground.match(/[\d.]+/g)?.map(Number) ?? [];
        const gu = ground.startsWith("color(") ? 255 : 1;
        const back = gn.length >= 3 && (gn[3] ?? 1) >= 1 ? [gn[0]! * gu, gn[1]! * gu, gn[2]! * gu] : [20, 21, 23];
        lastBack = back;
        const toLin = new Float64Array(256);
        for (let i = 0; i < 256; i++) toLin[i] = i <= 10.31475 ? i / 255 / 12.92 : ((i / 255 + 0.055) / 1.055) ** 2.4;
        // Relative luminance of light (r, g, b) at alpha al composited over the ground, in 8-bit sRGB as drawn.
        const lumOver = (r: number, g: number, b: number, al: number) =>
            0.2126 * toLin[Math.round(al * r + (1 - al) * back[0]!)]! +
            0.7152 * toLin[Math.round(al * g + (1 - al) * back[1]!)]! +
            0.0722 * toLin[Math.round(al * b + (1 - al) * back[2]!)]!;
        const minLum = ambientParams.minLum ?? lumOver(0, 0, 0, 0);
        const maxLum = ambientParams.maxLum;
        // Keeps the composite of cell o within [minLum, maxLum] with the cell's hue: along one path, u in
        // [0, 1] scales the colour from black up to its brightest channel at 255, u in [1, 2] then moves it
        // toward white, the composite's luminance rising all the way; bisection finds the u at the bound.
        const clampLum = (o: number) => {
            const al = out[o + 3]! / 255;
            const r0 = out[o]!;
            const g0 = out[o + 1]!;
            const b0 = out[o + 2]!;
            const y = lumOver(r0, g0, b0, al);
            if (al <= 0 || (y >= minLum && y <= maxLum)) return;
            const top = Math.max(r0, g0, b0);
            const k = top > 0 ? 255 / top : 0;
            const at = (u: number) => {
                const s = Math.min(u, 1) * k;
                const t = Math.max(0, u - 1);
                return [r0 * s + t * (255 - r0 * s), g0 * s + t * (255 - g0 * s), b0 * s + t * (255 - b0 * s)] as const;
            };
            let lo = y < minLum ? top / 255 : 0;
            let hi = y < minLum ? 2 : top / 255;
            const goal = y < minLum ? minLum : maxLum;
            for (let i = 0; i < 16; i++) {
                const mid = (lo + hi) / 2;
                const [r, g, b] = at(mid);
                if (lumOver(r, g, b, al) < goal) lo = mid;
                else hi = mid;
            }
            const [r, g, b] = at(y < minLum ? hi : lo);
            out[o] = r;
            out[o + 1] = g;
            out[o + 2] = b;
        };
        const dist = new Float64Array(list.length);
        const weight = new Float64Array(list.length);
        let o = 0;
        for (let c = 0; c < w * h; c++) {
            const px = ((c % w) + 0.5) * cw;
            const py = (Math.floor(c / w) + 0.5) * ch;
            let nearest = Infinity;
            for (let i = 0; i < list.length; i++) {
                const s = list[i]!;
                dist[i] = s.px && s.level > 0 ? Math.hypot(Math.max(s.left - px, 0, px - s.right), Math.max(s.top - py, 0, py - s.bottom)) : Infinity;
                if (dist[i]! < nearest) nearest = dist[i]!;
            }
            // Off every picture's rect: collide. On one, the plain mix above.
            const blended = nearest > 0 && nearest < Infinity;
            if (blended) {
                let sum = 0;
                for (let i = 0; i < list.length; i++) {
                    const gap = dist[i]! - nearest;
                    // blendPx 0: the nearest alone, ties sharing evenly.
                    weight[i] = blendPx > 0 ? Math.exp(-gap / blendPx) : gap <= 1e-9 ? 1 : 0;
                    sum += weight[i]!;
                }
                for (let i = 0; i < list.length; i++) weight[i] = weight[i]! / sum;
            }
            let sumA = 0;
            let r = 0;
            let g = 0;
            let b = 0;
            let clear = 1;
            for (let i = 0; i < list.length; i++) {
                const s = list[i]!;
                const geo = s.geo!;
                if (!s.px || s.level <= 0) continue;
                const wi = blended ? weight[i]! : 1;
                if (wi <= 0) continue;
                let a: number;
                const p = geo.pix[c]!;
                if (p >= 0) {
                    // Inside the picture: the pixel under the point, at full level.
                    a = s.level;
                    r += a * s.px[p]!;
                    g += a * s.px[p + 1]!;
                    b += a * s.px[p + 2]!;
                } else {
                    // Outside it: the light its border emitters send here, each emitter's
                    // power p = 1 / N (N = the source's emitter count), so every source
                    // emits the same total. Received I = Σ p·L; opacity = level·norm·I / I₀,
                    // I₀ = cumTotal / N being what a point at an edge's middle receives
                    // (every angle covered, f ≈ 1): with norm 1 that point is at α ≈ 1.
                    // The p's cancel into the calibration (geo.raw = ΣL / cumTotal).
                    const q = geo.raw[c]!;
                    if (q <= 0) continue;
                    a = Math.min(1, s.level * norm * q) * wi;
                    const edges = s.edges;
                    const emitter = geo.emitter;
                    const share = geo.share;
                    let er = 0;
                    let eg = 0;
                    let eb = 0;
                    for (let j = geo.start[c]!, end = geo.start[c + 1]!; j < end; j++) {
                        const e = emitter[j]! * 3;
                        const f = share[j]!;
                        er += f * edges[e]!;
                        eg += f * edges[e + 1]!;
                        eb += f * edges[e + 2]!;
                    }
                    r += a * er;
                    g += a * eg;
                    b += a * eb;
                }
                sumA += a;
                clear *= 1 - a;
            }
            if (blended) clear = 1 - Math.min(1, sumA);
            if (sumA > 0) {
                // CSS saturate(saturation) then brightness(gain) on the mixed colour.
                r /= sumA;
                g /= sumA;
                b /= sumA;
                const luma = 0.213 * r + 0.715 * g + 0.072 * b;
                out[o] = gain * Math.min(255, Math.max(0, luma + sat * (r - luma)));
                out[o + 1] = gain * Math.min(255, Math.max(0, luma + sat * (g - luma)));
                out[o + 2] = gain * Math.min(255, Math.max(0, luma + sat * (b - luma)));
                out[o + 3] = (1 - clear) * 255;
                clampLum(o);
            } else out[o] = out[o + 1] = out[o + 2] = out[o + 3] = 0;
            o += 4;
        }
        const fresh = !target;
        target ??= new Float32Array(out.length);
        for (let i = 0; i < out.length; i += 4) {
            const a = out[i + 3]! / 255;
            target[i] = out[i]! * a;
            target[i + 1] = out[i + 1]! * a;
            target[i + 2] = out[i + 2]! * a;
            target[i + 3] = out[i + 3]!;
        }
        // A new canvas starts at the draw itself; later draws are eased into.
        if (fresh) shown = target.slice();
        from ??= new Float32Array(out.length);
        from.set(shown!);
        drawnAt = performance.now();
        // Re-armed on every draw, so a clock that paused or left since the last one is replaced.
        unschedule();
        schedule();
    }

    // Boxes are measured on every draw, so a resize, a scrolled grid or a
    // column added, moved or dropped is followed within one beat.
    function frame() {
        let wait = IDLE_MS;
        const now = performance.now();
        const dt = now - last;
        last = now;
        try {
            const root = document.querySelector<HTMLElement>(".cb-split-root");
            const grid = root?.querySelector<HTMLElement>(".cb-split-grid");
            if (!on || !root || !grid) drop();
            else if (!document.hidden) {
                ensureStyle();
                document.documentElement.classList.add("cb-ambient-on");
                if (!canvas || canvas.parentElement !== document.body) {
                    if (!canvas) {
                        canvas = Object.assign(document.createElement("canvas"), { className: "cb-ambient-layer", width: 1, height: 1 });
                        canvas.setAttribute("aria-hidden", "true");
                        ctx = canvas.getContext("2d")!;
                        blank = true;
                    }
                    document.body.append(canvas);
                }
                const fade = dt / Math.max(1, ambientParams.fadeMs);
                const frames = [...grid.querySelectorAll<HTMLIFrameElement>(".cb-split-body > iframe")].slice(0, MAX_SOURCES);
                const lit = new Set<Source>();
                clock = null;
                for (const f of frames) {
                    const video = f.contentDocument?.querySelector<HTMLVideoElement>("#layout-body main video");
                    const v = video && videoRect(video);
                    if (!video || !v?.width || !v.height) continue;
                    let s = sources.get(f);
                    if (!s) sources.set(f, (s = newSource()));
                    const fb = f.getBoundingClientRect();
                    s.left = fb.left + v.left;
                    s.top = fb.top + v.top;
                    s.right = s.left + v.width;
                    s.bottom = s.top + v.height;
                    if (playing(video) && sample(s, video)) {
                        s.level = 1;
                        lit.add(s);
                        clock ??= video;
                    }
                }
                // Paused, ended, offline, not yet loaded or gone: fade out.
                for (const [f, s] of sources) {
                    if (lit.has(s)) continue;
                    s.level = Math.max(0, s.level - fade);
                    if (s.level === 0 && !frames.includes(f)) sources.delete(f);
                }
                const list = [...sources.values()].filter((s) => s.level > 0 && s.px);
                if (list.length) {
                    render(list);
                    blank = false;
                    msSum += performance.now() - now;
                    draws++;
                    wait = 1000 / (reduced.matches ? FPS_REDUCED : FPS);
                } else if (!blank) {
                    resetEase();
                    ctx!.clearRect(0, 0, canvas.width, canvas.height);
                    blank = true;
                    clearSide();
                }
            }
        } catch (error) {
            logger.error`split draw failed ${error}`;
        }
        const end = performance.now();
        if (end - since >= 2000) {
            fps = Math.round((draws * 10000) / (end - since)) / 10;
            drawMs = draws ? Math.round((msSum / draws) * 100) / 100 : 0;
            draws = 0;
            msSum = 0;
            since = end;
        }
        timer = setTimeout(frame, wait);
    }
    let timer = setTimeout(frame, IDLE_MS);
    const wake = () => {
        clearTimeout(timer);
        timer = setTimeout(frame, 0);
    };
    // A column's play event stays in its frame; the frames' toggle reaches
    // here through the saved setting.
    document.addEventListener("visibilitychange", wake);
    window.addEventListener("resize", wake);
    setInterval(() => {
        const saved = readOn();
        if (saved === on) return;
        on = saved;
        wake();
    }, 1000);
    pageWindow.ChzzkBestAmbient = { stats: () => ({ on, shown: !blank, fps, draws, ms: drawMs }) };
})();

// ---- inside a column frame ----------------------------------------------
(() => {
    "use strict";
    if (!cbSplit.frame) return;
    let on = readOn();

    // The page behind the player and the chat panel let the split page's
    // one light through; the frame draws none of its own. The player box
    // itself stays black for a picture that does not fill it.
    const STYLE = `
        html.cb-ambient-on, html.cb-ambient-on body, html.cb-ambient-on #layout-body, html.cb-ambient-on #layout-body > section,
        html.cb-ambient-on #layout-body > section > div, html.cb-ambient-on #layout-body > section > div > main,
        html.cb-ambient-on #layout-body main > :first-child { background: transparent !important; }
        html.cb-ambient-on #aside-chatting {
            background-color: color-mix(in srgb, var(--sem-color-background-neutral-base) 30%, transparent) !important;
        }
        /* The header, ranking and input rows paint the panel colour themselves. The pinned message keeps the
           60% layer, since the list scrolls under it. Dialogs that open over the list (채팅 규칙) keep their own. */
        html.cb-ambient-on #aside-chatting > :not([role="alertdialog"]), html.cb-ambient-on #aside-chatting > * > h2 { background-color: transparent !important; }
        html.cb-ambient-on #aside-chatting > * > [class*="_fixed_"] {
            background-color: color-mix(in srgb, var(--sem-color-background-neutral-base) 30%, transparent) !important;
        }
        /* The cards over the list as raised glass with the header segments' frost, rim and drop: the
           pinned notice (공지), the party donation (파티 후원 진행 중) and the list's own notices
           (파티 후원이 시작되었습니다). Each keeps its surface colour at 45%; the party card's
           header and body, painted in two steps of it, go clear onto the one glass, its divider a faint rim. */
        html.cb-ambient-on #aside-chatting [class*="_fixed_"] > [class*="_container_"] > [class*="_wrapper_"],
        html.cb-ambient-on #aside-chatting [class*="_fixed_"] > [class*="_container_"]:has(> button),
        html.cb-ambient-on #aside-chatting [class*="_item_"] > [class*="_container_"] > [class*="_inner_"] {
            background-color: color-mix(in srgb, var(--sem-color-surface-neutral-weaker) 45%, transparent) !important;
            backdrop-filter: blur(16px) saturate(140%);
            box-shadow: inset 0 1px 0 rgb(255 255 255 / 0.28), inset 0 -1px 0 rgb(0 0 0 / 0.25), inset 0 0 0 1px rgb(255 255 255 / 0.16), 0 4px 16px rgb(0 0 0 / 0.35) !important;
        }
        html.cb-ambient-on #aside-chatting [class*="_fixed_"] > [class*="_container_"]:has(> button) { overflow: hidden; }
        html.cb-ambient-on #aside-chatting [class*="_fixed_"] > [class*="_container_"]:has(> button) > :is(button, [class*="_wrapper_"]) {
            background-color: transparent !important; border-top-color: rgb(255 255 255 / 0.1) !important;
        }
        /* The chat input sunk into the panel like the header's search box: the box Chzzk paints
           (the row holding the textarea) drops its colour for the same 30% black glass. Its placeholder one step whiter on the cool ladder
           (cool-base -> cool-strong); typed text stays cool-stronger. */
        html.cb-ambient-on #aside-chatting div:has(> textarea) {
            background-color: rgb(0 0 0 / 0.3) !important;
            backdrop-filter: blur(12px);
            box-shadow: inset 0 2px 6px rgb(0 0 0 / 0.6), inset 0 -1px 0 rgb(255 255 255 / 0.06);
            /* The rim that makes the search box read as sunk is Chzzk's own 1px border on it
               (border-neutral-weak); the input gets the same, its padding 1px less so the box
               keeps its 42px. */
            border: 1px solid var(--sem-color-border-neutral-weak);
            padding: 5px;
        }
        /* Focused, it stays sunk and marks focus the way the search box does: Chzzk's 2px ring
           (its :before) gives way to the rim turning border-brand-weak. */
        html.cb-ambient-on #aside-chatting div:has(> textarea)::before { content: none; }
        html.cb-ambient-on #aside-chatting div:has(> textarea:focus) { border-color: var(--sem-color-border-brand-weak); }
        html.cb-ambient-on #aside-chatting div:has(> textarea) > textarea::placeholder { color: var(--sem-color-content-neutral-cool-strong); }
        /* The channel row's buttons (팔로우, 구독, 구독 선물, 더보기) as stained glass: each keeps its own
           hue at 45%, with the header segments' frost and rim. Chzzk fills each variant from one of these
           surface colours; the row reads them and the buttons get them back mixed with transparent, so
           every variant and its disabled state follow without naming Chzzk's hashed classes. Hover and
           pressed are Chzzk's own background-image overlay, drawn on top of the tint unchanged.
           팔로우 (brand-strongest) and 구독 (neutral-strongest) carry near-black text, so their fill is 55%:
           the least, in 5% steps, that keeps 4.5:1 over any backdrop at the light's floor, the page's
           ground (any hue, through the glass's saturate), and its 0.85 ceiling. */
        html.cb-ambient-on #layout-body main > [class*="_details_"] {
            --cb-glass-brand-strongest: var(--sem-color-surface-brand-strongest);
            --cb-glass-neutral-strongest: var(--sem-color-surface-neutral-strongest);
            --cb-glass-neutral-strong: var(--sem-color-surface-neutral-strong);
            --cb-glass-neutral-base: var(--sem-color-surface-neutral-base);
            --cb-glass-violet-base: var(--sem-color-surface-accent-violet-base);
        }
        html.cb-ambient-on #layout-body main > [class*="_details_"] button {
            --sem-color-surface-brand-strongest: color-mix(in srgb, var(--cb-glass-brand-strongest) 55%, transparent);
            --sem-color-surface-neutral-strongest: color-mix(in srgb, var(--cb-glass-neutral-strongest) 55%, transparent);
            --sem-color-surface-neutral-strong: color-mix(in srgb, var(--cb-glass-neutral-strong) 45%, transparent);
            --sem-color-surface-neutral-base: color-mix(in srgb, var(--cb-glass-neutral-base) 45%, transparent);
            --sem-color-surface-accent-violet-base: color-mix(in srgb, var(--cb-glass-violet-base) 45%, transparent);
            backdrop-filter: blur(16px) saturate(140%);
            box-shadow: inset 0 1px 0 rgb(255 255 255 / 0.28), inset 0 -1px 0 rgb(0 0 0 / 0.25), inset 0 0 0 1px rgb(255 255 255 / 0.16), 0 4px 16px rgb(0 0 0 / 0.35);
        }
        .cb-ambient-item { cursor: pointer; }
        .pzp-pc:not(.pzp-pc--setting-home) .pzp-settings > .cb-ambient-item { display: none; }
    `;
    function ensureStyle() {
        if (document.getElementById("cb-ambient-style") || !document.head) return;
        const style = document.createElement("style");
        style.id = "cb-ambient-style";
        style.textContent = STYLE;
        document.head.append(style);
    }

    const apply = () => document.documentElement.classList.toggle("cb-ambient-on", on);

    function setOn(value: boolean) {
        on = value;
        GM_setValue(KEY_ON, on);
        syncItem();
        apply();
    }
    function syncItem() {
        const item = document.querySelector<HTMLElement>(".pzp-pc .cb-ambient-item");
        if (!item) return;
        item.setAttribute("aria-checked", String(on));
        const box = item.querySelector<HTMLInputElement>(".pzp-ui-toggle__checkbox")!;
        if (box.checked !== on) box.checked = on;
    }

    // Sits under the player's own 선명한 화면 (Vivid screen) row, the other
    // picture setting, or at the end of the menu without it.
    function ensureItem() {
        const menu = document.querySelector<HTMLElement>(".pzp-pc .pzp-settings");
        if (!menu) return;
        let item = menu.querySelector<HTMLElement>(":scope > .cb-ambient-item");
        if (!item) {
            item = document.createElement("div");
            item.className = "pzp-ui-setting-home-item cb-ambient-item";
            item.setAttribute("role", "menuitemcheckbox");
            item.tabIndex = 0;
            item.innerHTML =
                '<div class="pzp-ui-setting-home-item__top"><div class="pzp-ui-setting-home-item__left"><span class="pzp-ui-setting-home-item__label">앰비언트 라이트</span></div>' +
                '<div class="pzp-ui-setting-home-item__right"><div role="switch" class="pzp-ui-toggle"><input type="checkbox" tabindex="-1" class="pzp-ui-toggle__checkbox"> <div class="pzp-ui-toggle__handle"></div></div></div></div>';
            // The player reads clicks in its menu as navigation and keys as
            // seek/volume shortcuts.
            for (const type of ["pointerdown", "mousedown", "mouseup", "dblclick"]) item.addEventListener(type, (event) => event.stopPropagation());
            item.addEventListener("click", (event) => {
                event.stopPropagation();
                event.preventDefault();
                setOn(!on);
            });
            item.addEventListener("keydown", (event) => {
                event.stopPropagation();
                if (event.key !== "Enter" && event.key !== " ") return;
                event.preventDefault();
                setOn(!on);
            });
        }
        const anchor = menu.querySelector(".pzp-setting-intro-filter");
        if (anchor ? anchor.nextElementSibling !== item : item.parentElement !== menu) anchor ? anchor.after(item) : menu.append(item);
        syncItem();
    }

    function tick() {
        try {
            ensureStyle();
            // Another column may have flipped the saved setting.
            const saved = readOn();
            if (saved !== on) on = saved;
            apply();
            ensureItem();
        } catch (error) {
            logger.error`tick failed ${location.href} ${error}`;
        }
    }
    // The top page draws this frame's light; the frame has no loop of its own.
    pageWindow.ChzzkBestAmbient = { stats: () => ({ on, shown: on && !!document.querySelector("#aside-chatting"), fps: 0, draws: 0, ms: 0 }) };
    setInterval(tick, 1000);
    let scheduled = false;
    new MutationObserver(() => {
        if (scheduled) return;
        scheduled = true;
        setTimeout(() => {
            scheduled = false;
            tick();
        }, 300);
    }).observe(document, { subtree: true, childList: true });
})();
