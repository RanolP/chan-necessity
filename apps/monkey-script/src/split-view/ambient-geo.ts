// The geometry half of the ambient light (see ambient-light.ts): how much
// light each of a source's border emitters sends each canvas cell, from the
// picture's rect alone. Kept apart from the DOM so scripts/ambient-geo.check.mjs can
// run it under plain node.

// An emitter's light by the angle φ off its edge's normal at which the
// point sees it: density w(φ) = exp(-½(φ/σ)²)·cos φ, integrated over the
// angle the emitter's pixel covers from the point. The cumulative
// integral is a table over u = tanφ / (1 + |tanφ|), which runs -1..1 over
// -90..90°, so the hot loop needs no atan or exp. Integrating over the
// covered angle, rather than taking w at the pixel's centre, keeps a
// point close to an edge from flickering between "under a pixel" and
// "between two": the pixels along a whole edge cover every angle once.
// The cos φ takes the density to 0 at 90°, so a side's emitters fade in
// past the picture's corner instead of switching on at its line.
const CUM_STEPS = 2048;
const cum = new Float64Array(CUM_STEPS + 1);
const cumRad = new Float64Array(CUM_STEPS + 1);
let cumFor = NaN;
// ∫ w dφ over -90..90°: what a point at an edge's middle receives, the reference for norm.
let cumTotal = 1;
export function fillCum(sigma: number) {
    if (sigma === cumFor) return;
    cumFor = sigma;
    let prevRad = -Math.PI / 2;
    let prevW = 0;
    for (let k = 0; k <= CUM_STEPS; k++) {
        const u = (2 * k) / CUM_STEPS - 1;
        const rad = Math.atan2(u, 1 - Math.abs(u));
        const wt = Math.exp(-0.5 * ((rad * 180) / Math.PI / sigma) ** 2) * Math.cos(rad);
        cum[k] = k ? cum[k - 1]! + 0.5 * (wt + prevW) * (rad - prevRad) : 0;
        prevRad = rad;
        prevW = wt;
    }
    cumTotal = cum[CUM_STEPS]! || 1;
    // The same integral as a table over the angle itself, for the corner
    // emitters whose normals are turned off their edge's (see glow).
    prevW = 0;
    for (let k = 0; k <= CUM_STEPS; k++) {
        const rad = (k / CUM_STEPS - 0.5) * Math.PI;
        const wt = Math.exp(-0.5 * ((rad * 180) / Math.PI / sigma) ** 2) * Math.cos(rad);
        cumRad[k] = k ? cumRad[k - 1]! + (0.5 * (wt + prevW) * Math.PI) / CUM_STEPS : 0;
        prevW = wt;
    }
}
function cumAt(t: number) {
    const at = (t / (1 + Math.abs(t)) + 1) * (CUM_STEPS / 2);
    const k = Math.min(CUM_STEPS - 1, at | 0);
    return cum[k]! + (at - k) * (cum[k + 1]! - cum[k]!);
}
// ∫ w over -90°..φ, φ in radians; 0 below -90° and cumTotal above 90°.
function cumAtRad(rad: number) {
    const at = Math.min(CUM_STEPS, Math.max(0, (rad / Math.PI + 0.5) * CUM_STEPS));
    const k = Math.min(CUM_STEPS - 1, at | 0);
    return cumRad[k]! + (at - k) * (cumRad[k + 1]! - cumRad[k]!);
}
// Writes the light each of one edge's `n` emitters sends a point `dist`
// in front of the edge, whose projection on it is `at` (both in emitter
// units; pixel i covers i - ½..i + ½), into lit[base + i]: the pixel's
// covered-angle integral times f(r) = reach / (reach + r), r its distance
// to the point in CSS pixels (`unit` per emitter).
//
// Corners: an emitter whose centre is d < `fan` CSS pixels from either end
// of its edge has its normal turned toward that corner's diagonal by
// θ = 45°·(1 - d / fan), as if the border were a rounded rectangle of
// corner radius `fan`, so the light fans out around the corner instead of
// leaving the diagonal to two edges' Gaussian tails. A point that sees the
// pixel over ψa..ψb (ψ = atan((i - at) / dist), the angle off the edge's
// normal toward increasing i) receives ∫ w over the angle off the turned
// normal, -ψb - θ..-ψa - θ, with θ < 0 at the low end (toward decreasing
// i) and > 0 at the high end. Only `fan`'s emitters pay for an atan.
function glow(lit: Float64Array, base: number, n: number, at: number, dist: number, reachTan: number, unit: number, reach: number, fan: number) {
    const turned = Math.min(n >> 1, Math.max(0, Math.ceil(fan / unit - 0.5)));
    const lo = Math.max(turned, Math.ceil(at - dist * reachTan));
    const hi = Math.min(n - 1 - turned, Math.floor(at + dist * reachTan));
    let prev = cumAt((lo - 0.5 - at) / dist);
    for (let i = lo; i <= hi; i++) {
        const next = cumAt((i + 0.5 - at) / dist);
        const off = i - at;
        lit[base + i] = ((next - prev) * reach) / (reach + Math.sqrt(off * off + dist * dist) * unit);
        prev = next;
    }
    // A point closer than two emitters to the edge sees one pixel's span
    // under a wide angle, over which θ steps by 45° / (fan / unit) between
    // pixels; that step showed as a sawtooth along the border, so the span is
    // cut into `parts` slices, each with θ at its own centre.
    const parts = Math.min(8, Math.max(1, Math.ceil(2 / dist)));
    for (let j = 0; j < 2 * turned; j++) {
        const i = j < turned ? j : n - 2 * turned + j;
        const sign = j < turned ? -1 : 1;
        let got = 0;
        let a = Math.atan((i - 0.5 - at) / dist);
        for (let k = 1; k <= parts; k++) {
            const x = i - 0.5 + k / parts;
            const b = Math.atan((x - at) / dist);
            const mid = x - 0.5 / parts;
            const d = (j < turned ? mid + 0.5 : n - 0.5 - mid) * unit;
            const theta = ((sign * Math.PI) / 4) * Math.max(0, 1 - d / fan);
            got += cumAtRad(-a - theta) - cumAtRad(-b - theta);
            a = b;
        }
        const off = i - at;
        lit[base + i] = (got * reach) / (reach + Math.sqrt(off * off + dist * dist) * unit);
    }
}

// How much light each emitter sends each canvas cell depends only on the
// geometry (canvas size, picture rect, sample size, k, spread, corner
// radius), not on the frame, so it is worked out once per geometry and
// each draw only weighs the emitters' current colours. Per cell: `pix`,
// the byte offset of the frame pixel under a cell inside the picture (else
// -1); `raw`, the received light over I₀ (see render); and the emitters it
// hears from, emitter[start[c]..start[c + 1]), with each one's share of
// that light.
export type Geo = { key: string; pix: Int32Array; raw: Float32Array; start: Uint32Array; emitter: Uint16Array; share: Float32Array };
// The picture's rect in viewport coordinates and the sample's size, whose border pixels are the emitters.
export type GeoSource = { left: number; top: number; right: number; bottom: number; pw: number; ph: number };
// A cell drops its faintest emitters while together they carry at most
// this share of its light, and the rest are rescaled to sum to 1, so a
// colour channel moves by at most 0.4% of 255, about 1.
const SKIP_SHARE = 0.004;
// `fan` is the corner radius in CSS pixels, held to half the picture's shorter side so two corners' fans never overlap.
// `model` "angle" takes a cell's opacity from the light its emitters send it, as above. "distance" takes it
// from the cell's Euclidean distance to the picture alone: what the angle model with square corners gives a
// point that far out from the middle of the picture's top edge, so an edge's middle looks the same and every
// isophote is a rounded rectangle whose radius is its distance. The colour mix is the angle model's either way.
export type GeoModel = "angle" | "distance";
export function buildGeo(
    s: GeoSource,
    key: string,
    w: number,
    h: number,
    cw: number,
    ch: number,
    reach: number,
    reachTan: number,
    fan: number,
    model: GeoModel = "angle",
): Geo {
    const { pw, ph } = s;
    const n = 2 * pw + 2 * ph;
    const cells = w * h;
    const pix = new Int32Array(cells).fill(-1);
    const raw = new Float32Array(cells);
    const start = new Uint32Array(cells + 1);
    const emitter = new Uint16Array(cells * n);
    const share = new Float32Array(cells * n);
    const lit = new Float64Array(n);
    const order = new Float64Array(n);
    const sw = s.right - s.left;
    const sh = s.bottom - s.top;
    const ux = sw / pw;
    const uy = sh / ph;
    const r = Math.max(0, Math.min(fan, sw / 2, sh / 2));
    const probe = new Float64Array(pw);
    const edgeMiddle = (d: number) => {
        probe.fill(0);
        glow(probe, 0, pw, (pw - 1) / 2, Math.max(d, 1e-6) / ux, reachTan, ux, reach, 0);
        let sum = 0;
        for (let i = 0; i < pw; i++) sum += probe[i]!;
        return sum / cumTotal;
    };
    let used = 0;
    for (let y = 0, c = 0; y < h; y++) {
        const py = (y + 0.5) * ch;
        for (let x = 0; x < w; x++, c++) {
            start[c] = used;
            const px = (x + 0.5) * cw;
            if (px >= s.left && px <= s.right && py >= s.top && py <= s.bottom) {
                const u = Math.min(pw - 1, Math.floor(((px - s.left) / sw) * pw));
                const v = Math.min(ph - 1, Math.floor(((py - s.top) / sh) * ph));
                pix[c] = (v * pw + u) * 4;
                continue;
            }
            lit.fill(0);
            const atX = ((px - s.left) / sw) * pw - 0.5;
            const atY = ((py - s.top) / sh) * ph - 0.5;
            if (py < s.top) glow(lit, 0, pw, atX, (s.top - py) / ux, reachTan, ux, reach, r);
            if (py > s.bottom) glow(lit, pw, pw, atX, (py - s.bottom) / ux, reachTan, ux, reach, r);
            if (px < s.left) glow(lit, 2 * pw, ph, atY, (s.left - px) / uy, reachTan, uy, reach, r);
            if (px > s.right) glow(lit, 2 * pw + ph, ph, atY, (px - s.right) / uy, reachTan, uy, reach, r);
            let got = 0;
            for (let e = 0; e < n; e++) got += lit[e]!;
            if (got <= 0) continue;
            raw[c] = model === "distance" ? edgeMiddle(Math.hypot(Math.max(s.left - px, 0, px - s.right), Math.max(s.top - py, 0, py - s.bottom))) : got / cumTotal;
            let m = 0;
            for (let e = 0; e < n; e++) if (lit[e]! > 0) order[m++] = lit[e]!;
            const sorted = order.subarray(0, m).sort();
            let skipped = 0;
            let floor = 0;
            for (const v of sorted) {
                floor = v;
                if (skipped + v / got > SKIP_SHARE) break;
                skipped += v / got;
            }
            let kept = 0;
            for (let e = 0; e < n; e++) if (lit[e]! >= floor) kept += lit[e]!;
            for (let e = 0; e < n; e++) {
                if (lit[e]! < floor || lit[e]! <= 0) continue;
                emitter[used] = e;
                share[used++] = lit[e]! / kept;
            }
        }
    }
    start[cells] = used;
    return { key, pix, raw, start, emitter: emitter.slice(0, used), share: share.slice(0, used) };
}
