// Catches: the ambient light spreading in a cross, with the regions off a
// picture's corners left dark. With every border pixel aimed along its own
// edge's normal, a point 40 px out along a corner's diagonal got 8% of the
// light a point 40 px out from an edge's middle got; the corner fan
// (ambientParams.cornerRadius) brings it to about half.
// Run: node scripts/ambient-geo.check.mjs
import assert from "node:assert/strict";
import { buildGeo, fillCum } from "../src/split-view/ambient-geo.ts";

// A 3-column split's picture (440x247.5) on a 1600x900 view, one canvas cell per 4 px.
const cell = 4;
const w = 1600 / cell;
const h = 900 / cell;
const reach = 2 * 900; // ambientParams.k = 2
const sigma = 30; // ambientParams.spread
const maxAngle = sigma * Math.sqrt(2 * Math.log(100));
const reachTan = maxAngle >= 90 ? Infinity : Math.tan((maxAngle * Math.PI) / 180);
const s = { left: 500, top: 300, right: 940, bottom: 547.5, pw: 32, ph: 18 };
fillCum(sigma);
const alphaAt = (geo, x, y) => geo.raw[Math.floor(y / cell) * w + Math.floor(x / cell)];

const d = 40;
const square = buildGeo(s, "", w, h, cell, cell, reach, reachTan, 0);
const fanned = buildGeo(s, "", w, h, cell, cell, reach, reachTan, 0.1 * 900);
const edge = (geo) => alphaAt(geo, (s.left + s.right) / 2, s.top - d);
const diagonal = (geo) => alphaAt(geo, s.left - d / Math.SQRT2, s.top - d / Math.SQRT2);

// The fan must not take light from the point in front of an edge's middle: with norm 1 it stays at α ≈ 1.
assert.ok(edge(fanned) > 0.95, `edge middle α ${edge(fanned)}`);
assert.ok(Math.abs(edge(fanned) - edge(square)) < 0.02, `edge middle moved ${edge(square)} -> ${edge(fanned)}`);
// Square corners: the diagonal is dark (the bug this guards against, kept as the baseline).
assert.ok(diagonal(square) / edge(square) < 0.15, `square diagonal ${diagonal(square) / edge(square)}`);
// Fanned corners: the diagonal gets at least 40% of the edge middle at the same distance.
assert.ok(diagonal(fanned) / edge(fanned) >= 0.4, `fanned diagonal ${diagonal(fanned) / edge(fanned)}`);
// And no hot spot at a corner: nothing outside the picture gets brighter than with square corners.
const peak = (geo) => geo.raw.reduce((m, v, c) => (geo.pix[c] < 0 ? Math.max(m, v) : m), 0);
assert.ok(peak(fanned) <= peak(square) + 0.01, `peak α ${peak(square)} -> ${peak(fanned)} outside the picture`);
// The distance model (ambientParams.model = "distance") must have no cross at all: a corner's diagonal
// is as bright as an edge's middle at the same distance, here 80 px.
const byDistance = buildGeo(s, "", w, h, cell, cell, reach, reachTan, 0.1 * 900, "distance");
const far = 80;
const ratio80 = alphaAt(byDistance, s.left - far / Math.SQRT2, s.top - far / Math.SQRT2) / alphaAt(byDistance, (s.left + s.right) / 2, s.top - far);
assert.ok(ratio80 >= 0.95, `distance model diagonal/edge at ${far} px ${ratio80}`);
console.log(`ambient-geo: distance model diagonal/edge at ${far} px ${ratio80.toFixed(2)}`);
console.log(`ambient-geo: ok (diagonal/edge at ${d} px: square ${(diagonal(square) / edge(square)).toFixed(2)}, fanned ${(diagonal(fanned) / edge(fanned)).toFixed(2)})`);
