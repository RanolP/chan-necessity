// Run: node src/split-view/tag-color.check.ts
// Catches a tag colour that leaves its text under 4.5:1: the dim navy light
// that held the old color-dodge chip at 1.5:1, every grey from black to
// white, and saturated hues at both ends of lightness.
import { TAG_CONTRAST, tagColors, type Rgb } from "./tag-color.ts";

const cases: Rgb[] = [[22, 28, 52], [255, 0, 0], [0, 0, 255], [255, 255, 0], [0, 200, 120], [120, 40, 160]];
for (let v = 0; v <= 255; v += 17) cases.push([v, v, v]);
let failed = 0;
for (const light of cases) {
    const t = tagColors(light);
    if (t.contrast < TAG_CONTRAST) failed++;
    console.log(`${light.join(",").padEnd(12)} text ${t.text.join(",").padEnd(12)} tint ${t.tint.join(",").padEnd(12)} a ${t.alpha.toFixed(2)} ${t.contrast.toFixed(2)}:1`);
}
console.assert(failed === 0, `${failed} lights under ${TAG_CONTRAST}:1`);
