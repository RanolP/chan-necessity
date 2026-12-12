// Rebuilds fft-wasm.ts (the embedded WebAssembly FFT kernel) from the program below:
//   node src/live-caught/engine/fft-wasm.gen.mjs
// The kernel is fft.ts's radix-2 FFT with the same butterfly arithmetic (add, sub, mul only, no FMA), two
// butterflies at a time in f64x2 lanes, so it returns the same bits as the scalar loop.
//
//   fft(re, im, n, wr, ws, rev)   byte pointers into the imported memory, n >= 8 a power of two
//     1. bit-reversal permutation (rev: u32 table)
//     2. stages half=1 and half=2 fused (the half=1 twiddle is 1, its multiply is skipped)
//     3. pairs of stages (h, 2h) fused, for h = 4, 16, 64, ...; k runs over two lanes
//     4. one leftover stage when log2(n) is odd
//   wr / ws: per-stage twiddles, entry h + k for the stage with half = h (cos, and -sin or +sin).
import { writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const uleb = (v) => { const o = []; do { let b = v & 0x7f; v >>>= 7; if (v) b |= 0x80; o.push(b); } while (v); return o; };
const sleb = (v) => { const o = []; for (;;) { const b = v & 0x7f; v >>= 7; if ((v === 0 && !(b & 0x40)) || (v === -1 && b & 0x40)) { o.push(b); return o; } o.push(b | 0x80); } };
const vec = (items) => [...uleb(items.length), ...items.flat()];
const section = (id, body) => [id, ...uleb(body.length), ...body];
const str = (s) => vec([...s].map((c) => [c.charCodeAt(0)]));

// ---- locals ----
const names = [];
const params = ["re", "im", "n", "wr", "ws", "rev"];
const decl = (type, ...ns) => ns.forEach((n) => names.push([n, type]));
decl("i32", "i", "j", "s", "k", "h", "h2", "size", "o0", "o1", "o2", "o3", "w1", "w2", "w3");
decl("f64", "t0", "t1", "t2", "t3", "ar", "ai", "br", "bi", "cr", "ci", "dr", "di", "a1r", "a1i", "b1r", "b1i", "c1r", "c1i", "d1r", "d1i", "xr", "xi", "w1r", "w1i");
decl("v128", "p0r", "p0i", "p1r", "p1i", "p2r", "p2i", "p3r", "p3i", "xvr", "xvi", "v1r", "v1i", "v2r", "v2i", "v3r", "v3i", "e0", "e1", "e2", "e3");
const TYPES = { i32: 0x7f, f64: 0x7c, v128: 0x7b };
const idx = new Map(params.map((p, i) => [p, i]));
const groups = ["i32", "f64", "v128"];
let next = params.length;
for (const g of groups) for (const [n, t] of names) if (t === g) idx.set(n, next++);
const L = (n) => { if (!idx.has(n)) throw new Error("local " + n); return idx.get(n); };

// ---- expressions (each returns bytes leaving one value) ----
const get = (n) => [0x20, L(n)];
const set = (n, e) => [...e, 0x21, L(n)];
const c = (v) => [0x41, ...sleb(v)];
const bin = (op) => (a, b) => [...a, ...b, op];
const add = bin(0x6a), sub = bin(0x6b), mul = bin(0x6c), shl = bin(0x74), shru = bin(0x76);
const ltu = bin(0x49), gtu = bin(0x4b), leu = bin(0x4d);
const i32load = (addr) => [...addr, 0x28, 2, 0];
const f64load = (addr) => [...addr, 0x2b, 3, 0];
const f64store = (addr, v) => [...addr, ...v, 0x39, 3, 0];
const fadd = bin(0xa0), fsub = bin(0xa1), fmul = bin(0xa2);
const vload = (addr) => [...addr, 0xfd, 0x00, 3, 0];
const vstore = (addr, v) => [...addr, ...v, 0xfd, 0x0b, 3, 0];
const vadd = bin_v(0xf0), vsub = bin_v(0xf1), vmul = bin_v(0xf2);
function bin_v(op) { return (a, b) => [...a, ...b, 0xfd, op, 0x01]; }
const at = (base, byteOff) => add(get(base), byteOff); // address of base + byte offset expr
const el = (e) => shl(e, c(3)); // element index -> byte offset
const loop = (cond, body) => [0x02, 0x40, 0x03, 0x40, ...cond, 0x45, 0x0d, 1, ...body, 0x0c, 0, 0x0b, 0x0b];
const when = (cond, body) => [...cond, 0x04, 0x40, ...body, 0x0b];
const inc = (n, by) => set(n, add(get(n), by));

// scalar double copies used by the first fused stage and the bit reversal
const swapEl = (base) => [
    ...set("t0", f64load(at(base, el(get("i"))))), ...set("t1", f64load(at(base, el(get("j"))))),
    ...f64store(at(base, el(get("i"))), get("t1")), ...f64store(at(base, el(get("j"))), get("t0")),
];

const body = [];
// 1. bit reversal
body.push(...set("i", c(0)), ...loop(ltu(get("i"), get("n")), [
    ...set("j", i32load(add(get("rev"), shl(get("i"), c(2))))),
    ...when(gtu(get("j"), get("i")), [...swapEl("re"), ...swapEl("im")]),
    ...inc("i", c(1)),
]));
// 2. stages half=1 and half=2, scalar, 4 elements at a time
body.push(...set("w1r", f64load(add(get("wr"), c(24)))), ...set("w1i", f64load(add(get("ws"), c(24)))));
const ld = (arr, off) => f64load(at(arr, add(get("o0"), c(off))));
body.push(...set("s", c(0)), ...loop(ltu(get("s"), get("n")), [
    ...set("o0", el(get("s"))),
    ...set("ar", ld("re", 0)), ...set("ai", ld("im", 0)), ...set("br", ld("re", 8)), ...set("bi", ld("im", 8)),
    ...set("cr", ld("re", 16)), ...set("ci", ld("im", 16)), ...set("dr", ld("re", 24)), ...set("di", ld("im", 24)),
    ...set("a1r", fadd(get("ar"), get("br"))), ...set("a1i", fadd(get("ai"), get("bi"))),
    ...set("b1r", fsub(get("ar"), get("br"))), ...set("b1i", fsub(get("ai"), get("bi"))),
    ...set("c1r", fadd(get("cr"), get("dr"))), ...set("c1i", fadd(get("ci"), get("di"))),
    ...set("d1r", fsub(get("cr"), get("dr"))), ...set("d1i", fsub(get("ci"), get("di"))),
    ...set("xr", fsub(fmul(get("d1r"), get("w1r")), fmul(get("d1i"), get("w1i")))),
    ...set("xi", fadd(fmul(get("d1r"), get("w1i")), fmul(get("d1i"), get("w1r")))),
    ...f64store(at("re", get("o0")), fadd(get("a1r"), get("c1r"))), ...f64store(at("im", get("o0")), fadd(get("a1i"), get("c1i"))),
    ...f64store(at("re", add(get("o0"), c(16))), fsub(get("a1r"), get("c1r"))), ...f64store(at("im", add(get("o0"), c(16))), fsub(get("a1i"), get("c1i"))),
    ...f64store(at("re", add(get("o0"), c(8))), fadd(get("b1r"), get("xr"))), ...f64store(at("im", add(get("o0"), c(8))), fadd(get("b1i"), get("xi"))),
    ...f64store(at("re", add(get("o0"), c(24))), fsub(get("b1r"), get("xr"))), ...f64store(at("im", add(get("o0"), c(24))), fsub(get("b1i"), get("xi"))),
    ...inc("s", c(4)),
]));
// 3. fused stage pairs (h, 2h), two k per iteration
const V = (arr, o) => vload(at(arr, get(o)));
const stagePair = [];
{
    const a1 = (arr) => V(arr, "o1"), a0 = (arr) => V(arr, "o0"), a2 = (arr) => V(arr, "o2"), a3 = (arr) => V(arr, "o3");
    const tw = (tab, base) => vload(add(get(tab), shl(add(get(base), get("k")), c(3)))); // tab[base + k]
    stagePair.push(
        ...set("o0", add(el(get("s")), el(get("k")))),
        ...set("o1", add(get("o0"), el(get("h")))), ...set("o2", add(get("o1"), el(get("h")))), ...set("o3", add(get("o2"), el(get("h")))),
        // stage h: both pairs use w_h[k]
        ...set("e0", tw("wr", "h")), ...set("e1", tw("ws", "h")),
        ...set("v1r", a1("re")), ...set("v1i", a1("im")),
        ...set("xvr", vsub(vmul(get("v1r"), get("e0")), vmul(get("v1i"), get("e1")))),
        ...set("xvi", vadd(vmul(get("v1r"), get("e1")), vmul(get("v1i"), get("e0")))),
        ...set("v2r", a0("re")), ...set("v2i", a0("im")),
        ...set("p0r", vadd(get("v2r"), get("xvr"))), ...set("p0i", vadd(get("v2i"), get("xvi"))),
        ...set("p1r", vsub(get("v2r"), get("xvr"))), ...set("p1i", vsub(get("v2i"), get("xvi"))),
        ...set("v1r", a3("re")), ...set("v1i", a3("im")),
        ...set("xvr", vsub(vmul(get("v1r"), get("e0")), vmul(get("v1i"), get("e1")))),
        ...set("xvi", vadd(vmul(get("v1r"), get("e1")), vmul(get("v1i"), get("e0")))),
        ...set("v2r", a2("re")), ...set("v2i", a2("im")),
        ...set("p2r", vadd(get("v2r"), get("xvr"))), ...set("p2i", vadd(get("v2i"), get("xvi"))),
        ...set("p3r", vsub(get("v2r"), get("xvr"))), ...set("p3i", vsub(get("v2i"), get("xvi"))),
        // stage 2h: (a0,a2) with w_2h[k]; (a1,a3) with w_2h[k + h]
        ...set("e2", tw("wr", "h2")), ...set("e3", tw("ws", "h2")),
        ...set("xvr", vsub(vmul(get("p2r"), get("e2")), vmul(get("p2i"), get("e3")))),
        ...set("xvi", vadd(vmul(get("p2r"), get("e3")), vmul(get("p2i"), get("e2")))),
        ...vstore(at("re", get("o0")), vadd(get("p0r"), get("xvr"))), ...vstore(at("im", get("o0")), vadd(get("p0i"), get("xvi"))),
        ...vstore(at("re", get("o2")), vsub(get("p0r"), get("xvr"))), ...vstore(at("im", get("o2")), vsub(get("p0i"), get("xvi"))),
        ...set("e2", vload(add(get("wr"), add(shl(add(get("h2"), get("k")), c(3)), el(get("h")))))),
        ...set("e3", vload(add(get("ws"), add(shl(add(get("h2"), get("k")), c(3)), el(get("h")))))),
        ...set("xvr", vsub(vmul(get("p3r"), get("e2")), vmul(get("p3i"), get("e3")))),
        ...set("xvi", vadd(vmul(get("p3r"), get("e3")), vmul(get("p3i"), get("e2")))),
        ...vstore(at("re", get("o1")), vadd(get("p1r"), get("xvr"))), ...vstore(at("im", get("o1")), vadd(get("p1i"), get("xvi"))),
        ...vstore(at("re", get("o3")), vsub(get("p1r"), get("xvr"))), ...vstore(at("im", get("o3")), vsub(get("p1i"), get("xvi"))),
        ...inc("k", c(2)),
    );
}
body.push(
    ...set("h", c(4)),
    ...loop(leu(shl(get("h"), c(2)), get("n")), [
        ...set("h2", shl(get("h"), c(1))), ...set("size", shl(get("h"), c(2))),
        ...set("s", c(0)),
        ...loop(ltu(get("s"), get("n")), [...set("k", c(0)), ...loop(ltu(get("k"), get("h")), stagePair), ...inc("s", get("size"))]),
        ...set("h", shl(get("h"), c(2))),
    ]),
);
// 4. leftover single stage, half = h
{
    const tw = (tab) => vload(add(get(tab), shl(add(get("h"), get("k")), c(3))));
    body.push(...when(ltu(get("h"), get("n")), [
        ...set("size", shl(get("h"), c(1))),
        ...set("s", c(0)),
        ...loop(ltu(get("s"), get("n")), [
            ...set("k", c(0)),
            ...loop(ltu(get("k"), get("h")), [
                ...set("o0", add(el(get("s")), el(get("k")))), ...set("o1", add(get("o0"), el(get("h")))),
                ...set("e0", tw("wr")), ...set("e1", tw("ws")),
                ...set("v1r", vload(at("re", get("o1")))), ...set("v1i", vload(at("im", get("o1")))),
                ...set("xvr", vsub(vmul(get("v1r"), get("e0")), vmul(get("v1i"), get("e1")))),
                ...set("xvi", vadd(vmul(get("v1r"), get("e1")), vmul(get("v1i"), get("e0")))),
                ...set("v2r", vload(at("re", get("o0")))), ...set("v2i", vload(at("im", get("o0")))),
                ...vstore(at("re", get("o1")), vsub(get("v2r"), get("xvr"))), ...vstore(at("im", get("o1")), vsub(get("v2i"), get("xvi"))),
                ...vstore(at("re", get("o0")), vadd(get("v2r"), get("xvr"))), ...vstore(at("im", get("o0")), vadd(get("v2i"), get("xvi"))),
                ...inc("k", c(2)),
            ]),
            ...inc("s", get("size")),
        ]),
    ]));
}

const localDecl = groups.map((g) => [names.filter(([, t]) => t === g).length, TYPES[g]]).filter(([n]) => n > 0).map(([n, t]) => [...uleb(n), t]);
const code = [...vec(localDecl), ...body, 0x0b];
const bytes = [
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...section(1, vec([[0x60, ...vec(params.map(() => [0x7f])), 0x00]])),
    ...section(2, vec([[...str("env"), ...str("mem"), 0x02, 0x00, 0x01]])),
    ...section(3, vec([[0x00]])),
    ...section(7, vec([[...str("fft"), 0x00, 0x00]])),
    ...section(10, vec([[...uleb(code.length), ...code]])),
];
const b64 = Buffer.from(Uint8Array.from(bytes)).toString("base64");
const out = join(dirname(fileURLToPath(import.meta.url)), "fft-wasm.ts");
writeFileSync(out, `// Generated by fft-wasm.gen.mjs (node src/live-caught/engine/fft-wasm.gen.mjs); do not edit.\nexport const FFT_WASM_BASE64 =\n    "${b64}";\n`);
console.log("wrote", out, bytes.length, "bytes", WebAssembly.validate(Uint8Array.from(bytes)) ? "valid" : "INVALID");
