// Reads the numpy `.npz` the live-caught DB ships as: zip (stored or deflate,
// zip64 sizes) of `.npy` arrays, one of them a pickled object array of strings.

export interface NpyArray {
    dtype: string;
    shape: number[];
    data: Int8Array | Uint8Array | Int32Array | Float32Array | Float64Array | string[];
}

const EOCD = 0x06054b50;
const EOCD64 = 0x06064b50;
const EOCD64_LOCATOR = 0x07064b50;
const CENTRAL = 0x02014b50;

interface ZipEntry {
    name: string;
    method: number;
    csize: number;
    usize: number;
    offset: number;
}

function readEntries(buf: Uint8Array): ZipEntry[] {
    const v = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    let e = buf.length - 22;
    while (e >= 0 && v.getUint32(e, true) !== EOCD) e--;
    if (e < 0) throw new Error("npz: end of central directory not found");
    let count = v.getUint16(e + 10, true);
    let cdOffset = v.getUint32(e + 16, true);
    if (count === 0xffff || cdOffset === 0xffffffff) {
        if (v.getUint32(e - 20, true) !== EOCD64_LOCATOR) throw new Error("npz: zip64 locator missing");
        const z = Number(v.getBigUint64(e - 20 + 8, true));
        if (v.getUint32(z, true) !== EOCD64) throw new Error("npz: zip64 end record missing");
        count = Number(v.getBigUint64(z + 32, true));
        cdOffset = Number(v.getBigUint64(z + 48, true));
    }
    const out: ZipEntry[] = [];
    let p = cdOffset;
    for (let i = 0; i < count; i++) {
        if (v.getUint32(p, true) !== CENTRAL) throw new Error("npz: bad central directory");
        const method = v.getUint16(p + 10, true);
        let csize = v.getUint32(p + 20, true);
        let usize = v.getUint32(p + 24, true);
        const nameLen = v.getUint16(p + 28, true);
        const extraLen = v.getUint16(p + 30, true);
        const commentLen = v.getUint16(p + 32, true);
        let offset = v.getUint32(p + 42, true);
        const name = new TextDecoder().decode(buf.subarray(p + 46, p + 46 + nameLen));
        let x = p + 46 + nameLen;
        const xEnd = x + extraLen;
        while (x + 4 <= xEnd) {
            const id = v.getUint16(x, true);
            const size = v.getUint16(x + 2, true);
            if (id === 1) {
                let q = x + 4;
                if (usize === 0xffffffff) (usize = Number(v.getBigUint64(q, true))), (q += 8);
                if (csize === 0xffffffff) (csize = Number(v.getBigUint64(q, true))), (q += 8);
                if (offset === 0xffffffff) offset = Number(v.getBigUint64(q, true));
            }
            x += 4 + size;
        }
        out.push({ name, method, csize, usize, offset });
        p = xEnd + commentLen;
    }
    return out;
}

async function inflateRaw(src: Uint8Array): Promise<Uint8Array> {
    const stream = new Blob([src as BlobPart]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
    return new Uint8Array(await new Response(stream).arrayBuffer());
}

/** Minimal pickle reader: returns the longest list of strings the stream builds. */
function unpickleStrings(b: Uint8Array): string[] {
    const v = new DataView(b.buffer, b.byteOffset, b.byteLength);
    const dec = new TextDecoder();
    const stack: unknown[] = [];
    const marks: number[] = [];
    const memo: unknown[] = [];
    const lists: unknown[][] = [];
    let p = 0;
    const pop = () => stack.pop();
    while (p < b.length) {
        const op = b[p++]!;
        switch (op) {
            case 0x80: p += 1; break; // PROTO
            case 0x95: p += 8; break; // FRAME
            case 0x8c: { const n = b[p++]!; stack.push(dec.decode(b.subarray(p, p + n))); p += n; break; }
            case 0x58: { const n = v.getUint32(p, true); p += 4; stack.push(dec.decode(b.subarray(p, p + n))); p += n; break; }
            case 0x43: { const n = b[p++]!; stack.push(b.subarray(p, p + n)); p += n; break; }
            case 0x42: { const n = v.getUint32(p, true); p += 4; stack.push(b.subarray(p, p + n)); p += n; break; }
            case 0x94: memo.push(stack[stack.length - 1]); break; // MEMOIZE
            case 0x71: memo[b[p++]!] = stack[stack.length - 1]; break; // BINPUT
            case 0x72: memo[v.getUint32(p, true)] = stack[stack.length - 1]; p += 4; break; // LONG_BINPUT
            case 0x68: stack.push(memo[b[p++]!]); break; // BINGET
            case 0x6a: stack.push(memo[v.getUint32(p, true)]); p += 4; break; // LONG_BINGET
            case 0x5d: { const l: unknown[] = []; lists.push(l); stack.push(l); break; } // EMPTY_LIST
            case 0x29: stack.push([]); break; // EMPTY_TUPLE
            case 0x7d: stack.push({}); break; // EMPTY_DICT
            case 0x28: marks.push(stack.length); break; // MARK
            case 0x74: { const m = marks.pop()!; stack.splice(m); stack.push([]); break; } // TUPLE
            case 0x85: stack.splice(stack.length - 1, 1, []); break;
            case 0x86: stack.splice(stack.length - 2, 2, []); break;
            case 0x87: stack.splice(stack.length - 3, 3, []); break;
            case 0x61: { const x = pop(); (stack[stack.length - 1] as unknown[]).push(x); break; } // APPEND
            case 0x65: { // APPENDS
                const m = marks.pop()!;
                const items = stack.splice(m);
                (stack[stack.length - 1] as unknown[]).push(...items);
                break;
            }
            case 0x93: stack.splice(stack.length - 2, 2, null); break; // STACK_GLOBAL
            case 0x63: { while (b[p++] !== 0x0a); while (b[p++] !== 0x0a); stack.push(null); break; } // GLOBAL
            case 0x52: stack.splice(stack.length - 2, 2, null); break; // REDUCE
            case 0x62: pop(); break; // BUILD
            case 0x81: stack.splice(stack.length - 2, 2, null); break; // NEWOBJ
            case 0x4b: stack.push(b[p++]); break;
            case 0x4d: stack.push(v.getUint16(p, true)); p += 2; break;
            case 0x4a: stack.push(v.getInt32(p, true)); p += 4; break;
            case 0x8a: { const n = b[p++]!; p += n; stack.push(0); break; } // LONG1
            case 0x88: stack.push(true); break;
            case 0x89: stack.push(false); break;
            case 0x4e: stack.push(null); break;
            case 0x2e: { // STOP
                let best: unknown[] = [];
                for (const l of lists) if (l.length > best.length) best = l;
                return best as string[];
            }
            default: throw new Error(`npz: unsupported pickle opcode 0x${op.toString(16)}`);
        }
    }
    throw new Error("npz: pickle has no STOP");
}

export function parseNpy(b: Uint8Array): NpyArray {
    if (b[0] !== 0x93 || String.fromCharCode(...b.subarray(1, 6)) !== "NUMPY") throw new Error("npy: bad magic");
    const major = b[6]!;
    const v = new DataView(b.buffer, b.byteOffset, b.byteLength);
    const hlen = major === 1 ? v.getUint16(8, true) : v.getUint32(8, true);
    const hstart = major === 1 ? 10 : 12;
    const header = new TextDecoder().decode(b.subarray(hstart, hstart + hlen));
    const descr = /'descr':\s*'([^']*)'/.exec(header)![1]!;
    const shapeTxt = /'shape':\s*\(([^)]*)\)/.exec(header)![1]!;
    const shape = shapeTxt.split(",").map((s) => s.trim()).filter(Boolean).map(Number);
    const body = b.subarray(hstart + hlen);
    const n = shape.reduce((a, c) => a * c, 1);
    // Copy so typed arrays are aligned regardless of the zip offset.
    const aligned = (bytes: number) => Uint8Array.prototype.slice.call(body, 0, n * bytes).buffer as ArrayBuffer;
    let data: NpyArray["data"];
    switch (descr) {
        case "|O": data = unpickleStrings(body); break;
        case "|i1": data = new Int8Array(aligned(1)); break;
        case "|u1": data = new Uint8Array(aligned(1)); break;
        case "<i4": data = new Int32Array(aligned(4)); break;
        case "<f4": data = new Float32Array(aligned(4)); break;
        case "<f8": data = new Float64Array(aligned(8)); break;
        default:
            if (descr.startsWith("<U")) {
                const w = Number(descr.slice(2));
                const cps = new Uint32Array(aligned(4 * w));
                data = Array.from({ length: n }, (_, i) => {
                    let s = "";
                    for (let k = 0; k < w; k++) {
                        const c = cps[i * w + k]!;
                        if (c === 0) break;
                        s += String.fromCodePoint(c);
                    }
                    return s;
                });
                break;
            }
            throw new Error(`npy: unsupported dtype ${descr}`);
    }
    if (/'fortran_order':\s*True/.test(header) && shape.length === 2 && !Array.isArray(data)) {
        const [r, c] = shape as [number, number];
        const src = data as Float32Array;
        const dst = new (src.constructor as new (n: number) => Float32Array)(n);
        for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) dst[i * c + j] = src[j * r + i]!;
        data = dst;
    }
    return { dtype: descr, shape, data };
}

export async function readNpz(buf: ArrayBuffer): Promise<Record<string, NpyArray>> {
    const bytes = new Uint8Array(buf);
    const v = new DataView(buf);
    const out: Record<string, NpyArray> = {};
    for (const e of readEntries(bytes)) {
        const start = e.offset + 30 + v.getUint16(e.offset + 26, true) + v.getUint16(e.offset + 28, true);
        const raw = bytes.subarray(start, start + e.csize);
        const body = e.method === 0 ? raw : e.method === 8 ? await inflateRaw(raw) : null;
        if (!body) throw new Error(`npz: unsupported zip method ${e.method}`);
        out[e.name.replace(/\.npy$/, "")] = parseNpy(body);
    }
    return out;
}
