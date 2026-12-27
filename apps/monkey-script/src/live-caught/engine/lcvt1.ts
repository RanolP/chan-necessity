// Reader for the live-caught `lcvt1` static HTTP database (manifest, Stage-1
// PQ leaves, Stage-2 per-song blobs) and its Stage-1 multi-hop voting search.
// Stage-1 is fully resident after `open`; Stage-2 blobs are fetched per song.
import { CH, type Track } from "./signals.ts";
import { median, rint } from "./util.ts";

export const SONG_AID_STRIDE = 256;

/** Reads `[start, start+len)` of a DB file (the whole file without a range); `sha256` is the manifest hash of the file. */
export type ReadFn = (path: string, range?: [start: number, len: number], sha256?: string) => Promise<Uint8Array>;

export interface Manifest {
    format: string;
    version: string;
    stats: { songs: number };
    files: {
        s1_meta: { path: string; sha256: string };
        s1_leaf_packs: { pack_id: number; path: string; sha256: string }[];
        s1_route_packs: Record<string, unknown>;
        s2_dir: { path: string; sha256: string };
        s2_packs: { pack_id: number; path: string; sha256: string }[];
    };
}

export interface SongWork {
    id: string;
    title: Record<string, string | string[]>;
    /** artist uuid -> roles, in catalog order */
    artists: Record<string, string[]>;
}

export interface Stage1Hit {
    songIdx: number;
    arrLocal: number;
    coarseOffsetS: number;
    rawScore: number;
    cslsScore: number;
    inliers: number;
}

const f32 = Math.fround;
const OFFSET_TOL_S = 2.0;
const TOP_PER_HOP = 15;
const NPROBE = 2;
const S2_RECORD = 12;

async function inflateRaw(src: Uint8Array): Promise<Uint8Array> {
    const stream = new Blob([src as BlobPart]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
    return new Uint8Array(await new Response(stream).arrayBuffer());
}

function magic(b: Uint8Array, at: number): string {
    return String.fromCharCode(b[at]!, b[at + 1]!, b[at + 2]!, b[at + 3]!);
}

interface Leaf {
    n: number;
    sid: Uint32Array;
    off: Float32Array;
    codes: Uint8Array;
    arr: Uint8Array;
    hubQ: Uint8Array;
}

interface HopHit {
    sc: number;
    sid: number;
    arr: number;
    off: number;
}
interface HopHits {
    raw: HopHit[];
    csls: HopHit[];
}

function dequantUnit(q: Int8Array, rows: number, dim: number): Float32Array {
    const out = new Float32Array(rows * dim);
    for (let r = 0; r < rows; r++) {
        let n = 0;
        for (let d = 0; d < dim; d++) {
            const x = f32(q[r * dim + d]! * f32(1 / 127));
            out[r * dim + d] = x;
            n += x * x;
        }
        const norm = f32(f32(Math.sqrt(n)) + f32(1e-6));
        for (let d = 0; d < dim; d++) out[r * dim + d] = f32(out[r * dim + d]! / norm);
    }
    return out;
}

/** numpy's float32 sum over a contiguous row of 16 (8-way unrolled pairwise). */
function sum16(a: Float32Array): number {
    const r = new Float32Array(8);
    for (let j = 0; j < 8; j++) r[j] = f32(a[j]! + a[8 + j]!);
    return f32(f32(f32(r[0]! + r[1]!) + f32(r[2]! + r[3]!)) + f32(f32(r[4]! + r[5]!) + f32(r[6]! + r[7]!)));
}

export interface SongBundle {
    songIdx: number;
    work: SongWork;
    /** arr_local -> track */
    tracks: Track[];
}

export class Lcvt1Db {
    readonly songs: number;
    readonly manifest: Manifest;
    private readonly read: ReadFn;
    private readonly dim: number;
    private readonly pqM: number;
    private readonly pqK: number;
    private readonly dSub: number;
    private readonly cslsK: number;
    private readonly hubMin: number;
    private readonly hubScale: number;
    private readonly codebook: Float32Array;
    private readonly cohort: Float32Array;
    private readonly cohortN: number;
    private readonly rootN: number;
    private readonly rootCentroids: Float32Array;
    private readonly leaves: Leaf[] = [];
    private readonly s2Dir: Uint8Array;
    private readonly bundles = new Map<number, SongBundle>();
    private readonly works = new Map<number, SongWork>();
    private readonly idxByUuid = new Map<string, number>();
    private readonly arrCount = new Map<number, number>();
    private readonly hops = new Map<number, HopHits>();
    private readonly maxBundles: number;

    private constructor(read: ReadFn, manifest: Manifest, meta: Uint8Array, s2Dir: Uint8Array, maxBundles: number) {
        this.read = read;
        this.manifest = manifest;
        this.songs = manifest.stats.songs;
        this.s2Dir = s2Dir;
        this.maxBundles = maxBundles;
        const v = new DataView(meta.buffer, meta.byteOffset, meta.byteLength);
        if (magic(meta, 0) !== "LCMT") throw new Error("lcvt1: bad s1_meta magic");
        this.dim = v.getUint16(8, true);
        this.pqM = v.getUint16(10, true);
        this.pqK = v.getUint16(12, true);
        this.cohortN = v.getUint16(14, true);
        this.cslsK = v.getUint16(18, true);
        this.hubMin = v.getFloat32(20, true);
        const hubMax = v.getFloat32(24, true);
        const rootLen = v.getUint32(28, true);
        this.hubScale = f32((hubMax - this.hubMin) / 255.0);
        this.dSub = this.dim / this.pqM;
        if (this.pqM !== 16) throw new Error(`lcvt1: unsupported pq_m ${this.pqM}`);
        if (v.getUint16(16, true) !== 1) throw new Error("lcvt1: only tree_depth 1 is supported");
        let pos = 32;
        const cbN = this.pqM * this.pqK * this.dSub;
        this.codebook = new Float32Array(cbN);
        for (let i = 0; i < cbN; i++) this.codebook[i] = v.getFloat32(pos + i * 4, true);
        pos += cbN * 4;
        this.cohort = dequantUnit(new Int8Array(meta.buffer, meta.byteOffset + pos, this.cohortN * this.dim), this.cohortN, this.dim);
        pos += this.cohortN * this.dim;
        const root = meta.subarray(pos, pos + rootLen);
        const rv = new DataView(root.buffer, root.byteOffset, root.byteLength);
        if (magic(root, 0) !== "LCRT" || rv.getUint16(4, true) !== 0) throw new Error("lcvt1: bad root node");
        const k = rv.getUint16(6, true);
        this.rootN = k;
        let p = 16;
        this.rootPack = new Uint32Array(k);
        this.rootOff = new Uint32Array(k);
        this.rootLen = new Uint32Array(k);
        for (let i = 0; i < k; i++) this.rootPack[i] = rv.getUint32(p + i * 4, true);
        p += 4 * k;
        for (let i = 0; i < k; i++) this.rootOff[i] = rv.getUint32(p + i * 4, true);
        p += 4 * k;
        for (let i = 0; i < k; i++) this.rootLen[i] = rv.getUint32(p + i * 4, true);
        p += 4 * k;
        this.rootCentroids = dequantUnit(new Int8Array(root.buffer, root.byteOffset + p, k * this.dim), k, this.dim);
    }

    private rootPack!: Uint32Array;
    private rootOff!: Uint32Array;
    private rootLen!: Uint32Array;

    static async open(read: ReadFn, opts: { maxBundles?: number } = {}): Promise<Lcvt1Db> {
        const manifest = JSON.parse(new TextDecoder().decode(await read("manifest.json"))) as Manifest;
        if (manifest.format !== "lcvt1") throw new Error(`lcvt1: unsupported manifest format ${manifest.format}`);
        if (Object.keys(manifest.files.s1_route_packs ?? {}).length) throw new Error("lcvt1: route packs are not supported");
        const [meta, s2Dir] = await Promise.all([read(manifest.files.s1_meta.path, undefined, manifest.files.s1_meta.sha256), read(manifest.files.s2_dir.path, undefined, manifest.files.s2_dir.sha256)]);
        const db = new Lcvt1Db(read, manifest, meta, s2Dir, opts.maxBundles ?? 96);
        await db.loadLeaves();
        return db;
    }

    private async loadLeaves(): Promise<void> {
        const packs = new Map<number, Uint8Array>();
        await Promise.all(
            this.manifest.files.s1_leaf_packs.map(async (p) => packs.set(p.pack_id, await this.read(p.path, undefined, p.sha256))),
        );
        for (let i = 0; i < this.rootN; i++) {
            const pack = packs.get(this.rootPack[i]!);
            if (!pack) throw new Error(`lcvt1: missing leaf pack ${this.rootPack[i]}`);
            const buf = pack.subarray(this.rootOff[i]!, this.rootOff[i]! + this.rootLen[i]!);
            this.leaves.push(await this.parseLeaf(buf));
        }
    }

    private async parseLeaf(buf: Uint8Array): Promise<Leaf> {
        if (magic(buf, 0) !== "LCLF") throw new Error("lcvt1: bad leaf magic");
        const hv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
        const n = hv.getUint32(4, true);
        const flags = hv.getUint32(12, true);
        const body = flags & 1 ? await inflateRaw(buf.subarray(16)) : buf.subarray(16);
        const bv = new DataView(body.buffer, body.byteOffset, body.byteLength);
        const sid = new Uint32Array(n);
        const off = new Float32Array(n);
        let p = 0;
        for (let i = 0; i < n; i++) sid[i] = bv.getUint32(p + i * 4, true);
        p += 4 * n;
        const tenth = f32(0.1);
        for (let i = 0; i < n; i++) off[i] = f32(bv.getUint16(p + i * 2, true) * tenth);
        p += 2 * n;
        const codes = body.slice(p, p + n * this.pqM);
        p += n * this.pqM;
        const arr = body.slice(p, p + n);
        p += n;
        const hubQ = body.slice(p, p + n);
        return { n, sid, off, codes, arr, hubQ };
    }

    /** Forgets the per-shingle memo: shingle numbers start over with a new stream. */
    resetStream(): void {
        this.hops.clear();
    }

    /** Stage-1 shingle search, memoised per shingle (the result does not depend on the window). */
    private hop(key: number, emb: Float32Array): HopHits {
        let h = this.hops.get(key);
        if (!h) {
            h = this.searchHop(emb);
            this.hops.set(key, h);
            if (this.hops.size > 4096) this.hops.delete(this.hops.keys().next().value!);
        }
        return h;
    }

    private searchHop(embIn: Float32Array): HopHits {
        const { dim, pqM, pqK, dSub } = this;
        let nn = 0;
        for (let d = 0; d < dim; d++) nn += embIn[d]! * embIn[d]!;
        const norm = f32(Math.max(f32(Math.sqrt(nn)), 1e-8));
        const q = new Float32Array(dim);
        for (let d = 0; d < dim; d++) q[d] = f32(embIn[d]! / norm);

        // query hubness against the fixed cohort
        const coh = new Float32Array(this.cohortN);
        for (let r = 0; r < this.cohortN; r++) {
            let s = 0;
            for (let d = 0; d < dim; d++) s += q[d]! * this.cohort[r * dim + d]!;
            coh[r] = f32(s);
        }
        const top = Array.from(coh).sort((a, b) => b - a).slice(0, this.cslsK);
        let hs = 0;
        for (const x of top) hs += x;
        const qHub = f32(hs / top.length);

        // PQ lookup tables
        const lut = new Float32Array(pqM * pqK);
        for (let m = 0; m < pqM; m++)
            for (let k = 0; k < pqK; k++) {
                let s = 0;
                const cb = (m * pqK + k) * dSub;
                for (let d = 0; d < dSub; d++) s += q[m * dSub + d]! * this.codebook[cb + d]!;
                lut[m * pqK + k] = f32(s);
            }

        // route to the two nearest leaves
        const sims: [number, number][] = [];
        for (let c = 0; c < this.rootN; c++) {
            let s = 0;
            for (let d = 0; d < dim; d++) s += q[d]! * this.rootCentroids[c * dim + d]!;
            sims.push([f32(s), c]);
        }
        sims.sort((a, b) => b[0] - a[0] || a[1] - b[1]);

        const bestRaw = new Map<string, HopHit>();
        const bestCsls = new Map<string, HopHit>();
        const gathered = new Float32Array(pqM);
        for (const [cSim, leafIdx] of sims.slice(0, NPROBE)) {
            const L = this.leaves[leafIdx]!;
            if (L.n === 0) continue;
            const raw = new Float32Array(L.n);
            const csls = new Float32Array(L.n);
            for (let j = 0; j < L.n; j++) {
                for (let m = 0; m < pqM; m++) gathered[m] = lut[m * pqK + L.codes[j * pqM + m]!]!;
                raw[j] = f32(cSim + sum16(gathered));
                const rHub = f32(f32(this.hubMin) + f32(L.hubQ[j]! * this.hubScale));
                csls[j] = f32(raw[j]! - f32(f32(0.4) * f32(qHub + rHub)));
            }
            const take = (score: Float32Array, into: Map<string, HopHit>) => {
                const k = Math.min(TOP_PER_HOP, L.n);
                const order = Array.from({ length: L.n }, (_, i) => i).sort((a, b) => score[b]! - score[a]! || a - b);
                for (let t = 0; t < k; t++) {
                    const j = order[t]!;
                    const off = L.off[j]!;
                    const key = `${L.sid[j]},${L.arr[j]},${rint(off * 10.0)}`;
                    const sc = score[j]!;
                    const cur = into.get(key);
                    if (!cur || sc > cur.sc) into.set(key, { sc, sid: L.sid[j]!, arr: L.arr[j]!, off });
                }
            };
            take(raw, bestRaw);
            take(csls, bestCsls);
        }
        const rank = (m: Map<string, HopHit>) =>
            [...m.values()].sort((a, b) => b.sc - a.sc).slice(0, TOP_PER_HOP);
        return { raw: rank(bestRaw), csls: rank(bestCsls) };
    }

    /**
     * Candidates for the window of shingles `[i, i+embs.length)`; `embs` are the encoder's
     * unit embeddings and shingle `m` sits at query offset `2 m` seconds.
     */
    searchStage1(firstIdx: number, embs: Float32Array[], topK = 8): Stage1Hit[] {
        const M = embs.length;
        if (M === 0) return [];
        type Bucket = Map<number, [sc: number, delta: number]>;
        const raw = new Map<string, { sid: number; arr: number; hops: Bucket }>();
        const csls = new Map<string, { sid: number; arr: number; hops: Bucket }>();
        const accumulate = (buckets: typeof raw, m: number, hits: HopHit[]) => {
            const qOff = m * 2.0;
            for (const h of hits) {
                const delta = h.off - qOff;
                const b = rint(delta / OFFSET_TOL_S);
                for (const nb of [b - 1, b, b + 1]) {
                    const key = `${h.sid},${h.arr},${nb}`;
                    let e = buckets.get(key);
                    if (!e) buckets.set(key, (e = { sid: h.sid, arr: h.arr, hops: new Map() }));
                    const cur = e.hops.get(m);
                    if (!cur || h.sc > cur[0]) e.hops.set(m, [h.sc, delta]);
                }
            }
        };
        for (let m = 0; m < M; m++) {
            const h = this.hop(firstIdx + m, embs[m]!);
            accumulate(raw, m, h.raw);
            accumulate(csls, m, h.csls);
        }
        const rankAll = (buckets: typeof raw) => {
            const best = new Map<number, { sc: number; arr: number; off: number; inliers: number }>();
            for (const e of buckets.values()) {
                const vals = [...e.hops.values()].map((v) => v[0]).sort((a, b) => b - a);
                const n3 = Math.min(3, vals.length);
                let s3 = 0;
                for (let i = 0; i < n3; i++) s3 += vals[i]!;
                let sa = 0;
                for (const x of vals) sa += x;
                const sc = 0.65 * (s3 / n3) + 0.35 * ((sa / vals.length) * vals.length / M);
                const off = median([...e.hops.values()].map((v) => v[1]));
                const cur = best.get(e.sid);
                if (!cur || sc > cur.sc) best.set(e.sid, { sc, arr: e.arr, off, inliers: vals.length });
            }
            return [...best.entries()].sort((a, b) => b[1].sc - a[1].sc);
        };
        const rRaw = rankAll(raw);
        const rCsls = rankAll(csls);
        const rawMap = new Map(rRaw);
        const cslsMap = new Map(rCsls);
        const seen = new Set<number>();
        const out: Stage1Hit[] = [];
        for (const lst of [rRaw.slice(0, topK), rCsls.slice(0, topK)]) {
            for (const [sid, v] of lst) {
                if (seen.has(sid)) continue;
                seen.add(sid);
                out.push({
                    songIdx: sid,
                    arrLocal: v.arr,
                    coarseOffsetS: v.off,
                    rawScore: rawMap.get(sid)?.sc ?? v.sc,
                    cslsScore: cslsMap.get(sid)?.sc ?? v.sc,
                    inliers: v.inliers,
                });
                if (out.length >= topK) break;
            }
            if (out.length >= topK) break;
        }
        return out;
    }

    // ---- Stage 2 ----------------------------------------------------------

    /** Loads (and pins to the front of the LRU) the Stage-2 bundles of the songs. */
    async ensureSongs(idxs: Iterable<number>): Promise<void> {
        const want = [...new Set(idxs)];
        await Promise.all(
            want.map(async (i) => {
                const b = this.bundles.get(i);
                if (b) {
                    this.bundles.delete(i);
                    this.bundles.set(i, b);
                    return;
                }
                this.bundles.set(i, await this.fetchSong(i));
            }),
        );
        while (this.bundles.size > Math.max(this.maxBundles, want.length)) {
            const oldest = this.bundles.keys().next().value!;
            if (want.includes(oldest)) break;
            this.bundles.delete(oldest);
        }
    }

    private async fetchSong(idx: number): Promise<SongBundle> {
        if (idx < 0 || idx >= this.songs) throw new RangeError(`lcvt1: song ${idx} out of range`);
        const dv = new DataView(this.s2Dir.buffer, this.s2Dir.byteOffset, this.s2Dir.byteLength);
        const pid = dv.getUint32(idx * S2_RECORD, true);
        const off = dv.getUint32(idx * S2_RECORD + 4, true);
        const len = dv.getUint32(idx * S2_RECORD + 8, true);
        const pack = this.manifest.files.s2_packs.find((p) => p.pack_id === pid);
        if (!pack) throw new Error(`lcvt1: missing stage-2 pack ${pid}`);
        const b = await parseSong(await this.read(pack.path, [off, len], pack.sha256));
        this.works.set(idx, b.work);
        this.idxByUuid.set(b.work.id, idx);
        this.arrCount.set(idx, b.tracks.length);
        return b;
    }

    /** Song metadata of an already fetched song. */
    work(idx: number): SongWork | undefined {
        return this.works.get(idx);
    }

    songIdxOf(uuid: string): number | undefined {
        return this.idxByUuid.get(uuid);
    }

    /** Track of an arrangement id (`songIdx * 256 + arrLocal`); the song must have been ensured. */
    track(aid: number): Track | null {
        const b = this.bundles.get(Math.floor(aid / SONG_AID_STRIDE));
        return b?.tracks[aid % SONG_AID_STRIDE] ?? null;
    }

    arrangements(songUuid: string, fallback: number): number[] {
        const idx = this.idxByUuid.get(songUuid);
        const n = idx === undefined ? 0 : (this.arrCount.get(idx) ?? 0);
        return n ? Array.from({ length: n }, (_, l) => idx! * SONG_AID_STRIDE + l) : [fallback];
    }
}

async function parseSong(buf: Uint8Array): Promise<SongBundle> {
    if (magic(buf, 0) !== "LCS2") throw new Error("lcvt1: bad LCS2 magic");
    const hv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    const songIdx = hv.getUint32(4, true);
    const metaLen = hv.getUint32(8, true);
    const nArrs = hv.getUint16(12, true);
    const flags = hv.getUint8(15);
    const body = flags & 2 ? await inflateRaw(buf.subarray(16)) : buf.subarray(16);
    const bv = new DataView(body.buffer, body.byteOffset, body.byteLength);
    const work = JSON.parse(new TextDecoder().decode(body.subarray(0, metaLen))) as SongWork;
    let pos = metaLen + ((4 - (metaLen % 4)) % 4);
    const specs: number[] = [];
    for (let i = 0; i < nArrs; i++) {
        specs.push(bv.getUint32(pos + 4, true));
        pos += 8;
    }
    const tracks: Track[] = [];
    for (const frames of specs) {
        if (!(flags & 1)) throw new Error("lcvt1: only 4-bit stage-2 blobs are supported");
        tracks.push(unpack4bit(body.subarray(pos, pos + frames * 14), frames));
        pos += frames * 14;
    }
    return { songIdx, work, tracks };
}

/** 4-bit sqrt-companded track (14 bytes per frame) to the float layout of `Track`. */
function unpack4bit(b: Uint8Array, t: number): Track {
    const data = new Float32Array(t * CH);
    const nib = new Uint8Array(CH);
    const sq = new Float32Array(12);
    for (let i = 0; i < t; i++) {
        for (let k = 0; k < 14; k++) {
            nib[2 * k] = b[i * 14 + k]! >> 4;
            nib[2 * k + 1] = b[i * 14 + k]! & 15;
        }
        for (const base of [0, 12]) {
            let n = 0;
            for (let c = 0; c < 12; c++) {
                const x = f32(nib[base + c]! * f32(1 / 15));
                sq[c] = f32(x * x);
                n += sq[c]! * sq[c]!;
            }
            const norm = f32(f32(Math.sqrt(n)) + f32(1e-6));
            for (let c = 0; c < 12; c++) data[i * CH + base + c] = f32(sq[c]! / norm);
        }
        for (let c = 24; c < 28; c++) data[i * CH + c] = f32(f32(nib[c]! - 8) * f32(4 / 7));
    }
    return { t, data };
}

export interface ArtistNames {
    get(uuid: string): string | undefined;
}

/** `artists.jsonl`: one `{id, name:{original, ko, ...}}` per line; display name is ko, else original. */
export function parseArtists(text: string): Map<string, string> {
    const out = new Map<string, string>();
    for (const line of text.split("\n")) {
        if (!line.trim()) continue;
        const a = JSON.parse(line) as { id: string; name: Record<string, string> };
        out.set(a.id, a.name.ko || a.name.original || a.id.slice(0, 8));
    }
    return out;
}

function firstText(v: unknown): string | undefined {
    if (typeof v === "string") return v || undefined;
    if (Array.isArray(v) && v.length) return String(v[0]) || undefined;
    return undefined;
}

/** Same choice as the catalog: ko, else original, else the first language that has text. */
export function displayTitle(w: SongWork): string {
    const t = firstText(w.title.ko) ?? firstText(w.title.original);
    if (t) return t;
    for (const v of Object.values(w.title)) {
        const x = firstText(v);
        if (x) return x;
    }
    return w.id.slice(0, 8);
}

/** Every name the work has, original first, then the other languages' first titles. */
export function allTitles(w: SongWork): string[] {
    const out: string[] = [];
    const add = (x: string | undefined) => {
        if (x && !out.includes(x)) out.push(x);
    };
    add(firstText(w.title.original));
    for (const v of Object.values(w.title)) add(firstText(v));
    return out;
}

export function displayArtist(w: SongWork, names: Map<string, string>): string | undefined {
    const n = Object.keys(w.artists).flatMap((a) => (names.has(a) ? [names.get(a)!] : []));
    return n.length ? n.join(", ") : undefined;
}
