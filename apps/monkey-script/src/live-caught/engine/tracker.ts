// Stage-3 tracker and the segment finalizer of live-caught v0.7.0
// (`Stage3StreamTracker` and `finalize_stream_segments`).
import { FPS } from "./cqt.ts";
import { type Track, TRACK_FPS, extractMultisignal } from "./signals.ts";
import { type AlignmentScore, align } from "./stage2.ts";
import { median, rint, round } from "./util.ts";

/** (song uuid, arrangement id, coarse reference offset s, Stage-1 score) */
export type Candidate = [songId: string, aid: number, offsetS: number, s1: number];

/** Reference tracks the tracker aligns against; songs must be loaded before use. */
export interface RefDb {
    track(aid: number): Track | null;
    arrangements(songId: string, fallback: number): number[];
}

export interface TrackerConfig {
    strongLockPeakZ: number;
    strongLockScore: number;
    confirmLockPeakZ: number;
    confirmLockScore: number;
    stayPeakZ: number;
    stayOffsetTolS: number;
    overridePeakZ: number;
    overrideScore: number;
    maxMissStreak: number;
    stage2SearchRadiusS: number;
    slope1SearchRadiusS: number;
    geoOffsetTolS: number;
    geoMinPeakZ: number;
    anchorArrMinPeakZ: number;
    minLockedHits: number;
    holdPeakZ: number;
    holdScore: number;
    interiorMinOffsetS: number;
    interiorMinPeakZ: number;
}

/** The thresholds the v0.6.0 release ships with. */
export const V060_CONFIG: TrackerConfig = {
    strongLockPeakZ: 3.4,
    strongLockScore: 1.25,
    confirmLockPeakZ: 2.85,
    confirmLockScore: 1.15,
    stayPeakZ: 2.25,
    stayOffsetTolS: 1.5,
    overridePeakZ: 3.3,
    overrideScore: 1.25,
    maxMissStreak: 8,
    stage2SearchRadiusS: 10,
    slope1SearchRadiusS: 8,
    geoOffsetTolS: 2.5,
    geoMinPeakZ: 1.25,
    anchorArrMinPeakZ: 1.35,
    minLockedHits: 6,
    holdPeakZ: 1.8,
    holdScore: 0.85,
    interiorMinOffsetS: 8,
    interiorMinPeakZ: 2.2,
};

export interface Observation {
    t: number;
    startS: number;
    endS: number;
    songId: string;
    aid: number;
    score: number;
    peakZ: number;
    s1: number;
    offsetS: number;
    semitone: number;
    tracked: boolean;
}

export interface SongSpan {
    songId: string;
    startS: number;
    endS: number;
    scoreMean: number;
    semitone: number;
    hits: number;
    /** position in the reference song at `startS`, seconds */
    songPosS: number;
    /** length of the reference arrangement `songPosS` is measured on, seconds (absent when unknown) */
    arrDurS?: number;
}

interface Active {
    songId: string;
    aid: number;
    offsetS: number;
    semitone: number;
    lastT: number;
    missStreak: number;
}

interface Scored {
    u: string;
    comb: number;
    al: AlignmentScore;
    s1: number;
    aid: number;
}

export class Stage3Tracker {
    private active: Active | null = null;
    private pending: string | null = null;
    private readonly db: RefDb;
    private readonly cfg: TrackerConfig;
    /** Precomputed candidate alignments (the GPU table); null falls back to the CPU `align`. */
    lookup: ((a: number, coarse: number | null, radius: number) => AlignmentScore | null) | null = null;

    constructor(db: RefDb, cfg: TrackerConfig = V060_CONFIG) {
        this.db = db;
        this.cfg = cfg;
    }

    reset(): void {
        this.active = null;
        this.pending = null;
    }

    get locked(): boolean {
        return this.active !== null;
    }

    /** The song the tracker follows, if any. */
    get activeSong(): string | null {
        return this.active?.songId ?? null;
    }

    step(tStart: number, endS: number, q: Track, stage1: Candidate[]): Observation {
        const { cfg, db } = this;
        const cands = [...stage1];

        let activePred: number | null = null;
        if (this.active) {
            activePred = this.active.offsetS + (tStart - this.active.lastT);
            const r = db.track(this.active.aid);
            if (!r || activePred > r.t / TRACK_FPS + 4.0) {
                this.active = null;
                activePred = null;
            } else if (!cands.some((c) => c[0] === this.active!.songId)) {
                cands.push([this.active.songId, this.active.aid, activePred, 0.55]);
            }
        }

        const scored: Scored[] = [];
        let activeItem: Scored | null = null;
        for (const [u, aid, coarse, s1] of cands) {
            let best: AlignmentScore | null = null;
            let bestAid = aid;
            if (this.active && u === this.active.songId && activePred !== null) {
                const r = db.track(this.active.aid);
                if (r) {
                    best = align(q, r, activePred, cfg.slope1SearchRadiusS);
                    bestAid = this.active.aid;
                }
            } else {
                for (const a of db.arrangements(u, aid)) {
                    const r = db.track(a);
                    if (!r) continue;
                    const c = a === aid ? coarse : null;
                    const al = this.lookup?.(a, c, cfg.stage2SearchRadiusS) ?? align(q, r, c, cfg.stage2SearchRadiusS);
                    if (best === null || al.peakZ > best.peakZ) {
                        best = al;
                        bestAid = a;
                    }
                }
            }
            if (best) {
                const item: Scored = { u, comb: 0.45 * s1 + 0.45 * best.combinedScore + 0.12 * best.peakZ, al: best, s1, aid: bestAid };
                scored.push(item);
                if (this.active && u === this.active.songId) activeItem = item;
            }
        }
        if (scored.length === 0) {
            this.pending = null;
            return {
                t: round(0.5 * (tStart + endS), 1),
                startS: round(tStart, 1),
                endS: round(endS, 1),
                songId: "",
                aid: 0,
                score: 0,
                peakZ: 0,
                s1: 0,
                offsetS: 0,
                semitone: 0,
                tracked: false,
            };
        }
        scored.sort((a, b) => b.comb - a.comb);
        let top = scored[0]!;
        const bsc = top.comb;
        const ssc = scored.length > 1 ? scored[1]!.comb : bsc - 0.5;
        let finalSc = bsc + 0.8 * (bsc - ssc);

        let trackedSid: string | null = null;
        const act = this.active;
        if (act) {
            const otherStrong = top.u !== act.songId && top.al.peakZ >= cfg.overridePeakZ && finalSc >= cfg.overrideScore;
            const onSlope =
                activeItem !== null &&
                activeItem.al.semitone === act.semitone &&
                Math.abs(activeItem.al.offsetS - activePred!) <= cfg.stayOffsetTolS;
            if (!otherStrong && onSlope && activeItem!.al.peakZ >= cfg.stayPeakZ) {
                act.offsetS = activeItem!.al.offsetS;
                act.lastT = tStart;
                act.aid = activeItem!.aid;
                act.missStreak = 0;
                top = activeItem!;
                finalSc = Math.max(finalSc, top.comb + 0.15);
                trackedSid = top.u;
            } else if (!otherStrong && act.missStreak < cfg.maxMissStreak) {
                act.missStreak++;
            } else {
                this.active = null;
            }
        }

        const pz = top.al.peakZ;
        if (this.active === null) {
            const lock = (): Active => ({
                songId: top.u,
                aid: top.aid,
                offsetS: top.al.offsetS,
                semitone: top.al.semitone,
                lastT: tStart,
                missStreak: 0,
            });
            if (pz >= cfg.strongLockPeakZ && finalSc >= cfg.strongLockScore) {
                this.active = lock();
                trackedSid = top.u;
                this.pending = null;
            } else if (pz >= cfg.confirmLockPeakZ && finalSc >= cfg.confirmLockScore) {
                if (this.pending === top.u) {
                    this.active = lock();
                    trackedSid = top.u;
                    this.pending = null;
                } else {
                    this.pending = top.u;
                }
            } else {
                this.pending = null;
            }
        } else {
            this.pending = null;
        }

        return {
            t: round(0.5 * (tStart + endS), 1),
            startS: round(tStart, 1),
            endS: round(endS, 1),
            songId: trackedSid ?? top.u,
            aid: top.aid,
            score: round(finalSc, 3),
            peakZ: round(pz, 2),
            s1: round(top.s1, 3),
            offsetS: round(top.al.offsetS, 1),
            semitone: top.al.semitone,
            tracked: trackedSid !== null,
        };
    }
}

/** Window features and global alignments, reusable across finalize calls on one stream. */
export class FinalizeCache {
    readonly windows = new Map<string, Track>();
    readonly global = new Map<string, AlignmentScore>();
    clear(): void {
        this.windows.clear();
        this.global.clear();
    }
    /** Forgets entries whose window starts before CQT frame `minFrame`. */
    prune(minFrame: number): void {
        for (const k of this.windows.keys()) if (Number(k.slice(0, k.indexOf(":"))) < minFrame) this.windows.delete(k);
        for (const k of this.global.keys()) if (Math.floor(Number(k.slice(k.indexOf(":") + 1)) / 1000) < minFrame) this.global.delete(k);
    }
}

const CTX_F = 400;

/** The `t - offsetS` samples of the take being tracked, kept across the rolling window's trim. */
export interface PosHistory {
    samples(songId: string, aid: number): readonly number[] | undefined;
}

/**
 * Merge locked windows, walk each span backwards along its slope-1 diagonal, apply
 * hold hysteresis and snap the ends. Mutates `obs`; pass copies. `cqt` starts at absolute
 * frame `cqtBase` and `obs` may start mid-stream: a span cut by the first observation keeps
 * its song-relative `songPosS`, which comes from the observations' offsets.
 */
export function finalizeSegments(
    obs: Observation[],
    db: RefDb,
    cqt: Float32Array,
    frames: number,
    cache: FinalizeCache,
    cfg: TrackerConfig = V060_CONFIG,
    cqtBase = 0,
    posHist?: PosHistory,
): SongSpan[] {
    const n = obs.length;
    const detected: boolean[] = [];
    const hits: (string | null)[] = [];
    for (const o of obs) {
        const hit = o.tracked || (o.peakZ >= cfg.confirmLockPeakZ && o.score >= cfg.confirmLockScore);
        detected.push(hit);
        hits.push(hit ? o.songId : null);
    }
    const canHold = (o: Observation, sid: string) => o.songId === sid && (o.peakZ >= cfg.holdPeakZ || o.score >= cfg.holdScore);

    const spans: [string, number, number][] = [];
    for (let i = 0; i < n; ) {
        const sid = hits[i];
        if (sid === null || sid === undefined) {
            i++;
            continue;
        }
        let j = i;
        let hitCount = 1;
        let gap = 0;
        while (j + 1 < n) {
            const nxt = hits[j + 1];
            if (nxt === sid) {
                j++;
                hitCount++;
                gap = 0;
            } else if (nxt === null && (canHold(obs[j + 1]!, sid) || gap < cfg.maxMissStreak)) {
                j++;
                gap = canHold(obs[j]!, sid) ? 0 : gap + 1;
            } else break;
        }
        while (j > i && hits[j] !== sid) j--;
        if (hitCount >= cfg.minLockedHits) spans.push([sid, i, j]);
        i = j + 1;
    }

    const windowAt = (tS: number): [Track, number] => {
        const sf = Math.round(tS * FPS);
        const len = Math.max(0, Math.min(CTX_F, frames - sf));
        const key = `${sf}:${len}`;
        let w = cache.windows.get(key);
        if (!w) cache.windows.set(key, (w = extractMultisignal(cqt, frames, sf, CTX_F, cqtBase)));
        return [w, sf * 1000 + len];
    };
    const globalAlign = (q: Track, qKey: number, aid: number, r: Track): AlignmentScore => {
        const key = `${aid}:${qKey}`;
        let a = cache.global.get(key);
        if (!a) cache.global.set(key, (a = align(q, r, null, cfg.stage2SearchRadiusS)));
        return a;
    };

    const out: SongSpan[] = [];
    for (let s = 0; s < spans.length; s++) {
        const [sid, lo0, hi0] = spans[s]!;
        let lo = lo0;
        let hi = hi0;
        const prevEnd = s > 0 ? spans[s - 1]![2] + 1 : 0;
        const nextStart = s + 1 < spans.length ? spans[s + 1]![1] - 1 : n - 1;

        const own = obs.slice(lo, hi + 1).filter((p) => p.songId === sid);
        let peak = obs[lo]!;
        if (own.length) {
            peak = own[0]!;
            for (const p of own) if (p.peakZ > peak.peakZ) peak = p;
        }
        const lockedKey = rint(median(own.map((p) => p.semitone)));
        const [qAnchor, anchorKey] = windowAt(peak.startS);
        const arr = new Map<number, [number, number]>();
        for (const a of db.arrangements(sid, peak.aid)) {
            const r = db.track(a);
            if (!r) continue;
            const al = globalAlign(qAnchor, anchorKey, a, r);
            if (al.semitone === lockedKey && (a === peak.aid || al.peakZ >= cfg.anchorArrMinPeakZ))
                arr.set(a, [al.offsetS, peak.startS]);
        }
        if (arr.size === 0 && db.track(peak.aid)) arr.set(peak.aid, [peak.offsetS, peak.startS]);

        if (arr.size > 0) {
            let bestLo = lo;
            let miss = 0;
            let k = lo - 1;
            while (k >= prevEnd) {
                const tK = obs[k]!.startS;
                if ([...arr.values()].every(([co, ct]) => co - (ct - tK) < -6.0)) break;
                const [qK, qKey] = windowAt(tK);
                let bestHit: AlignmentScore | null = null;
                for (const [a, [curOff, curT]] of [...arr.entries()]) {
                    const pred = curOff - (curT - tK);
                    if (pred < -6.0) continue;
                    const r = db.track(a);
                    if (!r) continue;
                    const alG = globalAlign(qK, qKey, a, r);
                    let geo =
                        Math.abs(alG.offsetS - pred) <= cfg.geoOffsetTolS &&
                        alG.semitone === lockedKey &&
                        alG.peakZ >= cfg.geoMinPeakZ;
                    let use = alG;
                    if (!geo) {
                        const alL = align(qK, r, Math.max(0, pred), cfg.slope1SearchRadiusS);
                        if (
                            alL.peakZ >= cfg.stayPeakZ &&
                            alL.semitone === lockedKey &&
                            Math.abs(alL.offsetS - pred) <= cfg.geoOffsetTolS
                        ) {
                            geo = true;
                            use = alL;
                        }
                    }
                    if (geo) {
                        arr.set(a, [use.offsetS, tK]);
                        if (bestHit === null || use.peakZ > bestHit.peakZ) bestHit = use;
                    }
                }
                if (bestHit) {
                    bestLo = k;
                    miss = 0;
                    const p = obs[k]!;
                    p.songId = sid;
                    p.peakZ = round(bestHit.peakZ, 2);
                    p.offsetS = round(bestHit.offsetS, 1);
                    p.semitone = bestHit.semitone;
                    p.tracked = true;
                } else if (miss < cfg.maxMissStreak) miss++;
                else break;
                k--;
            }
            lo = bestLo;
        }

        while (lo > prevEnd && canHold(obs[lo - 1]!, sid)) lo--;
        while (hi < nextStart) {
            if (canHold(obs[hi + 1]!, sid)) hi++;
            else if (hi + 2 <= nextStart && canHold(obs[hi + 2]!, sid)) hi += 2;
            else break;
        }

        const pts = obs.slice(lo, hi + 1);
        for (const p of pts) p.songId = sid;
        const medKey = rint(median(pts.map((p) => p.semitone)));
        const prevSegEnd = out.length ? out[out.length - 1]!.endS : 0;

        const counts = new Map<number, number>();
        for (const p of pts)
            if (p.offsetS >= cfg.interiorMinOffsetS && p.peakZ >= cfg.interiorMinPeakZ) counts.set(p.aid, (counts.get(p.aid) ?? 0) + 1);
        let mainAid = obs[lo]!.aid;
        let bestCount = 0;
        for (const [a, c] of counts)
            if (c > bestCount) {
                bestCount = c;
                mainAid = a;
            }
        const t0s = pts
            .filter((p) => p.aid === mainAid && p.offsetS >= cfg.interiorMinOffsetS && p.peakZ >= cfg.interiorMinPeakZ)
            .map((p) => p.startS - p.offsetS);
        // The window holds only its last minute. The median is taken over the
        // take's samples carried across the trim: a song's repeated section
        // can put a few observations on a second diagonal ~100 s away, and a
        // short window would let those move the position of a song already placed.
        const carried = posHist?.samples(sid, mainAid);
        const tZero = carried?.length ? median([...carried]) : t0s.length ? median(t0s) : null;

        const loStart = obs[lo]!.startS;
        const hiStart = obs[hi]!.startS;
        const hiEnd = obs[hi]!.endS;
        const segStart =
            tZero !== null && loStart - 10 <= tZero && tZero <= loStart + 14 ? Math.max(prevSegEnd, tZero) : Math.max(prevSegEnd, loStart + 4);
        const rMain = db.track(mainAid);
        // The timeline `songPosS` is measured on: the arrangement `tZero` came from, else the first observation's.
        const rPos = tZero !== null ? rMain : db.track(obs[lo]!.aid);
        let segEnd = hiEnd;
        if (tZero !== null && rMain) {
            const refEnd = tZero + rMain.t / TRACK_FPS;
            if (hiStart <= refEnd && refEnd <= hiEnd) segEnd = refEnd;
        }
        segEnd = Math.max(segStart + 4, segEnd);

        out.push({
            songId: sid,
            startS: round(segStart, 1),
            endS: round(segEnd, 1),
            scoreMean: round(pts.reduce((a, p) => a + p.score, 0) / pts.length, 3),
            semitone: medKey,
            hits: pts.length,
            songPosS: Math.max(0, round(segStart - (tZero ?? obs[lo]!.startS - obs[lo]!.offsetS), 1)),
            arrDurS: rPos ? round(rPos.t / TRACK_FPS, 1) : undefined,
        });
    }
    return out;
}
