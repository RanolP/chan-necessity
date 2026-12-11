// Fragmented-MP4 box reading shared by the features that read the audio the
// player feeds its MediaSource (captions) or that Chzzk serves as HLS fMP4
// parts (live-caught).
export interface Mp4Box {
    type: string;
    start: number;
    end: number;
}
export interface SoundTrack {
    trackId: number;
    timescale: number;
}

export const u32 = (u8: Uint8Array, p: number) => ((u8[p] << 24) | (u8[p + 1] << 16) | (u8[p + 2] << 8) | u8[p + 3]) >>> 0;
export const fourcc = (u8: Uint8Array, p: number) => String.fromCharCode(u8[p], u8[p + 1], u8[p + 2], u8[p + 3]);
export function* boxes(u8: Uint8Array, from = 0, to = u8.length): Generator<Mp4Box> {
    let p = from;
    while (p + 8 <= to) {
        let size = u32(u8, p);
        let head = 8;
        if (size === 1) {
            size = u32(u8, p + 8) * 2 ** 32 + u32(u8, p + 12);
            head = 16;
        } else if (size === 0) size = to - p;
        if (size < head || p + size > to) return;
        yield { type: fourcc(u8, p + 4), start: p + head, end: p + size };
        p += size;
    }
}
export const child = (u8: Uint8Array, box: Mp4Box, type: string) => {
    for (const b of boxes(u8, box.start, box.end)) if (b.type === type) return b;
    return null;
};
// init segment → { trackId, timescale } of the first sound track
export function parseInit(u8: Uint8Array): SoundTrack | null {
    for (const moov of boxes(u8)) {
        if (moov.type !== "moov") continue;
        for (const trak of boxes(u8, moov.start, moov.end)) {
            if (trak.type !== "trak") continue;
            const tkhd = child(u8, trak, "tkhd");
            const mdia = child(u8, trak, "mdia");
            const mdhd = mdia && child(u8, mdia, "mdhd");
            const hdlr = mdia && child(u8, mdia, "hdlr");
            if (!tkhd || !mdhd || !hdlr || fourcc(u8, hdlr.start + 8) !== "soun") continue;
            return {
                trackId: u32(u8, tkhd.start + 4 + (u8[tkhd.start] ? 16 : 8)),
                timescale: u32(u8, mdhd.start + 4 + (u8[mdhd.start] ? 16 : 8)),
            };
        }
    }
    return null;
}
// media part → decode time of the sound track in seconds, or null
export function audioDecodeTime(u8: Uint8Array, init: SoundTrack) {
    for (const moof of boxes(u8)) {
        if (moof.type !== "moof") continue;
        for (const traf of boxes(u8, moof.start, moof.end)) {
            if (traf.type !== "traf") continue;
            const tfhd = child(u8, traf, "tfhd");
            const tfdt = child(u8, traf, "tfdt");
            if (!tfhd || !tfdt || u32(u8, tfhd.start + 4) !== init.trackId) continue;
            const t = u8[tfdt.start] ? u32(u8, tfdt.start + 4) * 2 ** 32 + u32(u8, tfdt.start + 8) : u32(u8, tfdt.start + 4);
            return t / init.timescale;
        }
    }
    return null;
}
