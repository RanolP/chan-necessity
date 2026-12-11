// MPEG-TS reading for the audio of Chzzk's HLS VODs: each 4 s segment is a
// transport stream with H.264 video and AAC-LC audio in ADTS framing. This
// pulls the audio PES payloads back out (they concatenate into a plain ADTS
// stream that decodeAudioData reads) and splits that stream into frames.

const TS_PACKET = 188;
const SYNC = 0x47;

export interface TsAudio {
    /** The AAC elementary stream, ADTS framed. */
    adts: Uint8Array;
    /** PTS of the first audio PES in seconds (90 kHz clock), or null. */
    pts: number | null;
}

export function demuxTsAudio(ts: Uint8Array): TsAudio | null {
    // Align on the first sync byte that repeats one packet later.
    let p = 0;
    while (p + TS_PACKET < ts.length && !(ts[p] === SYNC && ts[p + TS_PACKET] === SYNC)) p++;
    let audioPid = -1;
    const parts: Uint8Array[] = [];
    let total = 0;
    let pts: number | null = null;
    for (; p + TS_PACKET <= ts.length; p += TS_PACKET) {
        if (ts[p] !== SYNC) continue;
        const start = (ts[p + 1] & 0x40) !== 0;
        const pid = ((ts[p + 1] & 0x1f) << 8) | ts[p + 2];
        const adaptation = (ts[p + 3] >> 4) & 3;
        if (!(adaptation & 1)) continue; // no payload
        let at = p + 4;
        if (adaptation & 2) at += 1 + ts[p + 4];
        const end = p + TS_PACKET;
        if (at >= end) continue;
        if (start) {
            // PES header: 00 00 01 <stream_id> len(2) flags(2) hdrLen
            if (ts[at] !== 0 || ts[at + 1] !== 0 || ts[at + 2] !== 1) continue;
            const streamId = ts[at + 3];
            if (audioPid < 0 && streamId >= 0xc0 && streamId <= 0xdf) audioPid = pid;
            if (pid !== audioPid) continue;
            const hdrLen = ts[at + 8];
            if (pts === null && (ts[at + 7] & 0x80) !== 0) {
                const b = at + 9;
                const hi = (ts[b] >> 1) & 7;
                const mid = (ts[b + 1] << 7) | (ts[b + 2] >> 1);
                const lo = (ts[b + 3] << 7) | (ts[b + 4] >> 1);
                pts = (hi * 2 ** 30 + mid * 2 ** 15 + lo) / 90000;
            }
            at += 9 + hdrLen;
        } else if (pid !== audioPid) continue;
        if (at >= end) continue;
        parts.push(ts.subarray(at, end));
        total += end - at;
    }
    if (!parts.length) return null;
    const adts = new Uint8Array(total);
    let o = 0;
    for (const part of parts) {
        adts.set(part, o);
        o += part.length;
    }
    return { adts, pts };
}

export interface AdtsFrames {
    /** [start, end) byte offsets of each whole frame. */
    frames: [number, number][];
    sampleRate: number;
}
const RATES = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];

export function splitAdts(u8: Uint8Array): AdtsFrames {
    const frames: [number, number][] = [];
    let sampleRate = 48000;
    let p = 0;
    while (p + 7 <= u8.length) {
        if (u8[p] !== 0xff || (u8[p + 1] & 0xf0) !== 0xf0) {
            p++;
            continue;
        }
        const len = ((u8[p + 3] & 3) << 11) | (u8[p + 4] << 3) | (u8[p + 5] >> 5);
        if (len < 7 || p + len > u8.length) break;
        sampleRate = RATES[(u8[p + 2] >> 2) & 15] ?? sampleRate;
        frames.push([p, p + len]);
        p += len;
    }
    return { frames, sampleRate };
}
