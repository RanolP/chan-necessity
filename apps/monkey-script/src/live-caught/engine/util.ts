// Python-compatible rounding: the reference rounds observations with round(),
// whose ties go to the even digit; toFixed() sends exact ties up.

/** round(x) to an integer, ties to even (numpy.round / Python round). */
export function rint(x: number): number {
    const f = Math.floor(x);
    const d = x - f;
    if (d < 0.5) return f;
    if (d > 0.5) return f + 1;
    return f % 2 === 0 ? f : f + 1;
}

/** round(x, nd) with Python semantics. */
export function round(x: number, nd: number): number {
    if (!Number.isFinite(x)) return x;
    const s = Math.abs(x).toFixed(Math.min(100, nd + 30));
    const dot = s.indexOf(".");
    const tail = s.slice(dot + 1 + nd);
    if (/^50*$/.test(tail)) {
        const lowDigits = s.slice(0, dot + 1 + nd).replace(".", "");
        const down = Number(lowDigits.slice(-1)) % 2 === 0;
        const kept = Number(s.slice(0, dot + 1 + nd));
        const v = down ? kept : kept + 10 ** -nd;
        return Number((x < 0 ? -v : v).toFixed(nd));
    }
    return Number(x.toFixed(nd));
}

export function median(xs: number[]): number {
    const s = [...xs].sort((a, b) => a - b);
    const n = s.length;
    return n % 2 ? s[(n - 1) / 2]! : 0.5 * (s[n / 2 - 1]! + s[n / 2]!);
}
