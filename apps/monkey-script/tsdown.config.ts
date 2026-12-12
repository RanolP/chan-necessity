import { build as rolldown, type Plugin } from "rolldown";
import { defineConfig } from "tsdown";
import { meta, renderMeta } from "./userscript.config.ts";

// A Web Worker runs from a Blob URL, so it cannot load sibling files. Each
// worker is bundled on its own as one ESM module and imported by the page
// side as a string through a virtual module.
function workerModule(name: string, id: string, input: string): Plugin {
    return {
        name: `chan-necessity:${name}`,
        resolveId(source) {
            return source === id ? "\0" + id : null;
        },
        async load(source) {
            if (source !== "\0" + id) return null;
            const out = await rolldown({
                input,
                platform: "browser",
                write: false,
                output: { format: "esm", minify: false, codeSplitting: false },
            });
            const chunks = out.output.filter((o) => o.type === "chunk");
            if (chunks.length !== 1) throw new Error(`${name}: expected 1 chunk, got ${chunks.map((c) => c.fileName).join(", ")}`);
            for (const f of chunks[0].moduleIds) this.addWatchFile(f);
            return `export default ${JSON.stringify(chunks[0].code)};`;
        },
    };
}

const sttWorker = workerModule("captions-worker", "virtual:captions-worker", "src/captions/worker/main.ts");
const liveCaughtWorker = workerModule("live-caught-worker", "virtual:live-caught-worker", "src/live-caught/worker/main.ts");
const liveCaughtGpuWorker = workerModule("live-caught-gpu-worker", "virtual:live-caught-gpu-worker", "src/live-caught/worker/gpu.ts");
const liveCaughtAlignWorker = workerModule("live-caught-align-worker", "virtual:live-caught-align-worker", "src/live-caught/worker/align.ts");

export default defineConfig({
    entry: { "chan-necessity": "src/main.ts" },
    format: "iife",
    platform: "browser",
    target: false,
    minify: false,
    hash: false,
    dts: false,
    clean: true,
    outputOptions: { entryFileNames: "[name].user.js" },
    banner: renderMeta(meta),
    deps: { alwaysBundle: [/.*/] },
    plugins: [sttWorker, liveCaughtWorker, liveCaughtGpuWorker, liveCaughtAlignWorker],
});
