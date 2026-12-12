// The source of the detection worker (worker/main.ts), bundled by tsdown.
import SOURCE from "virtual:live-caught-worker";
import GPU_SOURCE from "virtual:live-caught-gpu-worker";
import ALIGN_SOURCE from "virtual:live-caught-align-worker";

export const workerSource = (): string => SOURCE;

export const gpuWorkerSource = (): string => GPU_SOURCE;
export const alignWorkerSource = (): string => ALIGN_SOURCE;
