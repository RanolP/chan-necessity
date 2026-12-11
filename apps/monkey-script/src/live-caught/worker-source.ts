// The source of the detection worker. Until the real engine worker is wired
// in (the tsdown virtual module for worker/main.ts), this is the stub.
import { STUB_WORKER_SOURCE } from "./stub-worker.ts";

export const workerSource = (): string => STUB_WORKER_SOURCE;
