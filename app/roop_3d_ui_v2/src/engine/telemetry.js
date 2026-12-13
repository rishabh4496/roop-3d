import { create } from 'zustand';

// Live numbers the engine reports: the render's pipeline status (GET /api/v1/pipeline/status, polled by
// run.js) and the hardware snapshot (the `system.telemetry` event on /api/v1/ws/events). Nothing here is
// estimated: a figure the engine did not send stays null and is not shown.

export const useTelemetryStore = create(() => ({
  /** pipeline.status: engine_state, engine_label, fps, eta_seconds, stage, stages, stage_progress_pct. */
  run: {},
  /** { gpu, vram_used, vram_total } in GB, from the hardware event. */
  system: null,
  /** The raw hardware event ({ gpus, logical_cpu_count }). */
  hardware: null,
  /** The active job's progress ({ frame, total_frames, fps, stage }). */
  job: null,
}));

export function publishHardware(hardware) {
  if (!hardware) return;
  const gpu = hardware.gpus?.[0];
  const system = gpu ? {
    gpu: gpu.name,
    vram_total: gpu.total_vram_mib / 1024,
    vram_used: Math.max(0, (gpu.total_vram_mib - gpu.free_vram_mib) / 1024),
    cpus: hardware.logical_cpu_count,
  } : { cpus: hardware.logical_cpu_count };
  useTelemetryStore.setState({ hardware, system });
}

export const publishRun = (run) => useTelemetryStore.setState({ run: run || {} });
export const publishJob = (job) => useTelemetryStore.setState({ job: job || null });

/** Render progress in one shape for the status bar, terminal and title. */
export function selectRenderProgress(s) {
  const job = s.job;
  const done = Number(job?.frame) || 0;
  const total = Number(job?.total_frames) || 0;
  const fpsNow = Number.isFinite(Number(s.run?.fps)) && Number(s.run?.fps) > 0 ? Number(s.run.fps) : (Number(job?.fps) || null);
  const eta = Number(s.run?.eta_seconds);
  const etaMs = Number.isFinite(eta) && eta > 0 ? eta * 1000 : (total && fpsNow ? ((total - done) / fpsNow) * 1000 : 0);
  return {
    label: String(job?.stage || s.run?.stage || 'render').replaceAll('_', ' '),
    done, total, fpsNow, etaMs,
    fraction: total ? Math.max(0, Math.min(1, done / total)) : 0,
  };
}
export const selectProg = (s) => selectRenderProgress(s).fraction;
