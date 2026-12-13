import React, { useState } from 'react';
import { Cpu, MemoryStick, Gauge, Eraser, FileDown, CheckCircle2, AlertTriangle, XCircle, Activity, Film } from 'lucide-react';
import { post } from '@v1/api';
import { useStudio } from '../engine/studio';
import { useTelemetryStore } from '../engine/telemetry';
import { notify } from '../ui/controls';
import { Panel } from '../fx/effects';
import { ScreenHead, Stat, useFetch, ReloadButton } from './common';

// The machine and the engine: GPUs and VRAM (live), execution providers, TensorRT, the environment
// health card (ffmpeg / NVENC / folders), the 3-stage pipeline state, feature gates, and VRAM purge.

const ok = (s) => /VERIFIED|HEALTHY|OK|READY/i.test(String(s || ''));
const Icon = ({ state }) => (ok(state) ? <CheckCircle2 size={13} className="text-[var(--ok)]" /> : /MISSING|FAIL|ERROR/i.test(String(state)) ? <XCircle size={13} className="text-[var(--danger)]" /> : <AlertTriangle size={13} className="text-[var(--warn)]" />);

export default function System() {
  const hw = useFetch('/system/hardware', { interval: 5000 });
  const health = useFetch('/system/environment-health');
  const status = useFetch('/pipeline/status', { interval: 3000 });
  const caps = useStudio((s) => s.caps);
  const config = useStudio((s) => s.config);
  const live = useTelemetryStore((s) => s.system);
  const [purging, setPurging] = useState(false);
  const h = hw.data;
  const gpus = h?.gpus || [];
  const trt = caps?.workstation?.tensorrt_mixed_precision;
  const features = caps?.workstation?.features || {};
  const pipe = status.data?.pipeline;
  const env = health.data || {};
  const purge = async () => {
    setPurging(true);
    try { const r = await post('/system/purge-vram', {}); notify(r?.freed_mib != null ? `Freed ${r.freed_mib} MiB` : 'VRAM purged'); hw.reload(); } catch (e) { notify(e.message, 'error'); } finally { setPurging(false); }
  };
  return (
    <div className="mx-auto max-w-7xl" data-testid="screen-system">
      <ScreenHead title="System" sub="What this machine offers the engine, measured locally.">
        <a className="btn btn-sm" href="/api/v1/system/diagnostics-report" download><FileDown size={13} /> Diagnostics report</a>
        <button type="button" className="btn btn-sm" disabled={purging} onClick={purge} data-testid="purge-vram"><Eraser size={13} /> Purge VRAM</button>
        <ReloadButton onClick={() => { hw.reload(); health.reload(); }} loading={hw.loading && !h} />
      </ScreenHead>

      <div className="mb-3 grid grid-cols-2 gap-2 md:grid-cols-4 xl:grid-cols-6">
        <Stat label="GPU" value={gpus[0]?.name?.replace('NVIDIA GeForce ', '') || 'none'} sub={gpus[0] ? `driver ${gpus[0].driver_version} · sm ${gpus[0].compute_capability}` : 'CPU only'} />
        <Stat label="VRAM free" value={gpus[0] ? `${(gpus[0].free_vram_mib / 1024).toFixed(1)} GB` : '—'} sub={gpus[0] ? `of ${(gpus[0].total_vram_mib / 1024).toFixed(1)} GB · budget ${(gpus[0].effective_vram_budget_mib / 1024).toFixed(1)} GB` : ''} />
        <Stat label="VRAM used (live)" value={live?.vram_used != null ? `${live.vram_used.toFixed(1)} GB` : '—'} sub={live?.vram_total ? `of ${live.vram_total.toFixed(1)} GB · socket telemetry` : 'waiting for telemetry'} />
        <Stat label="CPU" value={h ? `${h.physical_cpu_count}c / ${h.logical_cpu_count}t` : '—'} sub={h?.os ? `${h.os.system} ${h.os.release}` : ''} />
        <Stat label="RAM free" value={h ? `${(h.system_ram_available_mib / 1024).toFixed(1)} GB` : '—'} sub={h ? `of ${(h.system_ram_total_mib / 1024).toFixed(1)} GB` : ''} />
        <Stat label="Provider" value={(config?.preferred_provider || '').replace('ExecutionProvider', '') || '—'} sub={trt?.active ? `TensorRT ${trt.active_provider ? 'active' : ''}` : `precision ${config?.precision_policy || 'auto'}`} tone={trt?.active ? 'ok' : undefined} />
      </div>

      <div className="grid gap-3 lg:grid-cols-2">
        <Panel title={<span className="flex items-center gap-2"><Cpu size={14} /> Execution providers</span>}>
          <div className="flex flex-wrap gap-1.5">{(h?.advertised_providers || []).map((p) => <span key={p} className={`chip ${p === config?.preferred_provider ? 'on' : ''}`}>{p.replace('ExecutionProvider', '')}</span>)}</div>
          <div className="mt-2 font-mono text-[11px] text-[var(--fg-faint)]">probe {String(h?.provider_probe_state || '…').toLowerCase()} · hardware profile {caps?.workstation?.resolved_hardware_profile || caps?.workstation?.active_hardware_profile || '—'}</div>
          {gpus.map((g) => (
            <div key={g.index} className="mt-3">
              <div className="flex justify-between text-[12px]"><span className="text-white">GPU {g.index} · {g.name}</span><span className="font-mono text-[var(--fg-dim)]">{Math.round(g.total_vram_mib - g.free_vram_mib)} / {g.total_vram_mib} MiB</span></div>
              <div className="bar mt-1"><i style={{ width: `${((g.total_vram_mib - g.free_vram_mib) / g.total_vram_mib) * 100}%` }} /></div>
            </div>
          ))}
        </Panel>

        <Panel title={<span className="flex items-center gap-2"><Activity size={14} /> Render pipeline</span>} accent={pipe?.engine_state ? String(pipe.engine_state).toLowerCase() : undefined}>
          {pipe ? (
            <div className="space-y-2">
              {Object.entries(pipe.stages || {}).map(([k, v]) => (
                <div key={k} className="flex items-center justify-between rounded-lg border border-[var(--rule)] px-2.5 py-1.5 text-[12px]">
                  <span className="text-white">{k.replace(/^STAGE_\d_/, '').replaceAll('_', ' ').toLowerCase()}</span>
                  <span className={`font-mono text-[11px] ${v === 'DONE' || v === 'COMPLETE' ? 'text-[var(--ok)]' : v === 'RUNNING' ? 'text-[var(--accent-2)]' : 'text-[var(--fg-faint)]'}`}>{String(v).toLowerCase()}</span>
                </div>
              ))}
              <div className="st-stats">
                <span>{pipe.fps ? `${pipe.fps.toFixed(1)} fps` : 'idle'}</span>
                {pipe.eta_seconds != null && <span>eta {Math.round(pipe.eta_seconds)} s</span>}
                {pipe.skipped_frames_pct != null && <span>skipped {pipe.skipped_frames_pct.toFixed(1)}%</span>}
                {pipe.engine_label && <span>{pipe.engine_label}</span>}
                {pipe.engine_precision && <span>{pipe.engine_precision}</span>}
              </div>
            </div>
          ) : <div className="bar indeterminate"><i /></div>}
        </Panel>

        <Panel title={<span className="flex items-center gap-2"><Film size={14} /> Environment health</span>} accent={env.status ? String(env.status).toLowerCase() : undefined}>
          <div className="space-y-1.5 text-[12px]">
            {Object.entries(env).filter(([, v]) => v && typeof v === 'object' && !Array.isArray(v)).map(([k, v]) => (
              <div key={k} className="flex items-start gap-2">
                <Icon state={v.status || (v.path ? 'VERIFIED' : 'UNKNOWN')} />
                <span className="w-28 shrink-0 font-mono text-[11px] text-[var(--fg-dim)]">{k}</span>
                <span className="min-w-0 flex-1 break-all text-[11.5px] text-[var(--fg-faint)]">
                  {v.status ? `${String(v.status).toLowerCase()} · ` : ''}{v.path || ''}
                  {v.nvenc_encoders?.length ? ` · nvenc ${v.nvenc_encoders.join(', ')}` : ''}
                  {v.nvdec_decoders?.length ? ` · nvdec ${v.nvdec_decoders.length}` : ''}
                </span>
              </div>
            ))}
            {health.error && <div className="st-note st-note-warn">{health.error}</div>}
          </div>
        </Panel>

        <Panel title={<span className="flex items-center gap-2"><Gauge size={14} /> Engine features</span>}>
          <div className="grid grid-cols-2 gap-1.5">
            {Object.entries(features).map(([k, v]) => (
              <div key={k} className="flex items-center gap-1.5 text-[12px]" title={v.reason || ''}>
                {v.enabled ? <CheckCircle2 size={13} className="text-[var(--ok)]" /> : <XCircle size={13} className="text-[var(--fg-faint)]" />}
                <span className={v.enabled ? 'text-white' : 'text-[var(--fg-faint)]'}>{k.replaceAll('_', ' ')}</span>
              </div>
            ))}
          </div>
          <div className="mt-3 font-mono text-[11px] text-[var(--fg-faint)]">
            <MemoryStick size={11} className="mr-1 inline" />uploads up to {caps?.workstation?.max_asset_bytes ? `${Math.round(caps.workstation.max_asset_bytes / (1 << 30))} GB` : '—'} · models {caps?.models?.length ?? '—'} · downloads {String(caps?.automatic_model_download_state || '').toLowerCase()}
          </div>
        </Panel>
      </div>
    </div>
  );
}
