import React, { useEffect, useState } from 'react';
import { Eye, Power } from 'lucide-react';
import { PIPELINE_NODES, PIPELINE_ALT_NODES } from '@v1/components/workstation/pipeline';
import { api } from '@v1/api';
import { useStudio } from '../../engine/studio';
import { useRun } from '../../engine/run';
import { Section, RSwitch } from './ui';

// The 3D pipeline as stages: click one to solo its buffer in the viewport, bypass the enhancer or the colour
// transfer, and see which models the engine has actually loaded (GET /pipeline/status).

const NONE = [];
const BYPASS = { restorer: 'restorer', swap: null, matte: null };
const STAGE_COLORS = ['#60a5fa', '#a78bfa', '#f472b6', '#fbbf24', '#f43f5e', '#34d399', '#22d3ee', '#ffffff'];

export default function PipelinePanel() {
  const solo = useStudio((s) => (s.previewMode === 'stages' ? s.soloNode || 'final' : null));
  const bypass = useStudio((s) => s.parameters.bypass) || NONE;
  const live = useStudio((s) => s.liveSwap);
  const processing = useRun((r) => r.progress.processing);
  const [status, setStatus] = useState(null);
  useEffect(() => {
    let alive = true;
    const load = () => api('/pipeline/status').then((v) => { if (alive) setStatus(v); }).catch(() => {});
    load();
    const h = setInterval(load, processing ? 2000 : 8000);
    return () => { alive = false; clearInterval(h); };
  }, [processing]);
  const sel = status?.selected || {};
  const active = status?.active || {};
  return (
    <Section id="pipeline" title="3D pipeline" accent={solo ? `solo ${solo}` : undefined} defaultOpen={false}>
      <RSwitch label="Live swap preview" checked={live} onChange={(v) => useStudio.getState().setLiveSwap(v)} hint="Off = the viewport shows raw frames only (frees the GPU while you edit)" testId="live-swap" />
      <ol className="space-y-1" data-testid="pipeline-stages">
        {PIPELINE_NODES.map((n, i) => {
          const alt = PIPELINE_ALT_NODES.find((a) => a.parent === n.id);
          const by = BYPASS[n.id];
          const off = by && bypass.includes(by);
          return (
            <li key={n.id} className={`flex items-center gap-2 rounded-lg border px-2 py-1.5 ${solo === n.id ? 'border-[var(--accent)] bg-white/[0.04]' : 'border-[var(--rule)]'}`}>
              <span className="grid h-5 w-5 shrink-0 place-items-center rounded font-mono text-[10px] text-black" style={{ background: STAGE_COLORS[i] }}>{i + 1}</span>
              <button type="button" className="min-w-0 flex-1 text-left" title={n.note} onClick={() => useStudio.getState().setSolo(solo === n.id ? null : n.id)}>
                <span className={`block truncate text-[12px] ${off ? 'text-[var(--fg-faint)] line-through' : 'text-white'}`}>{n.label}</span>
              </button>
              {alt && <button type="button" className={`chip !h-6 ${solo === alt.id ? 'on' : ''}`} title={alt.note} onClick={() => useStudio.getState().setSolo(alt.id)}>{alt.short}</button>}
              {(n.id === 'restorer' || n.id === 'lighting') && (
                <button type="button" className={`btn btn-ghost btn-sm btn-icon ${off ? 'text-[var(--warn)]' : ''}`} aria-pressed={!!off}
                  title={n.id === 'restorer' ? (off ? 'Enhancer bypassed: click to enable' : 'Bypass the enhancer') : (bypass.includes('color') ? 'Colour transfer bypassed: click to enable' : 'Bypass the colour transfer')}
                  onClick={() => useStudio.getState().toggleBypass(n.id === 'restorer' ? 'restorer' : 'color')}><Power size={12} /></button>
              )}
              <button type="button" className={`btn btn-ghost btn-sm btn-icon ${solo === n.id ? 'text-[var(--accent-2)]' : ''}`} aria-label={`Solo ${n.label}`} title="Solo this buffer in the viewport"
                onClick={() => useStudio.getState().setSolo(n.id)}><Eye size={12} /></button>
            </li>
          );
        })}
      </ol>
      {bypass.includes('color') && <div className="st-note st-note-warn">Colour transfer is bypassed.</div>}
      {status && (
        <div className="st-stats" data-testid="pipeline-models">
          <span>swapper {active.swapper?.model_id || sel.swapper_model || '—'}{active.swapper ? ' ●' : ''}</span>
          <span>detector {active.detector?.model_id || sel.detector_model || '—'}{active.detector ? ' ●' : ''}</span>
          <span>enhancer {active.enhancer?.model_id || sel.enhancer_model || '—'}{active.enhancer ? ' ●' : ''}</span>
          {status.pipeline?.engine_state && <span>engine {String(status.pipeline.engine_state).toLowerCase()}</span>}
        </div>
      )}
    </Section>
  );
}
