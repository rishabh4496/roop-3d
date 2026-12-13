import React, { useState } from 'react';
import { Play, Pause, Square, Save, Loader2, CheckCircle2, AlertTriangle, Film, Download, RotateCcw } from 'lucide-react';
import { useShallow } from 'zustand/react/shallow';
import { useStudio, readinessOf, fpsOf, framesOf } from '../engine/studio';
import { useRun, ACTIVE, PAUSED, WAITING } from '../engine/run';
import { useTelemetryStore, selectRenderProgress } from '../engine/telemetry';
import { notify } from '../ui/controls';
import { Section } from './panels/ui';

const eta = (ms) => {
  if (!Number.isFinite(ms) || ms <= 0) return '—';
  const s = Math.round(ms / 1000);
  return s >= 3600 ? `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m` : s >= 60 ? `${Math.floor(s / 60)}m ${s % 60}s` : `${s}s`;
};

/** Start / pause / resume / cancel for the current render (also used by the top bar). */
export function RunControls({ compact = false }) {
  const why = useStudio(readinessOf);
  const busy = useStudio((s) => s.busy);
  const progress = useRun((r) => r.progress);
  const [starting, setStarting] = useState(false);
  const job = progress.job;
  const start = async () => {
    setStarting(true);
    try { await useStudio.getState().render(); } catch (e) { notify(e.message, 'error'); } finally { setStarting(false); }
  };
  const control = (action) => useRun.getState().control(job, action).catch((e) => notify(e.message, 'error'));
  if (job && (ACTIVE.includes(job.state) || PAUSED.includes(job.state))) {
    return (
      <div className="flex items-center gap-1.5" data-testid="run-controls">
        {job.state === 'paused' || job.state === 'interrupted'
          ? <button type="button" className="btn btn-sm btn-primary" onClick={() => control('resume')} data-testid="run-resume"><Play size={13} /> Resume</button>
          : <button type="button" className="btn btn-sm" disabled={job.state === 'pausing' || job.state === 'cancelling'} onClick={() => control('pause')} data-testid="run-pause"><Pause size={13} /> {job.state === 'pausing' ? 'Pausing…' : 'Pause'}</button>}
        <button type="button" className="btn btn-sm btn-danger" disabled={job.state === 'cancelling'} onClick={() => control('cancel')} data-testid="run-cancel"><Square size={12} /> {compact ? '' : 'Cancel'}</button>
      </div>
    );
  }
  return (
    <button type="button" className={`btn ${compact ? 'btn-sm' : ''} btn-primary`} disabled={!!why || starting || !!busy} title={why || 'Render the video with the current settings (Ctrl Enter)'}
      onClick={start} data-testid="run-start">
      {starting ? <Loader2 size={14} className="animate-spin" /> : <Play size={14} />} Render
    </button>
  );
}

export default function RunDeck() {
  const { why, projectName, project, target, trimStart, trimEnd } = useStudio(useShallow((s) => ({ why: readinessOf(s), projectName: s.projectName, project: s.project, target: s.target, trimStart: s.trimStart, trimEnd: s.trimEnd })));
  const progress = useRun((r) => r.progress);
  const jobs = useRun((r) => r.jobs);
  const etaMs = useTelemetryStore((s) => selectRenderProgress(s).etaMs);
  const job = progress.job;
  const live = job && (ACTIVE.includes(job.state) || PAUSED.includes(job.state));
  const waiting = jobs.filter((j) => WAITING.includes(j.state)).length;
  const lastDone = project && jobs.filter((j) => j.project_id === project.project_id && (j.state === 'succeeded' || j.state === 'failed'))
    .sort((a, b) => String(b.updated_at).localeCompare(String(a.updated_at)))[0];
  const fps = target ? fpsOf(target) : 30;
  const total = target ? framesOf(target) : 0;
  const span = target ? Math.max(1, Math.round(((trimEnd ?? total / fps) - (trimStart || 0)) * fps)) : 0;
  const pct = progress.total ? Math.min(100, (progress.frame / progress.total) * 100) : 0;
  const stages = job?.progress?.stage_timings_ms || {};
  return (
    <Section id="render" title="Render" beam={!!live && !progress.paused} accent={live ? `${Math.round(pct)}%` : waiting ? `${waiting} queued` : undefined}>
      <div className="flex items-center gap-2">
        <input className="input !h-8 min-w-0 flex-1 !text-[12.5px]" value={projectName} onChange={(e) => useStudio.getState().setProjectName(e.target.value)} aria-label="Project name" data-testid="project-name" />
        <button type="button" className="btn btn-sm btn-icon" title={project ? `Save (revision ${project.revision})` : 'Save as a project (Ctrl S)'} aria-label="Save project"
          disabled={!!why} onClick={() => useStudio.getState().saveProject().catch((e) => notify(e.message, 'error'))} data-testid="project-save"><Save size={14} /></button>
      </div>
      {live ? (
        <div className="space-y-2" data-testid="run-progress">
          <div className="flex items-baseline justify-between font-mono text-[11.5px]">
            <span className="text-white">{String(progress.stage).replaceAll('_', ' ')}</span>
            <span className="text-[var(--accent-2)] tnum">{progress.frame}/{progress.total || '?'} · {progress.fps ? progress.fps.toFixed(1) : '—'} fps</span>
          </div>
          <div className="bar"><i style={{ width: `${pct}%` }} /></div>
          <div className="flex justify-between font-mono text-[10.5px] text-[var(--fg-faint)]">
            <span>ETA {eta(etaMs)}</span>
            {job.progress?.advisory && <span className="text-[var(--warn)]">{job.progress.advisory}</span>}
            <span>{job.job_id.slice(0, 8)}</span>
          </div>
          {Object.keys(stages).length > 0 && (
            <ul className="st-stages">
              {Object.entries(stages).slice(0, 8).map(([k, v]) => (
                <li key={k}><span className="truncate">{k.replace(/_ms$/, '').replaceAll('_', ' ')}</span><span className="st-lat"><i style={{ width: `${Math.min(100, v / 2)}%`, '--c': 'var(--accent-2)' }} /></span><span className="font-mono">{Math.round(v)}ms</span></li>
              ))}
            </ul>
          )}
          <RunControls />
        </div>
      ) : (
        <>
          <div className="flex items-center gap-2">
            <RunControls />
            <span className="min-w-0 flex-1 text-[11.5px] text-[var(--fg-dim)]">
              {why ? <span className="text-[var(--warn)]"><AlertTriangle size={12} className="mr-1 inline" />{why}</span> : <>{span.toLocaleString()} frames · {target?.probe?.width}×{target?.probe?.height}</>}
            </span>
          </div>
          {lastDone && (
            <div className={`st-note ${lastDone.state === 'failed' ? 'st-note-warn' : ''}`} data-testid="last-run">
              {lastDone.state === 'failed' ? <AlertTriangle size={13} /> : <CheckCircle2 size={13} className="text-[var(--ok)]" />}
              <span className="min-w-0 flex-1">
                {lastDone.state === 'failed'
                  ? <>Last render failed: {lastDone.failure?.message || lastDone.failure?.code}</>
                  : <>Last render: {lastDone.output?.frames} frames{lastDone.output?.passes && Object.keys(lastDone.output.passes).length ? ` + ${Object.keys(lastDone.output.passes).length} passes` : ''}</>}
                <span className="mt-1 flex gap-1.5">
                  {lastDone.state === 'succeeded' && lastDone.output?.baked_video && (
                    <>
                      <button type="button" className="chip" onClick={() => window.dispatchEvent(new CustomEvent('roop:open-output', { detail: lastDone.job_id }))}><Film size={11} /> Watch</button>
                      <a className="chip" href={`/api/v1/jobs/${lastDone.job_id}/artifacts/video`} download><Download size={11} /> Video</a>
                    </>
                  )}
                  {lastDone.state === 'failed' && <button type="button" className="chip" onClick={() => useStudio.getState().openJob(lastDone)}><RotateCcw size={11} /> Load its settings</button>}
                </span>
              </span>
            </div>
          )}
        </>
      )}
    </Section>
  );
}
