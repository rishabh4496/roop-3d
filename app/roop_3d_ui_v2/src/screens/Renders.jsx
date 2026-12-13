import React, { useEffect, useMemo, useState } from 'react';
import { Play, Pause, Square, Film, Download, FileJson, RotateCcw, Clock, CheckCircle2, AlertTriangle, Loader2, ListVideo, X } from 'lucide-react';
import { useRun, ACTIVE, PAUSED, WAITING } from '../engine/run';
import { useStudio } from '../engine/studio';
import { notify } from '../ui/controls';
import { Panel } from '../fx/effects';
import { ScreenHead, Empty, Stat, when, ReloadButton } from './common';

// Renders: the job queue (live progress, pause / resume / cancel) and every finished output, playable in
// place, downloadable with its manifest, or loaded back into the Studio with the exact settings it used.

const TONE = { succeeded: 'text-[var(--ok)]', failed: 'text-[var(--danger)]', cancelled: 'text-[var(--fg-faint)]', paused: 'text-[var(--warn)]', interrupted: 'text-[var(--warn)]' };
const base = (p) => String(p || '').split(/[\\/]/).pop();

export default function Renders() {
  const jobs = useRun((r) => r.jobs);
  const caps = useStudio((s) => s.caps);
  const controls = caps?.workstation?.job_controls || {};
  const [filter, setFilter] = useState('all');
  const [watch, setWatch] = useState(null);
  const [loading, setLoading] = useState(false);
  useEffect(() => {
    const on = (e) => setWatch(e.detail);
    window.addEventListener('roop:open-output', on);
    return () => window.removeEventListener('roop:open-output', on);
  }, []);
  const sorted = useMemo(() => [...jobs].sort((a, b) => String(b.created_at).localeCompare(String(a.created_at))), [jobs]);
  const shown = sorted.filter((j) => filter === 'all' || (filter === 'active' ? [...ACTIVE, ...PAUSED, ...WAITING].includes(j.state) : filter === 'done' ? j.state === 'succeeded' : j.state === 'failed' || j.state === 'cancelled'));
  const count = (pred) => jobs.filter(pred).length;
  const can = (job, action) => (controls[action] || { pause: ['queued', 'preparing', 'running'], resume: ['paused', 'interrupted'], cancel: ['queued', 'preparing', 'running', 'pausing', 'paused', 'interrupted'] }[action]).includes(job.state);
  const act = (job, action) => useRun.getState().control(job, action).catch((e) => notify(e.message, 'error'));
  const watched = jobs.find((j) => j.job_id === watch);
  const reload = async () => { setLoading(true); try { await useRun.getState().refreshJobs(); } finally { setLoading(false); } };

  return (
    <div className="mx-auto max-w-7xl" data-testid="screen-renders">
      <ScreenHead title="Renders" sub="Every render job: queued, running, paused, finished. Outputs are verified by SHA-256 before they are served.">
        <div className="st-seg" role="radiogroup" aria-label="Filter jobs">
          {[['all', 'All'], ['active', 'Active'], ['done', 'Done'], ['failed', 'Failed']].map(([v, l]) => <button key={v} type="button" role="radio" aria-checked={filter === v} onClick={() => setFilter(v)}>{l}</button>)}
        </div>
        <ReloadButton onClick={reload} loading={loading} />
      </ScreenHead>
      <div className="mb-3 grid grid-cols-2 gap-2 md:grid-cols-4">
        <Stat label="Running" value={count((j) => ACTIVE.includes(j.state))} tone={count((j) => ACTIVE.includes(j.state)) ? 'ok' : undefined} />
        <Stat label="Queued / paused" value={count((j) => WAITING.includes(j.state) || PAUSED.includes(j.state))} />
        <Stat label="Finished" value={count((j) => j.state === 'succeeded')} />
        <Stat label="Failed" value={count((j) => j.state === 'failed')} tone={count((j) => j.state === 'failed') ? 'bad' : undefined} />
      </div>

      {watched && (
        <Panel title={<span className="flex items-center gap-2"><Film size={14} /> {base(watched.output?.output_path) || watched.job_id.slice(0, 8)}</span>} className="mb-3"
          actions={<button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Close player" onClick={() => setWatch(null)}><X size={14} /></button>}>
          <video key={watched.job_id} controls autoPlay preload="metadata" className="max-h-[62vh] w-full rounded-lg bg-black" src={`/api/v1/jobs/${watched.job_id}/artifacts/video`} data-testid="output-player" />
          <div className="mt-2 flex flex-wrap gap-2 font-mono text-[11px] text-[var(--fg-faint)]">
            <span>{watched.output?.frames} frames</span><span>audio {watched.output?.audio_policy}</span>
            <span title={watched.output?.output_sha256}>sha256 {String(watched.output?.output_sha256 || '').slice(0, 12)}…</span>
          </div>
        </Panel>
      )}

      {!shown.length ? (
        <Empty icon={ListVideo} title={jobs.length ? 'No job matches this filter' : 'No renders yet'}>Set up a swap in the Studio and press Render. Jobs survive restarts: an interrupted one can be resumed here.</Empty>
      ) : (
        <div className="space-y-2" data-testid="job-list">
          {shown.map((job) => {
            const p = job.progress || {};
            const pct = p.total_frames ? Math.min(100, (p.frame / p.total_frames) * 100) : 0;
            const live = ACTIVE.includes(job.state) || PAUSED.includes(job.state);
            const req = job.request || {};
            return (
              <div key={job.job_id} className="panel p-3" data-testid={`job-${job.job_id}`}>
                <div className="flex flex-wrap items-center gap-3">
                  <span className={`grid h-9 w-9 place-items-center rounded-lg bg-white/[0.04] ${TONE[job.state] || 'text-[var(--accent-2)]'}`}>
                    {job.state === 'succeeded' ? <CheckCircle2 size={17} /> : job.state === 'failed' ? <AlertTriangle size={17} /> : ACTIVE.includes(job.state) ? <Loader2 size={17} className="animate-spin" /> : <Clock size={17} />}
                  </span>
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-[13px] font-semibold text-white" title={req.target_path}>{base(req.target_path)} <span className="font-mono text-[11px] font-normal text-[var(--fg-faint)]">{job.job_id.slice(0, 8)}</span></div>
                    <div className="font-mono text-[11px] text-[var(--fg-dim)]">
                      <span className={TONE[job.state] || 'text-[var(--accent-2)]'}>{job.state}</span>
                      {' · '}{(req.face_mappings || []).length} mapping{(req.face_mappings || []).length === 1 ? '' : 's'} · {req.engine_id}{req.swapper_model_id ? ` · ${req.swapper_model_id}` : ''}
                      {' · '}{when(job.created_at)}
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {can(job, 'pause') && <button type="button" className="btn btn-sm" onClick={() => act(job, 'pause')}><Pause size={13} /> Pause</button>}
                    {can(job, 'resume') && <button type="button" className="btn btn-sm btn-primary" onClick={() => act(job, 'resume')}><Play size={13} /> Resume</button>}
                    {can(job, 'cancel') && <button type="button" className="btn btn-sm btn-danger" onClick={() => act(job, 'cancel')}><Square size={12} /> Cancel</button>}
                    {job.state === 'succeeded' && job.output?.baked_video && <button type="button" className="btn btn-sm btn-primary" onClick={() => setWatch(job.job_id)} data-testid="job-watch"><Film size={13} /> Watch</button>}
                    {job.state === 'succeeded' && job.output?.baked_video && <a className="btn btn-sm" href={`/api/v1/jobs/${job.job_id}/artifacts/video`} download><Download size={13} /> Video</a>}
                    {job.state === 'succeeded' && <a className="btn btn-sm btn-ghost" href={`/api/v1/jobs/${job.job_id}/artifacts/manifest`} download title="Render manifest"><FileJson size={13} /></a>}
                    <button type="button" className="btn btn-sm btn-ghost" title="Load this job's target and settings into the Studio" onClick={() => useStudio.getState().openJob(job).then(() => { window.location.hash = '#/studio'; }).catch((e) => notify(e.message, 'error'))}><RotateCcw size={13} /> Reopen</button>
                  </div>
                </div>
                {live && (
                  <div className="mt-2">
                    <div className="bar"><i style={{ width: `${pct}%` }} /></div>
                    <div className="mt-1 flex justify-between font-mono text-[10.5px] text-[var(--fg-faint)]">
                      <span>{String(p.stage || '').replaceAll('_', ' ')}</span>
                      <span>{p.frame}/{p.total_frames || '?'} · {p.fps ? `${p.fps.toFixed(1)} fps` : '—'}</span>
                    </div>
                  </div>
                )}
                {job.failure && <div className="st-note st-note-warn mt-2"><AlertTriangle size={13} /><span><b>{job.failure.code}</b> · {job.failure.message}{job.failure.recoverable ? ' (recoverable: resume it)' : ''}</span></div>}
                {job.output?.passes && Object.keys(job.output.passes).length > 0 && (
                  <div className="mt-2 flex flex-wrap gap-1">{Object.keys(job.output.passes).map((k) => <span key={k} className="chip">{k} pass</span>)}</div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
