import React, { useEffect, useRef, useState } from 'react';
import { FolderOpen, Download, Upload, FilePlus2, AlertTriangle, CheckCircle2, Loader2 } from 'lucide-react';
import { useStudio } from '../engine/studio';
import { notify } from '../ui/controls';
import { ScreenHead, Empty, SearchBox, ReloadButton, when } from './common';

// Saved projects: the full JobRequest (target, mappings, every workstation parameter, export options), the
// engine settings it was made with, and the checkpoint of its last render. Opening one restores all of it.

const base = (p) => String(p || '').split(/[\\/]/).pop();

export default function Projects() {
  const projects = useStudio((s) => s.projects);
  const current = useStudio((s) => s.project);
  const busy = useStudio((s) => s.busy);
  const [q, setQ] = useState('');
  const [loading, setLoading] = useState(false);
  const input = useRef(null);
  const reload = async () => { setLoading(true); try { await useStudio.getState().refreshProjects(); } finally { setLoading(false); } };
  useEffect(() => { void reload(); }, []);
  const list = (Array.isArray(projects) ? projects : []).filter((p) => !q || `${p.name} ${p.request?.target_path}`.toLowerCase().includes(q.toLowerCase()))
    .sort((a, b) => String(b.saved_at).localeCompare(String(a.saved_at)));
  const open = (id) => useStudio.getState().openProject(id).then(() => { window.location.hash = '#/studio'; }).catch((e) => notify(e.message, 'error'));
  return (
    <div className="mx-auto max-w-6xl" data-testid="screen-projects">
      <ScreenHead title="Projects" sub="A project is a render recipe: target, who becomes whom, every 3D and compositing setting, the export options and the engine settings it used.">
        <SearchBox value={q} onChange={setQ} placeholder="Filter projects" />
        <button type="button" className="btn btn-sm" onClick={() => { useStudio.getState().newProject(); window.location.hash = '#/studio'; }}><FilePlus2 size={13} /> New</button>
        <button type="button" className="btn btn-sm" onClick={() => input.current?.click()} disabled={!!busy}><Upload size={13} /> Import .json</button>
        <ReloadButton onClick={reload} loading={loading} />
        <input ref={input} type="file" accept="application/json,.json" className="hidden" onChange={(e) => { void useStudio.getState().importProject(e.target.files?.[0]); e.target.value = ''; }} />
      </ScreenHead>
      {!list.length ? (
        <Empty icon={FolderOpen} title={projects?.length ? 'No project matches' : 'No saved projects'}>Save from the Studio's Render panel (Ctrl S). Every render also saves its project.</Empty>
      ) : (
        <div className="grid gap-2 md:grid-cols-2" data-testid="project-list">
          {list.map((p) => {
            const missing = p.missing_inputs?.length;
            return (
              <div key={p.project_id} className={`panel p-3 ${current?.project_id === p.project_id ? 'ring-1 ring-[var(--accent)]' : ''}`} data-testid={`project-${p.project_id}`}>
                <div className="flex items-start gap-3">
                  <img src={`/api/v1/media/frame?${new URLSearchParams({ path: p.request?.target_path || '', frame_index: String(Math.round((p.preview?.timestamp || 0) * 30)), max_size: '200' })}`}
                    alt="" className="h-16 w-28 shrink-0 rounded-md bg-black object-cover" onError={(e) => { e.currentTarget.style.visibility = 'hidden'; }} />
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-[13.5px] font-semibold text-white">{p.name}</div>
                    <div className="truncate font-mono text-[11px] text-[var(--fg-dim)]" title={p.request?.target_path}>{base(p.request?.target_path)}</div>
                    <div className="mt-0.5 font-mono text-[10.5px] text-[var(--fg-faint)]">
                      {(p.request?.face_mappings || []).length} mapping(s) · rev {p.revision ?? 0} · {when(p.saved_at)}
                      {p.last_completed_frame ? ` · checkpoint f${p.last_completed_frame}` : ''}
                    </div>
                    {missing ? <div className="mt-1 text-[11px] text-[var(--warn)]"><AlertTriangle size={11} className="mr-1 inline" />{missing} input(s) missing</div>
                      : p.inputs_verified ? <div className="mt-1 text-[11px] text-[var(--ok)]"><CheckCircle2 size={11} className="mr-1 inline" />inputs verified</div> : null}
                  </div>
                </div>
                <div className="mt-2 flex gap-1.5">
                  <button type="button" className="btn btn-sm btn-primary" disabled={!!busy} onClick={() => open(p.project_id)}>{busy === 'Opening the project' ? <Loader2 size={13} className="animate-spin" /> : <FolderOpen size={13} />} Open</button>
                  <a className="btn btn-sm" href={`/api/v1/projects/${p.project_id}/download`} download><Download size={13} /> Export</a>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
