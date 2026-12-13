import React, { Suspense, lazy, useEffect, useMemo, useRef, useState } from 'react';
import { Users, ImagePlus, Download, Trash2, Pencil, Check, X, Box, Loader2, CheckCircle2, Star } from 'lucide-react';
import { api, post } from '@v1/api';
import { useStudio, facesetThumbURL } from '../engine/studio';
import { notify } from '../ui/controls';
import { Panel } from '../fx/effects';
import { ScreenHead, Empty, SearchBox, useFetch } from './common';

const FlameMeshViewer = lazy(() => import('@v1/components/three/FlameMeshViewer'));

// The FaceSet library: every source identity, its stored views and their head poses, the 5×3 angle
// coverage the 3D reconstruction works from, and the identity asset (a textured 3D head) built from it.

const YAW = [['−75°', -91, -60], ['−45°', -60, -25], ['0°', -25, 25], ['+45°', 25, 60], ['+75°', 60, 91]];
const PITCH = [['Up', 10, 91], ['Level', -10, 10], ['Down', -91, -10]];
const binOf = (v, bins) => bins.findIndex(([, lo, hi]) => v >= lo && v < hi);

export default function Library() {
  const facesets = useStudio((s) => s.facesets);
  const rev = useStudio((s) => s.facesetRevision);
  const selectedSource = useStudio((s) => s.selectedSource);
  const busy = useStudio((s) => s.busy);
  const [q, setQ] = useState('');
  const [open, setOpen] = useState(selectedSource || facesets[0]?.faceset_id || '');
  const input = useRef(null);
  useEffect(() => { if (!facesets.some((f) => f.faceset_id === open)) setOpen(facesets[0]?.faceset_id || ''); }, [facesets, open]);
  const shown = facesets.filter((f) => !q || f.name.toLowerCase().includes(q.toLowerCase()));
  const current = facesets.find((f) => f.faceset_id === open);
  return (
    <div className="mx-auto max-w-7xl" data-testid="screen-library">
      <ScreenHead title="FaceSet library" sub="Source identities. Several photos from different angles build a better 3D FaceSet: the 3D pipeline picks the stored view closest to each target head pose.">
        <SearchBox value={q} onChange={setQ} placeholder="Filter FaceSets" />
        <button type="button" className="btn btn-sm btn-primary" disabled={!!busy} onClick={() => input.current?.click()} data-testid="library-add"><ImagePlus size={13} /> New from photos / .fsz</button>
        <input ref={input} type="file" multiple accept="image/*,.fsz" className="hidden" onChange={(e) => { void useStudio.getState().addFiles(e.target.files, 'source'); e.target.value = ''; }} />
      </ScreenHead>
      {busy && <div className="st-note mb-3"><Loader2 size={13} className="animate-spin" /> {busy}…</div>}
      {!facesets.length ? (
        <Empty icon={Users} title="No FaceSets yet">Add photos of one person (front, three-quarter and profile views are best) or import a .fsz FaceSet.</Empty>
      ) : (
        <div className="grid gap-3 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.25fr)]">
          <div className="grid content-start gap-2 [grid-template-columns:repeat(auto-fill,minmax(150px,1fr))]" data-testid="library-grid">
            {shown.map((f) => (
              <button key={f.faceset_id} type="button" onClick={() => setOpen(f.faceset_id)}
                className={`tile relative overflow-hidden p-1.5 text-left ${open === f.faceset_id ? 'ring-2 ring-[var(--accent)]' : ''}`} data-testid={`lib-${f.faceset_id}`}>
                <img src={facesetThumbURL(f.faceset_id, rev)} alt="" loading="lazy" className="aspect-square w-full rounded-lg bg-black object-cover" />
                <div className="mt-1.5 truncate text-[12.5px] font-semibold text-white">{f.name}</div>
                <div className="font-mono text-[10.5px] text-[var(--fg-faint)]">{f.item_count} view{f.item_count === 1 ? '' : 's'}</div>
                {selectedSource === f.faceset_id && <span className="badge badge-accent absolute left-2 top-2"><Star size={10} /> active</span>}
              </button>
            ))}
          </div>
          {current && <Detail key={current.faceset_id} faceset={current} active={selectedSource === current.faceset_id} />}
        </div>
      )}
    </div>
  );
}

function Detail({ faceset, active }) {
  const id = faceset.faceset_id;
  const [editing, setEditing] = useState(false);
  const [name, setName] = useState(faceset.name);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const views = useFetch(`/facesets/${id}/views`);
  const asset = useFetch(`/facesets/${id}/identity-asset`);
  const [building, setBuilding] = useState(false);
  const [mesh, setMesh] = useState(null);
  const [meshBusy, setMeshBusy] = useState(false);
  const list = Array.isArray(views.data) ? views.data : [];
  const grid = useMemo(() => {
    const g = PITCH.map(() => YAW.map(() => 0));
    for (const v of list) {
      const x = binOf(v.yaw, YAW); const y = binOf(-v.pitch, PITCH);
      if (x >= 0 && y >= 0) g[y][x] += 1;
    }
    return g;
  }, [list]);
  const filled = grid.flat().filter(Boolean).length;
  const cov = asset.data?.coverage;
  const state = asset.data?.state;
  const rename = async () => {
    try { await useStudio.getState().renameFaceset(id, name.trim()); setEditing(false); notify('Renamed'); } catch (e) { notify(e.message, 'error'); }
  };
  const build = async () => {
    setBuilding(true);
    try { await post(`/facesets/${id}/identity-asset`, {}); asset.reload(); notify('3D identity asset built'); } catch (e) { notify(e.message, 'error'); } finally { setBuilding(false); }
  };
  const showMesh = async () => {
    if (mesh) { setMesh(null); return; }
    setMeshBusy(true);
    try { setMesh(await api(`/facesets/${id}/identity-asset/mesh`)); } catch (e) { notify(e.message, 'error'); } finally { setMeshBusy(false); }
  };
  return (
    <Panel data-testid="library-detail" title={editing ? (
      <span className="flex items-center gap-1.5">
        <input className="input !h-7 w-56 !text-[13px]" value={name} autoFocus onChange={(e) => setName(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') void rename(); if (e.key === 'Escape') setEditing(false); }} aria-label="FaceSet name" />
        <button type="button" className="btn btn-sm btn-icon" aria-label="Save name" onClick={rename} disabled={!name.trim()}><Check size={13} /></button>
        <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Cancel" onClick={() => setEditing(false)}><X size={13} /></button>
      </span>
    ) : faceset.name} accent={`${faceset.item_count} views`}
    actions={!editing && <>
      <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Rename" title="Rename" onClick={() => setEditing(true)}><Pencil size={13} /></button>
      <a className="btn btn-ghost btn-sm btn-icon" aria-label="Download .fsz" title="Download as .fsz" href={`/api/v1/facesets/${id}/download`} download><Download size={13} /></a>
      {confirmDelete
        ? <><button type="button" className="btn btn-sm btn-danger" onClick={() => useStudio.getState().deleteFaceset(id).catch((e) => notify(e.message, 'error'))} data-testid="lib-delete-confirm">Delete</button>
          <button type="button" className="btn btn-ghost btn-sm" onClick={() => setConfirmDelete(false)}>Keep</button></>
        : <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Delete FaceSet" title="Delete" onClick={() => setConfirmDelete(true)}><Trash2 size={13} /></button>}
    </>}>
      <div className="space-y-4">
        <div className="flex flex-wrap gap-2">
          <button type="button" className={`btn btn-sm ${active ? '' : 'btn-primary'}`} disabled={active} onClick={() => useStudio.getState().selectSource(id)}>{active ? <><CheckCircle2 size={13} /> Active source</> : 'Use as active source'}</button>
          <button type="button" className="btn btn-sm" onClick={() => { useStudio.getState().selectSource(id); window.location.hash = '#/studio'; }}>Open in Studio</button>
        </div>

        <div>
          <div className="field-label">Angle coverage · {filled}/15 cells</div>
          <div className="inline-grid gap-1" style={{ gridTemplateColumns: `3.2rem repeat(5, 2.6rem)` }} data-testid="coverage-grid">
            <span />{YAW.map(([l]) => <span key={l} className="text-center font-mono text-[10px] text-[var(--fg-faint)]">{l}</span>)}
            {PITCH.map(([pl], y) => (
              <React.Fragment key={pl}>
                <span className="font-mono text-[10px] text-[var(--fg-faint)] self-center">{pl}</span>
                {YAW.map(([yl], x) => {
                  const n = grid[y][x];
                  return <span key={yl} className="grid h-7 place-items-center rounded-md border font-mono text-[11px]" title={`${pl} · ${yl}: ${n} view${n === 1 ? '' : 's'}`}
                    style={{ borderColor: n ? 'color-mix(in oklab, var(--accent) 60%, transparent)' : 'var(--rule)', background: n ? `color-mix(in oklab, var(--accent) ${Math.min(60, 18 + n * 14)}%, transparent)` : 'transparent', color: n ? '#fff' : 'var(--fg-faint)' }}>{n || '·'}</span>;
                })}
              </React.Fragment>
            ))}
          </div>
          {cov && <div className="mt-1.5 font-mono text-[11px] text-[var(--fg-dim)]">readiness {String(cov.readiness).replaceAll('_', ' ')} · yaw span {Math.round(cov.yaw_span_deg)}° · pitch span {Math.round(cov.pitch_span_deg)}° · {cov.usable_count}/{cov.view_count} usable</div>}
        </div>

        <div>
          <div className="field-label">Stored views</div>
          {views.loading && !list.length ? <div className="bar indeterminate"><i /></div> : (
            <div className="grid gap-2 [grid-template-columns:repeat(auto-fill,minmax(92px,1fr))]" data-testid="views">
              {list.map((v) => (
                <figure key={v.index} className="tile overflow-hidden p-1">
                  <img src={`/api/v1/facesets/${id}/views/${v.index}/image`} alt={`View ${v.index + 1}`} loading="lazy" className="aspect-square w-full rounded-md bg-black object-cover" />
                  <figcaption className="mt-1 text-center font-mono text-[10px] text-[var(--fg-faint)]">yaw {Math.round(v.yaw)}° · pitch {Math.round(-v.pitch)}°</figcaption>
                </figure>
              ))}
            </div>
          )}
          {views.error && <div className="st-note st-note-warn">{views.error}</div>}
        </div>

        <div className="rounded-xl border border-[var(--rule)] p-3">
          <div className="flex flex-wrap items-center gap-2">
            <Box size={15} className="text-[var(--accent-2)]" />
            <span className="text-[13px] font-semibold text-white">3D identity asset</span>
            <span className={`chip ${state === 'ready' || state === 'built' ? 'on' : ''}`}>{state ? String(state).replaceAll('_', ' ') : '…'}</span>
            <span className="ml-auto flex gap-1.5">
              <button type="button" className="btn btn-sm" disabled={building} onClick={build} data-testid="asset-build">{building ? <Loader2 size={13} className="animate-spin" /> : <Box size={13} />} {state === 'not_built' ? 'Build 3D head' : 'Rebuild'}</button>
              {state && state !== 'not_built' && <button type="button" className={`btn btn-sm ${mesh ? 'btn-primary' : ''}`} disabled={meshBusy} onClick={showMesh} data-testid="asset-mesh">{meshBusy ? <Loader2 size={13} className="animate-spin" /> : null} {mesh ? 'Hide mesh' : 'View mesh'}</button>}
            </span>
          </div>
          <p className="mt-1 text-[11.5px] text-[var(--fg-faint)]">A textured head built on the CPU from the stored views (observed atlas, no invented texture). The 3D render modes and the pose matching read it.</p>
          {mesh && (
            <div className="mt-2 h-[380px] overflow-hidden rounded-lg border border-[var(--rule)] bg-black" data-testid="mesh-viewer">
              <Suspense fallback={<div className="grid h-full place-items-center"><Loader2 className="animate-spin" /></div>}><FlameMeshViewer mesh={mesh} /></Suspense>
            </div>
          )}
        </div>
      </div>
    </Panel>
  );
}
