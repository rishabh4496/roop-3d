import React, { useRef, useState } from 'react';
import { Film, ImagePlus, ScanFace, Upload, X, Users, Loader2, Library, UserRound, Ban, EyeOff, Sparkles, Clock, Shuffle } from 'lucide-react';
import { useShallow } from 'zustand/react/shallow';
import { useStudio, facesetThumbURL, trackThumb, fpsOf, framesOf } from '../../engine/studio';
import { Section, Note, RSelect, RSlider } from './ui';
import { notify } from '../../ui/controls';

const hue = (i) => `hsl(${(i * 67 + 300) % 360} 85% 66%)`;
export const personColor = hue;
const clock = (sec) => { const s = Math.max(0, sec || 0); const m = Math.floor(s / 60); return `${m}:${(s % 60).toFixed(1).padStart(4, '0')}`; };

// ── Media: the target video and the recent ones ──────────────────────────────
export function MediaPanel() {
  const { target, recent, busy, progress } = useStudio(useShallow((s) => ({ target: s.target, recent: s.recentTargets, busy: s.busy, progress: s.uploadProgress })));
  const input = useRef(null);
  const [over, setOver] = useState(false);
  const fps = target ? fpsOf(target) : 0;
  return (
    <Section id="media" title="Target" accent={target ? `${framesOf(target).toLocaleString()} fr` : undefined}
      actions={<button type="button" className="btn btn-sm" onClick={() => input.current?.click()} disabled={!!busy} data-testid="media-add"><Upload size={13} /> Open</button>}>
      <div className={`rounded-xl border border-dashed p-2 transition ${over ? 'border-[var(--accent-2)] bg-white/[0.04]' : 'border-[var(--rule-strong)]'}`}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); e.stopPropagation(); setOver(false); void useStudio.getState().addFiles(e.dataTransfer.files, 'target'); }}>
        {target ? (
          <div className="flex items-center gap-2.5" data-testid="media-current">
            <img src={`/api/v1/media/frame?${new URLSearchParams({ path: target.path, frame_index: '0', max_size: '160' })}`} alt="" className="h-12 w-20 rounded-md object-cover bg-black" />
            <div className="min-w-0 flex-1">
              <div className="truncate text-[13px] font-semibold text-white" title={target.path}>{target.name}</div>
              <div className="font-mono text-[10.5px] text-[var(--fg-faint)]">
                {target.probe.width}×{target.probe.height} · {fps.toFixed(fps % 1 ? 2 : 0)} fps · {clock(target.probe.duration_seconds)}
                {target.probe.audio_tracks?.length ? ` · ${target.probe.audio_tracks.length} audio` : ' · no audio'}
              </div>
            </div>
          </div>
        ) : (
          <button type="button" className="flex w-full flex-col items-center gap-1 py-3 text-center" onClick={() => input.current?.click()}>
            <Film size={20} className="text-[var(--accent-2)]" />
            <span className="text-[12.5px] font-semibold">Drop a target video</span>
            <span className="text-[11px] text-[var(--fg-faint)]">MP4, MOV, MKV, WebM…</span>
          </button>
        )}
        {busy === 'Uploading' && <div className="bar mt-2"><i style={{ width: `${Math.round(progress * 100)}%` }} /></div>}
      </div>
      {recent.filter((r) => r.path !== target?.path).length > 0 && (
        <div>
          <div className="field-label flex items-center gap-1"><Clock size={11} /> Recent</div>
          <div className="flex flex-col gap-1" data-testid="media-recent">
            {recent.filter((r) => r.path !== target?.path).slice(0, 6).map((r) => (
              <div key={r.path} className="group flex items-center gap-2 rounded-lg px-1.5 py-1 hover:bg-white/[0.04]">
                <button type="button" className="flex min-w-0 flex-1 items-center gap-2 text-left" onClick={() => void useStudio.getState().loadTarget(r.path).catch((e) => notify(e.message, 'error'))} title={r.path}>
                  <Film size={13} className="shrink-0 text-[var(--fg-faint)]" />
                  <span className="truncate text-[12px] text-[var(--fg-dim)]">{r.name}</span>
                </button>
                <button type="button" className="opacity-0 transition group-hover:opacity-100" aria-label={`Forget ${r.name}`} onClick={() => useStudio.getState().forgetRecent(r.path)}><X size={12} /></button>
              </div>
            ))}
          </div>
        </div>
      )}
      <input ref={input} type="file" accept="video/*,.mp4,.mov,.mkv,.webm,.avi,.m4v" className="hidden" data-testid="target-input"
        onChange={(e) => { void useStudio.getState().addFiles(e.target.files, 'target'); e.target.value = ''; }} />
    </Section>
  );
}

// ── Cast: the source FaceSets ────────────────────────────────────────────────
export function CastPanel({ onOpenLibrary }) {
  const { facesets, selected, sourceB, busy, rev } = useStudio(useShallow((s) => ({ facesets: s.facesets, selected: s.selectedSource, sourceB: s.identitySourceB, busy: s.busy, rev: s.facesetRevision })));
  const input = useRef(null);
  const [over, setOver] = useState(false);
  const blendT = useStudio((s) => s.parameters.identity_blend_t ?? 0);
  return (
    <Section id="cast" title="Cast" accent={`${facesets.length}`}
      actions={<>
        <button type="button" className="btn btn-sm btn-icon" title="Open the FaceSet library" aria-label="Open the FaceSet library" onClick={onOpenLibrary}><Library size={13} /></button>
        <button type="button" className="btn btn-sm" onClick={() => input.current?.click()} disabled={!!busy} data-testid="cast-add"><ImagePlus size={13} /> Add</button>
      </>}>
      <div className={`st-cast-grid ${over ? 'is-over' : ''}`} data-thumb="md" data-testid="cast-grid"
        onDragOver={(e) => { if (e.dataTransfer.types.includes('Files')) { e.preventDefault(); setOver(true); } }} onDragLeave={() => setOver(false)}
        onDrop={(e) => { if (!e.dataTransfer.files.length) return; e.preventDefault(); e.stopPropagation(); setOver(false); void useStudio.getState().addFiles(e.dataTransfer.files, 'source'); }}>
        {facesets.map((f) => (
          <button key={f.faceset_id} type="button" draggable
            onDragStart={(e) => { e.dataTransfer.setData('application/x-roop3d-faceset', f.faceset_id); e.dataTransfer.effectAllowed = 'copy'; }}
            className={`tile relative overflow-hidden p-1 text-left ${selected === f.faceset_id ? 'ring-2 ring-[var(--accent)]' : ''}`}
            onClick={() => useStudio.getState().selectSource(f.faceset_id)} title={`${f.name} · ${f.item_count} view${f.item_count === 1 ? '' : 's'} — drag onto a person`}
            data-testid={`cast-${f.faceset_id}`}>
            <img src={facesetThumbURL(f.faceset_id, rev)} alt="" className="aspect-square w-full rounded-lg object-cover bg-black/60" loading="lazy" />
            <span className="mt-1 block truncate text-[11.5px] font-medium text-white">{f.name}</span>
            <span className="block font-mono text-[10px] text-[var(--fg-faint)]">{f.item_count} view{f.item_count === 1 ? '' : 's'}</span>
            {sourceB === f.faceset_id && <span className="badge badge-accent absolute left-1.5 top-1.5">B</span>}
          </button>
        ))}
        {!facesets.length && (
          <button type="button" className="col-span-full flex flex-col items-center gap-1 rounded-xl border border-dashed border-[var(--rule-strong)] py-4" onClick={() => input.current?.click()}>
            <UserRound size={20} className="text-[var(--accent-2)]" />
            <span className="text-[12.5px] font-semibold">Add a source face</span>
            <span className="px-3 text-center text-[11px] text-[var(--fg-faint)]">Photos of one person (several angles build a better 3D FaceSet), or a .fsz FaceSet</span>
          </button>
        )}
      </div>
      {busy.startsWith('Building') && <Note icon={Loader2}>{busy}…</Note>}
      {facesets.length > 1 && (
        <div className="space-y-2 rounded-xl border border-[var(--rule)] p-2">
          <RSelect label="Identity blend: Source B" value={sourceB} onChange={(v) => useStudio.getState().setIdentitySourceB(v)}
            options={[{ value: '', label: 'Off (single identity)' }, ...facesets.filter((f) => f.faceset_id !== selected).map((f) => ({ value: f.faceset_id, label: f.name }))]}
            info="Spherical (slerp) blend of two identity embeddings: the assigned source is A, this FaceSet is B." testId="identity-b" />
          {sourceB && (
            <RSlider label="Blend toward B" value={blendT} min={0} max={1} step={0.01} format={(v) => `${Math.round(v * 100)}%`}
              onChange={(v) => useStudio.getState().setParam('identity_blend_t', v)} hint="0% = pure A, 100% = pure B" testId="identity-blend-t" />
          )}
        </div>
      )}
      <input ref={input} type="file" multiple accept="image/*,.fsz" className="hidden" data-testid="source-input"
        onChange={(e) => { void useStudio.getState().addFiles(e.target.files, 'source'); e.target.value = ''; }} />
    </Section>
  );
}

// ── People: the tracks the inspection found and who becomes whom ─────────────
const MODES = [['swap', 'Swap', Sparkles], ['ignore', 'Keep', EyeOff], ['exclude', 'Exclude', Ban]];

export function PeoplePanel() {
  const { target, inspection, modes, assignments, selectedTrack, facesets, busy, selectedSource, rev } = useStudio(useShallow((s) => ({
    target: s.target, inspection: s.inspection, modes: s.trackModes, assignments: s.assignments, selectedTrack: s.selectedTrack,
    facesets: s.facesets, busy: s.busy, selectedSource: s.selectedSource, rev: s.facesetRevision,
  })));
  const [dropOn, setDropOn] = useState('');
  const tracks = inspection?.tracks || [];
  const scanning = busy.startsWith('Scanning');
  const studio = useStudio.getState;
  return (
    <Section id="people" title="People" accent={inspection ? `${tracks.length}` : undefined}
      actions={<button type="button" className={`btn btn-sm ${!inspection && target ? 'btn-primary' : ''}`} disabled={!target || !!busy} onClick={() => void studio().inspect()} data-testid="people-scan">
        {scanning ? <Loader2 size={13} className="animate-spin" /> : <ScanFace size={13} />} {inspection ? 'Rescan' : 'Scan faces'}
      </button>}>
      {!target && <Note>Load a target video, then scan it: every person gets a track you can map to a source.</Note>}
      {target && !inspection && !scanning && <Note>Scan the whole video for people. Each one is tracked through cuts and head turns (identity-locked tracking).</Note>}
      {scanning && <div className="bar indeterminate"><i /></div>}
      {inspection?.truncated && <Note tone="warn">The scan hit its time budget: people who only appear late may be missing.</Note>}
      {tracks.length > 1 && selectedSource && (
        <button type="button" className="btn btn-sm w-full" onClick={() => studio().assignAll(selectedSource)}><Shuffle size={13} /> Map everyone to {facesets.find((f) => f.faceset_id === selectedSource)?.name || 'the selected source'}</button>
      )}
      <div className="flex flex-col gap-2" data-testid="people-list">
        {tracks.map((t, i) => {
          const mode = modes[t.track_id] || 'swap';
          const source = facesets.find((f) => f.faceset_id === assignments[t.track_id]);
          const sel = selectedTrack === t.track_id;
          return (
            <div key={t.track_id} className={`tile st-trow p-2 ${sel ? 'ring-1 ring-[var(--accent)]' : ''} ${dropOn === t.track_id ? 'ring-2 ring-[var(--accent-2)]' : ''}`}
              onDragOver={(e) => { if (e.dataTransfer.types.includes('application/x-roop3d-faceset')) { e.preventDefault(); setDropOn(t.track_id); } }}
              onDragLeave={() => setDropOn('')}
              onDrop={(e) => { const id = e.dataTransfer.getData('application/x-roop3d-faceset'); setDropOn(''); if (id) { e.preventDefault(); studio().assign(t.track_id, id); } }}
              data-testid={`person-${t.track_id}`}>
              <div className="flex items-center gap-2">
                <button type="button" className="relative shrink-0" onClick={() => studio().selectTrack(t.track_id)} title="Select and jump to the first frame">
                  <img src={trackThumb(t)} alt="" className="h-11 w-11 rounded-lg object-cover" style={{ boxShadow: `0 0 0 2px ${hue(i)}` }} />
                </button>
                <span className="text-[var(--fg-faint)]">→</span>
                {source
                  ? <img src={facesetThumbURL(source.faceset_id, rev)} alt="" className="h-11 w-11 shrink-0 rounded-lg object-cover" />
                  : <span className="grid h-11 w-11 shrink-0 place-items-center rounded-lg border border-dashed border-[var(--rule-strong)] text-[var(--fg-faint)]"><UserRound size={16} /></span>}
                <div className="min-w-0 flex-1">
                  <button type="button" className="block w-full truncate text-left text-[12.5px] font-semibold" style={{ color: hue(i) }} onClick={() => studio().selectTrack(t.track_id)}>Person {i + 1}</button>
                  <div className="font-mono text-[10px] text-[var(--fg-faint)]">{clock(t.first_timestamp_seconds)}–{clock(t.last_timestamp_seconds)} · {t.landmark_count}pt</div>
                </div>
              </div>
              <div className="mt-2 flex items-center gap-1.5">
                <select className="select !h-7 flex-1 !text-[12px]" value={assignments[t.track_id] || ''} aria-label={`Source for person ${i + 1}`}
                  onChange={(e) => studio().assign(t.track_id, e.target.value || null)} data-testid={`assign-${t.track_id}`}>
                  <option value="">Keep original face</option>
                  {facesets.map((f) => <option key={f.faceset_id} value={f.faceset_id}>{f.name}</option>)}
                </select>
                <div className="st-seg" role="radiogroup" aria-label={`Role of person ${i + 1}`}>
                  {MODES.map(([m, label, Icon]) => (
                    <button key={m} type="button" role="radio" aria-checked={mode === m} title={m === 'swap' ? 'Swap this person' : m === 'ignore' ? 'Keep the original face (reference guide)' : 'Exclude from the render'}
                      onClick={() => studio().setTrackMode(t.track_id, m)}><Icon size={12} /><span className="sr-only">{label}</span></button>
                  ))}
                </div>
              </div>
              {sel && t.pose_range && (
                <div className="st-stats mt-1.5">
                  {t.pose_range.yaw_degrees && <span>yaw {Math.round(t.pose_range.yaw_degrees[0])}…{Math.round(t.pose_range.yaw_degrees[1])}°</span>}
                  {t.pose_range.pitch_degrees && <span>pitch {Math.round(t.pose_range.pitch_degrees[0])}…{Math.round(t.pose_range.pitch_degrees[1])}°</span>}
                  {t.sampled_detections != null && <span>{t.sampled_detections} samples</span>}
                  <span>frames {t.first_frame}–{t.last_frame}</span>
                </div>
              )}
            </div>
          );
        })}
      </div>
      {inspection && !tracks.length && <Note tone="warn"><Users size={12} /> No faces were found in this clip.</Note>}
    </Section>
  );
}
