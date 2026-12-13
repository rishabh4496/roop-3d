import React, { useRef } from 'react';
import { FileVideo2, Upload, X } from 'lucide-react';
import { useShallow } from 'zustand/react/shallow';
import { useStudio, DEFAULT_EXPORT } from '../../engine/studio';
import { Section, RSelect, RSwitch, RSlider, Seg, Note } from './ui';
import { notify } from '../../ui/controls';

const PASSES = [
  ['alpha', 'Alpha matte', 'The blend matte as a separate pass'],
  ['occluder', 'Occluder', 'Hands, hair and objects in front of the face'],
  ['uv', 'UV', 'Canonical UV coordinates of the 3D face'],
  ['normal', 'Normals', 'RGB surface normals of the 3D face'],
  ['depth', 'Depth', 'Per-pixel depth of the 3D face'],
  ['relit', 'Relit', 'The face after SH relighting'],
];

/** Render output: export profile, compositing passes, HDR/subtitle policy, LUT, grain and provenance (media/finishing.py ExportOptions). */
export default function ExportPanel() {
  const { ex, profiles, probe } = useStudio(useShallow((s) => ({ ex: s.exportOptions, profiles: s.exportProfiles, probe: s.target?.probe })));
  const set = (patch) => useStudio.getState().setExport(patch);
  const fin = ex.finishing || DEFAULT_EXPORT.finishing;
  const grain = fin.grain || DEFAULT_EXPORT.finishing.grain;
  const setFin = (patch) => set({ finishing: { ...fin, ...patch } });
  const setGrain = (patch) => setFin({ grain: { ...grain, ...patch } });
  const lutInput = useRef(null);
  const passes = ex.passes || [];
  const profile = profiles.find((p) => p.id === ex.profile);
  const hdr = probe && /smpte2084|arib-std-b67|pq|hlg/i.test(String(probe.color_transfer || probe.transfer || ''));
  const changed = JSON.stringify(ex) !== JSON.stringify(DEFAULT_EXPORT);
  return (
    <Section id="export" title="Output" accent={profile?.label || (ex.baked_video === false ? 'passes only' : 'MP4')} defaultOpen={false}
      actions={changed ? <button type="button" className="btn btn-ghost btn-sm" onClick={() => set(DEFAULT_EXPORT)}>Reset</button> : null}>
      <RSwitch label="Baked video" checked={ex.baked_video !== false} onChange={(v) => set(v ? { baked_video: true } : { baked_video: false, profile: undefined, finishing: DEFAULT_EXPORT.finishing })}
        hint={ex.baked_video === false ? 'Passes only: no composited video is written' : undefined} testId="export-baked" />
      {ex.baked_video !== false && (
        <RSelect label="Export profile" value={ex.profile || ''} onChange={(v) => set({ profile: v || undefined })}
          options={[{ value: '', label: 'Default (Standard MP4)' }, ...profiles.map((p) => ({ value: p.id, label: `${p.label} · ${p.container}${p.container_bit_depth ? ` ${p.container_bit_depth}-bit` : ''}` }))]}
          hint={profile?.description} testId="export-profile" />
      )}
      {ex.profile === 'image_sequence' && <Seg label="Sequence format" value={ex.sequence_format || 'png'} onChange={(v) => set({ sequence_format: v })} options={[['png', 'PNG'], ['tiff', 'TIFF'], ['dpx', 'DPX']]} />}
      <div>
        <div className="field-label">Compositing passes <span className="text-[var(--fg-faint)]">({passes.length}/6)</span></div>
        <div className="flex flex-wrap gap-1.5" data-testid="export-passes">
          {PASSES.map(([id, label, tip]) => {
            const on = passes.includes(id);
            return <button key={id} type="button" className={`chip ${on ? 'on' : ''}`} aria-pressed={on} title={tip}
              onClick={() => set({ passes: on ? passes.filter((p) => p !== id) : [...passes, id] })}>{label}</button>;
          })}
        </div>
        {ex.baked_video === false && !passes.length && <Note tone="warn">Select at least one pass, or turn the baked video back on.</Note>}
      </div>
      <Seg label={`HDR source${hdr ? ' (this target is HDR)' : ''}`} value={ex.hdr_policy || 'tonemap_sdr'} onChange={(v) => set({ hdr_policy: v })} options={[['tonemap_sdr', 'Tone-map to SDR'], ['reject', 'Refuse HDR']]} />
      <Seg label="Subtitles" value={ex.subtitles || 'copy'} onChange={(v) => set({ subtitles: v })} options={[['copy', 'Copy'], ['require', 'Require'], ['drop', 'Drop']]} />
      {ex.baked_video !== false && (
        <>
          <div>
            <div className="field-label">Look LUT (.cube)</div>
            {fin.cube
              ? <div className="flex items-center gap-2"><span className="chip on"><FileVideo2 size={12} /> LUT loaded · {Math.round(fin.cube.length / 1024)} KB</span><button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Remove LUT" onClick={() => setFin({ cube: null })}><X size={13} /></button></div>
              : <button type="button" className="btn btn-sm" onClick={() => lutInput.current?.click()}><Upload size={13} /> Load a .cube LUT</button>}
            <input ref={lutInput} type="file" accept=".cube" className="hidden" onChange={async (e) => {
              const file = e.target.files?.[0]; e.target.value = '';
              if (!file) return;
              if (file.size > 1048576) { notify('A LUT must be under 1 MB', 'error'); return; }
              setFin({ cube: await file.text() });
            }} />
          </div>
          <RSlider label="Film grain" value={grain.intensity} min={0} max={0.2} step={0.005} onChange={(v) => setGrain({ intensity: v })} format={(v) => v.toFixed(3)} changed={grain.intensity > 0} onReset={() => setGrain({ intensity: 0 })} />
          {grain.intensity > 0 && (
            <div className="st-grid2">
              <RSlider label="Grain size" value={grain.size} min={0.5} max={8} step={0.1} onChange={(v) => setGrain({ size: v })} format={(v) => v.toFixed(1)} />
              <RSlider label="Seed" value={grain.seed} min={0} max={9999} step={1} onChange={(v) => setGrain({ seed: Math.round(v) })} />
              <RSlider label="In shadows" value={grain.shadows} min={0} max={2} step={0.05} onChange={(v) => setGrain({ shadows: v })} format={(v) => v.toFixed(2)} />
              <RSlider label="In highlights" value={grain.highlights} min={0} max={2} step={0.05} onChange={(v) => setGrain({ highlights: v })} format={(v) => v.toFixed(2)} />
            </div>
          )}
          <RSelect label="Provenance" value={fin.provenance || 'none'} onChange={(v) => setFin({ provenance: v })} disabled={ex.profile === 'image_sequence'}
            options={[{ value: 'none', label: 'None' }, { value: 'sha256', label: 'SHA-256 manifest' }, { value: 'hmac-sha256', label: 'HMAC-SHA256 (signed)' }, { value: 'c2pa', label: 'C2PA content credentials' }]}
            hint={ex.profile === 'image_sequence' ? 'An image sequence has no container to carry provenance.' : 'Embeds a verifiable record that this video was synthesised.'} />
        </>
      )}
    </Section>
  );
}
