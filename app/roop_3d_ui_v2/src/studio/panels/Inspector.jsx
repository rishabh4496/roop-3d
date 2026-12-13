import React, { useMemo } from 'react';
import { Cpu, Boxes, Box, Sun, Smile, AlertTriangle } from 'lucide-react';
import { useShallow } from 'zustand/react/shallow';
import { useModelCatalog, modelStatus, modelTitle, isInstalled, STATUS_META } from '@v1/stores/modelCatalog';
import { useStudio } from '../../engine/studio';
import { renderOnlyOf } from '../../engine/preview';
import { Section, PSlider, PSelect, PSwitch, PSeg, RSelect, Note, useParam } from './ui';

const statusText = (m) => { const st = modelStatus(m); return st === 'ready' || st === 'trt' ? '' : ` — ${STATUS_META[st].label.toLowerCase()}`; };
const byCategory = (models, cat) => models.filter((m) => m.category === cat && m.name);

/** Engine + model choices: what the render (and the preview) runs. */
export function EnginePanel() {
  const { engines, engineId, swapperId, detectorId, config, caps } = useStudio(useShallow((s) => ({ engines: s.engines, engineId: s.engineId, swapperId: s.swapperId, detectorId: s.detectorId, config: s.config, caps: s.caps })));
  const catalog = useModelCatalog();
  const models = catalog.loaded ? catalog.models : (caps?.models || []);
  const swapControls = caps?.workstation?.controls?.swapper_model_id || {};
  const swappers = useMemo(() => byCategory(models, 'swapper').filter((m) => Object.hasOwn(swapControls, m.id) || isInstalled(modelStatus(m)))
    .sort((a, b) => Number(isInstalled(modelStatus(b))) - Number(isInstalled(modelStatus(a)))), [models, swapControls]);
  const [restorer, setRestorer, restorerChanged, resetRestorer] = useParam('restorer_model');
  const enhancers = [
    { value: 'auto', label: `Auto (saved policy: ${config?.face_restoration_policy || 'gpen'})` },
    { value: 'gpen', label: 'GPEN BFR 512 — realistic' },
    { value: 'codeformer', label: 'CodeFormer — fidelity dial' },
    { value: 'gfpgan', label: 'GFPGAN v1.4 — smooth' },
    { value: 'ultramax', label: 'UltraMax — CodeFormer + detail fusion' },
  ];
  const effSwapper = swapperId ?? config?.swapper_model_id;
  const effDetector = detectorId ?? config?.detector_model_id;
  const engine = engines.find((e) => e.engine_id === engineId);
  return (
    <Section id="engine" title="Engine & models" keys={['restorer_model']}>
      <RSelect label="Render engine" value={engineId} onChange={(v) => useStudio.getState().setEngine(v)}
        options={engines.length ? engines.map((e) => ({ value: e.engine_id, label: `${e.name}${e.selectable ? '' : ` (${String(e.status).toLowerCase().replaceAll('_', ' ')})`}`, disabled: !e.selectable })) : [{ value: 'reference_onnx', label: 'Reference ONNX pipeline' }]}
        hint={engine?.evidence || engine?.purpose} testId="engine-select" />
      <RSelect label="Face swapper" value={effSwapper || ''} onChange={(v) => useStudio.getState().setSwapper(v === config?.swapper_model_id ? null : v)}
        options={[{ group: 'Installed', options: swappers.filter((m) => isInstalled(modelStatus(m))).map((m) => ({ value: m.id, label: modelTitle(m) })) },
          { group: 'Not installed (download in Models)', options: swappers.filter((m) => !isInstalled(modelStatus(m))).map((m) => ({ value: m.id, label: `${modelTitle(m)}${statusText(m)}`, disabled: true })) }]}
        hint={swapperId ? 'Overrides the saved default for this project.' : 'Following the saved default (Settings).'} testId="swapper-select" />
      <RSelect label="Face detector" value={effDetector || 'retinaface'} onChange={(v) => useStudio.getState().setDetector(v === config?.detector_model_id ? null : v)}
        options={[{ value: 'retinaface', label: 'RetinaFace — robust on profiles' }, { value: 'scrfd', label: 'SCRFD 10G — fastest' }, { value: 'yoloface', label: 'YOLOv8-Face — small faces' }]} testId="detector-select" />
      <RSelect label="Enhancer" value={restorer} onChange={setRestorer} changed={restorerChanged} onReset={resetRestorer} options={enhancers} testId="enhancer-select"
        info="Runs on the swapped face at its native resolution, then is blended back by Enhancer blend (Restore & detail)." />
      <div className="flex flex-wrap gap-1.5 font-mono text-[10.5px] text-[var(--fg-faint)]">
        <span className="chip"><Cpu size={11} /> {config?.preferred_provider?.replace('ExecutionProvider', '') || '…'}</span>
        <span className="chip">{config?.precision_policy || '…'}</span>
        <span className="chip"><Boxes size={11} /> {models.filter((m) => isInstalled(modelStatus(m))).length}/{models.length} models</span>
      </div>
    </Section>
  );
}

const COLOR_METHODS = [
  { value: 'lab', label: 'LAB statistics' }, { value: 'reinhard_lab', label: 'Reinhard LAB' }, { value: 'histogram', label: 'Stabilized histograms' },
  { value: 'ycbcr', label: 'YCbCr (render only)' }, { value: 'oklab', label: 'OKLab (render only)' }, { value: 'oklab_wasserstein', label: 'OKLab Wasserstein (render only)' },
];
const TRANSFERS = [['auto', 'Auto (source transfer)'], ['srgb', 'sRGB'], ['bt1886', 'BT.1886'], ['gamma22', 'Gamma 2.2'], ['gamma28', 'Gamma 2.8'], ['bt709_oetf', 'BT.709 OETF'], ['linear', 'Linear']].map(([value, label]) => ({ value, label }));

/** Every workstation parameter, grouped the way a compositor thinks about them. */
export function InspectorPanels() {
  const p = useStudio((s) => s.parameters);
  const renderOnly = renderOnlyOf(p);
  const relight = !!p.relight;
  const manual = p.lighting_mode === 'manual';
  const restoring = (p.restoration_blend ?? 0) > 0;
  return (
    <>
      <Section id="swap" title="Identity" keys={['swap_weight', 'fidelity_weight', 'expression_restore_factor']} accent="swap">
        <PSlider k="swap_weight" label="Swap strength" min={0} max={1} step={0.01} info="How much of the source identity replaces the target. Below 100% the target shows through." />
        <PSlider k="expression_restore_factor" label="Micro-expression restore" min={0} max={1} step={0.01} info="Re-injects the target's own expression residual (mouth, eyes) after the swap." />
        <PSlider k="fidelity_weight" label="Restorer fidelity" min={0} max={1} step={0.01} info="CodeFormer / UltraMax only: lower invents more detail, higher stays closer to the swap." />
      </Section>

      <Section id="pose3d" title="3D pose & geometry" keys={['render_mode', 'pose_mode', 'pose_strength', 'pose_frontalization', 'tps_expression_weight']}>
        <PSeg k="render_mode" label="3D render mode" options={[['standard', 'Standard', 'The proven identity swap'], ['pose_3d', 'Pose 3D', 'Swap projected on the source identity\'s own 3D geometry'], ['reenactment_3d', 'Reenact', 'Source geometry + the target\'s expression']]} />
        <PSeg k="pose_mode" label="Pose handling" options={[['retarget', 'Neural swap', 'Pose-guided neural identity swap (engine default)'], ['mesh_blend', 'Mesh blend', 'Geometry only: projects onto the 3D mesh and keeps most of the target face']]} />
        <PSlider k="pose_strength" label={p.pose_mode === 'mesh_blend' ? 'Mesh blend strength' : 'Retarget strength'} min={0} max={1} step={0.01} />
        <PSlider k="pose_frontalization" label="Pre-swap frontalization" min={0} max={1} step={0.01} info="Normalises the target's head pose before the swapper sees it, reducing profile mismatch on 128 px swappers." />
        <PSlider k="tps_expression_weight" label="TPS expression warp" min={0} max={1} step={0.01} info="Thin-plate-spline warp of the swapped face toward the target frame's 106 landmarks." />
        {p.render_mode && p.render_mode !== 'standard' && <Note icon={Box}>3D modes fall back to the standard swap on frames where the geometry is not reliable.</Note>}
      </Section>

      <Section id="mask" title="Mask & occlusion" keys={['occlusion_mode', 'occlusion_threshold', 'feather_px', 'erosion_px', 'hairline_offset_px', 'boundary_ribbon_matting']}>
        <PSeg k="occlusion_mode" label="Occlusion handling" options={[['standard', 'Standard', 'Face + occluder masks'], ['robust', 'Robust (XSeg + hair)', 'Unified face/occlusion analysis, flow-aware temporal matte, depth-ordered multi-face compositing']]} />
        <PSlider k="occlusion_threshold" label="Face parser confidence" min={0} max={1} step={0.01} info="BiSeNet must reach this confidence before its mask is trusted over the landmark hull." />
        <PSlider k="feather_px" label="Edge feather" min={0} max={64} step={1} format="px" />
        <PSlider k="erosion_px" label="Mask erode / dilate" min={-32} max={32} step={1} format="px" hint="− grows the mask, + shrinks it" />
        <PSlider k="hairline_offset_px" label="Hairline offset" min={-32} max={32} step={1} format="px" hint="+ grows the swap up the forehead, − pulls it down from the hair" />
        <PSwitch k="boundary_ribbon_matting" label="Boundary ribbon matting" hint="Render only" info="Alpha-mattes a thin ribbon along the swap boundary instead of a plain feather." />
      </Section>

      <Section id="protect" title="Hair, neck & skin" defaultOpen={false} keys={['neck_protection', 'hair_matting', 'preserve_ears_glasses', 'jaw_feather_px', 'skin_texture_retention', 'submental_contact_shadow', 'contact_shadow_opacity', 'contact_shadow_falloff_px', 'sss_shadow_warmth', 'sss_warmth_amount']}>
        <PSwitch k="neck_protection" label="Neck protection" info="Clamps the matte along the 3D jawline so neck and clothing stay the target's." />
        <PSwitch k="hair_matting" label="Hairline matting" info="Guided-filter matting of the forehead / hairline instead of a plain Gaussian feather." />
        <PSwitch k="preserve_ears_glasses" label="Keep ears & glasses" />
        <PSlider k="jaw_feather_px" label="Jaw-to-neck falloff" min={2} max={24} step={1} format="px" />
        <PSlider k="skin_texture_retention" label="Skin texture retention" min={0} max={1} step={0.01} info="Share of the target's pore / specular residual re-injected after the enhancer." />
        <PSwitch k="submental_contact_shadow" label="Under-chin contact shadow" hint="Render only" />
        {p.submental_contact_shadow && <>
          <PSlider k="contact_shadow_opacity" label="Shadow opacity" min={0} max={0.15} step={0.005} />
          <PSlider k="contact_shadow_falloff_px" label="Shadow falloff" min={6} max={14} step={0.5} format="px" />
        </>}
        <PSwitch k="sss_shadow_warmth" label="Subsurface shadow warmth" hint="Render only" />
        {p.sss_shadow_warmth && <PSlider k="sss_warmth_amount" label="Warmth amount" min={0} max={1} step={0.01} />}
      </Section>

      <Section id="restore" title="Restore & detail" keys={['restoration_blend', 'ultramax_small_face_mode', 'ultramax_min_native_pixels']}>
        <PSlider k="restoration_blend" label="Enhancer blend" min={0} max={1} step={0.01} info="0% leaves the raw swap; the enhancer only runs above 0%." />
        {!restoring && <Note>Enhancer is off until the blend is above 0%.</Note>}
        <PSeg k="ultramax_small_face_mode" label="UltraMax on small faces" options={[['off', 'Always'], ['adaptive', 'Adaptive'], ['bypass', 'Bypass']]} />
        <PSlider k="ultramax_min_native_pixels" label="Small-face threshold" min={64} max={1024} step={16} format="px" />
      </Section>

      <Section id="color" title="Colour & tone" keys={['color_method', 'color_strength', 'linear_light', 'blend_transfer']}>
        <PSelect k="color_method" label="Colour transfer" options={COLOR_METHODS} />
        <PSlider k="color_strength" label="Colour match" min={0} max={1} step={0.01} />
        <PSwitch k="linear_light" label="Blend in linear light" hint="Render only" info="Composites in linear light instead of display gamma: cleaner edges on bright skin." />
        {p.linear_light && <PSelect k="blend_transfer" label="Blend transfer curve" options={TRANSFERS} />}
      </Section>

      <Section id="light" title="3D relighting" defaultOpen={false} accent={relight ? 'on' : undefined} keys={['relight', 'relight_strength', 'specular_sheen', 'shadow_preservation', 'lighting_mode', 'manual_light_yaw', 'manual_light_pitch', 'ambient_fill']}>
        <PSwitch k="relight" label="Spherical-harmonics relight" info="Transfers the scene's illumination onto the swapped face (SH lighting estimated from the frame) with specular sheen and cast-shadow preservation." />
        {relight && <>
          <PSlider k="relight_strength" label="Relight strength" min={0} max={1} step={0.01} />
          <PSlider k="specular_sheen" label="Specular sheen" min={0} max={1} step={0.01} />
          <PSlider k="shadow_preservation" label="Shadow preservation" min={0} max={1} step={0.01} />
          <PSeg k="lighting_mode" label="Light source" options={[['auto', 'From scene'], ['manual', 'Manual key light']]} />
          {manual && <>
            <PSlider k="manual_light_yaw" label="Key light yaw" min={-180} max={180} step={1} format="deg" />
            <PSlider k="manual_light_pitch" label="Key light pitch" min={-90} max={90} step={1} format="deg" />
            <LightDial />
          </>}
          <PSlider k="ambient_fill" label="Ambient fill" min={0} max={1} step={0.01} />
        </>}
      </Section>

      <Section id="camera" title="Camera match" defaultOpen={false} keys={['sensor_shutter_angle', 'grain_match_strength']}>
        <PSlider k="sensor_shutter_angle" label="Shutter angle" min={0} max={360} step={1} format="deg" hint="180° is the conventional half-frame exposure · render only" />
        <PSlider k="grain_match_strength" label="Grain match" min={0} max={100} step={1} format={(v) => `${Math.round(v)}%`} hint="Render only" />
      </Section>

      <ExpressionSection />

      {renderOnly.length > 0 && <Note icon={AlertTriangle} tone="warn">The preview cannot show {renderOnly.map(([, l]) => l).join(', ')}. The render applies them.</Note>}
    </>
  );
}

/** A drag target for the manual key light: x = yaw, y = pitch. */
function LightDial() {
  const [yaw, setYaw] = useParam('manual_light_yaw');
  const [pitch, setPitch] = useParam('manual_light_pitch');
  const from = (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = Math.max(-1, Math.min(1, ((e.clientX - r.left) / r.width) * 2 - 1));
    const y = Math.max(-1, Math.min(1, ((e.clientY - r.top) / r.height) * 2 - 1));
    setYaw(Math.round(x * 180)); setPitch(Math.round(-y * 90));
  };
  const lx = 50 + (yaw / 180) * 50; const ly = 50 - (pitch / 90) * 50;
  return (
    <div className="relative mx-auto aspect-square w-40 cursor-crosshair rounded-full border border-[var(--rule-strong)]"
      style={{ background: `radial-gradient(circle at ${lx}% ${ly}%, rgba(255,240,200,.85), rgba(255,200,120,.25) 18%, rgba(20,20,26,.9) 60%)` }}
      onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); from(e); }} onPointerMove={(e) => { if (e.buttons) from(e); }}
      role="slider" aria-label="Key light direction" aria-valuetext={`yaw ${yaw}°, pitch ${pitch}°`} tabIndex={0} data-testid="light-dial">
      <Sun size={14} className="absolute -translate-x-1/2 -translate-y-1/2 text-white" style={{ left: `${lx}%`, top: `${ly}%` }} />
    </div>
  );
}

const NO_OVERRIDES = {};
const EXPR = [
  ['head_yaw', 'Head yaw °', -45, 45], ['head_pitch', 'Head pitch °', -30, 30], ['head_roll', 'Head roll °', -30, 30],
  ['gaze_x', 'Gaze left / right', -1, 1], ['gaze_y', 'Gaze up / down', -1, 1],
  ['blink_left', 'Blink left', 0, 1], ['blink_right', 'Blink right', 0, 1],
  ['eyebrow_raise', 'Brow raise', -1, 1], ['eyebrow_tilt', 'Brow tilt', -1, 1],
  ['mouth_smile', 'Smile', -1, 1], ['mouth_open', 'Mouth open', 0, 1], ['mouth_pout', 'Pout', 0, 1],
  ['jaw_width', 'Jaw width', -1, 1], ['chin_length', 'Chin length', -1, 1],
];

/** Per-person 3D expression edits (face_expression_overrides, keyed by track). */
function ExpressionSection() {
  const track = useStudio((s) => s.selectedTrack);
  const index = useStudio((s) => (s.inspection?.tracks || []).findIndex((t) => t.track_id === s.selectedTrack));
  const overrides = useStudio((s) => s.parameters.face_expression_overrides) || NO_OVERRIDES;
  const set = useStudio((s) => s.setParams);
  const mine = overrides[track] || {};
  const n = Object.keys(mine).length;
  const write = (key, v) => {
    const next = { ...mine, [key]: v };
    if (!v) delete next[key];
    const all = { ...overrides, [track]: next };
    if (!Object.keys(next).length) delete all[track];
    set({ face_expression_overrides: Object.keys(all).length ? all : undefined }, `expr-${track}-${key}`);
  };
  return (
    <Section id="expression" title="Expression editor" defaultOpen={false} accent={track ? `person ${index + 1}${n ? ` · ${n}` : ''}` : undefined}
      actions={n ? <button type="button" className="btn btn-ghost btn-sm" onClick={() => { const all = { ...overrides }; delete all[track]; set({ face_expression_overrides: Object.keys(all).length ? all : undefined }); }}>Clear</button> : null}>
      {!track ? <Note icon={Smile}>Select a person to edit their expression on the swapped face.</Note> : (
        <div className="st-grid2">
          {EXPR.map(([key, label, min, max]) => {
            const v = mine[key] ?? 0;
            return (
              <label key={key} className="block">
                <span className="flex justify-between text-[11px] text-[var(--fg-dim)]"><span>{label}</span><span className="font-mono text-[var(--accent-2)]">{max > 1 ? Math.round(v) : v.toFixed(2)}</span></span>
                <input type="range" className="range" min={min} max={max} step={max > 1 ? 1 : 0.01} value={v} style={{ '--fill': `${((v - min) / (max - min)) * 100}%` }}
                  onChange={(e) => write(key, Number(e.target.value))} onDoubleClick={() => write(key, 0)} aria-label={label} />
              </label>
            );
          })}
        </div>
      )}
    </Section>
  );
}
