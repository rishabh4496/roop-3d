// Building blocks of the Studio's side panels: a collapsible Section (open state per browser) and
// controls bound to one workstation parameter, each knowing its engine default (a dot when changed,
// double-click the label or press the reset icon to go back).
import React, { useId, useState } from 'react';
import { ChevronDown, Info, RotateCcw } from 'lucide-react';
import { create } from 'zustand';
import { Panel } from '../../fx/effects';
import { useStudio } from '../../engine/studio';

const OPEN_KEY = 'roop3d.v2.sections';
const loadOpen = () => { try { return JSON.parse(localStorage.getItem(OPEN_KEY) || '{}') || {}; } catch { return {}; } };
export const useSectionUi = create((set, get) => ({
  open: loadOpen(),
  toggle(id, fallback) {
    const cur = get().open[id] ?? fallback;
    const open = { ...get().open, [id]: !cur };
    try { localStorage.setItem(OPEN_KEY, JSON.stringify(open)); } catch { /* storage unavailable */ }
    set({ open });
  },
}));

/** Engine defaults of every workstation parameter (core/workstation.py WorkstationParameters). */
export const ENGINE_DEFAULTS = {
  expression_restore_factor: 0, color_method: 'lab', restorer_model: 'auto', fidelity_weight: 0.5, restoration_blend: 0, feather_px: 5,
  color_strength: 0.65, pose_strength: 0.35, pose_mode: 'retarget', swap_weight: 1, erosion_px: 0, linear_light: false, blend_transfer: 'auto',
  pose_frontalization: 0, tps_expression_weight: 0, render_mode: 'standard', occlusion_mode: 'standard', occlusion_threshold: 0.55, relight: false,
  relight_strength: 0.8, specular_sheen: 0.25, shadow_preservation: 0.85, ultramax_small_face_mode: 'off', ultramax_min_native_pixels: 320,
  lighting_mode: 'auto', manual_light_yaw: 35, manual_light_pitch: 25, ambient_fill: 0.3, hairline_offset_px: 0, neck_protection: true,
  hair_matting: true, preserve_ears_glasses: true, jaw_feather_px: 6, skin_texture_retention: 0.25, boundary_ribbon_matting: false,
  submental_contact_shadow: false, contact_shadow_opacity: 0.12, contact_shadow_falloff_px: 10, sss_shadow_warmth: false, sss_warmth_amount: 0.5,
  sensor_shutter_angle: 180, grain_match_strength: 100, identity_blend_t: 0,
};
/** Opt-in keys: set back to the engine default they are removed from the request, so earlier fingerprints stay identical. */
const OPT_IN = new Set(['expression_restore_factor', 'color_method', 'restorer_model', 'fidelity_weight', 'linear_light', 'blend_transfer',
  'pose_frontalization', 'tps_expression_weight', 'render_mode', 'occlusion_mode', 'occlusion_threshold', 'ultramax_small_face_mode',
  'ultramax_min_native_pixels', 'ambient_fill', 'hairline_offset_px', 'neck_protection', 'hair_matting', 'preserve_ears_glasses', 'jaw_feather_px',
  'skin_texture_retention', 'boundary_ribbon_matting', 'submental_contact_shadow', 'contact_shadow_opacity', 'contact_shadow_falloff_px',
  'sss_shadow_warmth', 'sss_warmth_amount', 'sensor_shutter_angle', 'grain_match_strength', 'identity_blend_t']);

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

/** [value, set, changed, reset] for one parameter. */
export function useParam(key) {
  const raw = useStudio((s) => s.parameters[key]);
  const setParam = useStudio((s) => s.setParam);
  const def = ENGINE_DEFAULTS[key];
  const value = raw ?? def;
  const set = (v) => setParam(key, OPT_IN.has(key) && same(v, def) ? undefined : v);
  return [value, set, !same(value, def), () => setParam(key, OPT_IN.has(key) ? undefined : def)];
}

/** How many of `keys` differ from their engine default. */
export function useChanged(keys) {
  return useStudio((s) => keys.filter((k) => !same(s.parameters[k] ?? ENGINE_DEFAULTS[k], ENGINE_DEFAULTS[k])).length);
}

export function Section({ id, title, accent, actions, beam = false, defaultOpen = true, keys, className = '', bodyClass = 'p-3', children, ...rest }) {
  const stored = useSectionUi((s) => s.open[id]);
  const toggle = useSectionUi((s) => s.toggle);
  const open = stored ?? defaultOpen;
  const changed = useChanged(keys || []);
  const bodyId = useId();
  const head = (
    <button type="button" className="st-head" aria-expanded={open} aria-controls={open ? bodyId : undefined} onClick={() => toggle(id, defaultOpen)}
      title={open ? `Collapse ${title}` : `Expand ${title}`} data-testid={`section-toggle-${id}`}>
      <ChevronDown size={14} className="st-chev" aria-hidden="true" />
      <span>{title}</span>
      {changed > 0 && <span className="st-changed" title={`${changed} setting${changed === 1 ? '' : 's'} changed from the engine default`}>{changed}</span>}
    </button>
  );
  return (
    <Panel title={head} accent={accent} actions={actions} beam={beam} className={`st-sec ${className}`} bodyClass={open ? bodyClass : 'hidden'} data-open={open ? 'true' : 'false'} data-testid={`section-${id}`} {...rest}>
      {open ? <div id={bodyId} className="st-body space-y-3">{children}</div> : null}
    </Panel>
  );
}

function ResetButton({ label, onReset }) {
  return <button type="button" className="st-reset" aria-label={`Reset ${label}`} title={`Reset ${label} to the engine default`} onClick={onReset}><RotateCcw size={11} aria-hidden="true" /></button>;
}

function useInfo(info, label) {
  const [open, setOpen] = useState(false);
  const id = useId();
  if (!info) return { button: null, text: null };
  return {
    button: (
      <button type="button" className={`st-info-btn ${open ? 'on' : ''}`} aria-expanded={open} aria-label={`About ${label}`} title={open ? 'Hide the note' : 'What this does'}
        onClick={(e) => { e.stopPropagation(); setOpen((o) => !o); }}><Info size={11} aria-hidden="true" /></button>
    ),
    text: open ? <div id={id} className="field-hint st-info">{info}</div> : null,
  };
}

export function RSlider({ label, value, min = 0, max = 1, step = 0.01, onChange, format, hint, info, changed = false, onReset, disabled = false, testId }) {
  const id = useId();
  const note = useInfo(info, label);
  const v = Number.isFinite(Number(value)) ? Number(value) : min;
  const fill = `${((v - min) / (max - min || 1)) * 100}%`;
  return (
    <div className="st-ctl" data-changed={changed ? 'true' : undefined} onDoubleClick={(e) => { if (changed && onReset && e.target.closest?.('label')) onReset(); }} style={disabled ? { opacity: 0.5 } : undefined}>
      <div className="flex items-center justify-between gap-2">
        <span className="flex min-w-0 items-center gap-1"><label className="field-label !mb-0" htmlFor={id}>{label}</label>{note.button}</span>
        <span className="flex items-center gap-1">
          {changed && onReset && <ResetButton label={label} onReset={onReset} />}
          <span className="font-mono text-[11.5px] text-[var(--accent-2)] tnum">{format ? format(v) : v}</span>
        </span>
      </div>
      <input id={id} type="range" className="range" min={min} max={max} step={step} value={v} disabled={disabled} style={{ '--fill': fill }}
        onChange={(e) => onChange(Number(e.target.value))} data-testid={testId} />
      {hint && <div className="field-hint">{hint}</div>}
      {note.text}
    </div>
  );
}

const asOption = (o) => (typeof o === 'object' ? o : { value: o, label: String(o) });

export function RSelect({ label, value, options = [], onChange, hint, info, changed = false, onReset, disabled = false, testId }) {
  const id = useId();
  const note = useInfo(info, label);
  const grouped = options.some((o) => o && o.group);
  const flat = (grouped ? options.flatMap((g) => g.options) : options).map(asOption);
  const known = flat.some((o) => String(o.value) === String(value ?? ''));
  return (
    <div className="st-ctl" data-changed={changed ? 'true' : undefined}>
      <div className="mb-1 flex items-center justify-between gap-2">
        <span className="flex min-w-0 items-center gap-1"><label className="field-label !mb-0" htmlFor={id}>{label}</label>{note.button}</span>
        {changed && onReset && <ResetButton label={label} onReset={onReset} />}
      </div>
      <select id={id} className="select" value={value ?? ''} disabled={disabled} onChange={(e) => onChange(e.target.value)} data-testid={testId}>
        {!known && value != null && value !== '' && <option value={value}>{String(value)}</option>}
        {grouped
          ? options.map((g) => <optgroup key={g.group} label={g.group}>{g.options.map(asOption).map((o) => <option key={o.value} value={o.value} disabled={o.disabled}>{o.label}</option>)}</optgroup>)
          : flat.map((o) => <option key={o.value} value={o.value} disabled={o.disabled}>{o.label}</option>)}
      </select>
      {hint && <div className="field-hint mt-1">{hint}</div>}
      {note.text}
    </div>
  );
}

export function RSwitch({ label, checked, onChange, hint, info, changed = false, onReset, disabled = false, testId }) {
  const note = useInfo(info, label);
  return (
    <div className="st-ctl" data-changed={changed ? 'true' : undefined}>
      <div className="flex items-center justify-between gap-2">
        <span className="flex min-w-0 items-center gap-1"><span className="field-label !mb-0 truncate" title={label}>{label}</span>{note.button}</span>
        <span className="flex shrink-0 items-center gap-1">
          {changed && onReset && <ResetButton label={label} onReset={onReset} />}
          <button type="button" role="switch" aria-checked={!!checked} aria-label={label} disabled={disabled} className={`switch ${checked ? 'on' : ''}`}
            onClick={() => onChange(!checked)} data-testid={testId}><i /></button>
        </span>
      </div>
      {hint && <div className="field-hint">{hint}</div>}
      {note.text}
    </div>
  );
}

/** A segmented radio row. options: [[value, label, title?]] */
export function Seg({ label, value, options, onChange, testId }) {
  return (
    <div>
      {label && <div className="field-label">{label}</div>}
      <div className="st-seg" role="radiogroup" aria-label={label} data-testid={testId}>
        {options.map(([v, text, title]) => (
          <button key={String(v)} type="button" role="radio" aria-checked={value === v} title={title || text} className="flex-1" onClick={() => onChange(v)}>{text}</button>
        ))}
      </div>
    </div>
  );
}

const pct = (v) => `${Math.round(v * 100)}%`;
const px = (v) => `${Number(v).toFixed(Number.isInteger(Number(v)) ? 0 : 1)} px`;
const deg = (v) => `${Math.round(v)}°`;
export const FORMATS = { pct, px, deg, raw: (v) => String(v) };

/** A slider bound to a workstation parameter. */
export function PSlider({ k, format = 'pct', ...rest }) {
  const [value, set, changed, reset] = useParam(k);
  return <RSlider value={value} onChange={set} changed={changed} onReset={reset} format={typeof format === 'function' ? format : FORMATS[format]} testId={`param-${k}`} {...rest} />;
}
export function PSelect({ k, ...rest }) {
  const [value, set, changed, reset] = useParam(k);
  return <RSelect value={value} onChange={set} changed={changed} onReset={reset} testId={`param-${k}`} {...rest} />;
}
export function PSwitch({ k, ...rest }) {
  const [value, set, changed, reset] = useParam(k);
  return <RSwitch checked={!!value} onChange={set} changed={changed} onReset={reset} testId={`param-${k}`} {...rest} />;
}
export function PSeg({ k, ...rest }) {
  const [value, set] = useParam(k);
  return <Seg value={value} onChange={set} testId={`param-${k}`} {...rest} />;
}

/** A short note row. tone: info | warn */
export function Note({ icon: Icon = Info, tone = 'info', children }) {
  return <div className={`st-note ${tone === 'warn' ? 'st-note-warn' : ''}`}><Icon size={13} aria-hidden="true" /><span>{children}</span></div>;
}
