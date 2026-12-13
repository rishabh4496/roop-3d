import React, { useEffect, useMemo, useState } from 'react';
import { Save, RotateCcw, Lock, Ban, Info, Loader2 } from 'lucide-react';
import { useStudio } from '../engine/studio';
import { notify } from '../ui/controls';
import { Panel } from '../fx/effects';
import { ScreenHead, SearchBox } from './common';
import { SETTING_GROUPS, SETTING_HELP, groupOf, settingLabel } from './settingsModel';

// Engine settings, generated from the engine's own schema (GET /system/capabilities legal_parameter_bounds):
// every setting it accepts appears with its real range and choices, the options the engine cannot run
// right now are disabled with its reason, and infrastructure settings are shown read-only. One PUT /config
// applies the whole draft; the live preview restarts on it.

const kindOf = (schema) => {
  if (!schema) return 'text';
  if (schema.const !== undefined) return 'const';
  if (schema.enum) return 'enum';
  if (schema.type === 'boolean') return 'bool';
  if (schema.type === 'integer' || schema.type === 'number') return 'number';
  if (schema.type === 'array') return 'list';
  if (schema.anyOf) {
    const t = schema.anyOf.find((x) => x.type !== 'null');
    return t?.type === 'integer' || t?.type === 'number' ? 'nnumber' : 'ntext';
  }
  return 'text';
};
const sliderable = (s) => (s.minimum !== undefined || s.exclusiveMinimum !== undefined) && (s.maximum !== undefined || s.exclusiveMaximum !== undefined) && ((s.maximum ?? s.exclusiveMaximum) - (s.minimum ?? s.exclusiveMinimum ?? 0)) <= 10000;

export default function Settings() {
  const caps = useStudio((s) => s.caps);
  const config = useStudio((s) => s.config);
  const busy = useStudio((s) => s.busy);
  const [draft, setDraft] = useState(config || {});
  const [q, setQ] = useState(() => new URLSearchParams(window.location.hash.split('?')[1] || '').get('q') || '');
  useEffect(() => { setDraft(config || {}); }, [config]);
  const schema = caps?.legal_parameter_bounds?.properties || {};
  const controls = caps?.workstation?.controls || {};
  const readOnly = caps?.workstation?.read_only_parameters || {};
  const disabled = caps?.workstation?.disabled_parameters || {};
  const keys = Object.keys(schema).filter((k) => k !== 'schema_version');
  const dirty = keys.filter((k) => JSON.stringify(draft[k]) !== JSON.stringify(config?.[k]));
  const match = (k) => !q || `${k} ${settingLabel(k, schema[k])} ${SETTING_HELP[k] || ''}`.toLowerCase().includes(q.toLowerCase());
  const groups = useMemo(() => SETTING_GROUPS.map((g) => ({ ...g, keys: keys.filter((k) => groupOf(k) === g.id && match(k)) })).filter((g) => g.keys.length),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [keys.join(), q]);
  const set = (k, v) => setDraft((d) => ({ ...d, [k]: v }));
  const save = () => useStudio.getState().saveSettings(draft).catch((e) => notify(e.message, 'error'));

  return (
    <div className="mx-auto max-w-6xl" data-testid="screen-settings">
      <ScreenHead title="Settings" sub={`${keys.length} engine settings, straight from the engine's schema. Changes apply to new previews and renders once saved.`}>
        <SearchBox value={q} onChange={setQ} placeholder="Find a setting" />
        <button type="button" className="btn btn-sm" disabled={!dirty.length} onClick={() => setDraft(config || {})}><RotateCcw size={13} /> Discard</button>
        <button type="button" className="btn btn-sm btn-primary" disabled={!dirty.length || !!busy} onClick={save} data-testid="settings-save">
          {busy === 'Applying settings' ? <Loader2 size={13} className="animate-spin" /> : <Save size={13} />} Save{dirty.length ? ` ${dirty.length}` : ''}
        </button>
      </ScreenHead>
      <div className="space-y-3">
        {groups.map((g) => (
          <Panel key={g.id} title={g.label} accent={`${g.keys.length}`} data-testid={`settings-${g.id}`}>
            <p className="-mt-1 mb-3 text-[12px] text-[var(--fg-faint)]">{g.description}</p>
            <div className="grid gap-x-5 gap-y-3 md:grid-cols-2">
              {g.keys.map((k) => <SettingRow key={k} k={k} schema={schema[k]} value={draft[k]} saved={config?.[k]} onChange={(v) => set(k, v)}
                options={controls[k]} readOnly={readOnly[k]} disabledReason={disabled[k]} />)}
            </div>
          </Panel>
        ))}
        {!groups.length && <div className="panel p-6 text-center text-[12.5px] text-[var(--fg-dim)]">No setting matches “{q}”.</div>}
      </div>
    </div>
  );
}

function SettingRow({ k, schema, value, saved, onChange, options, readOnly, disabledReason }) {
  const kind = kindOf(schema);
  const label = settingLabel(k, schema);
  const help = SETTING_HELP[k] || schema.description;
  const changed = JSON.stringify(value) !== JSON.stringify(saved);
  const locked = !!readOnly || !!disabledReason || kind === 'const';
  const def = schema.default;
  const isDefault = JSON.stringify(value) === JSON.stringify(def);
  let control;
  if (kind === 'bool') {
    control = <button type="button" role="switch" aria-checked={!!value} aria-label={label} disabled={locked} className={`switch ${value ? 'on' : ''}`} onClick={() => onChange(!value)}><i /></button>;
  } else if (kind === 'enum' || (options && Object.keys(options).length)) {
    const opts = options && Object.keys(options).length ? Object.entries(options) : (schema.enum || []).map((o) => [o, null]);
    control = (
      <select className="select" value={value ?? ''} disabled={locked} onChange={(e) => onChange(e.target.value)} aria-label={label}>
        {!opts.some(([o]) => o === value) && value != null && <option value={value}>{String(value)}</option>}
        {opts.map(([o, why]) => <option key={o} value={o} disabled={!!why} title={why || ''}>{o}{why ? ` — ${why}` : ''}</option>)}
      </select>
    );
  } else if (kind === 'number' || kind === 'nnumber') {
    const s = kind === 'nnumber' ? schema.anyOf.find((x) => x.type !== 'null') : schema;
    const int = s.type === 'integer';
    const lo = s.minimum ?? s.exclusiveMinimum ?? 0; const hi = s.maximum ?? s.exclusiveMaximum;
    const num = value == null ? '' : value;
    control = (
      <div className="flex items-center gap-2">
        {sliderable(s) && hi !== undefined && <input type="range" className="range flex-1" min={lo} max={hi} step={int ? 1 : (hi - lo) / 200} value={Number(num) || lo} disabled={locked}
          style={{ '--fill': `${(((Number(num) || lo) - lo) / (hi - lo || 1)) * 100}%` }} onChange={(e) => onChange(int ? Math.round(Number(e.target.value)) : Number(e.target.value))} aria-label={label} />}
        <input type="number" className="input !h-8 !text-[12.5px]" style={{ width: 112, flex: "none" }} value={num} min={lo} max={hi} step={int ? 1 : 'any'} disabled={locked}
          onChange={(e) => onChange(e.target.value === '' ? (kind === 'nnumber' ? null : def) : int ? Math.round(Number(e.target.value)) : Number(e.target.value))} aria-label={`${label} value`} />
      </div>
    );
  } else if (kind === 'list') {
    control = <textarea className="input min-h-[60px] w-full !text-[12px] font-mono" value={(value || []).join('\n')} disabled={locked} onChange={(e) => onChange(e.target.value.split('\n').map((x) => x.trim()).filter(Boolean))} aria-label={label} placeholder="one per line" />;
  } else {
    control = <input className="input !h-8 w-full !text-[12.5px]" value={value ?? ''} disabled={locked} onChange={(e) => onChange(kind === 'ntext' && !e.target.value ? null : e.target.value)} aria-label={label} />;
  }
  return (
    <div className="st-ctl" data-changed={changed ? 'true' : undefined} data-testid={`setting-${k}`}>
      <div className="mb-1 flex items-center gap-1.5">
        <span className="field-label !mb-0">{label}</span>
        {readOnly && <span title={readOnly}><Lock size={11} className="text-[var(--fg-faint)]" /></span>}
        {disabledReason && <span title={disabledReason}><Ban size={11} className="text-[var(--warn)]" /></span>}
        {!isDefault && !locked && def !== undefined && <button type="button" className="st-reset ml-auto" aria-label={`Reset ${label}`} title={`Reset to ${JSON.stringify(def)}`} onClick={() => onChange(def)}><RotateCcw size={11} /></button>}
      </div>
      {control}
      {(help || readOnly || disabledReason) && (
        <div className="field-hint mt-1 flex gap-1"><Info size={11} className="mt-[2px] shrink-0" />
          <span>{disabledReason || readOnly || help}{!disabledReason && !readOnly && def !== undefined ? ` · default ${JSON.stringify(def)}` : ''}</span></div>
      )}
    </div>
  );
}
