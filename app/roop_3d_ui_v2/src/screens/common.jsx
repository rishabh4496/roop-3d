import React, { useCallback, useEffect, useState } from 'react';
import { RefreshCw, Loader2, Search } from 'lucide-react';
import { api } from '@v1/api';

/** GET `path` (v1 API prefix), refetched when `path` or `nonce` changes, or on reload(). */
export function useFetch(path, { interval = 0, enabled = true } = {}) {
  const [state, setState] = useState({ data: null, error: '', loading: !!path && enabled });
  const [nonce, setNonce] = useState(0);
  const reload = useCallback(() => setNonce((n) => n + 1), []);
  useEffect(() => {
    if (!path || !enabled) return undefined;
    let alive = true;
    let timer = 0;
    const load = async () => {
      setState((s) => ({ ...s, loading: true }));
      try { const data = await api(path); if (alive) setState({ data, error: '', loading: false }); }
      catch (e) { if (alive) setState((s) => ({ ...s, error: e.message || String(e), loading: false })); }
      if (alive && interval) timer = setTimeout(load, interval);
    };
    void load();
    return () => { alive = false; clearTimeout(timer); };
  }, [path, nonce, interval, enabled]);
  return { ...state, reload };
}

export function ScreenHead({ title, sub, children }) {
  return (
    <div className="mb-3 flex flex-wrap items-end gap-3">
      <div className="min-w-0">
        <h2 className="text-[20px] font-semibold tracking-tight text-white">{title}</h2>
        {sub && <p className="mt-0.5 max-w-3xl text-[12.5px] text-[var(--fg-dim)]">{sub}</p>}
      </div>
      <div className="ml-auto flex flex-wrap items-center gap-2">{children}</div>
    </div>
  );
}

export function SearchBox({ value, onChange, placeholder = 'Filter…' }) {
  return (
    <label className="relative block">
      <Search size={13} className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 text-[var(--fg-faint)]" />
      <input className="input !h-8 w-56 !pl-8 !text-[12.5px]" value={value} onChange={(e) => onChange(e.target.value)} placeholder={placeholder} aria-label={placeholder} />
    </label>
  );
}

export function ReloadButton({ onClick, loading }) {
  return <button type="button" className="btn btn-sm" onClick={onClick} disabled={loading}>{loading ? <Loader2 size={13} className="animate-spin" /> : <RefreshCw size={13} />} Refresh</button>;
}

export function Empty({ icon: Icon, title, children }) {
  return (
    <div className="panel grid place-items-center gap-2 p-10 text-center">
      {Icon && <Icon size={26} className="text-[var(--accent-2)]" />}
      <div className="text-[15px] font-semibold text-white">{title}</div>
      {children && <div className="max-w-md text-[12.5px] text-[var(--fg-dim)]">{children}</div>}
    </div>
  );
}

export function Stat({ label, value, sub, tone }) {
  return (
    <div className="rounded-xl border border-[var(--rule)] bg-white/[0.02] px-3 py-2">
      <div className="font-mono text-[10px] uppercase tracking-[0.12em] text-[var(--fg-faint)]">{label}</div>
      <div className={`mt-0.5 text-[17px] font-semibold tnum ${tone === 'warn' ? 'text-[var(--warn)]' : tone === 'bad' ? 'text-[var(--danger)]' : tone === 'ok' ? 'text-[var(--ok)]' : 'text-white'}`}>{value}</div>
      {sub && <div className="truncate text-[11px] text-[var(--fg-faint)]" title={typeof sub === 'string' ? sub : undefined}>{sub}</div>}
    </div>
  );
}

export const when = (iso) => {
  if (!iso) return '';
  const d = new Date(iso);
  const s = (Date.now() - d.getTime()) / 1000;
  if (s < 60) return 'just now';
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return d.toLocaleString();
};
export const bytes = (n) => (n >= 1 << 30 ? `${(n / (1 << 30)).toFixed(2)} GB` : n >= 1 << 20 ? `${(n / (1 << 20)).toFixed(1)} MB` : n >= 1024 ? `${Math.round(n / 1024)} KB` : `${n || 0} B`);
