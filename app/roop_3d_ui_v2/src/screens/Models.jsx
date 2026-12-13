import React, { useMemo, useState } from 'react';
import { Boxes, Download, X, FolderInput, ScanSearch, Loader2, Cpu, Zap, ShieldAlert, CheckCircle2 } from 'lucide-react';
import { useModelCatalog, modelStatus, modelTitle, STATUS_META, isInstalled, ACTIVE_DOWNLOAD, startModelDownload, cancelModelDownload, rescanModels, importLocalWeights } from '@v1/stores/modelCatalog';
import { useStudio } from '../engine/studio';
import { notify } from '../ui/controls';
import { Panel } from '../fx/effects';
import { ScreenHead, SearchBox, Stat, useFetch, bytes } from './common';

// Every registered model: its state on this machine, verified SHA-256 status, licence, size and
// TensorRT cache; download (with licence acceptance where the registry requires it), cancel, rescan
// the folders, or import a local bundle. Also the render engines and the models loaded right now.

const CATS = [['all', 'All'], ['swapper', 'Swappers'], ['enhancer', 'Enhancers'], ['detector', 'Detectors'], ['occluder', 'Occluders'], ['upscaler', 'Upscalers'], ['other', '3D & other']];
const TONE = { trt: 'on', ready: 'on', disk: '', download: '', locate: '', blocked: '' };

export default function Models() {
  const catalog = useModelCatalog();
  const engines = useStudio((s) => s.engines);
  const config = useStudio((s) => s.config);
  const active = useFetch('/models/active', { interval: 8000 });
  const [cat, setCat] = useState('all');
  const [q, setQ] = useState('');
  const [installedOnly, setInstalledOnly] = useState(false);
  const [scanning, setScanning] = useState(false);
  const [importPath, setImportPath] = useState('');
  const [importing, setImporting] = useState(false);
  const [accept, setAccept] = useState(null);
  const models = catalog.models || [];
  const counts = useMemo(() => Object.fromEntries(CATS.map(([c]) => [c, models.filter((m) => c === 'all' || m.category === c).length])), [models]);
  const shown = models.filter((m) => (cat === 'all' || m.category === cat) && (!installedOnly || isInstalled(modelStatus(m)))
    && (!q || `${m.id} ${m.name} ${modelTitle(m)}`.toLowerCase().includes(q.toLowerCase())));
  const installed = models.filter((m) => isInstalled(modelStatus(m))).length;
  const rescan = async () => {
    setScanning(true);
    try { const r = await rescanModels(); notify(`Rescanned: ${r.installed}/${r.models} installed`); } catch (e) { notify(e.message, 'error'); } finally { setScanning(false); }
  };
  const doImport = async () => {
    setImporting(true);
    try {
      const r = await importLocalWeights(importPath);
      notify(`Imported ${r.imported?.length || 0}, skipped ${r.skipped?.length || 0}${r.corrupted?.length ? `, ${r.corrupted.length} corrupted` : ''}`, r.corrupted?.length ? 'warn' : 'success');
    } catch (e) { notify(e.message, 'error'); } finally { setImporting(false); }
  };
  const download = async (m, accepted = false) => {
    if (m.manual_acceptance_required && !accepted) { setAccept(m); return; }
    setAccept(null);
    try { await startModelDownload(m, accepted); notify(`Downloading ${modelTitle(m)}`); } catch (e) { notify(e.message, 'error'); }
  };
  const act = active.data?.active || {};
  const sel = active.data?.selected || {};

  return (
    <div className="mx-auto max-w-7xl" data-testid="screen-models">
      <ScreenHead title="Models" sub="Weights are verified against the registry by SHA-256 before the engine loads them. Weights you place in app/models are trusted locally.">
        <SearchBox value={q} onChange={setQ} placeholder="Filter models" />
        <button type="button" className="btn btn-sm" onClick={rescan} disabled={scanning} data-testid="models-rescan">{scanning ? <Loader2 size={13} className="animate-spin" /> : <ScanSearch size={13} />} Rescan folders</button>
      </ScreenHead>
      <div className="mb-3 grid grid-cols-2 gap-2 md:grid-cols-5">
        <Stat label="Registered" value={models.length} />
        <Stat label="Installed" value={installed} tone="ok" />
        <Stat label="Swapper (live)" value={act.swapper?.model_id || sel.swapper_model || config?.swapper_model_id || '—'} sub={act.swapper ? `loaded · ${act.swapper.provider.replace('ExecutionProvider', '')} ${act.swapper.precision}` : 'selected'} />
        <Stat label="Detector (live)" value={act.detector?.model_id || sel.detector_model || '—'} sub={act.detector ? `loaded · ${act.detector.provider.replace('ExecutionProvider', '')} ${act.detector.precision}` : 'selected'} />
        <Stat label="Enhancer (live)" value={act.enhancer?.model_id || sel.enhancer_model || '—'} sub={act.enhancer ? `loaded · ${act.enhancer.provider.replace('ExecutionProvider', '')} ${act.enhancer.precision}` : 'selected'} />
      </div>

      {engines.length > 0 && (
        <Panel title="Render engines" className="mb-3" accent={`${engines.filter((e) => e.selectable).length}/${engines.length} selectable`}>
          <div className="grid gap-2 md:grid-cols-2 xl:grid-cols-3" data-testid="engines">
            {engines.map((e) => (
              <div key={e.engine_id} className="rounded-xl border border-[var(--rule)] p-2.5">
                <div className="flex items-center gap-2">
                  <Cpu size={14} className={e.selectable ? 'text-[var(--ok)]' : 'text-[var(--fg-faint)]'} />
                  <span className="truncate text-[12.5px] font-semibold text-white">{e.name}</span>
                  <span className={`chip ml-auto ${e.selectable ? 'on' : ''}`}>{String(e.status).toLowerCase().replaceAll('_', ' ')}</span>
                </div>
                {(e.evidence || e.purpose) && <p className="mt-1 line-clamp-2 text-[11px] text-[var(--fg-faint)]">{e.evidence || e.purpose}</p>}
              </div>
            ))}
          </div>
        </Panel>
      )}

      <div className="mb-2 flex flex-wrap items-center gap-2">
        <div className="st-seg" role="radiogroup" aria-label="Category">
          {CATS.map(([c, l]) => <button key={c} type="button" role="radio" aria-checked={cat === c} onClick={() => setCat(c)}>{l} <span className="font-mono text-[10px] text-[var(--fg-faint)]">{counts[c]}</span></button>)}
        </div>
        <button type="button" role="switch" aria-checked={installedOnly} className={`chip ${installedOnly ? 'on' : ''}`} onClick={() => setInstalledOnly((v) => !v)}>Installed only</button>
      </div>

      {accept && (
        <div className="st-note st-note-warn mb-2" role="dialog" aria-label="Licence acceptance">
          <ShieldAlert size={14} />
          <span className="min-w-0 flex-1">
            <b>{modelTitle(accept)}</b> requires accepting its licence ({accept.license_id || 'see notice'}{accept.commercial_use ? ` · commercial use: ${accept.commercial_use}` : ''}).
            {accept.license_notice && <span className="mt-1 block text-[11px]">{accept.license_notice}</span>}
            <span className="mt-1.5 flex gap-1.5"><button type="button" className="btn btn-sm btn-primary" onClick={() => download(accept, true)}>I accept, download</button><button type="button" className="btn btn-sm" onClick={() => setAccept(null)}>Cancel</button></span>
          </span>
        </div>
      )}

      <div className="panel overflow-hidden" data-testid="model-list">
        {!catalog.loaded && <div className="p-4"><div className="bar indeterminate"><i /></div></div>}
        {catalog.error && <div className="st-note st-note-warn m-3">{catalog.error}</div>}
        <div className="divide-y divide-[var(--rule)]">
          {shown.map((m) => {
            const st = modelStatus(m);
            const dl = catalog.downloads?.[m.id];
            const downloading = dl && ACTIVE_DOWNLOAD.includes(dl.state);
            return (
              <div key={m.id} className="flex flex-wrap items-center gap-3 px-3 py-2" data-testid={`model-${m.id}`}>
                <span className="w-5 text-center" title={STATUS_META[st].hint}>{STATUS_META[st].glyph}</span>
                <div className="min-w-0 flex-1">
                  <div className="truncate text-[12.5px] font-semibold text-white">{modelTitle(m)} <span className="font-mono text-[10.5px] font-normal text-[var(--fg-faint)]">{m.id}</span></div>
                  <div className="flex flex-wrap gap-x-2 font-mono text-[10.5px] text-[var(--fg-faint)]">
                    <span>{m.category}</span>
                    {m.size_bytes ? <span>{bytes(m.size_bytes)}</span> : null}
                    {m.license_id && <span>{m.license_id}</span>}
                    {m.trt_cached && <span className="text-[var(--accent-2)]"><Zap size={10} className="inline" /> TRT cached</span>}
                    {m.vram_loaded && <span className="text-[var(--ok)]">in VRAM</span>}
                    {m.supports_3d_hybrid && <span>3D hybrid</span>}
                    {m.local_trust && <span>local trust</span>}
                  </div>
                  {downloading && <div className="bar mt-1"><i style={{ width: `${dl.percent || 0}%` }} /></div>}
                  {dl?.state === 'failed' && <div className="text-[11px] text-[var(--danger)]">download failed{dl.error_code ? `: ${dl.error_code}` : ''}</div>}
                </div>
                <span className={`chip ${TONE[st]}`}>{isInstalled(st) ? <CheckCircle2 size={11} /> : null}{STATUS_META[st].label}</span>
                {downloading
                  ? <button type="button" className="btn btn-sm" onClick={() => cancelModelDownload(m.id).catch((e) => notify(e.message, 'error'))}><X size={12} /> {Math.round(dl.percent || 0)}%</button>
                  : st === 'download' ? <button type="button" className="btn btn-sm btn-primary" onClick={() => download(m)} data-testid={`download-${m.id}`}><Download size={12} /> Download</button>
                  : st === 'locate' ? <span className="text-[11px] text-[var(--fg-faint)]">place the file in app/models, then Rescan</span> : null}
              </div>
            );
          })}
          {catalog.loaded && !shown.length && <div className="p-6 text-center text-[12.5px] text-[var(--fg-dim)]"><Boxes size={18} className="mx-auto mb-1" /> No model matches.</div>}
        </div>
      </div>

      <Panel title="Import local weights" className="mt-3">
        <p className="mb-2 text-[12px] text-[var(--fg-dim)]">A folder or a .zip on this machine holding model files. Only files whose SHA-256 and size match a registry record are installed; anything else is listed back to you.</p>
        <div className="flex gap-2">
          <input className="input !h-8 flex-1 !text-[12.5px]" placeholder="C:\\path\\to\\models or bundle.zip" value={importPath} onChange={(e) => setImportPath(e.target.value)} aria-label="Folder or zip path" />
          <button type="button" className="btn btn-sm" disabled={!importPath.trim() || importing} onClick={doImport}>{importing ? <Loader2 size={13} className="animate-spin" /> : <FolderInput size={13} />} Import</button>
        </div>
      </Panel>
    </div>
  );
}
