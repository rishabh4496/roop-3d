import React, { useCallback, useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion, MotionConfig } from 'framer-motion';
import { Clapperboard, ListVideo, Library as LibraryIcon, Boxes, FolderOpen, Settings2, TerminalSquare, Box, WifiOff, RefreshCw, Search, PanelLeftOpen, Loader2, Cpu } from 'lucide-react';
import { useStudio, readinessOf } from './engine/studio';
import { useRun } from './engine/run';
import Studio from './studio/Studio';
import { RunControls } from './studio/RunDeck';
import Renders from './screens/Renders';
import Library from './screens/Library';
import Models from './screens/Models';
import Projects from './screens/Projects';
import Settings from './screens/Settings';
import System from './screens/System';
import HorizonCanvas from './fx/HorizonCanvas';
import TerminalDock from './fx/TerminalDock';
import BootSequence from './fx/BootSequence';
import FxPanel from './fx/FxPanel';
import { Dock, SplitText } from './fx/effects';
import { useFxStore } from './fx/fxStore';
import { variantsFor } from './fx/transitions';
import { termLog } from './fx/termFeed';
import { Toasts, notify } from './ui/controls';
import CommandPalette from './ui/CommandPalette';
import ScreenBoundary from './shell/ScreenBoundary';
import StatusBar from './shell/StatusBar';
import NotificationCenter from './shell/NotificationCenter';
import ShortcutsOverlay from './shell/ShortcutsOverlay';
import DropOverlay from './shell/DropOverlay';
import OfflineBanner, { useAutoRetry } from './shell/OfflineBanner';
import NavRail from './shell/NavRail';
import Breadcrumb from './shell/Breadcrumb';
import RunLifecycle from './shell/RunLifecycle';
import { useQueueCounts } from './shell/queueCounts';
import { useShellPrefs, useLite } from './shell/prefs';
import { useApplyPrefs } from './shell/applyPrefs';
import { emitShell } from './shell/events';
import { HINTS, isTyping } from './shell/shortcuts';

// Roop 3D React UI 2.0 - the shell: hash routes, boot sequence, the top bar (route trail, engine chip,
// the render's Pause / Cancel, palette, notifications, effects), the dock or rail, the status bar, the
// terminal and the screen transitions. The engine work lives in engine/studio.js and engine/run.js.

const SCREENS = [
  { id: 'studio', label: 'Studio', icon: Clapperboard, kbd: 'Alt 1', render: (p) => <Studio {...p} /> },
  { id: 'queue', label: 'Renders', icon: ListVideo, kbd: 'Alt 2', render: () => <Renders /> },
  { id: 'library', label: 'FaceSets', icon: LibraryIcon, kbd: 'Alt 3', render: () => <Library /> },
  { id: 'models', label: 'Models', icon: Boxes, kbd: 'Alt 4', render: () => <Models /> },
  { id: 'projects', label: 'Projects', icon: FolderOpen, kbd: 'Alt 5', render: () => <Projects /> },
  { id: 'settings', label: 'Settings', icon: Settings2, kbd: 'Alt 6', render: () => <Settings /> },
  { id: 'system', label: 'System', icon: Cpu, kbd: 'Alt 7', render: () => <System /> },
];
const ids = SCREENS.map((s) => s.id);
const fromHash = () => {
  const id = String(window.location.hash || '').replace(/^#\/?/, '').split(/[/?]/)[0];
  return ids.includes(id) ? id : 'studio';
};

function EngineChip() {
  const online = useRun((r) => r.online);
  const socket = useRun((r) => r.socket);
  const meta = useStudio((s) => s.meta);
  if (!online) return <span className="badge badge-danger"><WifiOff size={12} /> engine unreachable</span>;
  return (
    <span className="chip max-md:!hidden" title={socket ? 'Live telemetry socket connected' : 'Polling (socket not connected)'} data-testid="engine-chip">
      <span className={socket ? 'live-dot' : 'h-[7px] w-[7px] rounded-full bg-[var(--warn)]'} />
      <Box size={12} /> {String(meta?.active_provider || '…').replace('ExecutionProvider', '')}{meta?.tensorrt_active ? ' · trt' : ''}
    </span>
  );
}

export default function App() {
  const [screen, setScreen] = useState(fromHash);
  const [hash, setHash] = useState(() => window.location.hash);
  const [error, setError] = useState(null);
  const booted = useStudio((s) => s.booted);
  const meta = useStudio((s) => s.meta);
  const config = useStudio((s) => s.config);
  const processing = useRun((r) => r.progress.processing);
  const progress = useRun((r) => r.progress);
  const transition = useFxStore((s) => s.transition);
  const palette = useFxStore((s) => s.palette);
  const grain = useFxStore((s) => s.grain);
  const sunray = useFxStore((s) => s.sunray);
  const terminal = useFxStore((s) => s.terminal);
  const toggleFx = useFxStore((s) => s.toggleFx);
  const nav = useShellPrefs((s) => s.nav);
  const railCollapsed = useShellPrefs((s) => s.railCollapsed);
  const statusbar = useShellPrefs((s) => s.statusbar);
  const setPref = useShellPrefs((s) => s.setPref);
  const queue = useQueueCounts();
  const mainRef = useRef(null);

  const lite = useLite(!!processing);
  useApplyPrefs(lite);
  useEffect(() => { document.documentElement.dataset.palette = palette; }, [palette]);
  useEffect(() => { document.documentElement.classList.toggle('no-sunray', !sunray || lite); }, [sunray, lite]);
  useEffect(() => () => useRun.getState().stop(), []);

  const boot = useCallback(async () => {
    setError(null);
    try { await useStudio.getState().boot(); } catch (e) { setError(e.message || String(e)); }
  }, []);
  useEffect(() => { void boot(); }, [boot]);
  const bootAttempt = useCallback(async () => {
    try { await useStudio.getState().boot(); setError(null); return true; } catch (e) { setError(e.message || String(e)); return false; }
  }, []);
  const retry = useAutoRetry(!!error && !booted, bootAttempt);

  const go = useCallback((id, query) => {
    if (!ids.includes(id)) return;
    const next = `#/${id}${query ? `?${query}` : ''}`;
    if (window.location.hash !== next) window.location.hash = next;
    setScreen(id);
  }, []);
  useEffect(() => {
    if (!window.location.hash) window.history.replaceState(null, '', `#/${screen}`);
    const onHash = () => { setScreen(fromHash()); setHash(window.location.hash); };
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { termLog(`goto ${screen}`, 'info', 'nav'); }, [screen]);
  useEffect(() => {
    const onOutput = () => go('queue');
    window.addEventListener('roop:open-output', onOutput);
    return () => window.removeEventListener('roop:open-output', onOutput);
  }, [go]);

  // Global keys: Alt 1-7 screens, Ctrl S save, Ctrl Enter render, Ctrl Z / Ctrl Y undo / redo.
  useEffect(() => {
    const onKey = (e) => {
      if (e.altKey && !e.ctrlKey && !e.metaKey) {
        const i = Number(e.key) - 1;
        if (/^[1-9]$/.test(e.key) && i < SCREENS.length) { e.preventDefault(); go(SCREENS[i].id); }
        return;
      }
      if (!(e.ctrlKey || e.metaKey) || !useStudio.getState().booted) return;
      const st = useStudio.getState();
      const k = e.key.toLowerCase();
      if (k === 's') { e.preventDefault(); if (!readinessOf(st)) st.saveProject().catch((err) => notify(err.message, 'error')); else notify(readinessOf(st), 'warn'); }
      else if (k === 'enter') { e.preventDefault(); if (!useRun.getState().progress.processing) st.render().catch((err) => notify(err.message, 'error')); }
      else if (isTyping(e.target)) return;
      else if (k === 'z' && !e.shiftKey) { e.preventDefault(); st.undo(); }
      else if (k === 'y' || (k === 'z' && e.shiftKey)) { e.preventDefault(); st.redo(); }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [go]);

  const toggleTerminal = useCallback(() => { if (!useFxStore.getState().terminal) toggleFx('terminal'); toggleFx('terminalOpen'); }, [toggleFx]);

  const current = SCREENS.find((s) => s.id === screen) || SCREENS[0];
  const navItems = [
    ...SCREENS.map((s) => ({ id: s.id, label: s.label, icon: s.icon, kbd: s.kbd, badge: s.id === 'queue' ? queue.pending + queue.active : 0 })),
    { sep: true, key: 'sep' },
    { id: 'terminal', label: 'Terminal', icon: TerminalSquare, kbd: 'Ctrl `' },
  ];
  const onNav = (id) => { if (id === 'terminal') toggleTerminal(); else go(id); };
  const reserve = `var(--sh-status-h, 0px) + ${terminal ? 'var(--term-reserve, 33px)' : '0px'}`;
  const bottomPad = `calc(${reserve} + ${nav === 'dock' ? '86px' : '12px'})`;

  return (
    <MotionConfig reducedMotion={lite ? 'always' : 'user'}>
      <HorizonCanvas busy={!!processing} lite={lite} />
      {grain && !lite && <div className="v2-grain" aria-hidden="true" />}
      <BootSequence meta={meta} settings={config} error={error} />
      <RunLifecycle />
      <div className="relative z-10 flex h-full flex-col">
        <header className="topbar">
          {nav === 'hidden' && (
            <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Show navigation" title="Show navigation" onClick={() => setPref({ nav: 'dock' })} data-testid="show-nav"><PanelLeftOpen size={16} /></button>
          )}
          <a href="#/studio" className="flex items-center gap-2.5" aria-label="Roop 3D 2.0, Studio">
            <span className="brand-mark"><Box size={15} /></span>
            <span className="hidden leading-tight sm:block">
              <span className="block text-[13.5px] font-semibold tracking-tight"><span className="sunray">Roop 3D</span> <span className="font-mono text-[11px] text-[var(--accent-2)]">2.0</span></span>
              <span className="block font-mono text-[10px] text-[var(--fg-faint)]">{meta?.git_version || 'engine'}{meta?.profile ? ` · ${meta.profile}` : ''}</span>
            </span>
          </a>
          <span className="mx-1 hidden h-6 w-px bg-white/10 md:block" aria-hidden="true" />
          <div className="min-w-0">
            <Breadcrumb screen={screen} label={current.label} hash={hash} go={go} />
            <h1 className="truncate text-[15px] font-semibold leading-tight"><SplitText key={screen} text={current.label} /></h1>
          </div>
          <div className="ml-auto flex items-center gap-2">
            <EngineChip />
            {booted && <RunControls compact />}
            <button type="button" className="btn btn-sm sh-palette-btn" onClick={() => emitShell('palette')} aria-label="Open the command palette" title={`Command palette (${HINTS.palette()})`} data-testid="open-palette">
              <Search size={14} /> <span className="max-lg:hidden">Search</span> <kbd className="sh-kbd max-lg:hidden">{HINTS.palette()}</kbd>
            </button>
            <NotificationCenter />
            <FxPanel />
          </div>
        </header>

        {booted && <OfflineBanner />}

        <div className="flex min-h-0 flex-1">
          {nav === 'rail' && <NavRail items={navItems} active={screen} onSelect={onNav} collapsed={railCollapsed} onToggle={() => setPref({ railCollapsed: !railCollapsed })} />}
          <main ref={mainRef} className="relative min-h-0 min-w-0 flex-1 overflow-y-auto overflow-x-hidden px-3 pt-3" style={{ paddingBottom: bottomPad }}>
            {error && !booted ? (
              <div className="mx-auto mt-16 max-w-lg panel p-6 text-center" role="alert">
                <WifiOff size={28} className="mx-auto text-[var(--danger)]" />
                <div className="mt-2 text-lg font-semibold">Can't reach the Roop 3D engine</div>
                <div className="mt-1 text-[13px] text-[var(--fg-dim)] selectable">{error}</div>
                <div className="mt-2 text-[12px] text-[var(--fg-faint)] tnum">{retry.checking ? 'Checking…' : `Retrying in ${retry.secs}s`}</div>
                <button type="button" className="btn btn-primary mt-4" onClick={retry.retryNow} disabled={retry.checking}>
                  {retry.checking ? <Loader2 size={15} className="animate-spin" /> : <RefreshCw size={15} />} Retry now
                </button>
              </div>
            ) : !booted ? (
              <div className="grid h-[60vh] place-items-center"><div className="bar indeterminate w-64"><i /></div></div>
            ) : (
              <AnimatePresence mode="wait" onExitComplete={() => { if (mainRef.current) mainRef.current.scrollTop = 0; }}>
                <motion.div key={screen} variants={variantsFor(lite ? 'none' : transition)} initial="initial" animate="animate" exit="exit"
                  data-transition={lite ? 'none' : transition} className={screen === 'studio' ? 'xl:h-full xl:min-h-[640px]' : ''}>
                  <ScreenBoundary key={screen} name={screen} onHome={() => go('studio')}>{current.render({ onOpenLibrary: () => go('library') })}</ScreenBoundary>
                </motion.div>
              </AnimatePresence>
            )}
          </main>
        </div>
      </div>

      {nav === 'dock' && <Dock items={navItems} active={screen} onSelect={onNav} />}
      {booted && <CommandPalette screens={SCREENS} screen={screen} go={go} toggleTerminal={toggleTerminal} />}
      <ShortcutsOverlay screens={SCREENS} />
      {booted && <DropOverlay />}
      {terminal && <TerminalDock progress={progress} tabs={SCREENS} onNavigate={go} onOpenPalette={() => emitShell('palette')} />}
      {statusbar && booted && <StatusBar go={go} lite={lite} />}
      <Toasts />
    </MotionConfig>
  );
}
