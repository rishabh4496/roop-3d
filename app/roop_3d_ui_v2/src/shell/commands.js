// The command palette's commands: everything reachable without an argument. Layout and Preview
// actions are the `roop:layout` / `roop:preview` window events their owners listen for; the rest
// calls the same store actions the buttons do. An action that cannot run right now is listed with
// the reason instead of being hidden.
import { useMemo } from 'react';
import { post } from '@v1/api';
import { PIPELINE_NODES } from '@v1/components/workstation/pipeline';
import { useStudio, readinessOf } from '../engine/studio';
import { useRun } from '../engine/run';
import { useFxStore, TRANSITIONS, PALETTES } from '../fx/fxStore';
import { notify } from '../ui/controls';
import { useShellPrefs, DENSITIES, NAV_MODES, SCALE_MIN, SCALE_MAX, SCALE_STEP } from './prefs';
import { emit, emitShell } from './events';
import { HINTS } from './shortcuts';

export const GROUP_ORDER = ['Navigate', 'Studio layout', 'Preview', 'Render', 'Faces', 'Appearance', 'System', 'Help'];

const STUDIO_WAIT_MS = 600; // the Studio must mount (the screen transition runs first) before it can hear an event
const on = (v) => (v ? 'on' : 'off');

export function useCommands({ screens, screen, go, toggleTerminal }) {
  const studio = useStudio();
  const p = useRun((r) => r.progress);
  const control = useRun((r) => r.control);
  const fx = useFxStore();
  const prefs = useShellPrefs();
  const why = readinessOf(studio);

  return useMemo(() => {
    const toStudio = (name, action) => () => {
      if (screen !== 'studio') { go('studio'); setTimeout(() => emit(name, action), STUDIO_WAIT_MS); } else emit(name, action);
    };
    const cmd = (group, id, label, run, extra = {}) => ({ id, group, label, run, ...extra });
    const list = [];

    screens.forEach((s) => list.push(cmd('Navigate', `go-${s.id}`, s.label, () => go(s.id), { hint: s.kbd, keywords: ['go', 'open', 'screen'], state: screen === s.id ? 'here' : '' })));

    const lay = (id, label, action, extra) => list.push(cmd('Studio layout', id, label, toStudio('roop:layout', action), { keywords: ['studio', 'panels', 'layout'], ...extra }));
    lay('layout-default', 'Layout: default', 'preset:default');
    lay('layout-focus', 'Layout: focus (viewport and timeline only)', 'preset:focus', { hint: HINTS['layout-focus']() });
    lay('layout-theater', 'Layout: theater (largest viewport)', 'preset:theater', { hint: HINTS['layout-theater']() });
    lay('layout-review', 'Layout: review (wider right column)', 'preset:review');
    lay('layout-left', 'Toggle the left panel (media, cast and people)', 'toggle:left');
    lay('layout-right', 'Toggle the right panel (render and settings)', 'toggle:right');
    lay('layout-timeline', 'Toggle the timeline', 'toggle:timeline');
    lay('layout-reset', 'Reset the Studio layout', 'reset');

    const pre = (id, label, action, extra) => list.push(cmd('Preview', id, label, toStudio('roop:preview', action), { keywords: ['viewport', 'preview'], ...extra }));
    pre('pv-swap', 'Show the swap', 'mode:swap');
    pre('pv-original', 'Show the original', 'mode:original');
    pre('pv-compare', 'Compare: wipe original and swap', 'mode:compare');
    pre('pv-quad', 'Compare: four-up (original, swap, matte, pose)', 'mode:quad');
    PIPELINE_NODES.forEach((n, i) => pre(`pv-solo-${n.id}`, `Solo pipeline stage ${i + 1}: ${n.label}`, `solo:${n.id}`, { keywords: ['pipeline', 'stage', 'buffer', 'solo', n.short || ''] }));
    pre('pv-fit', 'Zoom to fit', 'fit', { hint: HINTS['pv-fit']() });
    pre('pv-100', 'Zoom to 100%', 'zoom100', { hint: HINTS['pv-100']() });
    pre('pv-in', 'Zoom in', 'zoomin', { hint: HINTS['pv-in']() });
    pre('pv-out', 'Zoom out', 'zoomout', { hint: HINTS['pv-out']() });
    pre('pv-guides', 'Toggle guides', 'guides', { hint: HINTS['pv-guides']() });
    pre('pv-fullscreen', 'Full-screen preview', 'fullscreen', { hint: HINTS['pv-fullscreen']() });
    pre('pv-snapshot', 'Save a snapshot of the preview', 'snapshot');

    const job = p.job;
    list.push(
      cmd('Render', 'run-start', 'Render the current setup', () => { go('studio'); void studio.render(); }, { disabled: why || '', keywords: ['start', 'queue', 'export'] }),
      cmd('Render', 'run-save', 'Save the project', () => void studio.saveProject(), { disabled: why || '', keywords: ['project'] }),
      cmd('Render', 'run-pause', p.paused ? 'Resume render' : 'Pause render', () => job && control(job, p.paused ? 'resume' : 'pause'), { disabled: job ? '' : 'no render is running' }),
      cmd('Render', 'run-stop', 'Cancel render', () => job && control(job, 'cancel'), { disabled: job ? '' : 'no render is running' }),
      cmd('Render', 'undo', 'Undo the last settings change', () => studio.undo(), { hint: 'Ctrl Z', disabled: studio.past.length ? '' : 'nothing to undo' }),
      cmd('Render', 'redo', 'Redo', () => studio.redo(), { hint: 'Ctrl Y', disabled: studio.future.length ? '' : 'nothing to redo' }),
      cmd('Faces', 'faces-scan', 'Scan the target for people', () => { go('studio'); void studio.inspect(); }, { disabled: studio.target ? '' : 'no target loaded', keywords: ['inspect', 'detect', 'tracks'] }),
      cmd('Faces', 'faces-library', 'Open the FaceSet library', () => go('library'), { keywords: ['source', 'cast'] }),
    );

    const app = (id, label, run, extra) => list.push(cmd('Appearance', id, label, run, extra));
    app('terminal', 'Toggle the terminal', toggleTerminal, { hint: HINTS.terminal() });
    PALETTES.forEach((pl) => app(`palette-${pl.id}`, `Palette: ${pl.label}`, () => fx.setFx({ palette: pl.id }), { keywords: ['colour', 'color', 'accent', 'theme'], state: fx.palette === pl.id ? 'current' : '' }));
    TRANSITIONS.forEach((t) => app(`transition-${t.id}`, `Transition: ${t.label}`, () => fx.setFx({ transition: t.id }), { keywords: ['animation', 'screen change'], state: fx.transition === t.id ? 'current' : '' }));
    app('fx-grain', 'Toggle film grain', () => fx.toggleFx('grain'), { state: on(fx.grain) });
    app('fx-sunray', 'Toggle the title light sweep', () => fx.toggleFx('sunray'), { keywords: ['sunray'], state: on(fx.sunray) });
    app('fx-ambient', 'Toggle the 3D horizon', () => fx.toggleFx('ambient'), { keywords: ['background', 'canvas'], state: on(fx.ambient) });
    app('perf-mode', 'Performance mode: no horizon, grain, blur or animation', () => prefs.togglePref('performance'), { keywords: ['lite', 'fast', 'gpu', 'effects'], state: on(prefs.performance) });
    app('perf-auto', 'Auto-lite while rendering', () => prefs.togglePref('autoLite'), { keywords: ['performance', 'lite', 'gpu'], state: on(prefs.autoLite) });
    DENSITIES.forEach((d) => app(`density-${d.id}`, `Density: ${d.label}`, () => prefs.setPref({ density: d.id }), { keywords: ['spacing', 'size'], state: prefs.density === d.id ? 'current' : '' }));
    app('scale-up', 'UI scale: larger', () => prefs.setPref({ uiScale: prefs.uiScale + SCALE_STEP }), { disabled: prefs.uiScale >= SCALE_MAX ? `already ${SCALE_MAX}%` : '', keywords: ['zoom', 'font', 'bigger'], state: `${prefs.uiScale}%` });
    app('scale-down', 'UI scale: smaller', () => prefs.setPref({ uiScale: prefs.uiScale - SCALE_STEP }), { disabled: prefs.uiScale <= SCALE_MIN ? `already ${SCALE_MIN}%` : '', keywords: ['zoom', 'font'], state: `${prefs.uiScale}%` });
    app('scale-reset', 'UI scale: reset to 100%', () => prefs.setPref({ uiScale: 100 }), { disabled: prefs.uiScale === 100 ? 'already 100%' : '', keywords: ['zoom', 'font'] });
    NAV_MODES.forEach((m) => app(`nav-${m.id}`, `Navigation: ${m.label}`, () => prefs.setPref({ nav: m.id }), { keywords: ['menu', 'dock', 'rail', 'sidebar'], state: prefs.nav === m.id ? 'current' : '' }));
    app('statusbar', 'Toggle the status bar', () => prefs.togglePref('statusbar'), { keywords: ['footer', 'telemetry'], state: on(prefs.statusbar) });
    app('prefs-reset', 'Reset appearance and performance preferences', () => { prefs.resetPrefs(); notify('Appearance and performance preferences reset', 'info'); }, { keywords: ['defaults'] });

    list.push(
      cmd('System', 'sys-purge', 'Free GPU memory (purge VRAM)', async () => { try { await post('/system/purge-vram', {}); notify('VRAM purged'); } catch (e) { notify(e.message, 'error'); } }, { disabled: p.processing ? 'a render is running' : '', keywords: ['vram', 'gpu', 'memory'] }),
      cmd('System', 'sys-rescan', 'Rescan the model folder', () => go('models'), { keywords: ['models', 'weights'] }),
      cmd('System', 'sys-v1', 'Open React UI 1.0', () => { window.location.href = '/v1/'; }, { keywords: ['classic', 'legacy', 'old'] }),
    );

    list.push(
      cmd('Help', 'help-shortcuts', 'Keyboard shortcuts', () => emitShell('shortcuts'), { hint: HINTS.shortcuts(), keywords: ['keys', 'hotkeys', 'cheat sheet', 'help'] }),
      cmd('Help', 'help-api', 'API reference (opens the engine docs)', () => window.open('/docs', '_blank', 'noopener'), { keywords: ['docs', 'documentation', 'swagger', 'help'] }),
    );
    return list;
  }, [screens, screen, go, toggleTerminal, studio, p.processing, p.paused, p.job, why, control, fx, prefs]);
}
