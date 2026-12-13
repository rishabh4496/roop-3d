import React, { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { ChevronsLeft, ChevronLeft, ChevronRight, ChevronsRight, Play, Pause, Flag, FlagOff, Scissors, RotateCcw, PanelBottomClose, PanelBottomOpen, Diamond } from 'lucide-react';
import { useFilmstrip, filmstripCount } from '@v1/frameScrub';
import { useStudio, fpsOf, framesOf, frameURL } from '../engine/studio';
import { personColor } from './panels/LeftPanels';

// ── The timeline ────────────────────────────────────────────────────────────
// A filmstrip (one request, server-side thumbnails), a playhead you drag (raw frames while dragging, the
// 3D swap once you let go), In/Out handles that become the render's trim, keyframe ticks and one lane per
// person the inspection tracked. Keys: ←/→ one frame (Shift 10), ,/. jump keyframes, Home/End, I / O, Space.

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const timecode = (frame, fps) => {
  const s = frame / (fps || 30);
  const m = Math.floor(s / 60);
  return `${String(m).padStart(2, '0')}:${(s - m * 60).toFixed(2).padStart(5, '0')}`;
};
function niceStep(frames, fps, px) {
  const want = Math.max(4, Math.floor(px / 90));
  const raw = frames / want;
  const steps = [1, 2, 5, 10, 15, 30, 60, 120, 150, 300, 600, 900, 1800, 3600, 9000, 18000].map((k) => (k <= 2 ? k : Math.round((k * (fps || 30)) / 30)));
  return steps.find((s) => s >= raw) || Math.ceil(raw);
}

export default function Timeline({ onScrub, collapsed = false, onToggleCollapsed }) {
  const target = useStudio((s) => s.target);
  const frame = useStudio((s) => s.frame);
  const playing = useStudio((s) => s.playing);
  const trimStart = useStudio((s) => s.trimStart);
  const trimEnd = useStudio((s) => s.trimEnd);
  const inspection = useStudio((s) => s.inspection);
  const modes = useStudio((s) => s.trackModes);
  const selectedTrack = useStudio((s) => s.selectedTrack);
  const { setFrame, setPlaying, setTrim } = useStudio.getState();
  const total = Math.max(1, framesOf(target));
  const fps = fpsOf(target);
  const last = total - 1;

  const strip = useRef(null);
  const [w, setW] = useState(800);
  useLayoutEffect(() => {
    const el = strip.current;
    if (!el) return undefined;
    const ro = new ResizeObserver(([e]) => setW(e.contentRect.width));
    ro.observe(el);
    return () => ro.disconnect();
  }, [collapsed]);
  const film = useFilmstrip(target?.path || '', filmstripCount(w));

  const xOf = (f) => (f / Math.max(1, last)) * w;
  const fOf = useCallback((clientX) => {
    const r = strip.current.getBoundingClientRect();
    return clamp(Math.round(((clientX - r.left) / r.width) * last), 0, last);
  }, [last]);

  // In / out as frames; the store keeps seconds (JobRequest trim_*_seconds).
  const inF = Math.round((trimStart || 0) * fps);
  const outF = trimEnd == null ? last : Math.min(last, Math.round(trimEnd * fps));
  const [range, setRange] = useState({ a: inF, b: outF });
  useEffect(() => { setRange({ a: inF, b: outF }); }, [inF, outF]);
  const commitRange = (a, b) => setTrim(a / fps, b >= last ? null : (b + 1) / fps);

  const [scrubbing, setScrubbing] = useState(false);
  const [hover, setHover] = useState(null);
  const startScrub = (e) => {
    if (e.button !== 0 || e.target.closest('[data-handle]')) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    if (playing) setPlaying(false);
    setScrubbing(true); onScrub?.(true);
    setFrame(fOf(e.clientX));
  };
  const moveScrub = (e) => {
    const f = fOf(e.clientX);
    setHover({ f, x: xOf(f) });
    if (scrubbing) setFrame(f);
  };
  const endScrub = () => { if (scrubbing) { setScrubbing(false); onScrub?.(false); } };

  const dragHandle = (which) => (e) => {
    e.preventDefault(); e.stopPropagation();
    let cur = { ...range };
    const move = (ev) => {
      const f = fOf(ev.clientX);
      cur = which === 'a' ? { ...cur, a: Math.min(f, cur.b) } : { ...cur, b: Math.max(f, cur.a) };
      setRange(cur);
    };
    const up = () => {
      window.removeEventListener('pointermove', move); window.removeEventListener('pointerup', up);
      commitRange(cur.a, cur.b);
    };
    window.addEventListener('pointermove', move); window.addEventListener('pointerup', up);
  };

  const keyframes = (target?.keyframes || []).map((t) => Math.round(t * fps)).filter((f) => f >= 0 && f <= last);
  const jumpKey = (dir) => {
    const f = useStudio.getState().frame;
    const next = dir > 0 ? keyframes.find((k) => k > f) : [...keyframes].reverse().find((k) => k < f);
    if (next != null) setFrame(next);
  };

  // Keys (ignored while typing)
  useEffect(() => {
    const onKey = (e) => {
      if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey ||
          e.target.closest?.('input, textarea, select, [contenteditable], [role="separator"], [role="slider"], [role="dialog"]')) return;
      if (e.key === ' ' && e.target.closest?.('button, [role="button"], a[href], summary')) return;
      const st = useStudio.getState();
      const f = st.frame;
      const step = e.shiftKey ? 10 : 1;
      if (e.key === 'ArrowRight') { st.setFrame(f + step); e.preventDefault(); }
      else if (e.key === 'ArrowLeft') { st.setFrame(f - step); e.preventDefault(); }
      else if (e.key === 'Home') st.setFrame(range.a);
      else if (e.key === 'End') st.setFrame(range.b);
      else if (e.key === ' ') { st.setPlaying(!st.playing); e.preventDefault(); }
      else if (e.key === '.') jumpKey(1);
      else if (e.key === ',') jumpKey(-1);
      else if (e.key.toLowerCase() === 'i') commitRange(Math.min(f, range.b), range.b);
      else if (e.key.toLowerCase() === 'o') commitRange(range.a, Math.max(f, range.a));
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  if (!target) return null;
  const step = niceStep(total, fps, w);
  const ticks = [];
  for (let f = 0; f <= last; f += Math.max(1, Math.round(step / 5))) ticks.push(f);
  const tracks = inspection?.tracks || [];
  const thumbs = film.data?.frames || [];

  return (
    <div className="tl lay-tl-root" data-testid="timeline">
      <div className={`lay-tl-transport flex flex-wrap items-center gap-1.5 ${collapsed ? '' : 'mb-2'}`}>
        <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="To in point" title="To in point (Home)" onClick={() => setFrame(range.a)}><ChevronsLeft size={16} /></button>
        <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Previous frame" title="Previous frame (←)" onClick={() => setFrame(frame - 1)}><ChevronLeft size={16} /></button>
        <button type="button" className={`btn btn-sm btn-icon ${playing ? 'btn-primary' : ''}`} aria-label={playing ? 'Pause' : 'Play'} title="Play / pause (Space)" onClick={() => setPlaying(!playing)} data-testid="tl-play">
          {playing ? <Pause size={15} /> : <Play size={15} />}
        </button>
        <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Next frame" title="Next frame (→)" onClick={() => setFrame(frame + 1)}><ChevronRight size={16} /></button>
        <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="To out point" title="To out point (End)" onClick={() => setFrame(range.b)}><ChevronsRight size={16} /></button>
        {keyframes.length > 0 && (
          <>
            <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Previous keyframe" title="Previous keyframe (,)" onClick={() => jumpKey(-1)}><Diamond size={11} />‹</button>
            <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Next keyframe" title="Next keyframe (.)" onClick={() => jumpKey(1)}>›<Diamond size={11} /></button>
          </>
        )}
        <div className="ml-1 flex items-center gap-1.5 rounded-lg border border-[var(--rule-strong)] bg-black/50 px-2 py-1 font-mono text-[12px]">
          <span className="tnum text-white">{timecode(frame, fps)}</span>
          <span className="text-[var(--fg-faint)]">/</span>
          <span className="tnum text-[var(--fg-dim)]">{timecode(total, fps)}</span>
          <span className="mx-1 h-3 w-px bg-white/15" />
          <label className="sr-only" htmlFor="tl-frame">Frame</label>
          <input id="tl-frame" type="number" min={0} max={last} value={frame} onChange={(e) => setFrame(Number(e.target.value))}
            className="w-16 bg-transparent text-right text-[var(--accent-2)] outline-none tnum" data-testid="tl-frame" />
          <span className="text-[var(--fg-faint)]">f</span>
        </div>
        <div className="ml-auto flex flex-wrap items-center gap-1.5">
          <span className="chip" data-testid="tl-range"><Scissors size={12} /> in <b className="tnum">{range.a}</b> · out <b className="tnum">{range.b}</b> · {Math.max(0, range.b - range.a + 1)} f</span>
          <button type="button" className="btn btn-sm" onClick={() => commitRange(Math.min(frame, range.b), range.b)} title="Set in at the playhead (I)"><Flag size={13} /> In</button>
          <button type="button" className="btn btn-sm" onClick={() => commitRange(range.a, Math.max(frame, range.a))} title="Set out at the playhead (O)"><FlagOff size={13} /> Out</button>
          <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Render the whole clip" title="Reset In / Out to the whole clip" onClick={() => setTrim(0, null)}><RotateCcw size={14} /></button>
          {onToggleCollapsed && (
            <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label={collapsed ? 'Expand timeline' : 'Collapse timeline'} aria-expanded={!collapsed} onClick={onToggleCollapsed} data-testid="timeline-collapse">
              {collapsed ? <PanelBottomOpen size={15} /> : <PanelBottomClose size={15} />}
            </button>
          )}
        </div>
      </div>

      <div className="lay-tl-body-inner" hidden={collapsed}>
        <div className="tl-ruler" aria-hidden="true">
          {ticks.map((f) => {
            const major = f % step === 0;
            return <span key={f} className={`tl-tick ${major ? 'major' : ''}`} style={{ left: xOf(f), height: major ? 10 : 5 }}>{major && <span>{timecode(f, fps)}</span>}</span>;
          })}
        </div>

        <div ref={strip} className="tl-strip flex" role="slider" tabIndex={0} aria-label="Timeline" aria-valuemin={0} aria-valuemax={last} aria-valuenow={frame}
          onPointerDown={startScrub} onPointerMove={moveScrub} onPointerUp={endScrub} onPointerCancel={endScrub} onPointerLeave={() => setHover(null)} data-testid="timeline-strip">
          {thumbs.length
            ? thumbs.map((t) => <img key={t.slot} src={t.data_url} alt="" draggable={false} className="h-full min-w-0 flex-1 object-cover" />)
            : <div className="h-full flex-1 animate-pulse bg-white/[0.03]" />}
          <div className="tl-out" style={{ left: 0, width: xOf(range.a) }} />
          <div className="tl-out" style={{ left: xOf(range.b), right: 0 }} />
          <div className="tl-range" style={{ left: xOf(range.a), width: Math.max(2, xOf(range.b) - xOf(range.a)) }} />
          <div data-handle className="tl-handle" style={{ left: xOf(range.a) - 6 }} onPointerDown={dragHandle('a')} role="slider" aria-label="In point" aria-valuenow={range.a} tabIndex={0} />
          <div data-handle className="tl-handle" style={{ left: xOf(range.b) - 6 }} onPointerDown={dragHandle('b')} role="slider" aria-label="Out point" aria-valuenow={range.b} tabIndex={0} />
          {keyframes.length < 400 && keyframes.map((k) => <span key={`k${k}`} className="tl-cut" style={{ left: xOf(k), opacity: 0.45 }} title={`Keyframe · frame ${k}`} />)}
          <div className="tl-playhead" style={{ left: xOf(frame) - 1 }} />
          {hover && !scrubbing && (
            <div className="tl-hover" style={{ left: clamp(hover.x, 70, w - 70) }}>
              <img src={frameURL(target.path, hover.f, 240)} alt="" className="block h-[78px] w-[138px] object-cover" />
              <div className="px-2 py-0.5 text-center font-mono text-[10.5px] text-white">{timecode(hover.f, fps)} · f{hover.f}</div>
            </div>
          )}
        </div>

        <div className="lay-tl-lower">
          {tracks.length > 0 ? (
            <div className="mt-2 space-y-1" aria-label="Who appears when" data-testid="tl-people">
              {tracks.slice(0, 12).map((t, i) => {
                const mode = modes[t.track_id] || 'swap';
                const a = Math.round(t.first_timestamp_seconds * fps); const b = Math.round(t.last_timestamp_seconds * fps);
                return (
                  <button key={t.track_id} type="button" className={`flex w-full items-center gap-2 rounded text-left ${selectedTrack === t.track_id ? 'bg-white/[0.04]' : ''}`}
                    onClick={() => useStudio.getState().selectTrack(t.track_id)} title={`Person ${i + 1}: frames ${a}–${b} (${mode})`}>
                    <span className="w-24 shrink-0 truncate text-[11px] font-medium" style={{ color: personColor(i) }}>Person {i + 1}{mode !== 'swap' ? ` · ${mode === 'ignore' ? 'keep' : 'excl.'}` : ''}</span>
                    <div className="tl-lane flex-1">
                      <i style={{ left: `${(a / Math.max(1, last)) * 100}%`, width: `${Math.max(0.4, ((b - a + 1) / total) * 100)}%`, background: personColor(i), opacity: mode === 'swap' ? 1 : 0.35, boxShadow: mode === 'swap' ? `0 0 8px ${personColor(i)}` : 'none' }} />
                    </div>
                  </button>
                );
              })}
            </div>
          ) : (
            <div className="mt-1.5 text-[11.5px] text-[var(--fg-faint)]">Person lanes appear once the target has been scanned for people (People → Scan faces).</div>
          )}
        </div>
      </div>
    </div>
  );
}
