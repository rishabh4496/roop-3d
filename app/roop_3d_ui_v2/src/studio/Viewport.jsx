import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Film, ImagePlus, RefreshCw, ScanFace, TriangleAlert, Users, Zap, UserPlus, Layers, Power } from 'lucide-react';
import { useShallow } from 'zustand/react/shallow';
import { useLiveSwapPreview } from '@v1/livePreview';
import { useScrubFrame } from '@v1/frameScrub';
import { PIPELINE_NODES, PIPELINE_ALT_NODES, stageLatency, formatMs } from '@v1/components/workstation/pipeline';
import { useModelCatalog } from '@v1/stores/modelCatalog';
import { useStudio, fpsOf, framesOf, mediaURL, trackIndex, readinessOf } from '../engine/studio';
import { previewPayloadOf } from '../engine/preview';
import { useRun } from '../engine/run';
import { Meteors } from '../fx/effects';
import { notify } from '../ui/controls';
import Toolbar from './preview/Toolbar';
import { PreviewView } from './preview/view';
import { usePvPrefs, anyGuide } from './preview/prefs';
import { Stage, WipeHandle, useViewSel } from './preview/Stage';
import Guides from './preview/Guides';
import Loupe from './preview/Loupe';
import Scopes from './preview/Scopes';
import Minimap from './preview/Minimap';
import { useGestures } from './preview/gestures';
import { useViewportKeys } from './preview/keys';
import { captureBlob, canCopyImage, copyBlob, downloadBlob } from './preview/sample';
import { personColor } from './panels/LeftPanels';

// ── The viewport ────────────────────────────────────────────────────────────
// The frame under the playhead, as the render will write it:
//   * Swap     - the live 3D swap from POST /api/preview (cached per frame + settings, so revisiting is instant);
//   * Original - the decoded target frame and its detected faces (click one to select that person);
//   * Compare  - original and swap with a draggable wipe;
//   * Quad     - original, swap, difference and the blend matte, pixel-aligned;
//   * Stages   - one buffer of the 3D pipeline soloed (detector boxes, 6DoF mesh, UV, SH lighting, ...).
// Scrubbing shows raw frames from a "latest frame wins" queue and asks for the swap once the playhead
// settles; playing streams the original video itself. Zoom/pan is PreviewView (no React re-render).

const FILL = 'absolute inset-0 h-full w-full select-none';
const timecode = (frame, fps) => {
  const s = frame / (fps || 30);
  const m = Math.floor(s / 60);
  return `${String(m).padStart(2, '0')}:${(s - m * 60).toFixed(2).padStart(5, '0')}`;
};
const STAGES = [...PIPELINE_NODES, ...PIPELINE_ALT_NODES];
export const nodeOf = (id) => STAGES.find((n) => n.id === id) || null;

function ZoomText({ view }) {
  const pct = useViewSel(view, (v) => v.info.pct);
  const mode = useViewSel(view, (v) => v.info.mode);
  return <span className="tnum">{mode === 'fit' ? 'Fit ' : mode === 'fill' ? 'Fill ' : ''}{pct}%</span>;
}

export default function Viewport({ scrubbing }) {
  const target = useStudio((s) => s.target);
  return target ? <Loaded key={target.path} scrubbing={scrubbing} target={target} /> : <EmptyViewport />;
}

function EmptyViewport() {
  const [over, setOver] = useState(false);
  const input = useRef(null);
  const recent = useStudio((s) => s.recentTargets);
  return (
    <div className={`viewport dropzone pv-empty-root ${over ? 'over' : ''}`}
      onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); void useStudio.getState().addFiles(e.dataTransfer.files, 'auto'); }}
      data-testid="viewport-empty">
      <Meteors count={14} />
      <div className="relative grid h-16 w-16 place-items-center rounded-2xl border border-[var(--rule-strong)] bg-black/60">
        <Film size={28} strokeWidth={1.6} className="text-[var(--accent-2)]" />
      </div>
      <div className="relative text-lg font-semibold text-white">Drop a target video to begin</div>
      <div className="relative max-w-md text-[13px] text-[var(--fg-dim)]">Videos become the target. Photos of a person become a 3D FaceSet in the cast. Then scan for people and map who becomes whom.</div>
      <div className="relative mt-2 flex gap-2">
        <button type="button" className="btn btn-primary" onClick={() => input.current?.click()}><ImagePlus size={16} /> Choose media</button>
        {recent[0] && <button type="button" className="btn" onClick={() => void useStudio.getState().loadTarget(recent[0].path).catch((e) => notify(e.message, 'error'))}>Reopen {recent[0].name}</button>}
      </div>
      <input ref={input} type="file" multiple accept="video/*,image/*,.fsz" className="hidden"
        onChange={(e) => { void useStudio.getState().addFiles(e.target.files, 'auto'); e.target.value = ''; }} />
    </div>
  );
}

function Loaded({ scrubbing, target }) {
  const s = useStudio(useShallow((st) => ({
    frame: st.frame, playing: st.playing, previewMode: st.previewMode, soloNode: st.soloNode, liveSwap: st.liveSwap, revision: st.previewRevision,
    inspection: st.inspection, selectedTrack: st.selectedTrack, assignments: st.assignments, facesets: st.facesets, setPreviewMode: st.setPreviewMode,
  })));
  const studioState = useStudio();
  const processing = useRun((r) => r.progress.processing);
  const catalog = useModelCatalog();
  const prefs = usePvPrefs();
  const fps = fpsOf(target);
  const total = framesOf(target);
  const [view] = useState(() => new PreviewView());
  const rootRef = useRef(null);
  const canvasRef = useRef(null);
  const videoRef = useRef(null);
  const space = useRef({ held: false, used: false });
  const pointer = useRef({ x: null, y: null });
  const [nat, setNat] = useState({ w: target.probe?.width || 0, h: target.probe?.height || 0 });
  const [wipe, setWipe] = useState(50);
  const [over, setOver] = useState(false);
  const [peek, setPeek] = useState(false);
  const [flicker, setFlicker] = useState(false);
  const [phase, setPhase] = useState(false);
  const [fs, setFs] = useState(false);
  const [faceMenu, setFaceMenu] = useState(null);
  const [currentFace, setCurrentFace] = useState(false);
  const pannable = useViewSel(view, (v) => v.info.pannable);
  useEffect(() => () => view.dispose(), [view]);
  useEffect(() => { if (nat.w) view.setNat(nat.w, nat.h); }, [view, nat]);

  // ── raw frames (scrub queue) ───────────────────────────────────────────────
  const raw = useScrubFrame({ path: target.path, time: s.frame / fps, fps, maxIndex: total - 1, enabled: !s.playing, detect: true });

  // ── live swap ──────────────────────────────────────────────────────────────
  const settled = !scrubbing && !s.playing && !processing && s.liveSwap;
  const stageNode = s.previewMode === 'stages' ? nodeOf(s.soloNode || 'final') : null;
  const solo = stageNode && stageNode.buffer !== 'final' ? stageNode.buffer : null;
  const payload = useMemo(() => (settled && s.previewMode !== 'original' ? previewPayloadOf(studioState, { solo, models: catalog.models, currentFace }) : null),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [settled, s.previewMode, solo, s.frame, studioState.parameters, studioState.assignments, studioState.trackModes, studioState.inspection, studioState.engineId, studioState.swapperId,
      studioState.detectorId, studioState.identitySourceB, studioState.selectedSource, studioState.singleFaceIndex, studioState.maskBase64, studioState.exportOptions, studioState.config,
      studioState.target, studioState.facesets, catalog.models, currentFace, s.revision]);
  const preview = useLiveSwapPreview(payload);
  const matteNeeded = settled && s.previewMode === 'quad';
  const mattePayload = useMemo(() => (matteNeeded && payload ? { ...payload, solo_node: 'matte' } : null), [matteNeeded, payload]);
  const matte = useLiveSwapPreview(mattePayload, 260);
  const swapReady = preview.status === 'ready' && !preview.stale && !!preview.url && Math.abs((preview.meta?.frame_index ?? -9) - s.frame) <= 1;
  const swapSrc = swapReady ? preview.url : null;

  const rawSrc = raw.source;
  const showVideo = s.playing;
  const original = s.previewMode === 'original' || !payload || !swapSrc || scrubbing;
  const compare = s.previewMode === 'compare' && !original;
  const quad = s.previewMode === 'quad' && !original;
  const showOrig = s.previewMode === 'swap' && !original && (peek || (flicker && phase));
  const mainSrc = original ? rawSrc : swapSrc;

  // ── playback: the original video streams, the playhead follows it ─────────
  useEffect(() => {
    const v = videoRef.current;
    if (!v) return undefined;
    if (!s.playing) { v.pause(); return undefined; }
    v.currentTime = s.frame / fps;
    v.play().catch(() => useStudio.getState().setPlaying(false));
    let handle = 0;
    const tick = () => {
      useStudio.getState().setFrame(Math.round(v.currentTime * fps));
      handle = v.requestVideoFrameCallback ? v.requestVideoFrameCallback(tick) : requestAnimationFrame(tick);
    };
    handle = v.requestVideoFrameCallback ? v.requestVideoFrameCallback(tick) : requestAnimationFrame(tick);
    const end = () => useStudio.getState().setPlaying(false);
    v.addEventListener('ended', end);
    return () => { v.removeEventListener('ended', end); if (v.cancelVideoFrameCallback) v.cancelVideoFrameCallback(handle); else cancelAnimationFrame(handle); v.pause(); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [s.playing, fps]);

  // ── flicker A/B ────────────────────────────────────────────────────────────
  useEffect(() => {
    if (!flicker || s.previewMode !== 'swap') { setPhase(false); return undefined; }
    const h = setInterval(() => setPhase((p) => !p), 500 / prefs.flickerHz);
    return () => clearInterval(h);
  }, [flicker, s.previewMode, prefs.flickerHz]);

  const onNat = (e) => {
    const { naturalWidth: w, naturalHeight: h } = e.currentTarget;
    if (!w || !h) return;
    // The swap and the raw frame can differ in size (the raw JPEG is shrunk): the stage keeps the native size.
    const W = target.probe?.width || w; const H = target.probe?.height || h;
    setNat((n) => (n.w === W && n.h === H ? n : { w: W, h: H }));
  };

  // ── faces ──────────────────────────────────────────────────────────────────
  const tracks = s.inspection?.tracks || [];
  const faces = useMemo(() => {
    if (quad || showVideo || !nat.w) return [];
    if (raw.faces && raw.current) {
      return raw.faces.map((f) => ({ box: f.bbox_norm.map((v, i) => v * (i % 2 ? nat.h : nat.w)), faceIndex: f.face_index, trackId: f.track_id, pose: f.pose3d }));
    }
    if (!original && preview.meta?.faces && preview.meta.width) {
      const kx = nat.w / preview.meta.width; const ky = nat.h / preview.meta.height;
      return preview.meta.faces.map((f, i) => ({ box: [f.box[0] * kx, f.box[1] * ky, f.box[2] * kx, f.box[3] * ky], faceIndex: i, trackId: null, pose: { yaw: f.yaw, pitch: f.pitch, roll: f.roll } }));
    }
    return [];
  }, [raw.faces, raw.current, preview.meta, original, quad, showVideo, nat]);

  // Overlays are hidden in quad / playback; the status line still counts what the engine found.
  const faceCount = faces.length || (swapReady ? preview.meta?.faces?.length || 0 : 0);

  const onPickFace = (face, e) => {
    e.stopPropagation();
    const r = canvasRef.current.getBoundingClientRect();
    if (face.trackId && tracks.some((t) => t.track_id === face.trackId)) useStudio.getState().selectTrack(face.trackId, false);
    setFaceMenu({ face, x: e.clientX - r.left, y: e.clientY - r.top });
  };

  // ── snapshot / fullscreen ──────────────────────────────────────────────────
  const grab = useCallback(async (copy) => {
    try {
      const blob = await captureBlob(canvasRef.current, { pane: null, x: pointer.current.x, y: pointer.current.y });
      if (copy) { await copyBlob(blob); notify('Frame copied to the clipboard'); return; }
      const base = String(target.name || 'frame').replace(/\.[^.]+$/, '').replace(/[^\w.-]+/g, '_');
      const name = `roop3d-${base}-f${s.frame}-${s.previewMode}.png`;
      downloadBlob(blob, name);
      notify(`Saved ${name}`);
    } catch (err) { notify(err?.message || 'Could not capture the frame', 'error'); }
  }, [target.name, s.frame, s.previewMode]);
  const canFullscreen = typeof document !== 'undefined' && !!document.fullscreenEnabled;
  const toggleFullscreen = useCallback(() => {
    if (document.fullscreenElement) { document.exitFullscreen?.(); return; }
    rootRef.current?.requestFullscreen?.().catch(() => notify('The browser blocked fullscreen', 'warn'));
  }, []);
  useEffect(() => {
    const on = () => setFs(document.fullscreenElement === rootRef.current);
    document.addEventListener('fullscreenchange', on);
    return () => document.removeEventListener('fullscreenchange', on);
  }, []);

  // ── one dispatcher for the toolbar, the keys and the roop:preview event ────
  const act = (a) => {
    const p = usePvPrefs.getState();
    const st = useStudio.getState();
    switch (a) {
      case 'fit': view.setMode('fit'); break;
      case 'fill': view.setMode('fill'); break;
      case 'zoom100': view.setPercent(100); break;
      case 'zoom200': view.setPercent(200); break;
      case 'zoom400': view.setPercent(400); break;
      case 'zoomin': view.zoomBy(1.25); break;
      case 'zoomout': view.zoomBy(1 / 1.25); break;
      case 'fullscreen': if (canFullscreen) toggleFullscreen(); break;
      case 'snapshot': void grab(false); break;
      case 'loupe': p.toggle('loupe'); break;
      case 'retry': preview.retry(); break;
      case 'live': st.setLiveSwap(!st.liveSwap); break;
      case 'guides':
        if (p.guidesOn && anyGuide(p)) p.set({ guidesOn: false });
        else p.set({ guidesOn: true, ...(anyGuide(p) ? {} : { thirds: true }) });
        break;
      default:
        if (a?.startsWith('mode:')) st.setPreviewMode(a.slice(5));
        else if (a?.startsWith('solo:')) st.setSolo(a.slice(5));
    }
  };
  const actRef = useRef(act);
  useEffect(() => { actRef.current = act; });
  useEffect(() => {
    const on = (e) => actRef.current(e.detail?.action);
    window.addEventListener('roop:preview', on);
    return () => window.removeEventListener('roop:preview', on);
  }, []);
  useViewportKeys(rootRef, space, (a) => actRef.current(a), (down) => setPeek(down));
  const gestures = useGestures(view, canvasRef, space);
  const onCanvasMove = (e) => { pointer.current.x = e.clientX; pointer.current.y = e.clientY; gestures.onPointerMove(e); };

  const wipeStyle = compare ? { '--pv-wipe': `${wipe}%` } : undefined;
  const wipeAttrs = compare ? { 'data-pv-wipe': '', 'data-pv-orient': prefs.orient } : {};
  const latency = preview.meta?.latency;
  const totalMs = latency?.total_ms;
  const unsupported = preview.meta?.unsupported || [];
  const why = !payload && s.previewMode !== 'original' ? previewBlocker(studioState, { scrubbing, processing, playing: s.playing, live: s.liveSwap }) : '';

  return (
    <div ref={rootRef} className={`viewport pv-root ${preview.status === 'loading' ? 'beam' : ''} ${over ? 'ring-2 ring-[var(--accent-2)]' : ''} ${fs ? 'pv-fs' : ''}`}
      data-bg={prefs.bg}
      onDragOver={(e) => { if (e.dataTransfer.types.includes('Files')) { e.preventDefault(); setOver(true); } }} onDragLeave={() => setOver(false)}
      onDrop={(e) => { if (!e.dataTransfer.files.length) return; e.preventDefault(); setOver(false); void useStudio.getState().addFiles(e.dataTransfer.files, 'auto'); }}
      data-testid="viewport">
      <Toolbar view={view} previewMode={s.previewMode} onMode={s.setPreviewMode} fullscreen={fs} canFullscreen={canFullscreen}
        flicker={flicker} onFlicker={() => setFlicker((f) => !f)}
        onSnapshot={() => void grab(false)} onCopy={() => void grab(true)} canCopy={canCopyImage()} onFullscreen={toggleFullscreen} />
      {s.previewMode === 'stages' && <StageBar active={s.soloNode || 'final'} latency={latency} />}

      <div ref={canvasRef} className={`pv-canvas ${pannable ? 'pv-pannable' : ''}`} data-testid="viewport-canvas"
        onPointerDownCapture={gestures.onPointerDownCapture} onPointerDown={(e) => { setFaceMenu(null); gestures.onPointerDown(e); }} onPointerMove={onCanvasMove}
        onPointerUp={gestures.onPointerUp} onPointerCancel={gestures.onPointerCancel} onClickCapture={gestures.onClickCapture} onDoubleClick={gestures.onDoubleClick}>
        <span className="viewport-corner tl" /><span className="viewport-corner tr" />
        <span className="viewport-corner bl" /><span className="viewport-corner br" />

        <Stage view={view} nat={nat} main className={quad ? 'pv-hide' : ''} style={wipeStyle} {...wipeAttrs}>
          <video ref={videoRef} src={mediaURL(target.path)} muted={false} playsInline preload="auto" className={`${FILL} ${showVideo ? '' : 'invisible'}`} data-testid="pv-video" />
          {!showVideo && (compare ? (
            <>
              {rawSrc && <img src={rawSrc} alt="Original frame" className={FILL} draggable={false} data-pv-src="orig" />}
              <img src={swapSrc} alt="Swapped frame" className={`${FILL} pv-clip-b`} draggable={false} data-pv-src="swap" onLoad={onNat} />
              <WipeHandle label="Compare wipe" orient={prefs.orient} value={wipe} onCommit={setWipe} />
            </>
          ) : (
            <>
              {mainSrc && <img src={mainSrc} alt={original ? 'Target frame' : 'Swap preview'} className={FILL} draggable={false} data-pv-src={original ? 'orig' : 'swap'} onLoad={onNat} data-testid="pv-main" />}
              {showOrig && rawSrc && <img src={rawSrc} alt="Original frame (held)" className={FILL} draggable={false} data-pv-src="orig" />}
            </>
          ))}
          {nat.w > 0 && faces.length > 0 && (
            <svg className="absolute inset-0 h-full w-full" viewBox={`0 0 ${nat.w} ${nat.h}`} preserveAspectRatio="none">
              {faces.map((f, i) => {
                const [x1, y1, x2, y2] = f.box;
                const ti = f.trackId ? trackIndex(tracks, f.trackId) : -1;
                const color = ti >= 0 ? personColor(ti) : '#ffffff';
                const sel = f.trackId && f.trackId === s.selectedTrack;
                const w = x2 - x1; const h = y2 - y1; const c = Math.min(w, h) * 0.22;
                const d = `M${x1},${y1 + c} V${y1} H${x1 + c} M${x2 - c},${y1} H${x2} V${y1 + c} M${x2},${y2 - c} V${y2} H${x2 - c} M${x1 + c},${y2} H${x1} V${y2 - c}`;
                return (
                  <g key={i} data-face className={`face-box ${sel ? 'selected' : ''}`} style={{ color, cursor: 'pointer' }} onClick={(e) => onPickFace(f, e)}>
                    <rect className="frame" x={x1} y={y1} width={w} height={h} stroke={color} fill="transparent" style={{ pointerEvents: 'all' }} />
                    <path className="corner" d={d} stroke={color} />
                  </g>
                );
              })}
            </svg>
          )}
          {prefs.labels !== false && nat.w > 0 && faces.map((f, i) => {
            const ti = f.trackId ? trackIndex(tracks, f.trackId) : -1;
            const color = ti >= 0 ? personColor(ti) : '#ffffff';
            const src = ti >= 0 ? s.facesets.find((x) => x.faceset_id === s.assignments[f.trackId]) : null;
            const below = f.box[1] / nat.h < 0.12;
            return (
              <button key={`t${i}`} type="button" data-face className={`face-tag ${below ? 'face-tag-below' : ''}`}
                style={{ color, left: `${(f.box[0] / nat.w) * 100}%`, top: `${((below ? f.box[3] : f.box[1]) / nat.h) * 100}%` }}
                onClick={(e) => onPickFace(f, e)} title="Click for face actions">
                <ScanFace size={13} />
                <span className="text-white">{ti >= 0 ? `Person ${ti + 1}` : `Face ${i + 1}`}</span>
                {ti >= 0 && <span className="font-mono text-[10.5px] text-[var(--fg-dim)]">→ {src ? src.name : 'keep'}</span>}
                {f.pose && <span className="font-mono text-[10px] text-[var(--fg-faint)]">{Math.round(f.pose.yaw)}°</span>}
              </button>
            );
          })}
          <Guides nat={nat} prefs={prefs} />
        </Stage>

        {quad && (
          <div className="pv-quad" data-testid="quad">
            {[
              ['orig', 'original', rawSrc && <img src={rawSrc} alt="" className={FILL} draggable={false} data-pv-src="orig" />],
              ['swap', 'swap', <img key="s" src={swapSrc} alt="" className={FILL} draggable={false} data-pv-src="swap" onLoad={onNat} />],
              ['diff', 'difference ×2', (
                <div key="d" className="absolute inset-0" style={{ isolation: 'isolate', filter: 'brightness(2.2)' }}>
                  {rawSrc && <img src={rawSrc} alt="" className={FILL} draggable={false} />}
                  <img src={swapSrc} alt="" className={FILL} draggable={false} style={{ mixBlendMode: 'difference' }} />
                </div>
              )],
              ['matte', 'blend matte', matte.url ? <img key="m" src={matte.url} alt="" className={FILL} draggable={false} /> : null],
            ].map(([id, label, node]) => (
              <div key={id} className="pv-pane" data-pv-pane={id}>
                <Stage view={view} nat={nat}>{node}</Stage>
                <span className="hud pv-pane-tag">{label}</span>
                {id === 'matte' && !matte.url && <span className="pv-pane-note">{matte.status === 'error' ? matte.error : 'rendering the matte…'}</span>}
              </div>
            ))}
          </div>
        )}

        {preview.status === 'loading' && <div className="scanline" aria-hidden="true" />}
        {!rawSrc && raw.error && original && (
          <div className="pv-state" role="alert" data-testid="pv-frame-error">
            <TriangleAlert size={18} className="text-[var(--warn)]" />
            <b>This frame is not available</b>
            <span>{raw.error}</span>
            <button type="button" className="chip on" onClick={raw.retry}><RefreshCw size={12} /> Retry</button>
          </div>
        )}

        {faceMenu && (
          <div className="pv-pop absolute z-20 w-56 p-1" style={{ left: Math.min(faceMenu.x, (canvasRef.current?.clientWidth || 400) - 230), top: faceMenu.y + 8 }} role="menu" data-testid="face-menu"
            onPointerDown={(e) => e.stopPropagation()}>
            <div className="px-2 py-1 font-mono text-[10.5px] text-[var(--fg-faint)]">Face {faceMenu.face.faceIndex + 1} · frame {s.frame}</div>
            <button type="button" role="menuitem" className="pv-item" onClick={() => { setFaceMenu(null); void useStudio.getState().faceFromFrame(faceMenu.face.faceIndex, 'source_gallery'); }}>
              <UserPlus size={14} /><span>Use as a new source</span>
            </button>
            {studioState.selectedSource && (
              <button type="button" role="menuitem" className="pv-item" onClick={() => { setFaceMenu(null); void useStudio.getState().faceFromFrame(faceMenu.face.faceIndex, 'active_faceset'); }}>
                <Layers size={14} /><span>Add as a view of {studioState.facesets.find((f) => f.faceset_id === studioState.selectedSource)?.name || 'the selected FaceSet'}</span>
              </button>
            )}
            {faceMenu.face.trackId && studioState.selectedSource && s.inspection && (
              <button type="button" role="menuitem" className="pv-item" onClick={() => { setFaceMenu(null); useStudio.getState().assign(faceMenu.face.trackId, studioState.selectedSource); }}>
                <Zap size={14} /><span>Swap this person with the selected source</span>
              </button>
            )}
            {(!s.inspection || currentFace) && studioState.selectedSource && (
              <button type="button" role="menuitem" className="pv-item" onClick={() => { setFaceMenu(null); useStudio.getState().setSingleFaceIndex(faceMenu.face.faceIndex); }}>
                <Zap size={14} /><span>Preview swap on this face</span>
              </button>
            )}
          </div>
        )}

        {prefs.hud && (
          <div className="hud pv-hud" data-testid="viewport-hud">
            <span className="text-[var(--accent-2)]">F</span><span className="tnum">{s.frame}</span>
            <span className="text-[var(--fg-faint)]">/ {total}</span>
            <span className="pv-hud-more text-[var(--fg-faint)]">·</span>
            <span className="tnum pv-hud-more">{timecode(s.frame, fps)}</span>
            {nat.w > 0 && <><span className="pv-hud-more text-[var(--fg-faint)]">·</span><span className="pv-hud-more">{nat.w}×{nat.h}</span></>}
            <span className="text-[var(--fg-faint)]">·</span><ZoomText view={view} />
            {totalMs != null && !original && <><span className="text-[var(--fg-faint)]">·</span><span className="tnum" title="Engine time of the last swap preview">{Math.round(totalMs)} ms</span></>}
            {preview.cached && !original && <span className="text-[var(--ok)]" title="Served from the preview cache">cache</span>}
          </div>
        )}
        {compare && <span className="hud pv-ab" data-testid="pv-ab">original {prefs.orient === 'h' ? '↕' : '↔'} swap</span>}
        {showOrig && <span className="hud pv-ab" data-testid="pv-ab">{flicker ? 'original · flicker A/B' : 'original · held'}</span>}
        <div className="hud pv-status" data-testid="viewport-status">
          {processing ? <span className="text-[var(--warn)]">render running — live preview paused</span>
            : s.playing ? <span className="text-[var(--fg-dim)]">playing the original · pause to see the swap</span>
            : scrubbing ? <span className="text-[var(--fg-dim)]">scrubbing · raw frames</span>
            : !s.liveSwap && s.previewMode !== 'original' ? <button type="button" className="chip !h-6" onClick={() => useStudio.getState().setLiveSwap(true)}><Power size={11} /> Live swap is off — turn on</button>
            : preview.status === 'error' && payload ? (
              <><span className="text-[var(--danger)]">{preview.error}</span>
                <button type="button" className="chip !h-6" onClick={preview.retry} data-testid="pv-retry"><RefreshCw size={11} /> Retry</button>
                {!s.inspection && studioState.selectedSource && faces.length > 1 && (
                  <button type="button" className="chip !h-6" onClick={() => {
                    const largest = faces.reduce((a, b) => ((b.box[2] - b.box[0]) * (b.box[3] - b.box[1]) > (a.box[2] - a.box[0]) * (a.box[3] - a.box[1]) ? b : a), faces[0]);
                    useStudio.getState().setSingleFaceIndex(largest.faceIndex);
                  }}>Swap largest face</button>
                )}
                {!currentFace && s.inspection && studioState.selectedSource &&
                  <button type="button" className="chip !h-6" onClick={() => setCurrentFace(true)}>Preview current face</button>}</>
            )
            : preview.status === 'busy' ? <span className="text-[var(--warn)]">engine busy ({String(preview.stage || '').toLowerCase().replaceAll('_', ' ')}) · retrying</span>
            : preview.status === 'loading' ? <span className="text-[var(--accent-2)]">rendering the 3D swap…</span>
            : why ? <span className="text-[var(--warn)]">{why}</span>
            : swapReady && faceCount ? <span><Users size={12} className="mr-1 inline" />{payload?.single_face_source ? 'Current-frame swap' : `${faceCount} face${faceCount > 1 ? 's' : ''}`}{stageNode ? ` · ${stageNode.short}` : ''}</span>
            : swapReady ? <span className="text-[var(--fg-dim)]">no face on this frame</span> : null}
          {currentFace && s.inspection && s.previewMode !== 'original' &&
            <button type="button" className="chip !h-6" onClick={() => setCurrentFace(false)}>Use mapped tracks</button>}
          {unsupported.length > 0 && !original && <span className="text-[var(--warn)]" title={unsupported.join(', ')}> · {unsupported.length} inert</span>}
        </div>

        {prefs.minimap && pannable && nat.w > 0 && mainSrc && <Minimap view={view} src={mainSrc} nat={nat} />}
        {prefs.loupe && <Loupe hostRef={canvasRef} />}
        {prefs.scopes && <Scopes swapSrc={swapReady ? swapSrc : null} origSrc={rawSrc} />}
      </div>
    </div>
  );
}

function previewBlocker(st, { scrubbing, processing, playing, live }) {
  if (scrubbing || processing || playing || !live) return '';
  if (!st.inspection) return 'Choose a source in Cast to preview the swap.';
  return readinessOf(st);
}

/** Stages mode: which pipeline buffer is soloed, with each stage's measured time. */
function StageBar({ active, latency }) {
  return (
    <div className="pv-gridbar flex flex-wrap items-center gap-1 px-2 py-1" role="radiogroup" aria-label="Pipeline stage" data-testid="stage-bar">
      {PIPELINE_NODES.map((n, i) => {
        const ms = stageLatency(n, latency);
        const alt = PIPELINE_ALT_NODES.find((a) => a.parent === n.id);
        return (
          <React.Fragment key={n.id}>
            <button type="button" role="radio" aria-checked={active === n.id} className={`chip ${active === n.id ? 'on' : ''}`} title={n.note}
              onClick={() => useStudio.getState().setSolo(n.id)} data-testid={`stage-${n.id}`}>
              <span className="font-mono text-[10px] text-[var(--fg-faint)]">{i + 1}</span> {n.short}
              {ms != null && <span className="font-mono text-[10px] text-[var(--accent-2)]">{formatMs(ms)}</span>}
            </button>
            {alt && (
              <button type="button" role="radio" aria-checked={active === alt.id} className={`chip ${active === alt.id ? 'on' : ''}`} title={alt.note}
                onClick={() => useStudio.getState().setSolo(alt.id)} data-testid={`stage-${alt.id}`}>↳ {alt.short}</button>
            )}
          </React.Fragment>
        );
      })}
    </div>
  );
}
