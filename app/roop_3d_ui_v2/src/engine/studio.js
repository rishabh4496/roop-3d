import { create } from 'zustand';
import { api, post, upload, mediaURL, extractFaceFromFrame } from '@v1/api';
import { JOB_START_EVENT } from '@v1/livePreview';
import { RUNTIME_SETTINGS_CHANGED } from '@v1/runtimeSettings';
import { DEFAULT_PARAMETERS } from '@v1/components/workstation/pipeline';
import { DEFAULT_VIEWPORT } from '@v1/previewPreferences';
import { fetchMediaInfo } from '@v1/frameScrub';
import { refreshCatalog } from '@v1/stores/modelCatalog';
import { useRun } from './run';
import { termLog } from '../fx/termFeed';
import { notify } from '../ui/controls';

// Roop 3D 2.0's studio state and every engine action it takes. One zustand store; components select the
// slices they read. The request bodies are built here exactly the way React UI 1.0 builds them (the
// backend contracts reject unknown fields), so a v2 render and a v1 render of the same setup are equal.

export const DEFAULT_EXPORT = { baked_video: true, passes: [], finishing: { cube: null, grain: { size: 1, intensity: 0, shadows: 1, highlights: 0.5, seed: 0 }, provenance: 'none' } };
// pose_mode follows the engine default (retarget = the pose-guided neural swap). Measured on a real clip: mesh_blend
// alone left the target identity almost untouched (mean face delta 3.3 vs 7.5 for retarget), so it is opt-in here.
export const DEFAULT_PARAMS = { ...DEFAULT_PARAMETERS, pose_mode: 'retarget' };
const RECENT_KEY = 'roop3d.v2.recentTargets';
const HISTORY_LIMIT = 200;

const readJSON = (key, fallback) => { try { const v = JSON.parse(localStorage.getItem(key) || 'null'); return v ?? fallback; } catch { return fallback; } };
const writeJSON = (key, value) => { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* storage unavailable */ } };
const baseName = (path) => String(path || '').split(/[\\/]/).pop() || 'target';
export const fpsOf = (target) => {
  if (target?.info?.fps > 0) return target.info.fps;
  const r = target?.probe?.fps_rational;
  if (r) { const [a, b] = r.split('/').map(Number); if (a > 0) return a / (b || 1); }
  return 30;
};
export const framesOf = (target) => {
  if (target?.info?.total_frames > 0) return target.info.total_frames;
  if (target?.probe?.declared_frame_count > 0) return target.probe.declared_frame_count;
  const d = target?.probe?.duration_seconds;
  return d ? Math.max(1, Math.round(d * fpsOf(target))) : 1;
};
export const frameURL = (path, frame, maxSize = 1280) => `/api/v1/media/frame?${new URLSearchParams({ path, frame_index: String(Math.max(0, Math.round(frame))), max_size: String(maxSize) })}`;
export const facesetThumbURL = (id, v = '') => `/api/v1/facesets/${encodeURIComponent(id)}/thumb${v ? `?v=${v}` : ''}`;
export const trackThumb = (track) => (track?.thumbnail_base64 ? `data:${track.thumbnail_mime || 'image/jpeg'};base64,${track.thumbnail_base64}` : '');
export const trackLabel = (track, index) => `Person ${index + 1}`;
export { mediaURL };

/** The 1-based display number of each track (order of first appearance). */
export const trackIndex = (tracks, id) => tracks.findIndex((t) => t.track_id === id);

/** Track → FaceSet mappings a render or a preview sends: only Swap tracks with a source that still exists. */
export function mappingsOf(s) {
  const tracks = s.inspection?.tracks || [];
  const facesets = new Set(s.facesets.map((f) => f.faceset_id));
  return tracks
    .filter((t) => (s.trackModes[t.track_id] || 'swap') === 'swap' && s.assignments[t.track_id] && facesets.has(s.assignments[t.track_id]))
    .map((t) => ({ track_id: t.track_id, faceset_id: s.assignments[t.track_id] }));
}

/** Why a render/preview cannot be built yet, or ''. */
export function readinessOf(s) {
  if (!s.target) return 'Load a target video first.';
  if (!s.facesets.length) return 'Add a source face (a FaceSet) to the cast.';
  if (!s.inspection) return 'Scan the target for faces.';
  if (!s.inspection.tracks.length) return 'No faces were found in this target.';
  if (!mappingsOf(s).length) return 'Assign a source to at least one person.';
  if (s.identitySourceB && s.identitySourceB === s.selectedSource) return 'Source A and Source B must be different identities.';
  return '';
}

export function modelSelectionOf(s) {
  const config = s.config || {};
  const swapper = s.swapperId ?? (typeof config.swapper_model_id === 'string' ? config.swapper_model_id : undefined);
  const det = s.detectorId ?? config.detector_model_id;
  const detector = det === 'scrfd' || det === 'retinaface' || det === 'yoloface' ? det : undefined;
  return { engine_id: s.engineId, swapper_model_id: swapper, detector_model_id: detector };
}

/** The JobRequest body (jobs/schema.py JobRequest). Throws with the readiness reason when it cannot be built. */
export function requestOf(s) {
  const why = readinessOf(s);
  if (why) throw new Error(why);
  const mappings = mappingsOf(s);
  const blendA = s.selectedSource && mappings.some((m) => m.faceset_id === s.selectedSource) ? s.selectedSource : mappings[0].faceset_id;
  return {
    ...modelSelectionOf(s),
    identity_lock_id: undefined,
    identity_blend: s.identitySourceB ? { method: 'slerp', source_face_ids: [blendA, s.identitySourceB], weights: [1, 0] } : undefined,
    target_path: s.target.path,
    inspection_id: s.inspection.inspection_id,
    face_mappings: mappings,
    processing: 'local',
    remote_consent: false,
    trim_start_seconds: s.trimStart || null,
    trim_end_seconds: s.trimEnd,
    mask_base64: s.maskBase64 || undefined,
    workstation_parameters: s.parameters,
    parameter_curves: { tracks: {} },
    face_segments: undefined,
    export: s.exportOptions,
  };
}
export const safeRequest = (s) => { try { return requestOf(s); } catch { return null; } };

function freshProject() {
  return {
    target: null, frame: 0, playing: false, inspection: null, trackModes: {}, assignments: {},
    selectedTrack: '', selectedSource: '', identitySourceB: '', singleFaceIndex: null, engineId: 'reference_onnx',
    swapperId: null, detectorId: null, parameters: { ...DEFAULT_PARAMS }, exportOptions: DEFAULT_EXPORT,
    trimStart: 0, trimEnd: null, maskBase64: null, past: [], future: [], previewMode: 'swap',
    soloNode: null, liveSwap: true, previewRevision: 0, project: null, projectName: 'Untitled project',
  };
}

let uploadAbort = null;
let lastMerge = { key: '', at: 0 };
let queueKey = { fingerprint: '', key: '' };
let targetGeneration = 0;

export const useStudio = create((set, get) => {
  /** Run an action with a busy label; errors become a toast. Returns the action's value (or undefined). */
  const run = async (label, work) => {
    set({ busy: label });
    try { return await work(); }
    catch (error) {
      if (error?.name !== 'AbortError') { notify(error.message || String(error), 'error'); termLog(`${label}: ${error.message}`, 'error', 'engine'); }
      return undefined;
    } finally { set({ busy: '' }); }
  };

  return {
    booted: false,
    busy: '',
    uploadProgress: 0,
    caps: null,
    config: null,
    meta: null,
    facesets: [],
    facesetRevision: 0,
    projects: [],
    engines: [],
    exportProfiles: [],

    ...freshProject(),
    recentTargets: readJSON(RECENT_KEY, []),

    // ── boot ────────────────────────────────────────────────────────────────
    async boot() {
      // /models/hub re-hashes the engine weights (~7 s on a cold disk cache), so it never holds up the
      // first paint: the Studio opens at once and the engine list fills in when the hub answers.
      void api('/models/hub').then((hub) => set({ engines: Array.isArray(hub?.engines) ? hub.engines : [] })).catch(() => undefined);
      const [caps, config, facesets, profiles, health] = await Promise.all([
        api('/system/capabilities'), api('/config'), api('/facesets'),
        api('/media/export-profiles').catch(() => ({ profiles: [] })),
        api('/health').catch(() => null),
      ]);
      const trt = caps.workstation?.tensorrt_mixed_precision;
      set({
        caps, config, facesets,
        exportProfiles: Array.isArray(profiles?.profiles) ? profiles.profiles : [],
        meta: { active_provider: trt?.active_provider || config.preferred_provider, tensorrt_active: !!trt?.active, profile: caps.workstation?.resolved_hardware_profile, git_version: health?.version ? `v${health.version}` : '' },
        booted: true,
      });
      void get().refreshProjects();
      void refreshCatalog();
      useRun.getState().start();
      termLog(`engine online · ${caps.models?.length ?? 0} models registered`, 'ok', 'engine');
    },

    async refresh() {
      const [caps, config, facesets] = await Promise.all([api('/system/capabilities'), api('/config'), api('/facesets')]);
      set({ caps, config, facesets });
    },
    async refreshFacesets() {
      const facesets = await api('/facesets');
      set((s) => ({ facesets, facesetRevision: s.facesetRevision + 1, selectedSource: facesets.some((f) => f.faceset_id === s.selectedSource) ? s.selectedSource : '' }));
      return facesets;
    },
    async refreshProjects() {
      try { set({ projects: await api('/projects') }); } catch { /* the projects screen shows its own error */ }
    },

    // ── media ───────────────────────────────────────────────────────────────
    async loadTarget(path) {
      const generation = ++targetGeneration;
      const [probe, frames, info] = await Promise.all([
        post('/media/probe', { path }),
        api(`/media/keyframes?${new URLSearchParams({ path })}`).catch(() => ({ timestamps: [] })),
        fetchMediaInfo(path).catch(() => null),
      ]);
      if (generation !== targetGeneration) return null;
      const target = { path, name: baseName(path), probe, info, keyframes: frames.timestamps || [] };
      const recent = [{ path, name: target.name, at: Date.now() }, ...get().recentTargets.filter((r) => r.path !== path)].slice(0, 12);
      writeJSON(RECENT_KEY, recent);
      set({ target, recentTargets: recent, frame: 0, playing: false, inspection: null, trackModes: {}, assignments: {}, selectedTrack: '', singleFaceIndex: null, trimStart: 0, trimEnd: null, maskBase64: null, project: null, projectName: 'Untitled project', previewMode: 'swap', soloNode: null });
      termLog(`target ${target.name} · ${probe.width}×${probe.height} · ${framesOf(target)} frames`, 'info', 'media');
      return target;
    },
    forgetRecent(path) {
      const recent = get().recentTargets.filter((r) => r.path !== path);
      writeJSON(RECENT_KEY, recent);
      set({ recentTargets: recent });
    },

    /** Upload files: videos become the target, images and .fsz FaceSets become sources. */
    async addFiles(files, as = 'auto') {
      const list = Array.from(files || []);
      if (!list.length) return;
      const caps = get().caps;
      if (!caps) { notify('Still connecting to the engine. Try again in a moment.', 'warn'); return; }
      if (list.length > 32) { notify('Import at most 32 files at a time.', 'warn'); return; }
      await run('Uploading', async () => {
        const controller = new AbortController(); uploadAbort = controller; set({ uploadProgress: 0 });
        const images = []; let facesetId = ''; let video = '';
        for (const [i, file] of list.entries()) {
          const result = await upload(file, caps, (p) => set({ uploadProgress: (i + p) / list.length }), controller.signal);
          if (result.kind === 'video' && result.path) video = result.path;
          else if (result.kind === 'image' && result.path) images.push(result.path);
          else if (result.kind === 'faceset') facesetId = result.faceset_id || '';
        }
        set({ uploadProgress: 1 });
        if (controller.signal.aborted) return;
        if (video && as !== 'source' && !await get().loadTarget(video)) return;
        if (images.length) {
          set({ busy: `Building a 3D FaceSet from ${images.length} image${images.length > 1 ? 's' : ''}` });
          const built = await post('/faceset/reconstruct-3d', { source_image_paths: images }, { signal: controller.signal });
          facesetId = built.faceset_id;
        }
        if (facesetId) {
          await get().refreshFacesets();
          if (controller.signal.aborted) return;
          get().selectSource(facesetId);
          notify('Source added to the cast');
        } else if (video) notify('Target loaded. Scan it for faces next.');
      });
      set({ uploadProgress: 0 });
    },
    cancelUpload() { uploadAbort?.abort(); },

    // ── faces ───────────────────────────────────────────────────────────────
    async inspect() {
      const s = get();
      if (!s.target) return;
      await run('Scanning the target for faces', async () => {
        const result = await post('/media/inspect-faces', { path: s.target.path, identity_lock: true, full_video: true, time_budget_seconds: 900 });
        if (get().target !== s.target) return;
        const modes = Object.fromEntries(result.tracks.map((t) => [t.track_id, 'swap']));
        set({ inspection: result, trackModes: modes, assignments: {}, selectedTrack: result.tracks[0]?.track_id || '', singleFaceIndex: null });
        if (get().selectedSource) get().autoAssign(get().selectedSource);
        termLog(`inspection ${result.inspection_id.slice(0, 8)} · ${result.tracks.length} people${result.truncated ? ' (truncated)' : ''}`, 'info', 'faces');
        if (!result.tracks.length) notify('No faces were found. Try a clearer clip.', 'warn');
        else notify(`${result.tracks.length} ${result.tracks.length === 1 ? 'person' : 'people'} found`);
        for (const w of result.warnings || []) termLog(w, 'warn', 'faces');
      });
    },
    /** Map the sole person — or the clear dominant foreground person — to `facesetId` when nothing is mapped yet. */
    autoAssign(facesetId) {
      const s = get();
      const tracks = s.inspection?.tracks || [];
      if (!facesetId || !tracks.length || Object.keys(s.assignments).length) return;
      if (tracks.length === 1) {
        get().assign(tracks[0].track_id, facesetId);
        return;
      }
      const areaOf = (t) => {
        const b = t.bounding_box;
        return b ? Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1) : 0;
      };
      const ranked = [...tracks].sort((a, b) => (b.sampled_detections || 0) - (a.sampled_detections || 0) || areaOf(b) - areaOf(a));
      const top = ranked[0];
      const runnerUp = ranked[1];
      if ((top.sampled_detections || 0) >= Math.max(5, (runnerUp.sampled_detections || 1) * 4) && areaOf(top) >= areaOf(runnerUp) * 3) {
        get().assign(top.track_id, facesetId);
      }
    },
    setSingleFaceIndex(index) { set({ singleFaceIndex: index == null ? null : Math.max(0, Math.round(index)) }); },
    assign(trackId, facesetId) {
      const assignments = { ...get().assignments };
      if (facesetId) assignments[trackId] = facesetId; else delete assignments[trackId];
      const trackModes = facesetId ? { ...get().trackModes, [trackId]: 'swap' } : get().trackModes;
      set({ assignments, trackModes, selectedTrack: trackId, ...(facesetId ? { selectedSource: facesetId } : {}) });
    },
    assignAll(facesetId) {
      const tracks = get().inspection?.tracks || [];
      set({ assignments: Object.fromEntries(tracks.map((t) => [t.track_id, facesetId])), trackModes: Object.fromEntries(tracks.map((t) => [t.track_id, 'swap'])) });
    },
    setTrackMode(trackId, mode) { set({ trackModes: { ...get().trackModes, [trackId]: mode } }); },
    selectTrack(trackId, seek = true) {
      const s = get();
      const track = s.inspection?.tracks.find((t) => t.track_id === trackId);
      set({ selectedTrack: trackId, ...(s.assignments[trackId] ? { selectedSource: s.assignments[trackId] } : {}) });
      if (seek && track && s.target) get().setFrame(Math.round(track.first_timestamp_seconds * fpsOf(s.target)));
    },
    selectSource(id) {
      set((s) => ({ selectedSource: id, identitySourceB: s.identitySourceB === id ? '' : s.identitySourceB }));
      get().autoAssign(id);
    },
    setIdentitySourceB(id) { set({ identitySourceB: id || '' }); },

    /** "Use face from frame": crop face `faceIndex` (left-to-right) of the current frame into a source. */
    async faceFromFrame(faceIndex, destination = 'source_gallery') {
      const s = get();
      if (!s.target) return;
      await run('Extracting the face', async () => {
        const result = await extractFaceFromFrame({ target_media_path: s.target.path, frame_index: s.frame, face_index: faceIndex, destination,
          ...(destination === 'active_faceset' && s.selectedSource ? { faceset_id: s.selectedSource } : {}) });
        await get().refreshFacesets();
        const id = result.active_source?.faceset_id || result.faceset?.faceset_id;
        if (id && get().target === s.target) get().selectSource(id);
        notify(destination === 'active_faceset' ? `Added a ${result.inserted?.pose_cell || ''} view to ${result.faceset?.name || 'the FaceSet'}` : 'Face added to the cast');
      });
    },

    // ── playhead ────────────────────────────────────────────────────────────
    setFrame(frame) {
      const total = framesOf(get().target);
      const f = Math.max(0, Math.min(total - 1, Math.round(Number(frame) || 0)));
      if (f !== get().frame) set({ frame: f, singleFaceIndex: null });
    },
    step(delta) { get().setFrame(get().frame + delta); },
    setPlaying(playing) { set({ playing: !!playing }); },

    // ── parameters (undoable) ───────────────────────────────────────────────
    setParam(key, value) { get().setParams({ [key]: value }, key); },
    setParams(patch, mergeKey = '') {
      const before = get().parameters;
      const next = { ...before };
      for (const [k, v] of Object.entries(patch)) { if (v === undefined) delete next[k]; else next[k] = v; }
      if (JSON.stringify(next) === JSON.stringify(before)) return;
      const now = performance.now();
      const merge = mergeKey && lastMerge.key === mergeKey && now - lastMerge.at < 900;
      lastMerge = { key: mergeKey, at: now };
      set((s) => ({ parameters: next, past: merge ? s.past : [...s.past, before].slice(-HISTORY_LIMIT), future: [] }));
    },
    resetParams(keys) {
      if (!keys) { get().setParams(Object.fromEntries(Object.keys({ ...get().parameters, ...DEFAULT_PARAMS }).map((k) => [k, DEFAULT_PARAMS[k]]))); return; }
      get().setParams(Object.fromEntries(keys.map((k) => [k, DEFAULT_PARAMS[k]])));
    },
    toggleBypass(stage) {
      const bypass = get().parameters.bypass || [];
      get().setParam('bypass', bypass.includes(stage) ? bypass.filter((b) => b !== stage) : [...bypass, stage]);
    },
    undo() {
      const { past, parameters, future } = get();
      if (!past.length) return;
      lastMerge = { key: '', at: 0 };
      set({ parameters: past[past.length - 1], past: past.slice(0, -1), future: [parameters, ...future] });
    },
    redo() {
      const { past, parameters, future } = get();
      if (!future.length) return;
      lastMerge = { key: '', at: 0 };
      set({ parameters: future[0], future: future.slice(1), past: [...past, parameters] });
    },
    setExport(patch) { set({ exportOptions: { ...get().exportOptions, ...patch } }); },
    setTrim(start, end) {
      const total = (framesOf(get().target) / fpsOf(get().target)) || 86400;
      const s = Math.max(0, Math.min(Number(start) || 0, total - 0.01));
      const e = end == null ? null : Math.max(s + 0.01, Math.min(Number(end), total));
      set({ trimStart: s, trimEnd: e });
    },
    setEngine(engineId) { set({ engineId }); },
    setSwapper(id) { set({ swapperId: id || null }); },
    setDetector(id) { set({ detectorId: id || null }); },
    setMask(maskBase64) { set({ maskBase64: maskBase64 || null }); },

    // ── preview ─────────────────────────────────────────────────────────────
    setPreviewMode(mode) { set({ previewMode: mode }); },
    setSolo(node) { set({ soloNode: node || null, previewMode: node ? 'stages' : get().previewMode === 'stages' ? 'swap' : get().previewMode }); },
    setLiveSwap(on) { set({ liveSwap: !!on }); },
    bumpPreview() { set((s) => ({ previewRevision: s.previewRevision + 1 })); },

    // ── render ──────────────────────────────────────────────────────────────
    async persistProject(copy = false) {
      const s = get();
      const draft = {
        name: s.projectName || 'Untitled project',
        request: requestOf(s),
        checkpoint_job_id: null,
        revision: !copy ? s.project?.revision ?? 0 : undefined,
        preview: { timestamp: s.frame / fpsOf(s.target), selected_track: s.selectedTrack, source_faceset_id: s.selectedSource, viewport: DEFAULT_VIEWPORT },
      };
      const saved = s.project && !copy
        ? await api(`/projects/${s.project.project_id}`, { method: 'PUT', body: JSON.stringify(draft) })
        : await post('/projects', draft);
      if (get().target === s.target) set({ project: saved });
      void get().refreshProjects();
      return saved;
    },
    async saveProject() {
      const s = get();
      const why = readinessOf(s);
      if (why) { notify(why, 'warn'); return; }
      await run('Saving the project', async () => { await get().persistProject(); notify('Project saved with input and model hashes'); });
    },
    async render() {
      const s = get();
      const why = readinessOf(s);
      if (why) { notify(why, 'warn'); return null; }
      return run('Queueing the render', async () => {
        const saved = await get().persistProject();
        const fingerprint = JSON.stringify({ project: saved.project_id, request: saved.request });
        if (queueKey.fingerprint !== fingerprint) queueKey = { fingerprint, key: crypto.randomUUID() };
        window.dispatchEvent(new Event(JOB_START_EVENT));
        const job = await post(`/projects/${saved.project_id}/jobs`, {}, { headers: { 'Idempotency-Key': queueKey.key } });
        queueKey = { fingerprint: '', key: '' };
        await useRun.getState().refreshJobs();
        notify('Render added to the queue');
        termLog(`queued job ${job.job_id.slice(0, 8)} · ${saved.request.face_mappings.length} mapping(s)`, 'info', 'queue');
        return job;
      });
    },
    setProjectName(name) { set({ projectName: name }); },
    async openProject(id) {
      await run('Opening the project', async () => {
        const generation = ++targetGeneration;
        const saved = await api(`/projects/${id}`);
        if (generation !== targetGeneration) return;
        const caps = get().caps;
        const config = get().config || {};
        const changed = Object.fromEntries(Object.entries(saved.effective_settings || {}).filter(([k, v]) => JSON.stringify(config[k]) !== JSON.stringify(v) && !caps?.workstation.read_only_parameters[k]));
        if (Object.keys(changed).length) set({ config: await api('/config', { method: 'PUT', body: JSON.stringify({ ...config, ...changed }) }) });
        if (generation !== targetGeneration) return;
        const target = await get().loadTarget(saved.request.target_path);
        if (!target) return;
        const inspection = await api(`/media/inspections/${saved.request.inspection_id}?${new URLSearchParams({ path: saved.request.target_path })}`);
        if (get().target !== target) return;
        const assignments = Object.fromEntries(saved.request.face_mappings.map((m) => [m.track_id, m.faceset_id]));
        const fps = fpsOf(get().target);
        set({
          project: saved, projectName: saved.name, inspection,
          trackModes: Object.fromEntries(inspection.tracks.map((t) => [t.track_id, assignments[t.track_id] ? 'swap' : 'ignore'])),
          assignments,
          selectedTrack: saved.preview?.selected_track || inspection.tracks[0]?.track_id || '',
          selectedSource: saved.preview?.source_faceset_id || saved.request.face_mappings[0]?.faceset_id || '',
          identitySourceB: saved.request.identity_blend?.source_face_ids?.[1] || '',
          engineId: saved.request.engine_id || 'reference_onnx',
          swapperId: saved.request.swapper_model_id ?? null,
          detectorId: saved.request.detector_model_id ?? null,
          parameters: { ...DEFAULT_PARAMS, ...saved.request.workstation_parameters, pose_mode: saved.request.workstation_parameters?.pose_mode ?? 'retarget' },
          exportOptions: saved.request.export || DEFAULT_EXPORT,
          trimStart: saved.request.trim_start_seconds ?? 0, trimEnd: saved.request.trim_end_seconds ?? null,
          maskBase64: saved.request.mask_base64 ?? null,
          frame: Math.round((saved.preview?.timestamp || 0) * fps),
          past: [], future: [],
        });
        window.location.hash = '#/studio';
        notify(`Opened ${saved.name}: input and model hashes verified`);
      });
    },
    newProject() {
      targetGeneration++;
      uploadAbort?.abort();
      lastMerge = { key: '', at: 0 };
      set(freshProject());
    },
    async importProject(file) {
      if (!file) return;
      await run('Importing the project', async () => {
        if (file.size > 512 * 1024) throw new Error('Project manifest exceeds 512 KiB.');
        const saved = await post('/projects/import', JSON.parse(await file.text()));
        await get().refreshProjects();
        notify(`Imported ${saved.name}`);
      });
    },
    /** Re-open a job's setup in the studio (target, people, sources, parameters). */
    async openJob(job) {
      await run('Opening the job', async () => {
        const target = await get().loadTarget(job.request.target_path);
        if (!target) return;
        const inspection = await api(`/media/inspections/${job.request.inspection_id}?${new URLSearchParams({ path: job.request.target_path })}`);
        if (get().target !== target) return;
        const assignments = Object.fromEntries(job.request.face_mappings.map((m) => [m.track_id, m.faceset_id]));
        set({
          inspection, assignments,
          trackModes: Object.fromEntries(inspection.tracks.map((t) => [t.track_id, assignments[t.track_id] ? 'swap' : 'ignore'])),
          selectedTrack: inspection.tracks[0]?.track_id || '', selectedSource: job.request.face_mappings[0]?.faceset_id || '',
          engineId: job.request.engine_id || 'reference_onnx', swapperId: job.request.swapper_model_id ?? null, detectorId: job.request.detector_model_id ?? null,
          parameters: { ...DEFAULT_PARAMS, ...job.request.workstation_parameters, pose_mode: job.request.workstation_parameters?.pose_mode ?? 'retarget' },
          exportOptions: job.request.export || DEFAULT_EXPORT,
          trimStart: job.request.trim_start_seconds ?? 0, trimEnd: job.request.trim_end_seconds ?? null,
          identitySourceB: job.request.identity_blend?.source_face_ids?.[1] || '',
          maskBase64: job.request.mask_base64 ?? null,
          past: [], future: [],
        });
        window.location.hash = '#/studio';
      });
    },

    // ── settings ────────────────────────────────────────────────────────────
    async saveSettings(value) {
      return run('Applying settings', async () => {
        const saved = await api('/config', { method: 'PUT', body: JSON.stringify(value) });
        set({ config: saved });
        window.dispatchEvent(new Event(RUNTIME_SETTINGS_CHANGED));
        set({ caps: await api('/system/capabilities') });
        notify('Settings saved');
        return saved;
      });
    },
    async setConfigValue(key, value) {
      const config = get().config;
      if (!config) return;
      await get().saveSettings({ ...config, [key]: value });
    },

    // ── facesets ────────────────────────────────────────────────────────────
    async renameFaceset(id, name) {
      await run('Renaming', async () => { await post(`/facesets/${id}/rename`, { name }); await get().refreshFacesets(); });
    },
    async deleteFaceset(id) {
      await run('Deleting the FaceSet', async () => {
        await api(`/facesets/${id}`, { method: 'DELETE' });
        const assignments = Object.fromEntries(Object.entries(get().assignments).filter(([, f]) => f !== id));
        set({ assignments, identitySourceB: get().identitySourceB === id ? '' : get().identitySourceB });
        await get().refreshFacesets();
        notify('FaceSet deleted');
      });
    },
  };
});

/** Current render-ready state in one call (for buttons). */
export const useReadiness = () => useStudio((s) => readinessOf(s));

// Test / debugging hook (like React UI 1.0's render probe): lets automation drive the store.
if (typeof window !== 'undefined') window.__ROOP3D_STUDIO__ = useStudio;
