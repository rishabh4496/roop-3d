# Roop 3D — React UI 2.0

A new workstation for the Roop 3D engine. Its look and layout follow Roop Ultimate's React UI v2:
the glass shell, the planet horizon, the dock, the command palette, the terminal dock and the boot
sequence. Every control is wired to a real Roop 3D endpoint. Nothing in it is a mock-up.

It is the default UI, served by the engine process at **`http://127.0.0.1:<port>/`**
(old `/v2/` links redirect there). In Pinokio, use **Open Roop 3D**. UI 1.0 is at `/v1/`.

## Screens (dock, or Alt+1…7)

| Screen | What it does |
|---|---|
| **Studio** | Target video, cast (FaceSets), people (face tracks), live 3D preview, timeline, inspector, render. |
| **Renders** | Job queue with pause/resume/cancel/retry, an inline player, and video/manifest/sequence downloads. *Reopen* loads a job's exact settings back into the Studio. |
| **FaceSets** | Library: rename, download (.fsz), delete, set active, 5×3 angle coverage, stored views, build the 3D identity asset, textured 3D head viewer. |
| **Models** | All registered models with live install state, licence-gated downloads, local-weight import, folder rescan, render engines, and the models actually loaded in VRAM. |
| **Projects** | Saved projects: open, export (.json), import, new. |
| **Settings** | All engine settings, generated from the engine's own schema and bounds. Shows lock reasons for read-only or disabled keys. Draft, then Save. |
| **System** | GPU/VRAM/RAM, providers, TensorRT state, pipeline stages, environment health, feature flags, VRAM purge, diagnostics report. |

## Studio

- **Preview modes:** Swap, Original, Compare (drag the wipe), Quad (original / swap / difference / blend matte),
  and Stages (solo any pipeline buffer: raw, 6DoF mesh and pose, UV projection, SH relight, normals, base swap,
  expression, UltraMax, XSeg + hair matte, final, with per-stage latency).
- **Live preview:** every setting change re-renders the current frame through `POST /api/preview`.
  Results are cached by the engine, so going back to an earlier setting returns in about 0.2 s.
  Playback uses the original video. The swap resumes when you pause.
- **Faces on the frame:** click a face box to use it as a new source, add it as a view to the selected FaceSet,
  or swap that person.
- **Timeline:** filmstrip, In/Out trim (I / O), keyframe navigation (, and .), person lanes,
  arrows step frames (Shift = 10), Home/End, Space to play.
- **Inspector:** engine, swapper, detector, enhancer, identity (Source B blend), 3D pose and geometry,
  mask and occlusion, hair/neck/skin, restore, colour, 3D relighting (drag the light sphere),
  camera match, and a per-person expression editor. Every engine knob shows when it differs from the
  default and can be reset on its own.
- **Pipeline:** live swap on/off, solo any stage, bypass restorer or colour transfer.
- **Export:** baked video or passes (alpha, occluder, UV, normal, depth, relit), image sequence format,
  HDR policy, subtitles, LUT (≤1 MB), film grain, provenance.
- **Keys:** Ctrl+S save project · Ctrl+Enter render · Ctrl+Z / Ctrl+Y undo/redo · Ctrl+K command palette.

## Build and run

`start.js` builds this UI automatically (`npm ci` the first time, then `vite build`), after UI 1.0.
By hand:

```bash
cd app/roop_3d_ui_v2
npm ci
npx vite build          # writes dist/, which the engine mounts at /
```

This UI reuses UI 1.0's tested logic modules (live preview, frame scrubbing, model catalogue, 3D head viewer)
through the `@v1` alias to `../roop_3d_ui/src`. Install UI 1.0's dependencies first.

## API used by the main features

The engine's full API is described in the root `README.md`. These are the calls behind the Studio's preview
and render.

**Live preview of one frame (curl):**

```bash
curl -s -X POST http://127.0.0.1:8030/api/preview -H "Content-Type: application/json" -o swap.jpg -D - \
  -d '{"engine_id":"reference_onnx","target_path":"roop_3d/.runtime/media/<file>.mp4",
       "inspection_id":"<inspection>","timestamp":12.4,
       "face_mappings":[{"track_id":0,"faceset_id":"<faceset>"}],"color_strength":0.65}'
# headers: X-Preview-Meta (faces, latency), X-Preview-Cache: HIT|MISS
```

**Python:**

```python
import json, urllib.request
body = {"engine_id": "reference_onnx", "target_path": "roop_3d/.runtime/media/<file>.mp4",
        "inspection_id": "<inspection>", "timestamp": 12.4,
        "face_mappings": [{"track_id": 0, "faceset_id": "<faceset>"}]}
req = urllib.request.Request("http://127.0.0.1:8030/api/preview", json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
with urllib.request.urlopen(req) as r:
    meta = json.loads(r.headers["X-Preview-Meta"])
    open("swap.jpg", "wb").write(r.read())
```

**JavaScript:**

```js
const r = await fetch('/api/preview', { method: 'POST', headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ engine_id: 'reference_onnx', target_path, inspection_id, timestamp: 12.4,
    face_mappings: [{ track_id: 0, faceset_id }] }) });
const meta = JSON.parse(r.headers.get('X-Preview-Meta'));
const url = URL.createObjectURL(await r.blob());
```

To render, the Studio saves the project (`POST /api/v1/projects`) and queues it with
`POST /api/v1/projects/{id}/jobs`. A raw `POST /api/v1/jobs` with a job request also works. Then watch it on
`GET /api/v1/jobs/{id}` or the `/api/v1/ws/events` socket. Download it from `/api/v1/jobs/{id}/artifacts/video`.

## Known limits (measured, not hidden)

- **Preview speed is set by the engine.** Each new setting builds a fresh engine session.
  On an RTX 4070 (480×854 clip) that takes ~12 s in *Mesh blend* and ~18 s in *Neural swap*
  (LivePortrait's warp model runs in ORT's slow convolution fallback). Revisiting a cached setting takes ~0.2 s.
- **Pose mode default is *Neural swap* (retarget), the engine's own default.** *Mesh blend* is a geometry-only
  pass. On a real clip it left the target identity almost unchanged (mean face delta 3.3 vs 7.5), so it is opt-in.
- Not yet in 2.0: identity locks, face segments, parameter curves, the batch matrix, live webcam,
  a mask paint brush (the mask API is wired, there is no brush yet), and the GLB/Blender bridge. Use UI 1.0 for these.
