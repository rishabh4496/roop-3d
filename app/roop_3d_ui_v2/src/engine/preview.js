import { restorerAvailable } from '@v1/components/workstation/pipeline';
import { fpsOf, modelSelectionOf, safeRequest } from './studio';

// The live swap preview body (POST /api/preview, server/live_preview.py LivePreviewPayload). It is the
// JobRequest of the render, re-shaped the way React UI 1.0's buildLivePayload does it, minus the few
// render knobs the preview endpoint does not take (it forbids unknown fields). Those are listed by
// renderOnlyOf() so the UI can say which of the current settings the preview cannot show.

const PREVIEW_COLOR = new Set(['lab', 'reinhard_lab', 'histogram']);
const RESTORERS = new Set(['gpen', 'codeformer', 'gfpgan', 'ultramax']);

/** Render-only parameter keys that differ from their engine default, as [key, label] pairs. */
export function renderOnlyOf(p) {
  const out = [];
  if (p.linear_light) out.push(['linear_light', 'linear-light blending']);
  if (p.blend_transfer && p.blend_transfer !== 'auto') out.push(['blend_transfer', 'blend transfer curve']);
  if (p.boundary_ribbon_matting) out.push(['boundary_ribbon_matting', 'boundary ribbon matting']);
  if (p.submental_contact_shadow) out.push(['submental_contact_shadow', 'contact shadow']);
  if (p.sss_shadow_warmth) out.push(['sss_shadow_warmth', 'subsurface shadow warmth']);
  if (p.sensor_shutter_angle != null && p.sensor_shutter_angle !== 180) out.push(['sensor_shutter_angle', 'shutter angle']);
  if (p.grain_match_strength != null && p.grain_match_strength !== 100) out.push(['grain_match_strength', 'grain match']);
  if (p.color_method && !PREVIEW_COLOR.has(p.color_method)) out.push(['color_method', `${p.color_method} colour transfer (preview uses LAB)`]);
  return out;
}

/** The restorer the preview runs: the chosen one, 'auto' resolved through the saved policy. */
export function previewRestorer(p, config) {
  if (RESTORERS.has(p.restorer_model)) return p.restorer_model;
  const policy = config?.face_restoration_policy;
  return RESTORERS.has(policy) ? policy : 'gpen';
}

export function restorerReady(models, p, config) {
  return restorerAvailable(models, previewRestorer(p, config));
}

/** The preview body for the studio's current frame, or null when the setup is not previewable yet. */
export function previewPayloadOf(s, { solo = null, frame = s.frame, models = [], currentFace = false } = {}) {
  const request = currentFace ? null : safeRequest(s);
  const quickSource = (currentFace || !s.inspection) && s.facesets.some((f) => f.faceset_id === s.selectedSource) ? s.selectedSource : '';
  if (!s.target || (!request && !quickSource)) return null;
  const p = s.parameters;
  const restorer = previewRestorer(p, s.config);
  const restoring = restorerAvailable(models, restorer) && p.restoration_blend > 0 && !(p.bypass || []).includes('restorer');
  const fps = fpsOf(s.target);
  const payload = {
    ...modelSelectionOf(s),
    target_path: s.target.path,
    ...(quickSource ? {
      single_face_source: quickSource,
      ...(s.singleFaceIndex != null ? { single_face_index: s.singleFaceIndex } : {}),
      frame_index: frame,
    } : {
      inspection_id: request.inspection_id,
      timestamp: Math.max(0, (Math.round(frame) - 0.25) / fps),
      face_mappings: request.face_mappings,
    }),
    frontalization_weight: p.pose_mode === 'mesh_blend' ? p.pose_strength : undefined,
    pose_frontalization: p.pose_frontalization || undefined,
    tps_expression_weight: p.tps_expression_weight || undefined,
    expression_restore_factor: p.expression_restore_factor,
    face_expression_overrides: p.face_expression_overrides,
    pose_strength: p.pose_strength,
    solo_node: solo || undefined,
    occlusion: { erosion_px: p.erosion_px ?? 0, feather_px: p.feather_px },
    mask_base64: s.maskBase64 || undefined,
    restorer: restoring ? restorer : 'off',
    identity_blend: request?.identity_blend ?? (quickSource && s.identitySourceB && s.identitySourceB !== quickSource
      ? { method: 'slerp', source_face_ids: [quickSource, s.identitySourceB], weights: [1, 0] }
      : undefined),
    identity_blend_t: p.identity_blend_t,
    fidelity_weight: p.fidelity_weight,
    restoration_blend: restoring ? p.restoration_blend : undefined,
    color_strength: p.color_strength,
    color_method: PREVIEW_COLOR.has(p.color_method) ? p.color_method : 'lab',
    ultramax_small_face_mode: p.ultramax_small_face_mode,
    ultramax_min_native_pixels: p.ultramax_min_native_pixels,
    swap_weight: p.swap_weight ?? 1,
    hairline_offset_px: p.hairline_offset_px || undefined,
    neck_protection: p.neck_protection,
    hair_matting: p.hair_matting,
    preserve_ears_glasses: p.preserve_ears_glasses,
    jaw_feather_px: p.jaw_feather_px,
    skin_texture_retention: p.skin_texture_retention,
    occlusion_threshold: p.occlusion_threshold,
    bypass: p.bypass,
    render_mode: p.render_mode && p.render_mode !== 'standard' ? p.render_mode : undefined,
    occlusion_mode: p.occlusion_mode && p.occlusion_mode !== 'standard' ? p.occlusion_mode : undefined,
    ...(p.relight ? {
      relight: true, relight_strength: p.relight_strength, specular_sheen: p.specular_sheen, shadow_preservation: p.shadow_preservation,
      lighting_mode: p.lighting_mode, manual_light_yaw: p.manual_light_yaw, manual_light_pitch: p.manual_light_pitch, ambient_fill: p.ambient_fill,
    } : {}),
    export: s.exportOptions,
  };
  return payload;
}
