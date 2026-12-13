// How the Settings screen groups and explains the engine's settings. The settings themselves (their
// types, ranges and choices) come from the engine's schema, so a setting added there appears here even
// before it has a group or a description (it lands in "Other").

export const SETTING_GROUPS = [
  { id: 'compute', label: 'Compute', description: 'Execution provider, precision, hardware profile and VRAM budget' },
  { id: 'models', label: 'Models', description: 'The default swapper, detector and enhancer every new render starts from' },
  { id: 'stream', label: 'Streaming pipeline', description: 'Render backend, batch and ring sizes, worker pools' },
  { id: 'spatial', label: '3D & temporal', description: 'Pose smoothing, hysteresis and the execution mode' },
  { id: 'finishing', label: 'Finishing', description: 'Frame timing, audio, lip sync and the output notice' },
  { id: 'offload', label: 'Offload', description: 'OpenVINO / QSV co-processors and heterogeneous splits' },
  { id: 'infra', label: 'Infrastructure', description: 'Storage roots, network and diagnostics (set offline)' },
  { id: 'other', label: 'Other', description: 'Settings the engine reports that have no group yet' },
];

const GROUP = {
  hardware_profile: 'compute', preferred_provider: 'compute', precision_policy: 'compute', vram_limit_mb: 'compute',
  memory_safety_reserve_mb: 'compute', execution_threads: 'compute', max_concurrent_jobs: 'compute',
  swapper_model_id: 'models', detector_model_id: 'models', face_restoration_policy: 'models', enhancer_blend: 'models',
  restorer_fidelity: 'models', ultramax_native_bypass: 'models', ultramax_min_pixels: 'models', dfm_morph_factor: 'models',
  render_backend: 'stream', stream_batch_size: 'stream', stream_ring_slots: 'stream', stream_segment_frames: 'stream',
  sparse_interval: 'stream', restorer_threads: 'stream', restorer_pool_size: 'stream',
  execution_mode: 'spatial', pose_hysteresis_degrees: 'spatial', temporal_min_cutoff: 'spatial', temporal_beta: 'spatial', temporal_d_cutoff: 'spatial',
  video_timing_policy: 'finishing', audio_policy: 'finishing', lip_sync_mode: 'finishing', lip_sync_audio_path: 'finishing',
  lip_sync_audio_stream: 'finishing', synthetic_media_notice: 'finishing', remote_processing_enabled: 'finishing',
  heterogeneous_split_mode: 'offload', openvino_device: 'offload', qsv_offload_enabled: 'offload', auxiliary_offload_enabled: 'offload',
  model_search_paths: 'infra', output_root: 'infra', cache_root: 'infra', host: 'infra', port: 'infra', max_body_bytes: 'infra',
  dev_cors: 'infra', diagnostics_level: 'infra', schema_version: 'infra',
};

const LABEL = {
  hardware_profile: 'Hardware profile', preferred_provider: 'Execution provider', precision_policy: 'Precision',
  vram_limit_mb: 'VRAM limit (MB, 0 = no limit)', memory_safety_reserve_mb: 'Memory safety reserve (MB)', execution_threads: 'Execution threads',
  max_concurrent_jobs: 'Concurrent renders', swapper_model_id: 'Default swapper', detector_model_id: 'Default face detector',
  face_restoration_policy: 'Default enhancer', enhancer_blend: 'Enhancer blend', restorer_fidelity: 'Restorer fidelity',
  ultramax_native_bypass: 'UltraMax native-size bypass', ultramax_min_pixels: 'UltraMax minimum face size (px)', dfm_morph_factor: 'DFM morph factor',
  render_backend: 'Render backend', stream_batch_size: 'Stream batch size', stream_ring_slots: 'Stream ring slots',
  stream_segment_frames: 'Frames per segment', sparse_interval: 'Sparse pre-scan interval', restorer_threads: 'Restorer threads',
  restorer_pool_size: 'Restorer pool size', execution_mode: 'Execution mode', pose_hysteresis_degrees: 'Pose hysteresis (°)',
  temporal_min_cutoff: 'Temporal filter: min cutoff', temporal_beta: 'Temporal filter: beta', temporal_d_cutoff: 'Temporal filter: derivative cutoff',
  video_timing_policy: 'Frame timing', audio_policy: 'Audio', lip_sync_mode: 'Lip sync', lip_sync_audio_path: 'Lip sync audio file',
  lip_sync_audio_stream: 'Lip sync audio stream', synthetic_media_notice: 'Synthetic media notice', remote_processing_enabled: 'Remote processing',
  heterogeneous_split_mode: 'Heterogeneous split', openvino_device: 'OpenVINO device', qsv_offload_enabled: 'Intel QSV offload',
  auxiliary_offload_enabled: 'Auxiliary offload', model_search_paths: 'Model search paths', output_root: 'Output folder', cache_root: 'Cache folder',
  host: 'Host', port: 'Port', max_body_bytes: 'Max request body (bytes)', dev_cors: 'Developer CORS', diagnostics_level: 'Log level', schema_version: 'Schema version',
};

export const SETTING_HELP = {
  hardware_profile: 'auto picks the tier from the detected GPU; 6gb / 12gb cap batch sizes and model choices for that VRAM.',
  preferred_provider: 'TensorRT is the fastest once its engines are built (the first run compiles them); CUDA starts immediately; CPU is the slow fallback.',
  precision_policy: 'fp16 halves memory and is faster on RTX GPUs; fp32 is the exact reference.',
  vram_limit_mb: 'Hard cap on the VRAM the engine allocates. 0 leaves it to the hardware profile.',
  memory_safety_reserve_mb: 'VRAM kept free for the desktop and the browser.',
  execution_threads: 'Parallel inference lanes. More is faster only while the GPU is not saturated.',
  max_concurrent_jobs: 'Renders that may run at the same time.',
  swapper_model_id: 'Used when a render does not pick one in the Studio.',
  detector_model_id: 'RetinaFace is the most robust on profiles; SCRFD is faster; YOLOv8-Face handles small faces.',
  face_restoration_policy: 'The enhancer applied after the swap when a render does not pick one.',
  enhancer_blend: 'How much of the enhancer output is mixed back over the swap.',
  restorer_fidelity: 'CodeFormer fidelity: lower = more hallucinated detail, higher = closer to the swap.',
  ultramax_native_bypass: 'Skip UltraMax on faces that are already larger than its native resolution.',
  ultramax_min_pixels: 'Faces smaller than this are not sent through UltraMax.',
  render_backend: 'stream = the batched GPU pipeline (fastest); reference = frame by frame (exact); auto chooses.',
  stream_batch_size: 'Frames per GPU batch in the stream backend.',
  stream_ring_slots: 'Decoded frames buffered ahead of the GPU.',
  stream_segment_frames: 'Checkpoint granularity: a render can resume from the last finished segment.',
  sparse_interval: 'Every Nth frame is pre-scanned to find the ranges that contain faces.',
  execution_mode: 'swap is the 2D/3D identity swap; volumetric uses the reconstructed head; hybrid / diffusion need a verified diffusion loader.',
  pose_hysteresis_degrees: 'Head pose must move this far before the source view switches (stops view flicker).',
  temporal_min_cutoff: 'One-euro filter: lower = smoother, more lag.',
  temporal_beta: 'One-euro filter: higher = follows fast motion sooner.',
  temporal_d_cutoff: 'One-euro filter cutoff for the speed estimate.',
  video_timing_policy: 'preserve keeps the source timestamps (VFR safe); cfr writes constant frame rate.',
  audio_policy: 'copy keeps the original audio bit for bit; transcode re-encodes; drop removes it.',
  lip_sync_mode: 'Re-time the mouth to an audio track after the swap.',
  synthetic_media_notice: 'Embeds a synthetic-media notice in the output metadata (required).',
};

export const groupOf = (key) => GROUP[key] || 'other';
export const settingLabel = (key, schema) => LABEL[key] || schema?.title || key.replaceAll('_', ' ');
