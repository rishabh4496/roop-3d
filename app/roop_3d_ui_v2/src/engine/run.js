import { create } from 'zustand';
import { api, post } from '@v1/api';
import { EventConnection } from '@v1/events';
import { publishHardware, publishJob, publishRun } from './telemetry';
import { termLog } from '../fx/termFeed';

// Render state: the job queue (GET /api/v1/jobs), the live event socket (/api/v1/ws/events) and, while a
// render runs, the pipeline status (GET /api/v1/pipeline/status). Start / Pause / Resume / Cancel go
// straight to the job endpoints; the server's own job_controls table (capabilities) says which apply.

export const ACTIVE = ['preparing', 'running', 'pausing', 'cancelling'];
export const WAITING = ['queued'];
export const PAUSED = ['paused', 'interrupted'];
export const DONE = ['succeeded', 'failed', 'cancelled'];

const IDLE_PROGRESS = { processing: false, paused: false, pause_requested: false, job: null, frame: 0, total: 0, fps: 0, stage: '' };

function progressOf(jobs) {
  const job = jobs.find((j) => ACTIVE.includes(j.state)) || jobs.find((j) => PAUSED.includes(j.state) && j.state === 'paused');
  if (!job) return IDLE_PROGRESS;
  const p = job.progress || {};
  return {
    processing: ACTIVE.includes(job.state) || job.state === 'paused',
    paused: job.state === 'paused',
    pause_requested: job.state === 'pausing',
    job,
    frame: p.frame || 0,
    total: p.total_frames || 0,
    fps: p.fps || 0,
    stage: p.stage || job.state,
  };
}

let events = null;
let jobTimer = 0;
let statusTimer = 0;
let refreshQueued = 0;
const seen = new Map();

export const useRun = create((set, get) => ({
  online: true,
  socket: false,
  jobs: [],
  progress: IDLE_PROGRESS,
  lastError: '',

  setJobs(jobs) {
    const list = Array.isArray(jobs) ? jobs : [];
    // A job that changed state is news for the terminal and the notification centre.
    for (const job of list) {
      const before = seen.get(job.job_id);
      if (before && before !== job.state) termLog(`job ${job.job_id.slice(0, 8)} ${before} → ${job.state}`, job.state === 'failed' ? 'error' : 'info', 'queue');
      seen.set(job.job_id, job.state);
    }
    const progress = progressOf(list);
    publishJob(progress.job ? progress.job.progress : null);
    set({ jobs: list, progress, online: true, lastError: '' });
  },

  async refreshJobs() {
    try {
      get().setJobs(await api('/jobs'));
      return true;
    } catch (error) {
      set({ online: false, lastError: error.message });
      return false;
    }
  },

  async control(job, action) {
    await post(`/jobs/${job.job_id}/${action}`, {});
    termLog(`${action} job ${job.job_id.slice(0, 8)}`, 'info', 'queue');
    await get().refreshJobs();
  },

  start() {
    if (events) return;
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    events = new EventConnection(`${proto}//${location.host}/api/v1/ws/events`, (event) => {
      if (event.type === 'system.telemetry' && event.hardware) publishHardware(event.hardware);
      if (event.type.startsWith('job.') || event.type === 'stream.ready' || event.type === 'stream.gap') {
        if (!refreshQueued) refreshQueued = setTimeout(() => { refreshQueued = 0; void get().refreshJobs(); }, 120);
      }
    }, (state) => set({ socket: state === 'online' }));
    events.start();
    const tickJobs = async () => {
      await get().refreshJobs();
      jobTimer = setTimeout(tickJobs, get().progress.processing ? 1500 : 6000);
    };
    void tickJobs();
    const tickStatus = async () => {
      if (get().progress.processing) {
        try { publishRun((await api('/pipeline/status')).pipeline); } catch { /* the offline banner says so */ }
      } else publishRun({});
      statusTimer = setTimeout(tickStatus, get().progress.processing ? 1000 : 4000);
    };
    void tickStatus();
  },

  stop() {
    events?.stop(); events = null;
    clearTimeout(jobTimer); clearTimeout(statusTimer);
  },
}));
