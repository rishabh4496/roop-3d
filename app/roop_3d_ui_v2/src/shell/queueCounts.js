import { useShallow } from 'zustand/react/shallow';
import { useRun, ACTIVE, WAITING, PAUSED } from '../engine/run';

/** { known, pending, active, paused, total } from the job list run.js keeps current. */
export function useQueueCounts() {
  return useRun(useShallow((r) => ({
    known: true,
    pending: r.jobs.filter((j) => WAITING.includes(j.state)).length,
    active: r.jobs.filter((j) => ACTIVE.includes(j.state)).length,
    paused: r.jobs.filter((j) => PAUSED.includes(j.state)).length,
    total: r.jobs.length,
  })));
}
