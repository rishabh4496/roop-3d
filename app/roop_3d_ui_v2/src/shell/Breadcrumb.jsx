import React from 'react';
import { ChevronRight } from 'lucide-react';
import { useStudio } from '../engine/studio';
import { useQueueCounts } from './queueCounts';

// The route header's trail: Roop > screen > what that screen is about right now (the target in
// Studio, the open page or search in Settings, the queue depth in Batch). Read-only context taken
// from stores the screens already own.

const SETTINGS_TABS = { engine: 'Engine settings', storage: 'Storage', tuning: 'Tuning', system: 'System and updates' };

/** The query of the current hash route as URLSearchParams. */
export const hashQuery = (hash) => new URLSearchParams(String(hash || '').split('?')[1] || '');

/** The third crumb for `screen`, or ''. Pure so it can be checked without a render. */
export function contextOf(screen, { target, pending, hash }) {
  if (screen === 'studio') {
    if (!target) return 'no target loaded';
    const frames = Number(target.frames);
    return `${target.name || 'target'}${frames > 1 ? ` · ${frames.toLocaleString()} frames` : ''}`;
  }
  if (screen === 'settings') {
    const q = hashQuery(hash);
    if (q.get('q')) return `search “${q.get('q')}”`;
    return SETTINGS_TABS[q.get('tab')] || '';
  }
  if (screen === 'queue') return pending > 0 ? `${pending} waiting` : '';
  return '';
}

export default function Breadcrumb({ screen, label, hash, go }) {
  const targetName = useStudio((s) => s.target?.name || '');
  const targetFrames = useStudio((s) => s.target?.info?.total_frames || 0);
  const target = screen === 'studio' && targetName ? { name: targetName, frames: targetFrames } : null;
  const pending = useQueueCounts().pending;
  const context = contextOf(screen, { target, pending, hash });
  return (
    <ol className="sh-crumbs" aria-label="Breadcrumb">
      <li><button type="button" className="sh-crumb" onClick={() => go('studio')}>roop</button></li>
      <li aria-hidden="true"><ChevronRight size={10} /></li>
      <li><span className="sh-crumb is-here" aria-current={context ? undefined : 'page'}>{label.toLowerCase()}</span></li>
      {context && (
        <>
          <li aria-hidden="true"><ChevronRight size={10} /></li>
          <li className="min-w-0"><span className="sh-crumb is-context" aria-current="page" title={context}>{context}</span></li>
        </>
      )}
    </ol>
  );
}
