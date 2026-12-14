import { AlertCircle, Search } from 'lucide-react';
import type { PhotoAssessment, RepairOption } from '../api';

export function AttentionResult({ assessment, saved = false }: { assessment: PhotoAssessment; saved?: boolean }) {
  const found = assessment.status === 'attention';
  const Icon = found ? AlertCircle : Search;
  return (
    <section aria-label="Road attention assessment" className="rounded-xl border border-slate-200 bg-white p-5 flex items-start gap-3">
      <Icon aria-hidden="true" className={found ? 'mt-1 h-5 w-5 shrink-0 text-amber-700' : 'mt-1 h-5 w-5 shrink-0 text-slate-600'} />
      <div>
        <p className="text-sm text-slate-600">{saved ? 'Original photo assessment' : 'Does this road visibly need attention?'}</p>
        <h2 className="mt-1 text-xl font-semibold text-slate-900">{assessment.title}</h2>
        <p className="mt-1 text-sm text-slate-600">{assessment.evidence}</p>
      </div>
    </section>
  );
}

export function RepairGuidance({ options, reviewed = false }: { options: RepairOption[]; reviewed?: boolean }) {
  if (!options.length) return null;
  return (
    <section className="rounded-xl border border-slate-200 bg-white p-5 space-y-3">
      <h2 className="text-lg font-semibold text-slate-900">{reviewed ? 'Repair options for inspector-confirmed defects' : 'Repair options and materials'}</h2>
      <p className="text-sm text-slate-600">Confirm the observed condition and pavement material on site before selecting a treatment.</p>
      {options.map(option => (
        <div key={option.condition} className="border-t border-slate-200 pt-3">
          <h3 className="font-semibold">{option.condition}</h3>
          <dl className="mt-2 grid gap-x-3 gap-y-1 text-sm sm:grid-cols-[7rem_1fr]">
            <dt className="font-medium">Field check</dt><dd>{option.inspect}</dd>
            <dt className="font-medium">Repair</dt><dd>{option.treatment}</dd>
            <dt className="font-medium">Materials</dt><dd>{option.materials}</dd>
          </dl>
        </div>
      ))}
      <p className="text-xs text-slate-600">
        <a className="underline" href="https://www.fhwa.dot.gov/maintenance/pavement.cfm">FHWA pavement maintenance manuals</a>
        {' · '}
        <a className="underline" href="https://dot.ca.gov/-/media/dot-media/programs/maintenance/documents/fpmtagchapter5-patching-a11y.pdf">Caltrans patching guide</a>
        {' · '}
        <a className="underline" href="https://www.fhwa.dot.gov/pavement/asphalt/pubs/hif19053.pdf">FHWA overlay selection</a>
      </p>
    </section>
  );
}
