import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';

interface Metric { confidence: number; condition: string; per_class: Record<string, { tp: number; fp: number; fn: number; precision: number | null; recall: number | null }> }
interface Report { name: string; split: string; images: number; metrics: Metric[]; weights_sha256: string; manifest_sha256: string }
export default function LocalEvaluations() {
  const [reports, setReports] = useState<Report[]>([]);
  const [error, setError] = useState('');
  const [condition, setCondition] = useState('all');
  useEffect(() => { fetch('/api/evaluations/local').then(async r => { if (!r.ok) throw new Error('Local evaluation reports could not be loaded.'); return r.json(); }).then(r => setReports(r.reports)).catch(e => setError(e.message)); }, []);
  const domains = [...new Set(['all', ...reports.flatMap(r => r.metrics.map(m => m.condition))])];
  const percent = (v: number | null) => v === null ? 'N/A' : `${(v * 100).toFixed(1)}%`;
  return <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-4"><h2 className="text-lg font-semibold">Local-road validation</h2><p className="text-sm text-slate-600">Fixed-threshold results on inspector-reviewed photos. Compare checkpoints using the same manifest hash and split. Select confidence using validation data, then evaluate the test set once.</p>
    {error && <p role="alert" className="text-rose-700">{error}</p>}
    {!reports.length ? <p className="text-sm p-4 rounded-lg bg-amber-50">No local evaluation reports yet. <Link to="/maintenance" className="underline">Review and export local road images</Link>, then run the evaluator documented in docs/REVIEW_AND_MAINTENANCE.md. Save reports in runs/local_evaluations to display them here.</p> : <>
      <label className="text-sm">Scene condition <select className="border rounded-lg px-3 py-2 bg-white" value={condition} onChange={e => setCondition(e.target.value)}>{domains.map(d => <option key={d}>{d}</option>)}</select></label>
      {reports.map(r => <div key={r.name} className="space-y-2"><h3 className="font-semibold">{r.name} · {r.split} · {r.images} images</h3><p className="text-sm text-slate-500 break-all">Checkpoint {r.weights_sha256.slice(0, 12)} · Dataset {r.manifest_sha256.slice(0, 12)}</p><div className="overflow-x-auto"><table className="w-full text-sm text-left"><thead><tr>{['Confidence', 'Class', 'Precision', 'Recall', 'Correct', 'False alarms', 'Missed'].map(h => <th key={h} className="p-2 border-b">{h}</th>)}</tr></thead><tbody>{r.metrics.filter(m => m.condition === condition).flatMap(m => Object.entries(m.per_class).map(([c, v]) => <tr key={`${m.confidence}-${c}`}><td className="p-2">{m.confidence}</td><td>{c}</td><td>{percent(v.precision)}</td><td>{percent(v.recall)}</td><td>{v.tp}</td><td>{v.fp}</td><td>{v.fn}</td></tr>))}</tbody></table></div></div>)}
    </>}
  </section>;
}
