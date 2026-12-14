import { useEffect, useState } from 'react';
import { AlertTriangle, Cpu } from 'lucide-react';
import { api } from '../api';
import RoadScan from '../components/RoadScan';
import LocalEvaluations from '../components/LocalEvaluations';

export default function ModelInfoPage() {
  const [info, setInfo] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(false);

  useEffect(() => {
    api
      .getModelInfo()
      .then(setInfo)
      .catch(() => setError(true))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return <div className="py-12 text-center text-sm text-slate-500">Loading model metadata...</div>;
  }

  const runs = info?.experiments?.runs || {};

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Model & research</h1>
        <p className="text-sm text-slate-600">
          Architecture, supported classes, actual test metrics, and documented limitations.
        </p>
      </div>

      {/* Active Model Card */}
      {error && <div className="data-notice" role="alert"><span>Model metadata is unavailable. Connect the backend to load model details and evaluated research results.</span><a href="/settings">Connection settings</a></div>}
      <div className="bg-white border border-slate-200 rounded-xl p-6 grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="space-y-1">
          <div className="text-xs text-slate-500 uppercase font-medium">Architecture</div>
          <div className="text-lg font-semibold text-slate-900 flex items-center gap-2">
            <Cpu className="h-5 w-5" />
            {info?.architecture || 'Unavailable'}
          </div>
          {info?.checkpoint_bytes > 0 && info?.parameter_count > 0 && (
            <p className="text-xs text-slate-600">
              {(info.checkpoint_bytes / 1_000_000).toFixed(2)} MB · {info.parameter_count.toLocaleString()} parameters
            </p>
          )}
        </div>
        <div className="space-y-1">
          <div className="text-xs text-slate-500 uppercase font-medium">Active Version</div>
          <div className="text-lg font-semibold text-slate-900">
            {info?.model_version || 'Not loaded'}
          </div>
        </div>
        <div className="space-y-1">
          <div className="text-xs text-slate-500 uppercase font-medium">Inference Device</div>
          <div className="text-lg font-semibold text-slate-900">{info?.device || 'N/A'}</div>
        </div>
      </div>

      {info?.photo_models && <section className="rounded-xl border border-slate-200 bg-white p-5 space-y-2">
        <h2 className="font-semibold">Photo assessment models</h2>
        <p className="text-sm">Whole-photo classification · {info.photo_models.scene ?? 'Unavailable'}</p>
        <p className="text-sm">Additional region detector · {info.photo_models.surface ?? 'Unavailable'}</p>
        {info.photo_models.surface_classes.length > 0 && <p className="text-sm text-slate-600">Active surface findings · {info.photo_models.surface_classes.map((s: string) => s.replace(/_/g, ' ')).join(', ')}</p>}
      </section>}
      <details className="section-disclosure"><summary>Local model evaluations</summary><LocalEvaluations /></details>
      {/* Supported Classes */}
      <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
        <h2 className="font-semibold text-slate-900">RDD detector classes</h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          {(info?.classes || []).map((c: any) => (
            <div key={c.id} className="border border-slate-200 rounded-lg p-3 bg-slate-50">
              <div className="text-xs text-slate-500">Class ID {c.id}</div>
              <div className="font-bold text-slate-900">{c.code}</div>
              <div className="text-sm text-slate-700">{c.name}</div>
            </div>
          ))}
        </div>
      </div>

      <details className="section-disclosure"><summary>Explore damage classes</summary><RoadScan /></details>

      {/* Experiment Evaluation Tables */}
      <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
        <h2 className="font-semibold text-slate-900">Evaluated Experiment Results (Reserved Test Sets)</h2>
        {Object.keys(runs).length === 0 ? (
          <p className="text-sm text-slate-500">No completed experiment evaluations found yet.</p>
        ) : (
          <div className="space-y-6">
            {Object.entries(runs).map(([expName, expData]: any) => {
              const tm = expData.test_metrics;
              if (!tm) {
                return (
                  <div key={expName} className="border border-slate-200 rounded-lg p-4 text-sm text-slate-600">
                    <span className="font-semibold text-slate-900">{expName}</span>: training in progress or test evaluation pending.
                  </div>
                );
              }
              return (
                <details key={expName} className="section-disclosure"><summary>{expName.replace(/_/g, ' ')}</summary>
                  <div className="flex flex-wrap items-center justify-between gap-2">

                    <span className="text-xs text-slate-500">
                      {expData.source === 'published' && 'Published evaluation · '}
                      Split: {tm.split} • Model Size: {tm.model_size_mb} MiB • Inference:{' '}
                      {tm.speed_ms_per_image?.inference} ms/img
                    </span>
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 text-sm">
                    <div className="bg-slate-50 rounded p-2.5">
                      <div className="text-xs text-slate-500">Precision</div>
                      <div className="font-bold">{(tm.overall.precision * 100).toFixed(2)}%</div>
                    </div>
                    <div className="bg-slate-50 rounded p-2.5">
                      <div className="text-xs text-slate-500">Recall</div>
                      <div className="font-bold">{(tm.overall.recall * 100).toFixed(2)}%</div>
                    </div>
                    <div className="bg-slate-50 rounded p-2.5">
                      <div className="text-xs text-slate-500">F1 Score</div>
                      <div className="font-bold">{(tm.overall.f1 * 100).toFixed(2)}%</div>
                    </div>
                    <div className="bg-slate-50 rounded p-2.5">
                      <div className="text-xs text-slate-500">mAP@50</div>
                      <div className="font-bold">{(tm.overall.map50 * 100).toFixed(2)}%</div>
                    </div>
                    <div className="bg-slate-50 rounded p-2.5">
                      <div className="text-xs text-slate-500">mAP@50-95</div>
                      <div className="font-bold">{(tm.overall.map50_95 * 100).toFixed(2)}%</div>
                    </div>
                  </div>
                </details>
              );
            })}
          </div>
        )}
      </div>

      {/* Limitations */}
      <div className="bg-amber-50 border border-amber-200 rounded-xl p-6 space-y-2">
        <div className="flex items-center gap-2 font-semibold text-amber-900">
          <AlertTriangle className="h-5 w-5" />
          <span>Documented Model & System Limitations</span>
        </div>
        <ul className="list-disc pl-5 text-sm text-amber-900 space-y-1">
          {(info?.limitations || []).map((lim: string, i: number) => (
            <li key={i}>{lim}</li>
          ))}
        </ul>
      </div>
    </div>
  );
}
