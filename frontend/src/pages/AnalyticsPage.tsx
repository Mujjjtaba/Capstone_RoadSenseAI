import { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../api';

export default function AnalyticsPage() {
  const [view, setView] = useState<'inspections' | 'research'>('inspections');
  const [dist, setDist] = useState<any[]>([]);
  const [trends, setTrends] = useState<any[]>([]);
  const [experiments, setExperiments] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(false);

  useEffect(() => {
    Promise.all([
      api.getDamageDistribution(),
      api.getAnalyticsTrends(),
      api.getExperiments(),
    ])
      .then(([d, t, e]) => {
        setDist(d.distribution || []);
        setTrends(t.trends || []);
        setExperiments(e);
      })
      .catch(() => setError(true))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return <div className="py-12 text-center text-sm text-slate-500">Loading analytics...</div>;
  }

  const datasetStats = experiments?.dataset_split_stats?.roadsense_yolo_grouped?.splits;
  const datasetClassData = datasetStats
    ? ['D00', 'D10', 'D20', 'D40'].map((code) => ({
        code,
        Train: datasetStats.train.classes[code] || 0,
        Val: datasetStats.val.classes[code] || 0,
        Test: datasetStats.test.classes[code] || 0,
      }))
    : [];

  const runs = experiments?.runs || {};
  const comparisonData = Object.entries(runs)
    .filter(([, v]: any) => v.test_metrics?.overall)
    .map(([key, v]: any) => ({
      experiment: key,
      Precision: Number((v.test_metrics.overall.precision * 100).toFixed(2)),
      Recall: Number((v.test_metrics.overall.recall * 100).toFixed(2)),
      mAP50: Number((v.test_metrics.overall.map50 * 100).toFixed(2)),
      'mAP50-95': Number((v.test_metrics.overall.map50_95 * 100).toFixed(2)),
    }));

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Analytics</h1>
      </div>

      <div className="view-switch" role="group" aria-label="Analytics view">
        <button aria-pressed={view === 'inspections'} onClick={() => setView('inspections')}>Saved inspections</button>
        <button aria-pressed={view === 'research'} onClick={() => setView('research')}>Research dataset</button>
      </div>
      {error && <div className="data-notice" role="alert"><span>Analytics are unavailable. Connect the backend to view inspection trends and research metrics.</span><a href="/settings">Connection settings</a></div>}
      {view === 'inspections' && <section>
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="bg-white border border-slate-200 rounded-xl p-6">
            <h2 className="font-semibold text-slate-900 mb-3">
              User Inspection Damage Distribution
            </h2>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={dist}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="code" />
                  <YAxis allowDecimals={false} />
                  <Tooltip />
                  <Bar dataKey="count" fill="#438b61" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-xl p-6">
            <h2 className="font-semibold text-slate-900 mb-3">
              Inspections & Defects Over Time
            </h2>
            {trends.length === 0 ? (
              <div className="h-64 flex items-center justify-center text-sm text-slate-500 border border-dashed border-slate-200 rounded-lg">
                No time-series inspection data recorded yet.
              </div>
            ) : (
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={trends}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="date" />
                    <YAxis allowDecimals={false} />
                    <Tooltip />
                    <Legend />
                    <Line type="monotone" dataKey="inspections" stroke="#0f172a" strokeWidth={2} />
                    <Line type="monotone" dataKey="defects" stroke="#d97706" strokeWidth={2} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>
        </div>
      </section>}

      {/* Section 2: Research Dataset & Experiments */}
      {view === 'research' && <section>
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="bg-white border border-slate-200 rounded-xl p-6">
            <h2 className="font-semibold text-slate-900 mb-3">
              Grouped Dataset Object Counts by Split (45,585 Objects)
            </h2>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={datasetClassData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="code" />
                  <YAxis />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="Train" fill="#0f172a" />
                  <Bar dataKey="Val" fill="#475569" />
                  <Bar dataKey="Test" fill="#94a3b8" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-xl p-6">
            <h2 className="font-semibold text-slate-900 mb-3">
              Evaluated Experiment Comparison (%)
            </h2>
            {comparisonData.length === 0 ? (
              <div className="h-64 flex items-center justify-center text-sm text-slate-500 border border-dashed border-slate-200 rounded-lg">
                Experiment test evaluations will appear here as runs complete.
              </div>
            ) : (
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={comparisonData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="experiment" />
                    <YAxis domain={[0, 100]} />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="Precision" fill="#0f172a" />
                    <Bar dataKey="Recall" fill="#334155" />
                    <Bar dataKey="mAP50" fill="#d97706" />
                    <Bar dataKey="mAP50-95" fill="#64748b" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>
        </div>
      </section>}
    </div>
  );
}
