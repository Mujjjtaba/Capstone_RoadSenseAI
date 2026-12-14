import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight, ChevronRight, ClipboardList, Plus } from 'lucide-react';
import { api, Inspection } from '../api';

interface DashboardSummary {
  total_inspections: number;
  total_detected_defects: number;
  average_inference_ms: number;
  geotagged_inspections: number;
  priority_breakdown: Record<string, number>;
  recent_inspections: Inspection[];
}

const priorities = ['Urgent review', 'High', 'Medium', 'Low', 'Pending field review', 'None Detected'];
const dateFormat = new Intl.DateTimeFormat(undefined, { month: 'short', day: 'numeric', year: 'numeric' });

export default function DashboardPage() {
  const [summary, setSummary] = useState<DashboardSummary | null>(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    let active = true;
    api.getAnalyticsSummary()
      .then(data => { if (active) setSummary(data); })
      .catch(() => { if (active) setError(true); });
    return () => { active = false; };
  }, []);

  const metrics = [
    { label: 'Inspections', value: summary?.total_inspections },
    { label: 'RDD defect boxes', value: summary?.total_detected_defects },
    { label: 'Geotagged', value: summary?.geotagged_inspections },
    { label: 'Avg. inference', value: summary ? Math.round(summary.average_inference_ms) : undefined, unit: 'ms' },
  ];
  return (
    <div className="dashboard">
      <div className="page-title-row">
        <h1>Inspection dashboard</h1>
        <Link className="primary-action" to="/inspect"><Plus size={17} />New inspection</Link>
      </div>
      {error && <div className="data-notice" role="alert"><span>Inspection data is unavailable.</span><Link to="/settings">Check connection</Link></div>}
      {!summary && !error ? <p className="loading-state" role="status">Loading inspections…</p> : (
        <>
          <dl className="metric-strip">
            {metrics.map(({ label, value, unit }) => (
              <div key={label}><dt>{label}</dt><dd>{value?.toLocaleString() ?? '—'}{unit && value != null && <small>{unit}</small>}</dd></div>
            ))}
          </dl>
          {summary && <div className="dashboard-columns">
            <section className="work-panel">
              <header><h2>Recent inspections</h2><Link to="/history">View history <ArrowRight size={14} /></Link></header>
              {summary.recent_inspections.length === 0 ? (
                <div className="empty-inspections"><ClipboardList size={26} strokeWidth={1.5} />
                  <h3>No saved inspections</h3><p>Upload a road photo and save the result to see it here.</p>
                </div>
              ) : <ul className="inspection-list">
                {summary.recent_inspections.map(item => (
                  <li key={item.id}><Link to={`/inspections/${item.id}`}>
                    <img src={item.original_image_url} alt="" width="50" height="42" />
                    <div className="record-title"><strong>{item.location_name || `Inspection #${item.id}`}</strong>
                      <small>{dateFormat.format(new Date(item.created_at))} · {item.photo_assessment?.title ?? `${item.total_detections} RDD defect boxes`}</small>
                    </div>
                    <div className="record-priority"><span>{item.priority_label}</span><small>{item.priority_review_revision ? 'Inspector confirmed' : 'Model recommendation'}</small></div>
                    <ChevronRight size={16} aria-hidden="true" />
                  </Link></li>
                ))}
              </ul>}
            </section>
            <section className="work-panel">
              <header><h2>Maintenance priority</h2></header>
              <ul className="priority-list">{priorities.map(label => (
                <li key={label}><span>{label}</span><strong>{summary.priority_breakdown[label] ?? 0}</strong></li>
              ))}</ul>
              <Link className="panel-link" to="/maintenance">Review maintenance <ArrowRight size={14} /></Link>
            </section>
          </div>}
          {summary && <Link className="analysis-link" to="/analytics">Damage distribution and trends <ArrowRight size={14} /></Link>}
        </>
      )}
    </div>
  );
}
