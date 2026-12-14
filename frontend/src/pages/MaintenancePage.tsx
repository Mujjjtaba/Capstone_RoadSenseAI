import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { ChevronRight, Download } from 'lucide-react';
import { MaintenanceItem, workflowApi } from '../api';

const statuses = ['unassigned', 'assigned', 'scheduled', 'in_progress', 'repaired', 'verified'];
const statusName = (status: string) => status.replace(/_/g, ' ');

export default function MaintenancePage() {
  const [items, setItems] = useState<MaintenanceItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [filter, setFilter] = useState('');
  const [query, setQuery] = useState('');
  const [grouped, setGrouped] = useState(false);
  const [exporting, setExporting] = useState(false);

  useEffect(() => {
    workflowApi.maintenance().then(result => setItems(result.items))
      .catch(e => setError(e.message)).finally(() => setLoading(false));
  }, []);

  async function exportReviewed() {
    setExporting(true);
    try {
      await workflowApi.exportDataset();
      setError('');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Export failed.');
    } finally {
      setExporting(false);
    }
  }

  const groups = new Map<string, MaintenanceItem[]>();
  const term = query.toLowerCase().trim();
  for (const item of items) {
    const review = item.review;
    const matchesStatus = filter === 'needs_review' ? !review.reviewed : !filter || review.repair_status === filter;
    const searchable = [item.inspection_id, item.location_name, review.group_id, review.assignment].join(' ').toLowerCase();
    if (!matchesStatus || !searchable.includes(term)) continue;
    const key = grouped ? review.group_id : '';
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key)!.push(item);
  }

  const counts = [
    ['Awaiting review', items.filter(i => !i.review.reviewed).length],
    ['Open repairs', items.filter(i => ['assigned', 'scheduled', 'in_progress'].includes(i.review.repair_status)).length],
    ['Verified repairs', items.filter(i => i.review.repair_status === 'verified').length],
    ['Dataset images', items.filter(i => i.review.reviewed && i.review.dataset_split !== 'exclude').length],
  ] as const;

  return (
    <div className="space-y-5">
      <div className="page-title-row">
        <h1>Maintenance</h1>
        <button disabled={exporting} className="secondary-action" onClick={exportReviewed}>
          <Download size={15} />{exporting ? 'Exporting…' : 'Export YOLO dataset'}
        </button>
      </div>
      {error && <p role="alert" className="data-notice">{error}</p>}
      {loading ? <p role="status">Loading maintenance records…</p> : <>
        <dl className="metric-strip">
          {counts.map(([label, count]) => <div key={label}><dt>{label}</dt><dd>{error && !items.length ? '—' : count}</dd></div>)}
        </dl>
        <div className="queue-filters">
          <input aria-label="Search maintenance records" placeholder="Road, group, team or ID" value={query} onChange={e => setQuery(e.target.value)} />
          <select aria-label="Filter repair status" value={filter} onChange={e => setFilter(e.target.value)}>
            <option value="">All statuses</option><option value="needs_review">Needs review</option>
            {statuses.map(s => <option key={s} value={s}>{statusName(s)}</option>)}
          </select>
          <label><input type="checkbox" checked={grouped} onChange={e => setGrouped(e.target.checked)} /> Group by scene</label>
        </div>
        <section className="work-panel" aria-label="Repair queue">
          {groups.size === 0 ? (
            <div className="empty-inspections"><h2>{items.length ? 'No matching records' : 'No records to show'}</h2>
              {!items.length && !error && <Link className="panel-link" to="/inspect">Start an inspection</Link>}
            </div>
          ) : Array.from(groups, ([key, records]) => (
            <div key={key}>
              {grouped && <h2 className="queue-group">{key || 'Ungrouped'} · {records.length}</h2>}
              <ul className="inspection-list">{records.map(item => (
                <li key={item.inspection_id}><Link to={`/inspections/${item.inspection_id}`}>
                  <img src={item.original_image_url} alt="" width="50" height="42" />
                  <div className="record-title">
                    <strong>#{item.inspection_id} · {item.location_name || 'Location unspecified'}</strong>
                    <small>{item.review.reviewed ? `${item.review.annotations.length} reviewed defects` : `${item.model_detections} model detections · Review required`}</small>
                    {item.review.assignment && <small>{item.review.assignment}{item.review.due_date && ` · Due ${item.review.due_date}`}</small>}
                    {!item.review.assignment && item.review.due_date && <small>Due {item.review.due_date}</small>}
                  </div>
                  <div className="record-priority"><span>{item.confirmed_priority_label ?? 'Awaiting review'}</span><small>{statusName(item.review.repair_status)}</small></div>
                  <ChevronRight size={16} aria-hidden="true" />
                </Link></li>
              ))}</ul>
            </div>
          ))}
        </section>
      </>}
    </div>
  );
}
