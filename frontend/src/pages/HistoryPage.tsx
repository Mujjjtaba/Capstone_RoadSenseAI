import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Trash2 } from 'lucide-react';
import { api, Inspection } from '../api';

export default function HistoryPage() {
  const [items, setItems] = useState<Inspection[]>([]);
  const [priorityFilter, setPriorityFilter] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = () => {
    setLoading(true);
    setError(null);
    api
      .listInspections(priorityFilter ? { priority: priorityFilter } : undefined)
      .then(setItems)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load();
  }, [priorityFilter]);

  const handleDelete = async (id: number) => {
    if (!confirm(`Delete inspection #${id}?`)) return;
    try {
      await api.deleteInspection(id);
      setItems((prev) => prev.filter((x) => x.id !== id));
    } catch (e: any) {
      alert(e.message);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Inspection History</h1>
        </div>

        <div className="flex items-center gap-2">
          <label htmlFor="priority-filter" className="text-sm text-slate-600">Priority</label>
          <select
            id="priority-filter"
            value={priorityFilter}
            onChange={(e) => setPriorityFilter(e.target.value)}
            className="text-sm border border-slate-300 rounded-lg px-3 py-1.5 bg-white"
          >
            <option value="">All</option>
            <option value="Urgent review">Urgent review</option>
            <option value="High">High</option>
            <option value="Medium">Medium</option>
            <option value="Low">Low</option>
            <option value="None Detected">None Detected</option>
            <option value="Pending field review">Pending field review</option>
          </select>
        </div>
      </div>

      {error && (
        <div className="bg-rose-50 border border-rose-200 rounded-xl p-4 text-sm text-rose-800">
          {error}
        </div>
      )}

      {loading ? (
        <div className="py-12 text-center text-sm text-slate-500">Loading history...</div>
      ) : items.length === 0 ? (
        <div className="bg-white border border-slate-200 rounded-xl p-10 text-center space-y-2">
          <p className="text-sm text-slate-600">No saved inspection records found.</p>
          <Link to="/inspect" className="text-sm font-medium text-slate-900 underline">
            Inspect a road image to create one
          </Link>
        </div>
      ) : (
        <div className="bg-white border border-slate-200 rounded-xl overflow-hidden shadow-sm">
          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="bg-slate-50 text-xs text-slate-500 uppercase border-b border-slate-200">
                <tr>
                  <th className="py-3 px-4">ID</th>
                  <th className="py-3 px-4">Preview</th>
                  <th className="py-3 px-4">Date & Time</th>
                  <th className="py-3 px-4">Location</th>
                  <th className="py-3 px-4">Photo assessment</th>
                  <th className="py-3 px-4">Priority</th>
                  <th className="py-3 px-4">Status</th>
                  <th className="py-3 px-4 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {items.map((item) => (
                  <tr key={item.id} className="hover:bg-slate-50">
                    <td className="py-3 px-4 font-semibold">#{item.id}</td>
                    <td className="py-3 px-4">
                      <img
                        src={item.annotated_image_url}
                        alt={`Inspection ${item.id}`}
                        className="h-12 w-20 object-cover rounded border border-slate-200"
                      />
                    </td>
                    <td className="py-3 px-4 text-slate-600">
                      {new Date(item.created_at).toLocaleString()}
                    </td>
                    <td className="py-3 px-4 text-slate-600">
                      <div>{item.location_name || 'Unknown'}</div>
                      <div className="text-xs text-slate-400">{item.location_source}</div>
                    </td>
                    <td className="py-3 px-4 font-medium">{item.photo_assessment?.title ?? `${item.total_detections} RDD defect boxes`}</td>
                    <td className="py-3 px-4">
                      <span className="px-2.5 py-0.5 rounded-full text-xs font-medium bg-slate-100 text-slate-800">
                        {item.priority_label}
                      </span>
                      <div className="text-xs text-slate-500">{item.priority_review_revision ? 'Inspector confirmed' : 'Model recommendation'}</div>
                    </td>
                    <td className="py-3 px-4 capitalize text-slate-600">{item.status}</td>
                    <td className="py-3 px-4 text-right space-x-3">
                      <Link
                        to={`/inspections/${item.id}`}
                        className="text-slate-900 font-medium hover:underline"
                      >
                        Report
                      </Link>
                      <button
                        type="button"
                        onClick={() => handleDelete(item.id)}
                        className="text-rose-600 hover:text-rose-800 inline-flex items-center"
                        title="Delete"
                      >
                        <Trash2 className="h-4 w-4" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
