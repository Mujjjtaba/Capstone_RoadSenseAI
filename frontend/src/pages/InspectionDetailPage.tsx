import { useEffect, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { ArrowLeft, Download, MapPin, Save } from 'lucide-react';
import { api, Inspection } from '../api';
import ReviewEditor from '../components/ReviewEditor';
import { AttentionResult, RepairGuidance } from '../components/PhotoAssessment';

export default function InspectionDetailPage() {
  const { id } = useParams();
  const [item, setItem] = useState<Inspection | null>(null);
  const [status, setStatus] = useState('completed');
  const [notes, setNotes] = useState('');
  const [locationName, setLocationName] = useState('');
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!id) return;
    api
      .getInspection(id)
      .then((data) => {
        setItem(data);
        setStatus(data.status);
        setNotes(data.notes || '');
        setLocationName(data.location_name || '');
      })
      .catch((e) => setError(e.message));
  }, [id]);

  const handleUpdate = async () => {
    if (!item) return;
    setSaving(true);
    try {
      const updated = await api.updateInspection(item.id, {
        status,
        notes,
        location_name: locationName,
      });
      setItem(updated);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setSaving(false);
    }
  };

  if (error) {
    return (
      <div className="bg-rose-50 border border-rose-200 rounded-xl p-5 text-sm text-rose-800">
        {error}
      </div>
    );
  }

  if (!item) {
    return <div className="py-12 text-center text-sm text-slate-500">Loading report...</div>;
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <Link
            to="/history"
            className="p-2 rounded-lg border border-slate-200 bg-white hover:bg-slate-50"
          >
            <ArrowLeft className="h-4 w-4" />
          </Link>
          <div>
            <h1 className="text-2xl font-bold text-slate-900">Inspection Report #{item.id}</h1>
            <p className="text-xs text-slate-500">
              {new Date(item.created_at).toLocaleString()} • Model: {item.model_version} •{' '}
              {item.inference_time_ms} ms
            </p>
          </div>
        </div>

        <a
          href={item.annotated_image_url}
          download={`inspection_${item.id}_annotated.jpg`}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-xl border border-slate-300 bg-white text-sm font-medium hover:bg-slate-50"
        >
          <Download className="h-4 w-4" />
          Download Annotated Image
        </a>
      </div>

      {item.photo_assessment && <AttentionResult assessment={item.photo_assessment} saved />}
      <details className="section-disclosure">
        <summary>Original and annotated images</summary>
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-slate-200 rounded-xl p-4 space-y-2">
          <h2 className="text-sm font-semibold text-slate-700">Original Image</h2>
          <img
            src={item.original_image_url}
            alt="Original"
            className="w-full max-h-[440px] object-contain rounded-lg bg-slate-100"
          />
        </div>
        <div className="bg-white border border-slate-200 rounded-xl p-4 space-y-2">
          <h2 className="text-sm font-semibold text-slate-700">Annotated Image</h2>
          <img
            src={item.annotated_image_url}
            alt="Annotated"
            className="w-full max-h-[440px] object-contain rounded-lg bg-slate-100"
          />
        </div>
      </div>

      </details>
      {item.photo_assessment && item.priority_review_revision === null && <RepairGuidance options={item.photo_assessment.repairs} />}
      <ReviewEditor key={item.id} item={item} onConfirm={saved => {
        setItem(current => current?.id === item.id ? {
          ...current,
          priority_label: saved.prioritisation.priority_label,
          priority_score: saved.prioritisation.decision_support_score,
          priority_review_revision: saved.revision,
        } : current);
      }} />
      {/* Metadata + Detection Table */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 bg-white border border-slate-200 rounded-xl p-6">
          <h2 className="font-semibold text-slate-900 mb-3">
            RDD defect boxes ({item.total_detections})
          </h2>
          {item.detections.length === 0 ? (
            <p className="text-sm text-slate-500">No RDD defect boxes recorded.</p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-sm text-left">
                <thead className="text-xs text-slate-500 uppercase border-b border-slate-200">
                  <tr>
                    <th className="py-2 pr-3">Class</th>
                    <th className="py-2 pr-3">Confidence</th>
                    <th className="py-2 pr-3">Area Share</th>
                    <th className="py-2">Bounding Box (xyxy)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {item.detections.map((d, idx) => (
                    <tr key={idx}>
                      <td className="py-2.5 pr-3 font-medium">
                        {d.class_name}{' '}
                        <span className="text-xs text-slate-500 font-normal">
                          ({d.description})
                        </span>
                      </td>
                      <td className="py-2.5 pr-3">{(d.confidence * 100).toFixed(1)}%</td>
                      <td className="py-2.5 pr-3">{(d.area_ratio * 100).toFixed(2)}%</td>
                      <td className="py-2.5 font-mono text-xs text-slate-600">
                        [{d.bbox_xyxy.map((v) => v.toFixed(1)).join(', ')}]
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
          <h2 className="font-semibold text-slate-900">Inspection Review & Location</h2>
          <div className="text-sm space-y-1 text-slate-600">
            <div>
              Maintenance priority{' '}
              <span className="font-semibold text-slate-900">
                {['None Detected', 'Pending field review'].includes(item.priority_label) && item.priority_review_revision === null
                  ? 'Pending visual inspection' : `${item.priority_label} (score ${item.priority_score})`}
              </span>
            </div>
            {item.priority_review_revision !== null && (
              <p>Confirmed in revision {item.priority_review_revision}. Original model priority: {item.model_priority_label}{item.model_priority_label === 'Pending field review' ? '' : ` (score ${item.model_priority_score})`}.</p>
            )}
            <div className="flex items-center gap-1">
              <MapPin className="h-3.5 w-3.5" />
              <span>Source: {item.location_source}</span>
            </div>
            {item.latitude !== null && item.longitude !== null && (
              <div className="text-xs font-mono">
                {item.latitude}, {item.longitude}
              </div>
            )}
          </div>

          <div className="space-y-3 pt-2 border-t border-slate-100">
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Location</label>
              <input
                type="text"
                value={locationName}
                onChange={(e) => setLocationName(e.target.value)}
                className="w-full text-sm border border-slate-300 rounded-lg px-3 py-1.5"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Review Status</label>
              <select
                value={status}
                onChange={(e) => setStatus(e.target.value)}
                className="w-full text-sm border border-slate-300 rounded-lg px-3 py-1.5 bg-white"
              >
                <option value="completed">Completed</option>
                <option value="reviewed">Reviewed</option>
                <option value="archived">Archived</option>
              </select>
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Notes</label>
              <textarea
                rows={3}
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                className="w-full text-sm border border-slate-300 rounded-lg px-3 py-1.5"
              />
            </div>
            <button
              type="button"
              disabled={saving}
              onClick={handleUpdate}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2 rounded-lg bg-slate-900 text-white text-sm font-medium hover:bg-slate-800"
            >
              <Save className="h-4 w-4" />
              {saving ? 'Updating...' : 'Update Record'}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
