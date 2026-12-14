import { useEffect, useRef, useState } from 'react';
import type { PointerEvent } from 'react';
import { Link } from 'react-router-dom';
import { Inspection, Review, workflowApi } from '../api';
import { RepairGuidance } from './PhotoAssessment';

const classes = ['D00 · Longitudinal crack', 'D10 · Transverse crack', 'D20 · Alligator crack', 'D40 · Pothole'];
const conditions = ['dry', 'wet', 'water-filled', 'muddy', 'night', 'shadow', 'puddle', 'intact', 'other'];
const inputStyle = 'w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm';

export default function ReviewEditor({ item, onConfirm }: {
  item: Inspection;
  onConfirm: (saved: Review) => void;
}) {
  const [review, setReview] = useState<Review | null>(null);
  const [error, setError] = useState('');
  const [message, setMessage] = useState('');
  const [busy, setBusy] = useState(false);
  const [dirty, setDirty] = useState(false);
  const [classId, setClassId] = useState(3);
  const [draw, setDraw] = useState(false);
  const [start, setStart] = useState<number[] | null>(null);
  const [end, setEnd] = useState<number[] | null>(null);
  const [events, setEvents] = useState<Awaited<ReturnType<typeof workflowApi.events>>>([]);
  const [nearby, setNearby] = useState<Awaited<ReturnType<typeof workflowApi.nearby>>>([]);
  const coordinatePanel = useRef<HTMLDetailsElement>(null);
  const svg = useRef<SVGSVGElement>(null);
  const dragStart = useRef<number[] | null>(null);
  useEffect(() => {
    workflowApi.getReview(item.id).then(setReview).catch(e => setError(e.message));
    workflowApi.events(item.id).then(setEvents).catch(e => setError(e.message));
    workflowApi.nearby(item.id).then(setNearby).catch(e => setError(e.message));
  }, [item.id]);
  useEffect(() => {
    const warn = (e: BeforeUnloadEvent) => { if (dirty) e.preventDefault(); };
    window.addEventListener('beforeunload', warn);
    return () => window.removeEventListener('beforeunload', warn);
  }, [dirty]);
  const change = (patch: Partial<Review>) => {
    setReview(r => r ? { ...r, ...patch } : r); setDirty(true); setMessage('');
  };
  const point = (e: PointerEvent<SVGSVGElement>) => {
    const rect = svg.current!.getBoundingClientRect();
    return [Math.max(0, Math.min(item.image_width, (e.clientX - rect.left) / rect.width * item.image_width)),
      Math.max(0, Math.min(item.image_height, (e.clientY - rect.top) / rect.height * item.image_height))];
  };
  const save = async () => {
    if (!review) return;
    setBusy(true); setError(''); setMessage('');
    try {
      const saved = await workflowApi.saveReview(item.id, review);
      setReview(saved);
      setDirty(false);
      if (saved.reviewed) onConfirm(saved);
      setMessage('Review and maintenance record saved. Original model predictions are preserved.');
      setEvents(await workflowApi.events(item.id)); setNearby(await workflowApi.nearby(item.id));
    } catch (e: any) { setError(e.message); } finally { setBusy(false); }
  };
  if (!review) return <section className="bg-white border rounded-xl p-6">{error || 'Loading inspector workspace…'}</section>;
  return <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-5">
    <div><h2 className="text-xl font-semibold">Inspector review</h2>
      <p className="text-sm text-slate-600">Correct missed defects, reject false alarms, and record repairs. Review all four classes before confirming a photo, including photos with no defects.</p></div>
    {error && <p role="alert" className="p-3 rounded-lg bg-rose-50 text-rose-800">{error}</p>}
    {message && <p role="status" className="p-3 rounded-lg bg-emerald-50 text-emerald-800">{message}</p>}
    <fieldset disabled={busy} className="space-y-5 disabled:opacity-60">
      <div className="flex flex-wrap gap-3 items-center">
        <label>New defect class <select aria-label="New defect class" className={inputStyle} value={classId} onChange={e => setClassId(Number(e.target.value))}>{classes.map((c, i) => <option key={c} value={i}>{c}</option>)}</select></label>
        <button type="button" className="border rounded-lg px-4 py-2" aria-pressed={draw} onClick={() => setDraw(!draw)}>{draw ? 'Finish drawing' : 'Draw a missed defect'}</button>
        <button type="button" className="border rounded-lg px-4 py-2" onClick={() => {
          change({ annotations: [...review.annotations, { class_id: classId, bbox_xyxy: [0, 0, Math.min(100, item.image_width), Math.min(100, item.image_height)] }], reviewed: false });
          if (coordinatePanel.current) coordinatePanel.current.open = true;
        }}>Add box with coordinates</button>
      </div>
      <p className="text-sm text-slate-600">{draw ? 'Drag across a defect in the image to draw a box.' : 'Use drawing or edit pixel coordinates below. Deleting a box rejects that prediction.'}</p>
      <svg ref={svg} style={{ maxWidth: Math.round(360 * item.image_width / item.image_height), marginInline: "auto" }} viewBox={`0 0 ${item.image_width} ${item.image_height}`} role="img" aria-label="Reviewed defect annotations" className={`w-full bg-slate-100 rounded-lg ${draw ? 'touch-none cursor-crosshair' : ''}`}
        onPointerDown={e => { if (draw) { e.currentTarget.setPointerCapture(e.pointerId); dragStart.current = point(e); setStart(dragStart.current); setEnd(dragStart.current); } }}
        onPointerMove={e => { if (dragStart.current) setEnd(point(e)); }}
        onPointerCancel={() => { dragStart.current = null; setStart(null); setEnd(null); }}
        onPointerUp={e => { const origin = dragStart.current; if (!origin) return; const p = point(e); const box = [Math.min(origin[0], p[0]), Math.min(origin[1], p[1]), Math.max(origin[0], p[0]), Math.max(origin[1], p[1])].map(Math.round); if (box[2] > box[0] && box[3] > box[1]) change({ annotations: [...review.annotations, { class_id: classId, bbox_xyxy: box }], reviewed: false }); dragStart.current = null; setStart(null); setEnd(null); }}>
        <image href={item.original_image_url} width={item.image_width} height={item.image_height} />
        {review.annotations.map((a, i) => <g key={i} pointerEvents="none"><rect x={a.bbox_xyxy[0]} y={a.bbox_xyxy[1]} width={Math.max(0, a.bbox_xyxy[2] - a.bbox_xyxy[0])} height={Math.max(0, a.bbox_xyxy[3] - a.bbox_xyxy[1])} fill="none" stroke="#ff3030" strokeWidth={2} vectorEffect="non-scaling-stroke" /><text x={a.bbox_xyxy[0] + 3} y={Math.max(14, a.bbox_xyxy[1] - 4)} fill="white" stroke="black" strokeWidth={0.6} paintOrder="stroke" fontSize={Math.max(12, item.image_width / 60)}>{i + 1}: {classes[a.class_id].split(' · ')[0]}</text></g>)}
        {start && end && <rect x={Math.min(start[0], end[0])} y={Math.min(start[1], end[1])} width={Math.abs(end[0] - start[0])} height={Math.abs(end[1] - start[1])} fill="#10b98133" stroke="#059669" />}
      </svg>
      <details ref={coordinatePanel} className="section-disclosure"><summary>Edit annotation coordinates ({review.annotations.length})</summary>
      <div className="space-y-2">{review.annotations.map((a, i) => <div key={i} className="flex flex-wrap gap-2 items-end border-b pb-2">
        <label className="text-sm">Defect {i + 1}<select aria-label={`Class for defect ${i + 1}`} className={inputStyle} value={a.class_id} onChange={e => change({ annotations: review.annotations.map((v, j) => j === i ? { ...v, class_id: Number(e.target.value) } : v), reviewed: false })}>{classes.map((c, n) => <option key={c} value={n}>{c}</option>)}</select></label>
        {a.bbox_xyxy.map((v, k) => <label key={k} className="text-sm w-20">{['x1', 'y1', 'x2', 'y2'][k]}<input aria-label={`Defect ${i + 1} ${['x1', 'y1', 'x2', 'y2'][k]}`} type="number" step="any" value={v} className={inputStyle} onChange={e => change({ annotations: review.annotations.map((b, j) => j === i ? { ...b, bbox_xyxy: b.bbox_xyxy.map((x, l) => l === k ? Number(e.target.value) : x) } : b), reviewed: false })} /></label>)}
        <button className="text-rose-700 border rounded-lg p-2" onClick={() => change({ annotations: review.annotations.filter((_, j) => j !== i), reviewed: false })}>Delete defect {i + 1}</button>
      </div>)}{review.annotations.length === 0 && <p className="text-sm text-amber-800">No reviewed boxes. Confirm only after checking that the image contains none of the four target defect classes.</p>}</div>
      </details>
      <div className="grid md:grid-cols-3 gap-4">
        <label className="text-sm">Inspector name<input className={inputStyle} value={review.reviewer} onChange={e => change({ reviewer: e.target.value })} /></label>
      </div>
      <details className="section-disclosure"><summary>Site details and dataset allocation</summary>
      <div className="grid md:grid-cols-3 gap-4">
        <label className="text-sm">Scene / road segment group<input className={inputStyle} placeholder="e.g. ward3-segment12" value={review.group_id} onChange={e => change({ group_id: e.target.value })} /><span className="text-slate-500">Use the same group for repeated views of one scene.</span></label>
        <label className="text-sm">Dataset allocation<select className={inputStyle} value={review.dataset_split} onChange={e => change({ dataset_split: e.target.value as Review['dataset_split'] })}>{['exclude', 'train', 'val', 'test'].map(v => <option key={v}>{v}</option>)}</select></label>
        <label className="text-sm">Latitude<input className={inputStyle} type="number" step="any" min="-90" max="90" value={review.latitude ?? ''} onChange={e => change({ latitude: e.target.value === '' ? null : Number(e.target.value) })} /></label>
        <label className="text-sm">Longitude<input className={inputStyle} type="number" step="any" min="-180" max="180" value={review.longitude ?? ''} onChange={e => change({ longitude: e.target.value === '' ? null : Number(e.target.value) })} /></label>
        <label className="text-sm">Road importance<select className={inputStyle} value={review.road_importance} onChange={e => change({ road_importance: e.target.value })}>{['local', 'collector', 'arterial', 'highway'].map(v => <option key={v}>{v}</option>)}</select></label>
      </div>
      <div><p className="text-sm mb-2">Scene conditions</p><div className="flex flex-wrap gap-3">{conditions.map(c => <label key={c} className="text-sm flex gap-2 items-center"><input type="checkbox" checked={review.conditions.includes(c)} onChange={e => change({ conditions: e.target.checked ? [...review.conditions, c] : review.conditions.filter(v => v !== c) })} />{c}</label>)}</div></div>
      </details>
      <label className="flex items-start gap-2 text-sm font-medium"><input type="checkbox" checked={review.reviewed} onChange={e => change({ reviewed: e.target.checked })} />I checked the whole image and confirmed all visible target defects, or confirmed no target defects.</label>
      <div className="border rounded-xl p-4 space-y-3 bg-slate-50">
        <h3 className="font-semibold">Maintenance decision</h3>
        <p className="text-sm">Last saved review: {review.prioritisation.priority_label} · Score {review.prioritisation.decision_support_score}. {dirty && 'Save to recalculate.'}</p>
        <details className="text-sm"><summary>Explain score factors</summary><pre className="whitespace-pre-wrap">{JSON.stringify(review.prioritisation.factors, null, 2)}</pre><p>{review.prioritisation.disclaimer} Box area is image coverage, not physical size or depth.</p></details>
        <details className="section-disclosure"><summary>Edit priority and repair details</summary>
        <div className="grid md:grid-cols-2 gap-3">
          <label className="text-sm">Inspector priority override<select className={inputStyle} value={review.verified_priority} onChange={e => change({ verified_priority: e.target.value })}><option value="">Use rule-based recommendation</option>{['Low', 'Medium', 'High', 'Urgent review'].map(v => <option key={v}>{v}</option>)}</select></label>
          <label className="text-sm">Reason for priority override<input className={inputStyle} value={review.priority_reason} onChange={e => change({ priority_reason: e.target.value })} /></label>
          <label className="text-sm">Assigned person / team<input className={inputStyle} value={review.assignment} onChange={e => change({ assignment: e.target.value })} /></label>
          <label className="text-sm">Repair status<select className={inputStyle} value={review.repair_status} onChange={e => change({ repair_status: e.target.value })}>{['unassigned', 'assigned', 'scheduled', 'in_progress', 'repaired', 'verified'].map(v => <option key={v}>{v}</option>)}</select></label>
          <label className="text-sm">Target repair date<input type="date" className={inputStyle} value={review.due_date || ''} onChange={e => change({ due_date: e.target.value || null })} /></label>
          <label className="text-sm">After-repair evidence<input type="file" accept=".jpg,.jpeg,.png,.webp,.bmp" className={inputStyle} onChange={async e => { const f = e.target.files?.[0]; if (!f) return; setBusy(true); setError(''); try { const evidence = await workflowApi.uploadEvidence(f); change({ after_filename: evidence.filename, after_image_url: evidence.url }); } catch (err: any) { setError(err.message); } finally { setBusy(false); } }} /></label>
        </div>
        <label className="text-sm block">Repair notes<textarea className={inputStyle} value={review.repair_notes} onChange={e => change({ repair_notes: e.target.value })} /></label>
        {review.after_image_url && <img src={review.after_image_url} alt="After-repair evidence" className="max-h-64 rounded-lg" />}
        </details>
      </div>
      <button onClick={save} className="px-5 py-3 bg-slate-900 text-white rounded-xl disabled:opacity-50">{busy ? 'Saving…' : 'Save review & maintenance'}{dirty ? ' · Unsaved changes' : ''}</button>
    </fieldset>
    {!dirty && review.reviewed && <RepairGuidance options={review.repair_options} reviewed />}
    <div className="grid md:grid-cols-2 gap-4 text-sm">
      <details><summary>Nearby observations within 50 metres ({nearby.length})</summary><p className="text-slate-500">Compare the photos before assigning a common scene group. Proximity alone does not establish a repeated defect.</p>{nearby.map(n => <Link className="flex items-center gap-3 border rounded-lg p-2 mt-2" key={n.id} to={`/inspections/${n.id}`}><img src={n.original_image_url} alt={`Nearby inspection ${n.id}`} className="w-20 h-12 object-cover" />#{n.id} · {n.distance_m} m · {n.group_id || 'Ungrouped'}</Link>)}</details>
      <details><summary>Saved review history ({events.length})</summary>{events.map(e => <div key={e.revision} className="py-2 border-b">Revision {e.revision} · {e.review.reviewer || 'Draft'} · {new Date(e.created_at).toLocaleString()}<br />{e.review.annotations.length} boxes · {e.review.repair_status}</div>)}</details>
    </div>
  </section>;
}
