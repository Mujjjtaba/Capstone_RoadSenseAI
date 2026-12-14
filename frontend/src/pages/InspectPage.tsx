import { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  AlertCircle,
  Camera,
  Download,
  Film,
  Loader2,
  MapPin,
  Save,
  Upload,
} from 'lucide-react';
import { api, DetectResponse, VideoDetectResponse } from '../api';
import { loadSettings } from '../settings';
import { AttentionResult, RepairGuidance } from '../components/PhotoAssessment';

const emptyCoordinates = { latitude: '', longitude: '', edited: false };

export default function InspectPage() {
  const navigate = useNavigate();
  const initialSettings = loadSettings();

  const [mode, setMode] = useState<'image' | 'video'>('image');
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);

  const [confThreshold, setConfThreshold] = useState(initialSettings.defaultConfThreshold);
  const [iouThreshold, setIouThreshold] = useState(initialSettings.defaultIouThreshold);
  const [roadImportance, setRoadImportance] = useState(initialSettings.defaultRoadImportance);

  // Video options
  const [sampleInterval, setSampleInterval] = useState(1.0);
  const [maxFrames, setMaxFrames] = useState(15);

  // Location & notes for saving
  const [locationName, setLocationName] = useState('');
  const [coordinates, setCoordinates] = useState(emptyCoordinates);
  const { latitude, longitude } = coordinates;
  const [notes, setNotes] = useState('');

  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<DetectResponse | null>(null);
  const [videoResult, setVideoResult] = useState<VideoDetectResponse | null>(null);
  const [dragActive, setDragActive] = useState(false);

  useEffect(() => {
    if (!file || mode !== 'image') { setPreviewUrl(null); return; }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file, mode]);

  const resetPhoto = (nextFile: File | null) => {
    setFile(nextFile);
    setLocationName('');
    setCoordinates(emptyCoordinates);
    setNotes('');
    setResult(null);
    setVideoResult(null);
    setError(null);
  };

  const selectFile = (selected?: File) => {
    if (!selected || loading || saving) return;
    const valid = mode === 'image' ? /\.(jpe?g|png|webp|bmp)$/i : /\.(mp4|avi|mov|mkv)$/i;
    if (!valid.test(selected.name)) { setError(`Choose a supported ${mode} file.`); return; }
    if (selected.size > (mode === 'image' ? 20 : 100) * 1024 * 1024) { setError(`The file exceeds the ${mode === 'image' ? 20 : 100} MB limit.`); return; }
    resetPhoto(selected);
  };

  const handleDetect = async (confidence = confThreshold) => {
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      if (mode === 'image') {
        const res = await api.detectImage(file, confidence, iouThreshold, roadImportance);
        setResult(res);
        const gps = res.detected_exif_gps;
        setCoordinates(current => {
          if (current.edited) return current;
          if (!gps) return emptyCoordinates;
          return { latitude: String(gps.latitude), longitude: String(gps.longitude), edited: false };
        });
      } else {
        const vRes = await api.detectVideo(file, confidence, sampleInterval, maxFrames);
        setVideoResult(vRes);
      }
    } catch (err: any) {
      setError(err.message || 'Inference failed.');
    } finally {
      setLoading(false);
    }
  };

  const handleSaveInspection = async () => {
    if (!result) return;
    setSaving(true);
    setError(null);
    try {
      const hasCoords = latitude.trim() !== '';
      if (hasCoords !== (longitude.trim() !== '')) {
        throw new Error('Enter both latitude and longitude, or clear both fields.');
      }
      const lat = Number(latitude);
      const lon = Number(longitude);
      if (hasCoords && (!Number.isFinite(lat) || Math.abs(lat) > 90 ||
                        !Number.isFinite(lon) || Math.abs(lon) > 180)) {
        throw new Error('Use a latitude between −90 and 90 and a longitude between −180 and 180.');
      }
      let locSource = 'unknown';
      if (hasCoords || locationName.trim()) locSource = 'user_provided';
      if (hasCoords && result.detected_exif_gps && !coordinates.edited) locSource = 'gps_exif';

      const saved = await api.saveInspection({
        original_filename: result.original_filename,
        annotated_filename: result.annotated_filename,
        model_version: result.model_version,
        conf_threshold: result.conf_threshold,
        inference_time_ms: result.inference_time_ms,
        image_width: result.image_width,
        image_height: result.image_height,
        location_source: locSource,
        location_name: locationName.trim() || null,
        latitude: hasCoords ? lat : null,
        longitude: hasCoords ? lon : null,
        road_importance: roadImportance,
        priority_label: result.prioritisation.priority_label,
        priority_score: result.prioritisation.decision_support_score,
        status: 'completed',
        notes: notes.trim() || null,
        detections: result.detections,
        review_candidates: result.review_candidates,
      });
      navigate(`/inspections/${saved.id}`);
    } catch (err: any) {
      setError(err.message || 'Failed to save inspection.');
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Inspect a road</h1>
          <p className="text-sm text-slate-600">
            Choose a photo or video to check for road damage.
          </p>
        </div>

        <div className="inline-flex self-start rounded-xl border border-slate-200 bg-white p-1">
          <button
            type="button"
            disabled={loading || saving}
            aria-pressed={mode === 'image'}
            onClick={() => {
              if (mode === 'image') return;
              setMode('image');
              resetPhoto(null);
            }}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-sm font-medium ${
              mode === 'image' ? 'bg-slate-900 text-white' : 'text-slate-600'
            }`}
          >
            <Camera className="h-4 w-4" />
            Image
          </button>
          <button
            type="button"
            disabled={loading || saving}
            aria-pressed={mode === 'video'}
            onClick={() => {
              if (mode === 'video') return;
              setMode('video');
              resetPhoto(null);
            }}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-sm font-medium ${
              mode === 'video' ? 'bg-slate-900 text-white' : 'text-slate-600'
            }`}
          >
            <Film className="h-4 w-4" />
            Video (Sampled)
          </button>
        </div>
      </div>


      <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm space-y-5">
        <div className="upload-form">
          <label className={`upload-zone ${dragActive ? 'drag-active' : ''} border-2 border-dashed border-slate-300 rounded-xl p-6 flex flex-col items-center justify-center text-center cursor-pointer`} onDragOver={e => { e.preventDefault(); setDragActive(true); }} onDragLeave={() => setDragActive(false)} onDrop={e => { e.preventDefault(); setDragActive(false); selectFile(e.dataTransfer.files[0]); }}>
            <Upload className="h-7 w-7 text-slate-400 mb-2" />
            <span className="text-sm font-medium text-slate-800">
              {file
                ? file.name
                : mode === 'image'
                ? 'Drop your road image here, or click to browse'
                : 'Drop your inspection video here, or click to browse'}
            </span>
            <span className="text-xs text-slate-500 mt-1">
              {mode === 'image' ? 'JPEG, PNG, WebP, BMP · Up to 20 MB' : 'MP4, AVI, MOV, MKV · Up to 100 MB'}
            </span>
            <input
              type="file"
              accept={mode === 'image' ? '.jpg,.jpeg,.png,.webp,.bmp' : '.mp4,.avi,.mov,.mkv'}
              onChange={e => { selectFile(e.target.files?.[0]); e.currentTarget.value = ''; }}
              disabled={loading || saving}
              aria-label={mode === 'image' ? 'Upload road image' : 'Upload inspection video'}
            />
          </label>

          <details className="options-disclosure">
            <summary>Detection settings</summary>
            <div className="option-fields text-sm">
            <div>
              <div className="flex justify-between font-medium text-xs text-slate-700 mb-1">
                <span>Confidence Threshold</span>
                <span>{confThreshold.toFixed(2)}</span>
              </div>
              <input
                type="range"
                aria-label="Confidence threshold"
                min={0.05}
                max={0.95}
                step={0.05}
                value={confThreshold}
                onChange={(e) => setConfThreshold(parseFloat(e.target.value))}
                className="w-full"
              />
            </div>

            {mode === 'image' ? (
              <>
                <div>
                  <div className="flex justify-between font-medium text-xs text-slate-700 mb-1">
                    <span>IoU Threshold</span>
                    <span>{iouThreshold.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    aria-label="IoU threshold"
                    min={0.1}
                    max={0.9}
                    step={0.05}
                    value={iouThreshold}
                    onChange={(e) => setIouThreshold(parseFloat(e.target.value))}
                    className="w-full"
                  />
                </div>
                <div>
                  <label className="block font-medium text-xs text-slate-700 mb-1">
                    Road Importance (for Prioritisation)
                  </label>
                  <select
                    aria-label="Road importance"
                    value={roadImportance}
                    onChange={(e) => setRoadImportance(e.target.value)}
                    className="w-full border border-slate-300 rounded-lg px-2.5 py-1.5 text-sm bg-white"
                  >
                    <option value="local">Local Road</option>
                    <option value="collector">Collector Road</option>
                    <option value="arterial">Arterial Road</option>
                    <option value="highway">Highway</option>
                  </select>
                </div>
              </>
            ) : (
              <>
                <div>
                  <label className="block font-medium text-xs text-slate-700 mb-1">
                    Sample Interval (seconds)
                  </label>
                  <input
                    type="number"
                    aria-label="Video sample interval in seconds"
                    min={0.5}
                    max={10}
                    step={0.5}
                    value={sampleInterval}
                    onChange={(e) => setSampleInterval(parseFloat(e.target.value) || 1.0)}
                    className="w-full border border-slate-300 rounded-lg px-2.5 py-1.5 text-sm"
                  />
                </div>
                <div>
                  <label className="block font-medium text-xs text-slate-700 mb-1">
                    Max Sampled Frames
                  </label>
                  <input
                    type="number"
                    aria-label="Maximum sampled frames"
                    min={1}
                    max={40}
                    value={maxFrames}
                    onChange={(e) => setMaxFrames(parseInt(e.target.value, 10) || 15)}
                    className="w-full border border-slate-300 rounded-lg px-2.5 py-1.5 text-sm"
                  />
                </div>
              </>
            )}

            </div>
          </details>
          <div className="run-actions">
            <button
              type="button"
              disabled={!file || loading || saving}
              onClick={() => handleDetect()}
              className="primary-action disabled:opacity-40"
            >
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Running Detection...
                </>
              ) : (
                'Run Damage Detection'
              )}
            </button>
          </div>
        </div>
      </div>

      {loading && <div className="inspection-status" role="status"><Loader2 className="animate-spin" size={18} /> Analysing {mode}…</div>}
      {error && (
        <div role="alert" className="bg-rose-50 border border-rose-200 rounded-xl p-4 flex items-center gap-2 text-sm text-rose-800">
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Original Preview before detection */}
      {mode === 'image' && previewUrl && !result && (
        <div className={`preview-frame ${loading ? 'scanning' : ''} bg-white border border-slate-200 rounded-xl p-5`}>
          <h2 className="text-sm font-semibold text-slate-800 mb-3">Original Image Preview</h2>
          <img
            src={previewUrl}
            alt="Original preview"
            className="max-h-[480px] mx-auto rounded-lg border border-slate-200"
          />
        </div>
      )}

      {/* Image Detection Results */}
      {result && (
        <div className="space-y-6">
          <AttentionResult assessment={result.photo_assessment} />
          {/* Annotated Image */}
          <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-lg font-semibold text-slate-900">
                  Detection results
                </h2>
                <p className="text-xs text-slate-500">
                  Box model: {result.model_version} • Device: {result.device} • Photo analysis:{' '}
                  {result.inference_time_ms} ms • Resolution: {result.image_width}×
                  {result.image_height}
                </p>
              </div>
              <a
                href={result.review_preview_url || result.annotated_image_url}
                download={`roadsense_${result.annotated_filename}`}
                className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg border border-slate-300 text-sm font-medium text-slate-700 hover:bg-slate-50"
              >
                <Download className="h-4 w-4" />
                Download image
              </a>
            </div>

            <div className="bg-slate-900/5 rounded-xl p-2 flex justify-center">
              <img
                src={result.review_preview_url || result.annotated_image_url}
                alt={result.review_preview_url ? 'Possible damage regions for visual review' : 'Annotated road damage'}
                className="max-h-[580px] rounded-lg object-contain"
              />
            </div>

            <div className="result-counts">
              {!!result.review_candidates?.length && <strong>Review preview: {result.review_candidates.length} possible damage region(s) below the selected threshold</strong>}
              <strong>{result.total_detections} RDD defect boxes</strong>
              {!!result.photo_assessment.surface_findings?.length && <strong>{result.photo_assessment.surface_findings.length} surface detector findings</strong>}
              {Object.entries(result.class_counts).map(([code, count]) => (
                <span key={code}>{code} · {count}</span>
              ))}
            </div>
          </div>

          <RepairGuidance options={result.photo_assessment.repairs} />
          {/* Detections Table + Prioritisation + Save */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <div className="lg:col-span-2 bg-white border border-slate-200 rounded-xl p-6">
              <h3 className="font-semibold text-slate-900 mb-3">Localized findings</h3>
              {!!result.photo_assessment.surface_findings?.length && <ul className="mb-3 text-sm space-y-1">
                {result.photo_assessment.surface_findings.map((d,i) => <li key={i}>{d.kind.replace(/_/g,' ')} · model score {d.confidence.toFixed(2)}</li>)}
              </ul>}
              {result.detections.length === 0 ? (
                <p className="text-sm text-slate-500 py-4">
                  The four-class RDD detector returned no boxes at {result.conf_threshold.toFixed(2)}.
                </p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-sm text-left">
                    <thead className="text-xs text-slate-500 uppercase border-b border-slate-200">
                      <tr>
                        <th className="py-2 pr-3">#</th>
                        <th className="py-2 pr-3">Class</th>
                        <th className="py-2 pr-3">Confidence</th>
                        <th className="py-2 pr-3">Area Share</th>
                        <th className="py-2">BBox [x1, y1, x2, y2]</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {result.detections.map((d, i) => (
                        <tr key={i}>
                          <td className="py-2 pr-3 text-slate-500">{i + 1}</td>
                          <td className="py-2 pr-3 font-medium">
                            {d.class_name}{' '}
                            <span className="text-xs text-slate-500 font-normal">
                              ({d.description})
                            </span>
                          </td>
                          <td className="py-2 pr-3">
                            {(d.confidence * 100).toFixed(1)}%
                          </td>
                          <td className="py-2 pr-3">{(d.area_ratio * 100).toFixed(2)}%</td>
                          <td className="py-2 text-xs font-mono text-slate-600">
                            [{d.bbox_xyxy.join(', ')}]
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>

            {/* Prioritisation & Save Form */}
            <div className="space-y-4">
              <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-2">
                <p className="text-sm font-medium text-amber-900">Visual review required</p>
                <p className="text-sm text-slate-600">Save this report to draw missed defects, reject false alarms, and assign repairs.</p>
                {Math.min(result.image_width, result.image_height) < 480 && <p className="text-sm text-amber-800">Low-resolution image. Upload the original photo if available; enlarging it cannot restore missing detail.</p>}
                {result.conf_threshold < 0.25 && <p className="text-sm text-amber-800">Exploratory low-confidence predictions may include puddles or shadows. Confirm them visually before using them.</p>}
                {result.conf_threshold > 0.05 && <button type="button" disabled={loading || saving} onClick={() => { setConfThreshold(0.05); void handleDetect(0.05); }} className="border rounded-lg px-3 py-2 text-sm disabled:opacity-50">Inspect weak candidates at 0.05 confidence</button>}
                <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Maintenance Prioritisation (Decision Support)
                </div>
                <div className="flex items-baseline justify-between">
                  <span className="text-xl font-bold text-slate-900">
                    {result.prioritisation.factors.defect_count ? result.prioritisation.priority_label : 'Pending visual inspection'}
                  </span>
                  <span className="text-sm text-slate-600">
                    {result.photo_assessment.status === 'attention' && !!result.prioritisation.factors.defect_count && <>Score: {result.prioritisation.decision_support_score}</>}
                  </span>
                </div>
                {result.photo_assessment.status === 'attention' && !!result.prioritisation.factors.defect_count && <><p className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded-lg p-2.5">
                  {result.prioritisation.disclaimer}
                </p>
                <details className="text-sm"><summary>Explain priority factors</summary><pre className="whitespace-pre-wrap">{JSON.stringify(result.prioritisation.factors, null, 2)}</pre><p>Box area measures image coverage. It does not measure pothole depth or physical severity.</p></details></>}
              </div>

              <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-3">
                <div className="flex items-center gap-1.5 font-semibold text-sm text-slate-900">
                  <MapPin className="h-4 w-4" />
                  Save Inspection Report
                </div>
                {result.detected_exif_gps && !coordinates.edited && (
                  <p className="text-xs text-emerald-700 bg-emerald-50 border border-emerald-200 rounded p-2">
                    EXIF GPS coordinates extracted from image.
                  </p>
                )}
                <input
                  type="text"
                  placeholder="Road / Location name (optional)"
                  aria-label="Road or location name"
                  value={locationName}
                  onChange={(e) => setLocationName(e.target.value)}
                  className="w-full text-sm border border-slate-300 rounded-lg px-3 py-1.5"
                />
                <div className="grid grid-cols-2 gap-2">
                  <input
                    type="text"
                    placeholder="Latitude (optional)"
                    aria-label="Latitude"
                    value={latitude}
                    onChange={(e) => setCoordinates({ ...coordinates, latitude: e.target.value, edited: true })}
                    className="w-full text-sm border border-slate-300 rounded-lg px-3 py-1.5"
                  />
                  <input
                    type="text"
                    placeholder="Longitude (optional)"
                    aria-label="Longitude"
                    value={longitude}
                    onChange={(e) => setCoordinates({ ...coordinates, longitude: e.target.value, edited: true })}
                    className="w-full text-sm border border-slate-300 rounded-lg px-3 py-1.5"
                  />
                </div>
                <textarea
                  rows={2}
                  placeholder="Inspector notes (optional)"
                  aria-label="Inspector notes"
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                  className="w-full text-sm border border-slate-300 rounded-lg px-3 py-1.5"
                />
                <button
                  type="button"
                  disabled={saving || loading}
                  onClick={handleSaveInspection}
                  className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl bg-slate-900 text-white text-sm font-medium hover:bg-slate-800 disabled:opacity-50"
                >
                  <Save className="h-4 w-4" />
                  {saving ? 'Saving...' : 'Save Inspection Report'}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Video Results */}
      {videoResult && (
        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">
              Sampled Video Inspection Summary
            </h2>
            <p className="text-xs text-slate-500">
              Duration: {videoResult.video_duration_sec}s • Sampled:{' '}
              {videoResult.sampled_frames_count} frames (every {videoResult.sample_interval_sec}s)
            </p>
          </div>
          <p className="text-xs text-amber-900 bg-amber-50 border border-amber-200 rounded-lg p-3">
            {videoResult.tracking_note}
          </p>
          <details className="text-sm"><summary>Candidate associations ({videoResult.candidate_tracks?.length ?? 0})</summary><div className="flex flex-wrap gap-2 mt-2">{videoResult.candidate_tracks?.map(t => <span key={t.candidate_track_id} className="border rounded-lg p-2">Track {t.candidate_track_id} · {t.class_name} · {t.observations} observations · {t.first_timestamp_sec}–{t.last_timestamp_sec}s</span>)}</div></details>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {videoResult.frames.map((fr) => (
              <div key={fr.frame_index} className="border border-slate-200 rounded-lg p-3 space-y-2">
                <img
                  src={fr.annotated_frame_url}
                  alt={`Frame ${fr.frame_index}`}
                  className="w-full h-44 object-cover rounded"
                />
                <div className="flex justify-between text-xs text-slate-600">
                  <span className="font-medium">t = {fr.timestamp_sec}s</span>
                  <span>{fr.total_detections} detections</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
