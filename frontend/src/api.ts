export interface Detection {
  class_id: number;
  class_name: string;
  description: string;
  confidence: number;
  bbox_xyxy: number[];
  area_ratio: number;
  frame_timestamp_sec?: number | null;
}

export interface Prioritisation {
  priority_label: string;
  decision_support_score: number;
  factors: Record<string, unknown>;
  disclaimer: string;
}

export interface RepairOption {
  condition: string;
  inspect: string;
  treatment: string;
  materials: string;
}

export interface PhotoAssessment {
  source?: 'boxes' | 'surface' | 'scene' | 'none';
  scene_model?: string | null;
  surface_findings?: {kind: string; confidence: number; bbox_xyxy: number[]}[];
  status: 'attention' | 'possible' | 'unassessed';
  title: string;
  evidence: string;
  repairs: RepairOption[];
}

export interface DetectResponse {
  photo_assessment: PhotoAssessment;
  analysis_size?: number;
  review_candidates?: Detection[];
  review_preview_url?: string | null;
  model_version: string;
  device: string;
  conf_threshold: number;
  iou_threshold: number;
  image_width: number;
  image_height: number;
  inference_time_ms: number;
  total_detections: number;
  class_counts: Record<string, number>;
  detections: Detection[];
  prioritisation: Prioritisation;
  original_image_url: string;
  annotated_image_url: string;
  original_filename: string;
  annotated_filename: string;
  detected_exif_gps?: {
    latitude: number;
    longitude: number;
    source: string;
  } | null;
}

export interface VideoFrameResult {
  frame_index: number;
  timestamp_sec: number;
  annotated_frame_url: string;
  total_detections: number;
  inference_time_ms: number;
  detections: Detection[];
}

export interface VideoDetectResponse {
  candidate_tracks: { candidate_track_id: number; class_name: string; observations: number; first_timestamp_sec: number; last_timestamp_sec: number }[];
  model_version: string;
  device: string;
  video_duration_sec: number;
  fps: number;
  sample_interval_sec: number;
  sampled_frames_count: number;
  frame_level_class_counts: Record<string, number>;
  tracking_note: string;
  frames: VideoFrameResult[];
}

export interface Inspection {
  photo_assessment?: PhotoAssessment | null;
  id: number;
  created_at: string;
  original_image_url: string;
  annotated_image_url: string;
  location_source: string;
  location_name?: string | null;
  latitude?: number | null;
  longitude?: number | null;
  road_importance: string;
  priority_label: string;
  priority_score: number;
  priority_review_revision: number | null;
  model_priority_label: string;
  model_priority_score: number;
  model_version: string;
  conf_threshold: number;
  inference_time_ms: number;
  image_width: number;
  image_height: number;
  total_detections: number;
  status: string;
  notes?: string | null;
  detections: Detection[];
}

export interface HealthResponse {
  status: string;
  database_connected: boolean;
  model_loaded: boolean;
  model_version: string | null;
  device: string | null;
  model_error: string | null;
}

export interface Annotation { class_id: number; bbox_xyxy: number[] }
export interface Review {
  repair_options: RepairOption[];
  revision: number;
  reviewer: string;
  reviewed: boolean;
  annotations: Annotation[];
  group_id: string;
  dataset_split: 'exclude' | 'train' | 'val' | 'test';
  conditions: string[];
  road_importance: string;
  verified_priority: string;
  priority_reason: string;
  assignment: string;
  repair_status: string;
  due_date: string | null;
  repair_notes: string;
  after_filename: string;
  latitude: number | null;
  longitude: number | null;
  prioritisation: Prioritisation;
  updated_at: string | null;
  after_image_url: string | null;
}
export interface MaintenanceItem {
  confirmed_priority_label: string | null;
  inspection_id: number;
  location_name: string | null;
  original_image_url: string;
  model_detections: number;
  review: Review;
}
export const workflowApi = {
  getReview: (id: number) => fetch(`/api/inspections/${id}/review`).then(r => handleResponse<Review>(r)),
  saveReview: (id: number, review: Review) => {
    const { prioritisation, updated_at, after_image_url, repair_options, ...payload } = review;
    void prioritisation; void updated_at; void after_image_url; void repair_options;
    return fetch(`/api/inspections/${id}/review`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }).then(r => handleResponse<Review>(r));
  },
  events: (id: number) => fetch(`/api/inspections/${id}/review/events`).then(r => handleResponse<{ revision: number; created_at: string; review: Review }[]>(r)),
  nearby: (id: number) => fetch(`/api/inspections/${id}/nearby`).then(r => handleResponse<{ id: number; distance_m: number; group_id: string; original_image_url: string }[]>(r)),
  maintenance: () => fetch('/api/maintenance').then(r => handleResponse<{ items: MaintenanceItem[]; unique_scene_count: number; note: string }>(r)),
  uploadEvidence: (file: File) => {
    const body = new FormData(); body.append('file', file);
    return fetch('/api/repair-evidence', { method: 'POST', body }).then(r => handleResponse<{ filename: string; url: string }>(r));
  },
  exportDataset: async () => {
    const r = await fetch('/api/datasets/reviewed/export');
    if (!r.ok) await handleResponse(r);
    const url = URL.createObjectURL(await r.blob());
    const a = document.createElement('a'); a.href = url; a.download = 'roadsense_reviewed.zip'; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  },
};

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.status >= 500
      ? 'The RoadSense API is unavailable. Make sure the backend is running, then try again.'
      : `Request failed (HTTP ${res.status}). Please try again.`;
    try {
      const data = await res.json();
      if (typeof data.detail === 'string') detail = data.detail;
      else if (Array.isArray(data.detail)) detail = data.detail.map((item: { msg?: string }) => item.msg || 'Invalid input').join('; ');
    } catch {
      // ignore parse error
    }
    throw new Error(detail);
  }
  if (res.status === 204) {
    return undefined as T;
  }
  return res.json();
}

export const api = {
  getHealth: () => fetch('/api/health').then((r) => handleResponse<HealthResponse>(r)),

  getModelInfo: () => fetch('/api/model/info').then((r) => handleResponse<any>(r)),

  getExperiments: () => fetch('/api/experiments').then((r) => handleResponse<any>(r)),

  detectImage: (
    file: File,
    confThreshold: number,
    iouThreshold: number,
    roadImportance: string
  ) => {
    const form = new FormData();
    form.append('file', file);
    form.append('conf_threshold', String(confThreshold));
    form.append('iou_threshold', String(iouThreshold));
    form.append('road_importance', roadImportance);
    return fetch('/api/detect', { method: 'POST', body: form }).then((r) =>
      handleResponse<DetectResponse>(r)
    );
  },

  detectVideo: (
    file: File,
    confThreshold: number,
    sampleIntervalSec: number,
    maxFrames: number
  ) => {
    const form = new FormData();
    form.append('file', file);
    form.append('conf_threshold', String(confThreshold));
    form.append('sample_interval_sec', String(sampleIntervalSec));
    form.append('max_frames', String(maxFrames));
    return fetch('/api/detect/video', { method: 'POST', body: form }).then((r) =>
      handleResponse<VideoDetectResponse>(r)
    );
  },

  saveInspection: (payload: Record<string, unknown>) =>
    fetch('/api/inspections', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }).then((r) => handleResponse<Inspection>(r)),

  listInspections: (params?: { priority?: string; status?: string }) => {
    const qs = new URLSearchParams();
    if (params?.priority) qs.set('priority', params.priority);
    if (params?.status) qs.set('status', params.status);
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return fetch(`/api/inspections${suffix}`).then((r) => handleResponse<Inspection[]>(r));
  },

  getInspection: (id: string | number) =>
    fetch(`/api/inspections/${id}`).then((r) => handleResponse<Inspection>(r)),

  updateInspection: (id: string | number, payload: Record<string, unknown>) =>
    fetch(`/api/inspections/${id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }).then((r) => handleResponse<Inspection>(r)),

  deleteInspection: (id: string | number) =>
    fetch(`/api/inspections/${id}`, { method: 'DELETE' }).then((r) =>
      handleResponse<void>(r)
    ),

  getAnalyticsSummary: () =>
    fetch('/api/analytics/summary').then((r) => handleResponse<any>(r)),

  getDamageDistribution: () =>
    fetch('/api/analytics/damage-distribution').then((r) => handleResponse<any>(r)),

  getAnalyticsTrends: () =>
    fetch('/api/analytics/trends').then((r) => handleResponse<any>(r)),
};
