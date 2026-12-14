export interface AppSettings {
  defaultConfThreshold: number;
  defaultIouThreshold: number;
  defaultRoadImportance: string;
  showConfidenceBadges: boolean;
}

const STORAGE_KEY = 'roadsense_settings_v1';

export const DEFAULT_SETTINGS: AppSettings = {
  defaultConfThreshold: 0.25,
  defaultIouThreshold: 0.45,
  defaultRoadImportance: 'local',
  showConfidenceBadges: true,
};

export function loadSettings(): AppSettings {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return DEFAULT_SETTINGS;
    return { ...DEFAULT_SETTINGS, ...JSON.parse(raw) };
  } catch {
    return DEFAULT_SETTINGS;
  }
}

export function saveSettings(settings: AppSettings): void {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
}
