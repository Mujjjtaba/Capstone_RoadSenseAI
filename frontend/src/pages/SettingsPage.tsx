import { useEffect, useState } from 'react';
import { Check, RotateCcw } from 'lucide-react';
import { api, HealthResponse } from '../api';
import { AppSettings, DEFAULT_SETTINGS, loadSettings, saveSettings } from '../settings';

export default function SettingsPage() {
  const [settings, setSettings] = useState<AppSettings>(loadSettings);
  const [saved, setSaved] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);

  useEffect(() => {
    api.getHealth().then(setHealth).catch(() => setHealth(null));
  }, []);

  const handleSave = () => {
    saveSettings(settings);
    setSaved(true);
    setTimeout(() => setSaved(false), 2000);
  };

  const handleReset = () => {
    setSettings(DEFAULT_SETTINGS);
    saveSettings(DEFAULT_SETTINGS);
    setSaved(true);
    setTimeout(() => setSaved(false), 2000);
  };

  return (
    <div className="max-w-2xl space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Settings</h1>
        <p className="text-sm text-slate-600">
          Configure default detection thresholds and display preferences.
        </p>
      </div>

      <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-5 shadow-sm">
        <div>
          <div className="flex justify-between text-sm font-medium mb-1">
            <span>Default Confidence Threshold</span>
            <span>{settings.defaultConfThreshold.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0.05}
            max={0.95}
            step={0.05}
            value={settings.defaultConfThreshold}
            onChange={(e) =>
              setSettings({ ...settings, defaultConfThreshold: parseFloat(e.target.value) })
            }
            className="w-full"
          />
          <p className="text-xs text-slate-500 mt-1">
            Lower values catch more potential cracks (higher recall); higher values reduce false positives.
          </p>
        </div>

        <div>
          <div className="flex justify-between text-sm font-medium mb-1">
            <span>Default IoU (NMS) Threshold</span>
            <span>{settings.defaultIouThreshold.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0.1}
            max={0.9}
            step={0.05}
            value={settings.defaultIouThreshold}
            onChange={(e) =>
              setSettings({ ...settings, defaultIouThreshold: parseFloat(e.target.value) })
            }
            className="w-full"
          />
        </div>

        <div>
          <label className="block text-sm font-medium mb-1">Default Road Importance</label>
          <select
            value={settings.defaultRoadImportance}
            onChange={(e) => setSettings({ ...settings, defaultRoadImportance: e.target.value })}
            className="w-full text-sm border border-slate-300 rounded-lg px-3 py-2 bg-white"
          >
            <option value="local">Local Road (1.0x)</option>
            <option value="collector">Collector Road (1.2x)</option>
            <option value="arterial">Arterial Road (1.4x)</option>
            <option value="highway">Highway (1.6x)</option>
          </select>
        </div>

        <label className="flex items-center gap-2 text-sm">
          <input
            type="checkbox"
            checked={settings.showConfidenceBadges}
            onChange={(e) => setSettings({ ...settings, showConfidenceBadges: e.target.checked })}
          />
          <span>Show confidence badges in detection table</span>
        </label>

        <div className="flex items-center gap-3 pt-2">
          <button
            type="button"
            onClick={handleSave}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-slate-900 text-white text-sm font-medium hover:bg-slate-800"
          >
            <Check className="h-4 w-4" />
            {saved ? 'Saved!' : 'Save Preferences'}
          </button>
          <button
            type="button"
            onClick={handleReset}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg border border-slate-300 text-slate-700 text-sm font-medium hover:bg-slate-50"
          >
            <RotateCcw className="h-4 w-4" />
            Reset Defaults
          </button>
        </div>
      </div>

      {/* System Status */}
      <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-2 text-sm">
        <h2 className="font-semibold text-slate-900">Backend & Inference Status</h2>
        <div className="grid grid-cols-2 gap-2 text-slate-600 pt-1">
          <span>API Status:</span>
          <span className="font-medium text-slate-900">{health?.status || 'Unavailable'}</span>
          <span>Database:</span>
          <span className="font-medium text-slate-900">
            {health?.database_connected ? 'Connected' : 'Disconnected'}
          </span>
          <span>Active Model:</span>
          <span className="font-medium text-slate-900">{health?.model_version || 'None'}</span>
          <span>Compute Device:</span>
          <span className="font-medium text-slate-900">{health?.device || 'N/A'}</span>
        </div>
      </div>
    </div>
  );
}
