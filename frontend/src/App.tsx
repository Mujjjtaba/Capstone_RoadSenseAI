import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { lazy } from 'react';
import Layout from './components/Layout';

const AnalyticsPage = lazy(() => import('./pages/AnalyticsPage'));
const DashboardPage = lazy(() => import('./pages/DashboardPage'));
const HistoryPage = lazy(() => import('./pages/HistoryPage'));
const InspectionDetailPage = lazy(() => import('./pages/InspectionDetailPage'));
const InspectPage = lazy(() => import('./pages/InspectPage'));
const ModelInfoPage = lazy(() => import('./pages/ModelInfoPage'));
const SettingsPage = lazy(() => import('./pages/SettingsPage'));
const MaintenancePage = lazy(() => import('./pages/MaintenancePage'));

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<Layout />}>
          <Route index element={<Navigate to="/dashboard" replace />} />
          <Route path="dashboard" element={<DashboardPage />} />
          <Route path="inspect" element={<InspectPage />} />
          <Route path="history" element={<HistoryPage />} />
          <Route path="maintenance" element={<MaintenancePage />} />
          <Route path="inspections/:id" element={<InspectionDetailPage />} />
          <Route path="analytics" element={<AnalyticsPage />} />
          <Route path="model" element={<ModelInfoPage />} />
          <Route path="settings" element={<SettingsPage />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
