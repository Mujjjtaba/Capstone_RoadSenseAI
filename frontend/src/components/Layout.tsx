import { Suspense, useEffect, useRef, useState } from 'react';
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom';
import { Activity, BarChart3, Camera, ChevronDown, Cpu, History, Menu, Route, Search, Settings, Wrench, X } from 'lucide-react';
import { api, HealthResponse } from '../api';

const pages = [
  { to: '/dashboard', label: 'Dashboard', icon: Activity },
  { to: '/inspect', label: 'Inspect', icon: Camera },
  { to: '/history', label: 'History', icon: History },
  { to: '/maintenance', label: 'Maintenance', icon: Wrench },
  { to: '/analytics', label: 'Analytics', icon: BarChart3 },
  { to: '/model', label: 'Model & research', icon: Cpu },
  { to: '/settings', label: 'Settings', icon: Settings },
];

export default function Layout() {
  const { pathname } = useLocation();
  const current = pages.find(page => page.to === pathname)?.label ?? 'Inspection report';
  const dialog = useRef<HTMLDialogElement>(null);
  const [query, setQuery] = useState('');
  const [health, setHealth] = useState<HealthResponse | null | undefined>(undefined);

  function openNavigation() {
    setQuery('');
    dialog.current?.showModal();
  }

  useEffect(() => {
    let active = true;
    const refresh = () => {
      api.getHealth().then(value => { if (active) setHealth(value); })
        .catch(() => { if (active) setHealth(null); });
    };
    refresh();
    const timer = window.setInterval(refresh, 15000);
    window.addEventListener('focus', refresh);
    return () => {
      active = false;
      window.clearInterval(timer);
      window.removeEventListener('focus', refresh);
    };
  }, []);

  useEffect(() => {
    dialog.current?.close();
    document.title = `${current} · RoadSense AI`;
    window.scrollTo(0, 0);
  }, [pathname, current]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        openNavigation();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const matches = pages.filter(page => page.label.toLowerCase().includes(query.toLowerCase().trim()));
  const status = health === undefined ? 'Connecting' : !health ? 'API offline' : health.model_loaded ? 'Model ready' : 'Model unavailable';

  return (
    <>
      <a href="#main-content" className="skip-link">Skip to content</a>
      <header className="app-header">
        <div className="header-inner">
          <Link className="wordmark" to="/dashboard" aria-label="RoadSense AI home">
            <span className="logo-tile"><Route size={19} /></span>RoadSense <small>AI</small>
          </Link>
          <nav className="primary-nav" aria-label="Main navigation">
            {pages.slice(0, 4).map(page => (
              <NavLink key={page.to} to={page.to}>{page.label}</NavLink>
            ))}
            <button onClick={openNavigation} aria-haspopup="dialog" className={pages.slice(4).some(p => p.to === pathname) ? 'active' : ''}>
              More <ChevronDown size={13} />
            </button>
          </nav>
          <Link to="/settings" className="health-link">
            <i className={health?.model_loaded ? 'ready' : ''} />{status}
          </Link>
          <button className="mobile-nav-button" aria-label="Open navigation" aria-haspopup="dialog" onClick={openNavigation}>
            <Menu size={21} />
          </button>
        </div>
      </header>
      <main id="main-content" className="main-content" tabIndex={-1}>
        <Suspense fallback={<p className="loading-state" role="status">Loading…</p>}><Outlet key={pathname} /></Suspense>
      </main>
      <dialog className="command-dialog" ref={dialog} aria-label="Navigate to a page"
        onClick={event => { if (event.target === dialog.current) dialog.current.close(); }}>
        <div className="command-heading">
          <Search size={18} />
          <input autoFocus type="search" aria-label="Search pages" placeholder="Find a page…" value={query} onChange={event => setQuery(event.target.value)} />
          <button onClick={() => dialog.current?.close()} aria-label="Close navigation"><X size={18} /></button>
        </div>
        <nav className="command-results" aria-label="All pages">
          {matches.map(({ to, label, icon: Icon }) => (
            <NavLink key={to} to={to} onClick={() => dialog.current?.close()}><Icon size={16} />{label}</NavLink>
          ))}
          {!matches.length && <p>No matching pages.</p>}
        </nav>
      </dialog>
    </>
  );
}
