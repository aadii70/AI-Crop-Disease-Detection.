import React, { useEffect, useMemo, useState } from 'react';
import { getConfig, getHealth, getToken, setToken, firebaseSignIn, firebaseSignUp } from './api.js';
import { LANGUAGES, makeT } from './i18n.js';
import Detect from './pages/Detect.jsx';
import Compare from './pages/Compare.jsx';
import Dashboard from './pages/Dashboard.jsx';
import History from './pages/History.jsx';
import Knowledge from './pages/Knowledge.jsx';
import Performance from './pages/Performance.jsx';

const PAGES = [
  ['detect', 'nav_detect'],
  ['compare', 'nav_compare'],
  ['dashboard', 'nav_dashboard'],
  ['history', 'nav_history'],
  ['knowledge', 'nav_knowledge'],
  ['performance', 'nav_performance'],
];

export default function App() {
  const [page, setPage] = useState('detect');
  const [lang, setLang] = useState(() => {
    try {
      return localStorage.getItem('cd_lang') || 'en';
    } catch {
      return 'en';
    }
  });
  const [config, setConfig] = useState(null);
  const [health, setHealth] = useState(null);
  const [error, setError] = useState('');
  const [user, setUser] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem('cd_user') || 'null');
    } catch {
      return null;
    }
  });

  const t = useMemo(() => makeT(lang), [lang]);

  useEffect(() => {
    try {
      localStorage.setItem('cd_lang', lang);
    } catch {
      // ignore
    }
  }, [lang]);

  useEffect(() => {
    let cancelled = false;
    Promise.all([getConfig(), getHealth()])
      .then(([cfg, hl]) => {
        if (cancelled) return;
        setConfig(cfg);
        setHealth(hl);
      })
      .catch((err) => {
        if (!cancelled) setError(err.message || 'Cannot reach the backend.');
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const firebaseMode = config && config.auth_mode === 'firebase' && config.firebase && config.firebase.apiKey;

  function onSignedIn(data) {
    setToken(data.idToken);
    const nextUser = { email: data.email || '', token: data.idToken };
    setUser(nextUser);
    try {
      localStorage.setItem('cd_user', JSON.stringify(nextUser));
    } catch {
      // ignore
    }
  }

  function signOut() {
    setToken('');
    setUser(null);
    try {
      localStorage.removeItem('cd_user');
    } catch {
      // ignore
    }
  }

  return (
    <div className="app">
      <header className="header">
        <div className="brand">
          <span aria-hidden="true">🌿</span>
          <span>
            {t('appTitle')}
            <small>{t('tagline')}</small>
          </span>
        </div>
        <div className="spacer" />
        <label className="small" htmlFor="lang-select">{t('language')}</label>
        <select id="lang-select" value={lang} onChange={(e) => setLang(e.target.value)}>
          {LANGUAGES.map((item) => (
            <option key={item.code} value={item.code}>{item.label}</option>
          ))}
        </select>
        {firebaseMode && user ? (
          <>
            <span className="small">{t('signedInAs')} {user.email}</span>
            <button type="button" onClick={signOut}>{t('signOut')}</button>
          </>
        ) : !firebaseMode && config ? (
          <span className="small">{t('auth_local')}</span>
        ) : null}
      </header>

      <nav className="nav">
        {PAGES.map(([key, label]) => (
          <button
            key={key}
            type="button"
            className={page === key ? 'active' : ''}
            onClick={() => setPage(key)}
          >
            {t(label)}
          </button>
        ))}
      </nav>

      <main className="main">
        {error && (
          <div className="error-box">
            {t('error')} {error}
          </div>
        )}
        {health && health.model_ready === false && page !== 'performance' && (
          <div className="warning">{t('warningNoModel')}</div>
        )}
        {firebaseMode && !user && page === 'detect' && (
          <SignInCard config={config} t={t} onSignedIn={onSignedIn} />
        )}

        {page === 'detect' && <Detect lang={lang} t={t} />}
        {page === 'compare' && <Compare lang={lang} t={t} />}
        {page === 'dashboard' && <Dashboard lang={lang} t={t} />}
        {page === 'history' && <History lang={lang} t={t} />}
        {page === 'knowledge' && <Knowledge lang={lang} t={t} />}
        {page === 'performance' && <Performance t={t} />}
      </main>

      <footer className="footer">{t('disclaimer')}</footer>
    </div>
  );
}

function SignInCard({ config, t, onSignedIn }) {
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [mode, setMode] = useState('login');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  async function submit(event) {
    event.preventDefault();
    setError('');
    setBusy(true);
    try {
      const data = mode === 'login'
        ? await firebaseSignIn(config.firebase, email, password)
        : await firebaseSignUp(config.firebase, email, password);
      onSignedIn(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="card">
      <h2>{t('signInTitle')}</h2>
      {error && <div className="error-box">{error}</div>}
      <form className="auth-form" onSubmit={submit}>
        <label>
          {t('email')}
          <input type="email" value={email} onChange={(e) => setEmail(e.target.value)} required />
        </label>
        <label>
          {t('password')}
          <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} required minLength={6} />
        </label>
        <button className="btn" type="submit" disabled={busy}>
          {mode === 'login' ? t('login') : t('signup')}
        </button>
        <button
          className="btn secondary"
          type="button"
          onClick={() => setMode(mode === 'login' ? 'signup' : 'login')}
        >
          {mode === 'login' ? t('signup') : t('login')}
        </button>
      </form>
    </div>
  );
}
