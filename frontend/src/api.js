// Small wrapper around the FastAPI backend. All paths are under /api.
const API_BASE = import.meta.env.VITE_API_BASE || '/api';

export function getToken() {
  try {
    return localStorage.getItem('cd_auth_token') || '';
  } catch {
    return '';
  }
}

export function setToken(token) {
  try {
    if (token) localStorage.setItem('cd_auth_token', token);
    else localStorage.removeItem('cd_auth_token');
  } catch {
    // ignore storage errors (private mode)
  }
}

async function handle(res) {
  let data = null;
  try {
    data = await res.json();
  } catch {
    data = null;
  }
  if (!res.ok) {
    const detail = data && data.detail;
    let message = 'Request failed.';
    if (typeof detail === 'string') message = detail;
    else if (detail && detail.message) message = detail.message;
    else if (detail && Array.isArray(detail.errors) && detail.errors.length) {
      message = detail.errors.map((e) => e.msg || 'Invalid value').join('; ');
    }
    const error = new Error(message);
    error.status = res.status;
    throw error;
  }
  return data;
}

function headers(extra = {}) {
  const token = getToken();
  return token ? { ...extra, Authorization: `Bearer ${token}` } : extra;
}

export async function getConfig() {
  return handle(await fetch(`${API_BASE}/config`));
}

export async function getHealth() {
  return handle(await fetch(`${API_BASE}/health`));
}

export async function getCrops(lang) {
  return handle(await fetch(`${API_BASE}/crops?lang=${lang}`));
}

export async function getDiseases(lang, crop) {
  const q = new URLSearchParams({ lang });
  if (crop) q.set('crop', crop);
  return handle(await fetch(`${API_BASE}/diseases?${q.toString()}`));
}

export async function getDisease(classNames, lang) {
  return handle(await fetch(`${API_BASE}/diseases/${encodeURIComponent(classNames)}?lang=${lang}`));
}

export async function predict(file, lang, crop) {
  const form = new FormData();
  form.append('file', file);
  form.append('lang', lang);
  form.append('top_k', '3');
  if (crop) form.append('crop', crop);
  return handle(await fetch(`${API_BASE}/predict`, { method: 'POST', headers: headers(), body: form }));
}

export async function compare(fileA, fileB, lang) {
  const form = new FormData();
  form.append('file_a', fileA);
  form.append('file_b', fileB);
  form.append('lang', lang);
  return handle(await fetch(`${API_BASE}/compare`, { method: 'POST', headers: headers(), body: form }));
}

export async function getDashboard() {
  return handle(await fetch(`${API_BASE}/dashboard`, { headers: headers() }));
}

export async function getHistory({ limit = 10, offset = 0, status = '' } = {}) {
  const q = new URLSearchParams({ limit: String(limit), offset: String(offset) });
  if (status) q.set('status', status);
  return handle(await fetch(`${API_BASE}/history?${q.toString()}`, { headers: headers() }));
}

export async function getModelPerformance(architecture = '') {
  const q = architecture ? `?architecture=${architecture}` : '';
  return handle(await fetch(`${API_BASE}/model-performance${q}`));
}

export function historyImageUrl(id) {
  return `${API_BASE}/history/${id}/image`;
}

export function reportUrl(id, lang) {
  return `${API_BASE}/history/${id}/report.pdf?lang=${lang || 'en'}`;
}

export function figureUrl(path) {
  if (!path) return '';
  return `${API_BASE.replace(/\/api$/, '')}${path}`;
}

// --- Optional Firebase email/password sign-in through the REST API ---
export async function firebaseSignIn(firebaseConfig, email, password) {
  const res = await fetch(
    `https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key=${firebaseConfig.apiKey}`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password, returnSecureToken: true }),
    }
  );
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const map = {
      EMAIL_NOT_FOUND: 'No account with this email.',
      INVALID_PASSWORD: 'Wrong password.',
      INVALID_LOGIN_CREDENTIALS: 'Wrong email or password.',
      USER_DISABLED: 'This account is disabled.',
      TOO_MANY_ATTEMPTS_TRY_LATER: 'Too many attempts. Try again later.',
    };
    const code = (data.error && data.error.message) || 'SIGN_IN_FAILED';
    throw new Error(map[code] || 'Sign-in failed.');
  }
  return data;
}

export async function firebaseSignUp(firebaseConfig, email, password) {
  const res = await fetch(
    `https://identitytoolkit.googleapis.com/v1/accounts:signUp?key=${firebaseConfig.apiKey}`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password, returnSecureToken: true }),
    }
  );
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const map = {
      EMAIL_EXISTS: 'An account with this email already exists.',
      WEAK_PASSWORD: 'Password must have at least 6 characters.',
      OPERATION_NOT_ALLOWED: 'Email sign-up is not enabled in Firebase.',
    };
    const code = (data.error && data.error.message) || 'SIGN_UP_FAILED';
    throw new Error(map[code] || 'Sign-up failed.');
  }
  return data;
}
