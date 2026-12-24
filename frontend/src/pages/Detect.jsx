import React, { useEffect, useRef, useState } from 'react';
import { getCrops, predict } from '../api.js';
import ResultCard from '../components/ResultCard.jsx';

const ACCEPT = '.jpg,.jpeg,.png,.webp,.bmp,image/jpeg,image/png,image/webp,image/bmp';

export default function Detect({ lang, t }) {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState('');
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [crop, setCrop] = useState('');
  const [crops, setCrops] = useState([]);
  const fileInput = useRef(null);
  const cameraInput = useRef(null);

  useEffect(() => {
    let active = true;
    getCrops(lang)
      .then((list) => {
        if (active && Array.isArray(list)) setCrops(list);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [lang]);

  useEffect(() => {
    if (!file) {
      setPreview('');
      return undefined;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function onPick(event) {
    const next = event.target.files && event.target.files[0];
    if (next) {
      setFile(next);
      setResult(null);
      setError('');
    }
    event.target.value = '';
  }

  async function analyze() {
    if (!file) return;
    setBusy(true);
    setError('');
    try {
      const data = await predict(file, lang, crop || undefined);
      setResult(data);
    } catch (err) {
      setResult(null);
      setError(err.message || t('error'));
    } finally {
      setBusy(false);
    }
  }

  function clearAll() {
    setFile(null);
    setResult(null);
    setError('');
  }

  return (
    <>
      <div className="card">
        <h2>{t('chooseImage')}</h2>
        <input ref={fileInput} id="leaf-input" type="file" accept={ACCEPT} onChange={onPick} style={{ display: 'none' }} />
        <input ref={cameraInput} id="leaf-camera" type="file" accept="image/*" capture="environment" onChange={onPick} style={{ display: 'none' }} />

        <div className="dropzone">
          {preview ? (
            <img className="preview" src={preview} alt="Selected leaf" />
          ) : (
            <p className="muted" style={{ marginTop: 0 }}>{t('upload_hint')}</p>
          )}
          <div style={{ display: 'flex', gap: 8, justifyContent: 'center', flexWrap: 'wrap', marginTop: 8 }}>
            <label className="btn secondary" htmlFor="leaf-input" role="button" tabIndex={0}>
              {preview ? t('change') : t('chooseImage')}
            </label>
            <label className="btn secondary" htmlFor="leaf-camera" role="button" tabIndex={0}>
              {t('takePhoto')}
            </label>
            {file && (
              <button type="button" className="btn secondary" onClick={clearAll}>{t('clear')}</button>
            )}
          </div>
          {file && <p className="muted small" style={{ marginBottom: 0 }}>{t('selected')}: {file.name}</p>}
        </div>

        <div style={{ marginTop: 12 }}>
          <label htmlFor="crop-select" style={{ display: 'block', fontWeight: 600, marginBottom: 4 }}>
            {t('crop')}
          </label>
          <select
            id="crop-select"
            value={crop}
            onChange={(e) => setCrop(e.target.value)}
            style={{ maxWidth: 320, width: '100%', marginBottom: 4 }}
          >
            <option value="">{t('allCrops')}</option>
            {crops.map((c) => (
              <option key={c.crop} value={c.crop}>{c.name} ({c.crop})</option>
            ))}
          </select>
          <p className="muted small" style={{ marginTop: 0 }}>{t('cropHint')}</p>
        </div>

        <div style={{ marginTop: 12 }}>
          <button type="button" className="btn" onClick={analyze} disabled={!file || busy}>
            {busy ? t('analyzing') : t('analyze')}
          </button>
        </div>
        {error && <div className="error-box">{error}</div>}
      </div>

      <ResultCard result={result} t={t} lang={lang} />
    </>
  );
}
