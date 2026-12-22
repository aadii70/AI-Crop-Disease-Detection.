import React, { useEffect, useState } from 'react';
import { compare } from '../api.js';
import ResultCard from '../components/ResultCard.jsx';

const ACCEPT = '.jpg,.jpeg,.png,.webp,.bmp,image/jpeg,image/png,image/webp,image/bmp';

function Picker({ id, label, file, onPick, t }) {
  const [preview, setPreview] = useState('');
  useEffect(() => {
    if (!file) {
      setPreview('');
      return undefined;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  return (
    <div className="dropzone">
      <h3 style={{ marginTop: 0 }}>{label}</h3>
      {preview && <img className="preview" src={preview} alt={label} />}
      <input
        id={id}
        type="file"
        accept={ACCEPT}
        onChange={(event) => {
          const next = event.target.files && event.target.files[0];
          if (next) onPick(next);
          event.target.value = '';
        }}
        style={{ display: 'none' }}
      />
      <label className="btn secondary" htmlFor={id} role="button" tabIndex={0}>
        {file ? t('change') : t('chooseImage')}
      </label>
      {file && <p className="muted small" style={{ marginBottom: 0 }}>{file.name}</p>}
    </div>
  );
}

export default function Compare({ lang, t }) {
  const [fileA, setFileA] = useState(null);
  const [fileB, setFileB] = useState(null);
  const [busy, setBusy] = useState(false);
  const [data, setData] = useState(null);
  const [error, setError] = useState('');

  async function run() {
    if (!fileA || !fileB) return;
    setBusy(true);
    setError('');
    try {
      const res = await compare(fileA, fileB, lang);
      setData(res);
    } catch (err) {
      setData(null);
      setError(err.message || t('error'));
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <div className="card">
        <h2>{t('compareTitle')}</h2>
        <p className="muted" style={{ marginTop: 0 }}>{t('compareHint')}</p>
        <div className="grid two">
          <Picker id="compare-a" label={t('firstImage')} file={fileA} onPick={(f) => { setFileA(f); setData(null); }} t={t} />
          <Picker id="compare-b" label={t('secondImage')} file={fileB} onPick={(f) => { setFileB(f); setData(null); }} t={t} />
        </div>
        <div style={{ marginTop: 12 }}>
          <button type="button" className="btn" onClick={run} disabled={!fileA || !fileB || busy}>
            {busy ? t('comparing') : t('compareBtn')}
          </button>
        </div>
        {error && <div className="error-box">{error}</div>}
      </div>

      {data && data.comparison && (
        <div className="card">
          <h2>{t('notes')}</h2>
          <ul className="clean">
            {(data.comparison.notes || []).map((note, idx) => (
              <li key={idx}>{note}</li>
            ))}
          </ul>
          <p className="muted small" style={{ marginBottom: 0 }}>
            {t('sameClass')}: {data.comparison.same_class ? '✓' : '✗'} ·{' '}
            {t('sameCrop')}: {data.comparison.same_crop ? '✓' : '✗'} ·{' '}
            {t('confidenceDiff')}: {(data.comparison.confidence_difference * 100).toFixed(1)}%
          </p>
        </div>
      )}

      {data && (
        <div className="grid two">
          <ResultCard result={data.image_a} t={t} lang={lang} compact />
          <ResultCard result={data.image_b} t={t} lang={lang} compact />
        </div>
      )}
    </>
  );
}
