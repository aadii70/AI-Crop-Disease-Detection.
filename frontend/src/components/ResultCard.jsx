import React from 'react';

function Bullets({ items }) {
  if (!items || !items.length) return <p className="muted">-</p>;
  if (typeof items === 'string') return <p>{items}</p>;
  return (
    <ul className="clean">
      {items.map((item, idx) => (
        <li key={idx}>{item}</li>
      ))}
    </ul>
  );
}

function Bar({ label, value, max = 1 }) {
  const pct = Math.max(0, Math.min(1, value / max));
  return (
    <div className="bar-row">
      <span className="name" title={label}>{label}</span>
      <span className="bar-track">
        <span className="bar-fill" style={{ width: `${pct * 100}%` }} />
      </span>
      <span className="pct">{(value * 100).toFixed(1)}%</span>
    </div>
  );
}

export default function ResultCard({ result, t, lang, compact = false }) {
  if (!result) return null;
  const status = result.status;
  const info = result.predictions && result.predictions[0] ? result.predictions[0].info : null;
  const top = result.predictions && result.predictions[0] ? result.predictions[0] : null;

  return (
    <div className="card">
      <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
        <h2 style={{ margin: 0 }}>{t('result')}</h2>
        <span className={`badge ${status}`}>
          {status === 'healthy' ? t('healthy') : status === 'diseased' ? t('diseased') : t('uncertain')}
        </span>
      </div>

      {result.warning && <div className="warning">{result.warning}</div>}

      <div className="grid two" style={{ marginTop: 10 }}>
        <div>
          {result.image_url && (
            <img className="result-image" src={result.image_url} alt="Analyzed leaf" />
          )}
          {!compact && result.quality && (
            <p className="muted small" style={{ marginTop: 6 }}>
              {t('imageQuality')}: {result.quality.width}×{result.quality.height} px ·{' '}
              {Math.round((result.quality.brightness || 0) * 10) / 10} brightness ·{' '}
              {Math.round((result.quality.blur_score || 0) * 10) / 10} sharpness
            </p>
          )}
        </div>
        <div>
          <p style={{ marginTop: 0 }}>
            <strong>{t('crop')}:</strong> {result.crop || (top && top.crop) || '—'}<br />
            <strong>{t('disease')}:</strong> {result.disease || (top && top.disease) || '—'}<br />
            {info && info.severity && (
              <>
                <strong>{t('severity')}:</strong> {info.severity}<br />
              </>
            )}
            <strong>{t('confidence')}:</strong> {(result.confidence * 100).toFixed(1)}%<br />
            <strong>{t('model')}:</strong> {result.model && result.model.name}
          </p>
          <h3>{t('topPredictions')}</h3>
          {(result.predictions || []).map((p) => (
            <Bar key={p.class_name} label={`${p.crop} — ${p.disease}`} value={p.confidence} />
          ))}
          <div style={{ marginTop: 12, display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            {result.report_url && (
              <a className="btn small" href={`${result.report_url}?lang=${lang || 'en'}`} target="_blank" rel="noreferrer">
                {t('downloadPdf')}
              </a>
            )}
          </div>
        </div>
      </div>

      {info && !compact && (
        <>
          <h3>{t('description')}</h3>
          <p style={{ marginTop: 0 }}>{info.description}</p>
          <h3>{t('symptoms')}</h3>
          <Bullets items={info.symptoms} />
          <h3>{t('causes')}</h3>
          <p style={{ marginTop: 0 }}>{info.causes}</p>
          <h3>{t('prevention')}</h3>
          <Bullets items={info.prevention} />
          <h3>{t('organic')}</h3>
          <Bullets items={info.organic_treatment} />
          <h3>{t('chemical')}</h3>
          <Bullets items={info.chemical_treatment} />
          <h3>{t('fertilizer')}</h3>
          <p style={{ marginTop: 0 }}>{info.fertilizer}</p>
        </>
      )}
    </div>
  );
}
