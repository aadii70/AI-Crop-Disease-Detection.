import React, { useEffect, useState } from 'react';
import { getDashboard, historyImageUrl } from '../api.js';

function Stat({ label, value }) {
  return (
    <div className="stat">
      <div className="label">{label}</div>
      <div className="value">{value}</div>
    </div>
  );
}

export default function Dashboard({ t }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    getDashboard()
      .then((res) => {
        if (!cancelled) {
          setData(res);
          setError('');
        }
      })
      .catch((err) => {
        if (!cancelled) setError(err.message || t('error'));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  if (loading) return <div className="loading">{t('loading')}</div>;
  if (error) return <div className="error-box">{error}</div>;
  if (!data) return null;

  const maxCount = Math.max(1, ...(data.disease_distribution || []).map((d) => d.count));

  return (
    <>
      <h2 style={{ marginTop: 0 }}>{t('dashboardTitle')}</h2>
      {!data.model_ready && <div className="warning">{t('warningNoModel')}</div>}

      <div className="grid four" style={{ marginBottom: 16 }}>
        <Stat label={t('totalPredictions')} value={data.total_predictions} />
        <Stat label={t('healthyDetections')} value={data.healthy_detections} />
        <Stat label={t('diseasedDetections')} value={data.diseased_detections} />
        <Stat label={t('uncertainDetections')} value={data.uncertain_detections} />
        <Stat
          label={t('averageConfidence')}
          value={data.average_confidence != null ? `${(data.average_confidence * 100).toFixed(1)}%` : '—'}
        />
        <Stat label={t('supportedCrops')} value={data.supported_crops} />
        <Stat label={t('supportedClasses')} value={data.total_classes} />
        <Stat label={t('activeModel')} value={data.active_architecture || '—'} />
      </div>

      <div className="grid two">
        <div className="card">
          <h2>{t('diseaseDistribution')}</h2>
          {(data.disease_distribution || []).length === 0 && (
            <p className="muted">{t('noDetections')}</p>
          )}
          {(data.disease_distribution || []).map((item) => (
            <div className="bar-row" key={item.class_name}>
              <span className="name" title={item.class_name}>{item.crop} — {item.disease}</span>
              <span className="bar-track">
                <span className="bar-fill" style={{ width: `${(item.count / maxCount) * 100}%` }} />
              </span>
              <span className="pct">{item.count}</span>
            </div>
          ))}
        </div>

        <div className="card">
          <h2>{t('recentDetections')}</h2>
          {(data.recent_detections || []).length === 0 && (
            <p className="muted">{t('noDetections')}</p>
          )}
          {(data.recent_detections || []).map((item) => (
            <div className="history-item" key={item.id}>
              {item.stored_image && (
                <img className="thumb" src={historyImageUrl(item.id)} alt={item.original_filename || 'Leaf'} />
              )}
              <div className="meta">
                <div className="title">{item.crop || '—'} — {item.disease || '—'}</div>
                <div className="muted small">
                  {new Date(item.created_at).toLocaleString()} ·{' '}
                  {item.confidence != null ? `${(item.confidence * 100).toFixed(1)}%` : '—'}
                </div>
              </div>
              <span className={`badge ${item.status}`}>
                {item.status === 'healthy' ? t('healthy') : item.status === 'diseased' ? t('diseased') : t('uncertain')}
              </span>
            </div>
          ))}
        </div>
      </div>
    </>
  );
}
