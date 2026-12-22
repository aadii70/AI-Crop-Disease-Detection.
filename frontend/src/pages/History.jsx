import React, { useCallback, useEffect, useState } from 'react';
import { getHistory, historyImageUrl, reportUrl } from '../api.js';

const PAGE_SIZE = 10;

export default function History({ lang, t }) {
  const [items, setItems] = useState([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [status, setStatus] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const load = useCallback(
    async (nextOffset, replace) => {
      setLoading(true);
      setError('');
      try {
        const res = await getHistory({ limit: PAGE_SIZE, offset: nextOffset, status });
        setTotal(res.total);
        setOffset(nextOffset + res.items.length);
        setItems((prev) => (replace ? res.items : [...prev, ...res.items]));
      } catch (err) {
        setError(err.message || t('error'));
      } finally {
        setLoading(false);
      }
    },
    [status, t]
  );

  useEffect(() => {
    load(0, true);
  }, [load]);

  const filters = [
    ['', t('all')],
    ['healthy', t('healthy')],
    ['diseased', t('diseased')],
    ['uncertain', t('uncertain')],
  ];

  return (
    <>
      <h2 style={{ marginTop: 0 }}>{t('historyTitle')}</h2>
      <div className="chips">
        {filters.map(([value, label]) => (
          <button
            key={value || 'all'}
            type="button"
            className={`chip ${status === value ? 'active' : ''}`}
            onClick={() => setStatus(value)}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="card">
        {error && <div className="error-box">{error}</div>}
        {!loading && items.length === 0 && <p className="muted">{t('noHistory')}</p>}
        {items.map((item) => (
          <div className="history-item" key={item.id}>
            {item.stored_image && (
              <img className="thumb" src={historyImageUrl(item.id)} alt={item.original_filename || 'Leaf'} />
            )}
            <div className="meta">
              <div className="title">
                {item.crop || '—'} — {item.disease || '—'}{' '}
                <span className={`badge ${item.status}`}>
                  {item.status === 'healthy' ? t('healthy') : item.status === 'diseased' ? t('diseased') : t('uncertain')}
                </span>
              </div>
              <div className="muted small">
                #{item.id} · {new Date(item.created_at).toLocaleString()} ·{' '}
                {item.confidence != null ? `${(item.confidence * 100).toFixed(1)}%` : '—'} ·{' '}
                {item.model_architecture || '—'}
              </div>
              {item.warning && <div className="muted small">{item.warning}</div>}
            </div>
            {item.status !== 'uncertain' && (
              <a className="btn small secondary" href={`${reportUrl(item.id, lang)}`} target="_blank" rel="noreferrer">
                {t('report')}
              </a>
            )}
          </div>
        ))}
        {loading && <div className="loading">{t('loading')}</div>}
        {!loading && items.length < total && (
          <div style={{ marginTop: 12 }}>
            <button type="button" className="btn secondary" onClick={() => load(offset, false)}>
              {t('loadMore')}
            </button>
          </div>
        )}
        {!loading && items.length > 0 && (
          <p className="muted small" style={{ marginBottom: 0 }}>
            {items.length} / {total}
          </p>
        )}
      </div>
    </>
  );
}
