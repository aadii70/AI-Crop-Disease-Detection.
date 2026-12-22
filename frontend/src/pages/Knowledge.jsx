import React, { useEffect, useMemo, useState } from 'react';
import { getCrops, getDisease, getDiseases } from '../api.js';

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

export default function Knowledge({ lang, t }) {
  const [crops, setCrops] = useState([]);
  const [diseases, setDiseases] = useState([]);
  const [crop, setCrop] = useState('');
  const [query, setQuery] = useState('');
  const [selected, setSelected] = useState(null);
  const [detail, setDetail] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setSelected(null);
    setDetail(null);
    Promise.all([getCrops(lang), getDiseases(lang)])
      .then(([cropList, diseaseList]) => {
        if (cancelled) return;
        setCrops(cropList);
        setDiseases(diseaseList.items || []);
        setError('');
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
  }, [lang]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return diseases.filter((item) => {
      if (crop && item.crop !== crop) return false;
      if (!q) return true;
      return `${item.crop} ${item.disease} ${item.class_name}`.toLowerCase().includes(q);
    });
  }, [diseases, crop, query]);

  async function openDisease(classNames) {
    setSelected(classNames);
    setDetail(null);
    try {
      const res = await getDisease(classNames, lang);
      setDetail(res);
    } catch (err) {
      setError(err.message || t('error'));
    }
  }

  return (
    <>
      <h2 style={{ marginTop: 0 }}>{t('knowledgeTitle')}</h2>
      {error && <div className="error-box">{error}</div>}
      {loading && <div className="loading">{t('loading')}</div>}

      {!loading && (
        <>
          <div className="chips">
            <button type="button" className={`chip ${crop === '' ? 'active' : ''}`} onClick={() => setCrop('')}>
              {t('allCrops')} ({crops.length})
            </button>
            {crops.map((item) => (
              <button
                key={item.crop}
                type="button"
                className={`chip ${crop === item.crop ? 'active' : ''}`}
                onClick={() => setCrop(item.crop)}
              >
                {item.name} ({item.total_classes})
              </button>
            ))}
          </div>

          <div className="disease-grid">
            <div className="card" style={{ padding: 12 }}>
              <input
                type="search"
                placeholder={t('searchPlaceholder')}
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                style={{ width: '100%', padding: '8px 10px', borderRadius: 8, border: '1px solid #e2e8f0', marginBottom: 8 }}
              />
              <div className="disease-list">
                {filtered.map((item) => (
                  <button
                    key={item.class_name}
                    type="button"
                    className={selected === item.class_name ? 'active' : ''}
                    onClick={() => openDisease(item.class_name)}
                  >
                    <span className="crop-tag">{item.crop}</span>
                    {item.disease}
                  </button>
                ))}
                {filtered.length === 0 && <p className="muted small" style={{ padding: 10 }}>—</p>}
              </div>
            </div>

            <div className="card">
              {!selected && <p className="muted">{t('selectDisease')}</p>}
              {selected && !detail && <div className="loading">{t('loading')}</div>}
              {detail && (
                <>
                  <h2 style={{ marginBottom: 4 }}>{detail.crop} — {detail.disease}</h2>
                  <p className="muted small" style={{ marginTop: 0 }}>
                    {detail.disease_type} · {detail.is_healthy ? t('healthy') : detail.severity}
                  </p>
                  <h3>{t('description')}</h3>
                  <p style={{ marginTop: 0 }}>{detail.description}</p>
                  <h3>{t('symptoms')}</h3>
                  <Bullets items={detail.symptoms} />
                  <h3>{t('causes')}</h3>
                  <p style={{ marginTop: 0 }}>{detail.causes}</p>
                  <h3>{t('prevention')}</h3>
                  <Bullets items={detail.prevention} />
                  <h3>{t('organic')}</h3>
                  <Bullets items={detail.organic_treatment} />
                  <h3>{t('chemical')}</h3>
                  <Bullets items={detail.chemical_treatment} />
                  <h3>{t('fertilizer')}</h3>
                  <p style={{ marginTop: 0 }}>{detail.fertilizer}</p>
                </>
              )}
            </div>
          </div>
        </>
      )}
    </>
  );
}
