import React, { useEffect, useState } from 'react';
import { figureUrl, getModelPerformance } from '../api.js';

function Stat({ label, value }) {
  return (
    <div className="stat">
      <div className="label">{label}</div>
      <div className="value">{value}</div>
    </div>
  );
}

function pct(value) {
  return value != null ? `${(value * 100).toFixed(2)}%` : '—';
}

function num(value, digits = 4) {
  return value != null ? Number(value).toFixed(digits) : '—';
}

export default function Performance({ t }) {
  const [arch, setArch] = useState('');
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    getModelPerformance(arch)
      .then((res) => {
        if (!cancelled) {
          setData(res);
          setError('');
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setData(null);
          setError(err.message || t('error'));
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [arch]);

  const models = (data && data.available_models) || [];
  const training = (data && data.training) || {};

  return (
    <>
      <h2 style={{ marginTop: 0 }}>{t('performanceTitle')}</h2>

      <div className="card">
        <div className="chips" style={{ marginBottom: 0 }}>
          {['', 'cnn', 'mobilenet', 'efficientnet'].map((value) => {
            const info = models.find((m) => m.architecture === value);
            const label = value === '' ? t('activeModel') : value;
            return (
              <button
                key={value || 'active'}
                type="button"
                className={`chip ${arch === value ? 'active' : ''}`}
                onClick={() => setArch(value)}
                disabled={value !== '' && info && !info.available}
                title={info && !info.available ? t('notAvailable') : label}
              >
                {label}
                {info && info.available && info.test_accuracy != null ? ` (${pct(info.test_accuracy)})` : ''}
              </button>
            );
          })}
        </div>
      </div>

      {loading && <div className="loading">{t('loading')}</div>}
      {error && <div className="error-box">{error}</div>}

      {data && !loading && (
        <>
          <div className="grid four" style={{ marginBottom: 16 }}>
            <Stat label={t('accuracy')} value={pct(data.accuracy)} />
            <Stat label={t('top3')} value={pct(data.top3_accuracy)} />
            <Stat label={t('precision')} value={num(data.precision_macro)} />
            <Stat label={t('recall')} value={num(data.recall_macro)} />
            <Stat label={t('f1')} value={num(data.f1_macro)} />
            <Stat label={t('samples')} value={data.num_samples ?? '—'} />
            <Stat label={t('split')} value={data.split || '—'} />
            <Stat label={t('epochsRun')} value={training.epochs_run ?? '—'} />
          </div>

          <div className="card">
            <h2>{t('evalInfo')}</h2>
            <p className="muted small" style={{ marginTop: 0 }}>
              {t('architecture')}: <strong>{data.architecture}</strong> · {t('activeModel')}: <strong>{data.active_architecture}</strong>
              {data.evaluated_at ? ` · ${data.evaluated_at}` : ''}
            </p>
            <p className="small" style={{ marginBottom: 0 }}>
              {t('trainTime')}: {training.timings_seconds
                ? Math.round((training.timings_seconds.head_training_seconds || 0) + (training.timings_seconds.fine_tune_seconds || 0))
                : '—'}
              {' · '}{t('params')}: {training.trainable_parameters != null ? Number(training.trainable_parameters).toLocaleString() : '—'}
              {' · '}{t('best_val_accuracy') || 'Best validation accuracy'}: {pct(training.best_val_accuracy)}
            </p>
          </div>

          {(data.comparison || []).length > 0 && (
            <div className="card">
              <h2>{t('comparison')}</h2>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>{t('architecture')}</th>
                      <th>{t('accuracy')}</th>
                      <th>{t('top3')}</th>
                      <th>{t('precision')}</th>
                      <th>{t('recall')}</th>
                      <th>{t('f1')}</th>
                      <th>{t('samples')}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.comparison.map((row) => (
                      <tr key={row.architecture}>
                        <td><strong>{row.architecture}</strong>{row.architecture === data.active_architecture ? ' ★' : ''}</td>
                        <td>{pct(row.test_accuracy)}</td>
                        <td>{pct(row.top3_accuracy)}</td>
                        <td>{num(row.precision_macro)}</td>
                        <td>{num(row.recall_macro)}</td>
                        <td>{num(row.f1_macro)}</td>
                        <td>{row.test_samples}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          <div className="grid two figures">
            <div className="card">
              <h2>{t('trainingCurves')}</h2>
              {data.figures && data.figures.training_curves && (
                <img src={figureUrl(data.figures.training_curves)} alt="Training curves" />
              )}
            </div>
            <div className="card">
              <h2>{t('confusionMatrix')}</h2>
              {data.figures && data.figures.confusion_matrix && (
                <img src={figureUrl(data.figures.confusion_matrix)} alt="Confusion matrix" />
              )}
            </div>
          </div>

          {(data.per_class || []).length > 0 && (
            <div className="card">
              <h2>{t('perClass')}</h2>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>{t('classCol')}</th>
                      <th>{t('precision')}</th>
                      <th>{t('recall')}</th>
                      <th>{t('f1')}</th>
                      <th>{t('samples')}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.per_class.map((row) => (
                      <tr key={row.class}>
                        <td>{row.class}</td>
                        <td>{num(row.precision, 3)}</td>
                        <td>{num(row.recall, 3)}</td>
                        <td>{num(row.f1_score, 3)}</td>
                        <td>{row.support}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {data.dataset && (
            <div className="card">
              <h2>{t('datasetInfo')}</h2>
              <p className="small" style={{ marginBottom: 0 }}>
                {data.dataset.num_classes} classes · {data.dataset.num_crops} crops ·{' '}
                train {data.dataset.images.train} / validation {data.dataset.images.validation} / test {data.dataset.images.test} images
                {data.dataset.exact_duplicates_removed ? ` · ${data.dataset.exact_duplicates_removed} duplicates removed` : ''}
              </p>
            </div>
          )}
        </>
      )}
    </>
  );
}
