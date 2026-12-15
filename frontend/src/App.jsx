import React, { useEffect, useState, useCallback } from 'react';
import {
  Zap, Activity, ShieldCheck, ShieldAlert, BarChart3,
  Sparkles, RefreshCw, AlertTriangle, Layers, Cpu, CheckCircle2
} from 'lucide-react';
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip,
  CartesianGrid, Cell, ReferenceLine, LineChart, Line, Legend
} from 'recharts';

const API_BASE = 'http://localhost:8000';

const FEATURE_CONTROLS = [
  { key: 'blk_temp_mean', label: 'Block Mean Temp', unit: '°C', min: -5, max: 55, step: 0.5 },
  { key: 'blk_humidity_mean', label: 'Relative Humidity', unit: '%', min: 0, max: 100, step: 1 },
  { key: 'lf_7d_mean', label: '7-Day Mean Load Factor', unit: 'pu', min: 0, max: 2, step: 0.01 },
  { key: 'complaints_snap', label: '00:00 Complaints Snapshot', unit: 'cnt', min: 0, max: 100, step: 1 },
  { key: 'trips_7d_count', label: 'Prior 7-Day Trips', unit: 'cnt', min: 0, max: 25, step: 1 },
  { key: 'hours_since_last_trip', label: 'Hours Since Last Trip', unit: 'hr', min: 0, max: 200, step: 1 },
];

export default function App() {
  const [activeTab, setActiveTab] = useState('predict');
  const [meta, setMeta] = useState(null);
  const [errorMsg, setErrorMsg] = useState('');
  const [loadingMeta, setLoadingMeta] = useState(true);

  const [selectedModel, setSelectedModel] = useState('LightGBM');
  const [threshold, setThreshold] = useState(0.5);
  const [feederId, setFeederId] = useState('F01');
  const [date, setDate] = useState('');
  const [block, setBlock] = useState(2);

  const [rowMeta, setRowMeta] = useState(null);
  const [originalEditable, setOriginalEditable] = useState(null);
  const [inputs, setInputs] = useState({
    blk_temp_mean: 35,
    blk_humidity_mean: 55,
    lf_7d_mean: 0.45,
    complaints_snap: 2,
    trips_7d_count: 1,
    hours_since_last_trip: 72,
    is_holiday: 0,
    ramadan: 0,
  });

  const [useCustomTree, setUseCustomTree] = useState(false);
  const [customDepth, setCustomDepth] = useState(6);
  const [customEstimators, setCustomEstimators] = useState(100);

  const [predResult, setPredResult] = useState(null);
  const [predicting, setPredicting] = useState(false);

  // 1. Load metadata & comparison benchmark from FastAPI
  useEffect(() => {
    (async () => {
      try {
        const res = await fetch(`${API_BASE}/api/meta`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        setMeta(data);
        setSelectedModel(data.final_model_name);
        setThreshold(Number(data.threshold.toFixed(2)));
        const p = data.presets?.summer_peak;
        if (p) {
          setFeederId(p.feeder_id);
          setDate(p.date);
          setBlock(p.block);
        } else if (data.feeders?.length && data.dates?.length) {
          setFeederId(data.feeders[0]);
          setDate(data.dates[0]);
        }
      } catch (err) {
        setErrorMsg(`Cannot reach Python backend at ${API_BASE}: ${err.message}. Start FastAPI with: uvicorn backend.api:app --port 8000`);
      } finally {
        setLoadingMeta(false);
      }
    })();
  }, []);

  // 2. Fetch real test row features when feeder/date/block changes
  useEffect(() => {
    if (!feederId || !date) return;
    (async () => {
      try {
        const res = await fetch(`${API_BASE}/api/row?feeder_id=${encodeURIComponent(feederId)}&date=${encodeURIComponent(date)}&block=${block}`);
        if (!res.ok) return;
        const data = await res.json();
        setRowMeta(data);
        setOriginalEditable(data.editable);
        setInputs(data.editable);
      } catch {
        // handled by main banner
      }
    })();
  }, [feederId, date, block]);

  const isHypothetical = Boolean(
    originalEditable &&
    Object.keys(originalEditable).some((k) => Math.abs(Number(inputs[k]) - Number(originalEditable[k])) > 1e-6)
  );

  // 3. Run real model inference + SHAP + Reliability check
  const runInference = useCallback(async () => {
    if (!meta || !feederId || !date) return;
    setPredicting(true);
    setErrorMsg('');
    try {
      const payload = {
        model_name: selectedModel,
        threshold,
        feeder_id: feederId,
        date,
        block,
        overrides: inputs,
        is_hypothetical: isHypothetical,
        custom_max_depth: useCustomTree && (selectedModel === 'Decision Tree' || selectedModel === 'Random Forest') ? customDepth : null,
        custom_n_estimators: useCustomTree && selectedModel === 'Random Forest' ? customEstimators : null,
      };
      const res = await fetch(`${API_BASE}/api/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      setPredResult(data);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setPredicting(false);
    }
  }, [meta, selectedModel, threshold, feederId, date, block, inputs, useCustomTree, customDepth, customEstimators]);

  useEffect(() => {
    if (meta && rowMeta) {
      const t = setTimeout(() => { runInference(); }, 120);
      return () => clearTimeout(t);
    }
  }, [meta, rowMeta, selectedModel, threshold, inputs, useCustomTree, customDepth, customEstimators, runInference]);

  const applyPreset = (presetKey) => {
    const p = meta?.presets?.[presetKey];
    if (!p) return;
    setFeederId(p.feeder_id);
    setDate(p.date);
    setBlock(p.block);
  };

  const handleInputChange = (key, rawVal, min, max) => {
    const num = Number(rawVal);
    if (Number.isNaN(num)) return;
    setInputs((prev) => ({ ...prev, [key]: Math.max(min, Math.min(max, num)) }));
  };

  if (loadingMeta) {
    return (
      <div className="min-h-screen bg-[#faf3e4] text-[#141110] flex items-center justify-center font-mono text-sm">
        Loading AIC354 FEEDER-24 models &amp; evaluation artifacts...
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-[#faf3e4] text-[#141110] font-sans">
      {/* TOP NAVIGATION BAR */}
      <header className="sticky top-0 z-30 bg-[#141110] text-[#faf3e4] border-b border-white/10 px-4 sm:px-8 py-3.5">
        <div className="max-w-7xl mx-auto flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-[#ef4a23] flex items-center justify-center text-white shadow">
              <Zap className="w-5 h-5" />
            </div>
            <div>
              <div className="font-bold tracking-tight text-base sm:text-lg leading-none">
                FEEDER-24 <span className="text-[#ffd46e] font-mono text-xs ml-1.5">AIC354 · FA24-BSE-180</span>
              </div>
              <div className="text-[11px] text-[#faf3e4]/65 mt-0.5">
                Supervised Unplanned Trip Classification, Quantitative SHAP &amp; Prediction-Reliability System
              </div>
            </div>
          </div>

          <nav className="flex flex-wrap items-center gap-1.5 bg-white/10 p-1 rounded-xl">
            {[
              { id: 'predict', label: '1. Predictor & SHAP', icon: Activity },
              { id: 'reliability', label: '2. Reliability (C2)', icon: ShieldCheck },
              { id: 'benchmark', label: '3. 6-Model Benchmark', icon: BarChart3 },
              { id: 'shap_global', label: '4. SHAP Validation (C1)', icon: Sparkles },
              { id: 'reused', label: '5. Reused Control Room', icon: Layers },
            ].map((tab) => {
              const Icon = tab.icon;
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition-all cursor-pointer ${
                    active ? 'bg-[#ffd46e] text-[#141110]' : 'text-[#faf3e4]/80 hover:text-white'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  <span>{tab.label}</span>
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 sm:px-8 py-6 space-y-6">
        {errorMsg && (
          <div className="bg-[#fef2f2] border border-[#ef4a23] text-[#991b1b] rounded-2xl p-4 text-xs font-mono flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0 text-[#ef4a23]" />
            <span>{errorMsg}</span>
          </div>
        )}

        {/* GLOBAL MODEL & THRESHOLD CONTROL STRIP */}
        {meta && (
          <section className="bg-white rounded-2xl border border-[#141110]/12 p-4 sm:p-5 shadow-sm flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-4">
              <div>
                <label className="block text-[11px] font-mono uppercase tracking-wider text-[#141110]/60 mb-1">
                  Active Trained Classifier (6 Algorithms)
                </label>
                <select
                  value={selectedModel}
                  onChange={(e) => setSelectedModel(e.target.value)}
                  className="px-3.5 py-2 rounded-xl bg-[#faf3e4] border border-[#141110]/20 text-xs font-semibold text-[#141110] outline-none"
                >
                  {meta.comparison.map((m) => (
                    <option key={m.Model} value={m.Model}>
                      {m.Model} — PR-AUC: {m.PR_AUC.toFixed(3)} | ROC-AUC: {m.ROC_AUC.toFixed(3)} | F1: {m.F1.toFixed(3)}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-[11px] font-mono uppercase tracking-wider text-[#141110]/60 mb-1">
                  Decision Threshold τ: <strong className="text-[#ef4a23]">{threshold.toFixed(2)}</strong>
                  <span className="ml-1.5 text-[#141110]/50">(Val-locked: {meta.threshold.toFixed(3)})</span>
                </label>
                <div className="flex items-center gap-2">
                  <input
                    type="range"
                    min={0.05}
                    max={0.85}
                    step={0.01}
                    value={threshold}
                    onChange={(e) => setThreshold(Number(e.target.value))}
                    className="w-44 accent-[#ef4a23] cursor-pointer"
                  />
                  <button
                    type="button"
                    onClick={() => setThreshold(Number(meta.threshold.toFixed(2)))}
                    className="px-2 py-1 rounded-md bg-[#faf3e4] border border-[#141110]/15 text-[10px] font-mono cursor-pointer hover:bg-[#ffd46e]/40"
                  >
                    Val τ
                  </button>
                </div>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <span className="text-[11px] font-mono text-[#141110]/60 mr-1">Real Test Presets (May–Jun 2026):</span>
              <button
                type="button"
                onClick={() => applyPreset('summer_peak')}
                className="px-3 py-1.5 rounded-lg bg-[#ef4a23]/10 hover:bg-[#ef4a23]/20 text-[#ef4a23] text-xs font-semibold cursor-pointer"
              >
                Summer Peak
              </button>
              <button
                type="button"
                onClick={() => applyPreset('high_complaints')}
                className="px-3 py-1.5 rounded-lg bg-[#ffd46e]/45 hover:bg-[#ffd46e]/70 text-[#141110] text-xs font-semibold cursor-pointer"
              >
                High Complaints
              </button>
              <button
                type="button"
                onClick={() => applyPreset('cool_baseline')}
                className="px-3 py-1.5 rounded-lg bg-[#b9c48a]/35 hover:bg-[#b9c48a]/55 text-[#141110] text-xs font-semibold cursor-pointer"
              >
                Cool Baseline
              </button>
            </div>
          </section>
        )}

        {/* ================================================================
            TAB 1: LIVE PREDICTOR (PART B) + LOCAL SHAP (PART C1)
            ================================================================ */}
        {activeTab === 'predict' && meta && (
          <div className="grid lg:grid-cols-12 gap-6 items-start">
            {/* Left Column: Row Selector + Validated Feature Sliders */}
            <div className="lg:col-span-5 bg-white rounded-2xl border border-[#141110]/12 p-5 shadow-sm space-y-4">
              <div className="flex items-center justify-between border-b border-[#141110]/10 pb-3">
                <div>
                  <h2 className="font-bold text-base">Feeder Block Telemetry</h2>
                  <p className="text-xs text-[#141110]/65">Untouched Test Window (May–Jun 2026)</p>
                </div>
                {rowMeta && (
                  <span className="px-2.5 py-1 rounded-md bg-[#faf3e4] font-mono text-[11px]">
                    {rowMeta.grid_station} · {rowMeta.category} · {rowMeta.capacity_mw} MW
                  </span>
                )}
              </div>

              <div className="grid grid-cols-3 gap-2">
                <div>
                  <label className="block text-[10px] font-mono uppercase text-[#141110]/60 mb-1">Feeder</label>
                  <select
                    value={feederId}
                    onChange={(e) => setFeederId(e.target.value)}
                    className="w-full px-2.5 py-1.5 rounded-lg bg-[#faf3e4] border border-[#141110]/20 text-xs font-semibold"
                  >
                    {meta.feeders.map((f) => <option key={f} value={f}>{f}</option>)}
                  </select>
                </div>
                <div>
                  <label className="block text-[10px] font-mono uppercase text-[#141110]/60 mb-1">Date</label>
                  <select
                    value={date}
                    onChange={(e) => setDate(e.target.value)}
                    className="w-full px-2.5 py-1.5 rounded-lg bg-[#faf3e4] border border-[#141110]/20 text-xs font-semibold"
                  >
                    {meta.dates.map((d) => <option key={d} value={d}>{d}</option>)}
                  </select>
                </div>
                <div>
                  <label className="block text-[10px] font-mono uppercase text-[#141110]/60 mb-1">6h Block</label>
                  <select
                    value={block}
                    onChange={(e) => setBlock(Number(e.target.value))}
                    className="w-full px-2.5 py-1.5 rounded-lg bg-[#faf3e4] border border-[#141110]/20 text-xs font-semibold"
                  >
                    <option value={0}>0 (00-06)</option>
                    <option value={1}>1 (06-12)</option>
                    <option value={2}>2 (12-18)</option>
                    <option value={3}>3 (18-24)</option>
                  </select>
                </div>
              </div>

              <div className="space-y-3.5 pt-1">
                {FEATURE_CONTROLS.map((f) => (
                  <div key={f.key} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <label className="font-semibold">{f.label}</label>
                      <div className="flex items-center gap-1.5">
                        <input
                          type="number"
                          min={f.min}
                          max={f.max}
                          step={f.step}
                          value={inputs[f.key]}
                          onChange={(e) => handleInputChange(f.key, e.target.value, f.min, f.max)}
                          className="w-20 px-2 py-1 rounded-md bg-[#faf3e4] border border-[#141110]/20 font-mono text-xs text-right font-semibold"
                        />
                        <span className="font-mono text-[11px] text-[#141110]/60 w-6">{f.unit}</span>
                      </div>
                    </div>
                    <input
                      type="range"
                      min={f.min}
                      max={f.max}
                      step={f.step}
                      value={inputs[f.key]}
                      onChange={(e) => handleInputChange(f.key, e.target.value, f.min, f.max)}
                      className="w-full accent-[#141110] cursor-pointer"
                    />
                  </div>
                ))}

                <div className="grid grid-cols-2 gap-3 pt-1">
                  <label className="flex items-center justify-between px-3 py-2 rounded-xl bg-[#faf3e4] text-xs font-semibold cursor-pointer">
                    <span>Public Holiday</span>
                    <input
                      type="checkbox"
                      checked={Boolean(inputs.is_holiday)}
                      onChange={(e) => setInputs((p) => ({ ...p, is_holiday: e.target.checked ? 1 : 0 }))}
                      className="accent-[#ef4a23]"
                    />
                  </label>
                  <label className="flex items-center justify-between px-3 py-2 rounded-xl bg-[#faf3e4] text-xs font-semibold cursor-pointer">
                    <span>Ramadan</span>
                    <input
                      type="checkbox"
                      checked={Boolean(inputs.ramadan)}
                      onChange={(e) => setInputs((p) => ({ ...p, ramadan: e.target.checked ? 1 : 0 }))}
                      className="accent-[#ef4a23]"
                    />
                  </label>
                </div>
              </div>

              {(selectedModel === 'Decision Tree' || selectedModel === 'Random Forest') && (
                <div className="p-3.5 rounded-xl bg-[#faf3e4] border border-[#141110]/15 space-y-2.5">
                  <label className="flex items-center justify-between text-xs font-bold cursor-pointer">
                    <span className="flex items-center gap-1.5"><Cpu className="w-3.5 h-3.5 text-[#ef4a23]" /> Live Tree Hyperparameter Override</span>
                    <input type="checkbox" checked={useCustomTree} onChange={(e) => setUseCustomTree(e.target.checked)} className="accent-[#ef4a23]" />
                  </label>
                  {useCustomTree && (
                    <div className="space-y-2 text-xs">
                      <div className="flex justify-between"><span>max_depth</span><span className="font-mono font-bold">{customDepth}</span></div>
                      <input type="range" min={2} max={14} value={customDepth} onChange={(e) => setCustomDepth(Number(e.target.value))} className="w-full accent-[#ef4a23]" />
                      {selectedModel === 'Random Forest' && (
                        <>
                          <div className="flex justify-between"><span>n_estimators</span><span className="font-mono font-bold">{customEstimators}</span></div>
                          <input type="range" min={50} max={200} step={25} value={customEstimators} onChange={(e) => setCustomEstimators(Number(e.target.value))} className="w-full accent-[#ef4a23]" />
                        </>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Right Column: Trip Probability + Live Test Confusion Matrix + SHAP Waterfall */}
            <div className="lg:col-span-7 space-y-6">
              {predResult && (
                <>
                  {/* Prediction Card */}
                  <div className={`rounded-2xl p-6 border-2 transition-colors ${predResult.trip_flag === 1 ? 'bg-[#fef2f2] border-[#ef4a23]' : 'bg-white border-[#141110]/15'}`}>
                    <div className="flex flex-wrap items-start justify-between gap-4">
                      <div>
                        <div className="font-mono text-xs uppercase tracking-wider text-[#141110]/60">
                          Unplanned Trip Probability ({predResult.model_name})
                        </div>
                        <div className="text-4xl sm:text-5xl font-extrabold tracking-tight mt-1">
                          {(predResult.trip_prob * 100).toFixed(1)}<span className="text-xl font-mono font-normal">%</span>
                        </div>
                        <div className="mt-1.5 text-xs font-mono text-[#141110]/70">
                          {predResult.is_hypothetical ? (
                            <span className="text-[#ef4a23] font-semibold">Hypothetical Edited Scenario (Ground truth unknown; no single-row confusion matrix)</span>
                          ) : (
                            <>Ground Truth (this test block): <strong>{predResult.actual_trip === 1 ? 'TRIP OCCURRED (1)' : 'NO TRIP (0)'}</strong></>
                          )}
                        </div>
                      </div>

                      <div className="flex flex-col items-end gap-2">
                        <div className={`px-3.5 py-2 rounded-xl flex items-center gap-2 text-xs font-bold ${predResult.trip_flag === 1 ? 'bg-[#ef4a23] text-white' : 'bg-[#b9c48a]/45 text-[#141110]'}`}>
                          {predResult.trip_flag === 1 ? <AlertTriangle className="w-4 h-4" /> : <CheckCircle2 className="w-4 h-4 text-[#15803d]" />}
                          <span>{predResult.trip_flag === 1 ? `TRIP ALERT (prob ≥ ${threshold.toFixed(2)})` : `NORMAL (prob < ${threshold.toFixed(2)})`}</span>
                        </div>
                        <button
                          type="button"
                          onClick={() => setActiveTab('reliability')}
                          className={`px-3 py-1 rounded-lg font-mono text-[11px] font-bold cursor-pointer ${
                            predResult.reliability.badge === 'Reliable'
                              ? 'bg-[#dcfce7] text-[#166534]'
                              : predResult.reliability.badge === 'Caution'
                              ? 'bg-[#fef3c7] text-[#92400e]'
                              : 'bg-[#fee2e2] text-[#991b1b]'
                          }`}
                        >
                          Reliability Badge: {predResult.reliability.badge} ({predResult.reliability.n_signals} signals) →
                        </button>
                      </div>
                    </div>

                    <div className="mt-5 space-y-1.5">
                      <div className="flex justify-between font-mono text-xs">
                        <span>Predicted Probability vs Threshold τ = {threshold.toFixed(2)}</span>
                        <span>{predicting ? 'Updating...' : 'Live Python Inference'}</span>
                      </div>
                      <div className="relative h-3 w-full rounded-full bg-[#141110]/10 overflow-hidden">
                        <div
                          className="h-full rounded-full transition-all duration-300"
                          style={{
                            width: `${Math.min(100, predResult.trip_prob * 100)}%`,
                            backgroundColor: predResult.trip_flag === 1 ? '#ef4a23' : '#141110',
                          }}
                        />
                        <div
                          className="absolute top-0 bottom-0 w-0.5 bg-[#141110]"
                          style={{ left: `${threshold * 100}%` }}
                          title={`Threshold τ = ${threshold}`}
                        />
                      </div>
                    </div>
                  </div>

                  {/* Live Validation Metrics + Confusion Matrix (Rule 1: Threshold tuning on Validation ONLY) */}
                  <div className="bg-white rounded-2xl border border-[#141110]/12 p-5 shadow-sm grid sm:grid-cols-2 gap-4 items-center">
                    <div className="space-y-3">
                      <div className="font-mono text-[11px] uppercase text-[#141110]/60">
                        Validation Set Metrics @ τ = {threshold.toFixed(2)} (Test Set Locked)
                      </div>
                      <div className="grid grid-cols-3 gap-2">
                        <div className="p-3 rounded-xl bg-[#faf3e4]">
                          <div className="text-[10px] font-mono text-[#141110]/60">Val Precision</div>
                          <div className="text-lg font-extrabold">{predResult.val_metrics_at_thr.precision.toFixed(3)}</div>
                        </div>
                        <div className="p-3 rounded-xl bg-[#faf3e4]">
                          <div className="text-[10px] font-mono text-[#141110]/60">Val Recall</div>
                          <div className="text-lg font-extrabold">{predResult.val_metrics_at_thr.recall.toFixed(3)}</div>
                        </div>
                        <div className="p-3 rounded-xl bg-[#faf3e4]">
                          <div className="text-[10px] font-mono text-[#141110]/60">Val F1-Score</div>
                          <div className="text-lg font-extrabold text-[#ef4a23]">{predResult.val_metrics_at_thr.f1.toFixed(3)}</div>
                        </div>
                      </div>
                    </div>

                    <div>
                      <div className="font-mono text-[11px] uppercase text-[#141110]/60 mb-2">
                        Validation Confusion Matrix (Mar–Apr 2026, N = 9,760)
                      </div>
                      <div className="grid grid-cols-2 gap-2 text-center font-mono text-xs">
                        <div className="p-2.5 rounded-xl bg-[#b9c48a]/30">TN: <strong>{predResult.val_metrics_at_thr.confusion_matrix[0][0]}</strong></div>
                        <div className="p-2.5 rounded-xl bg-[#ffd46e]/40">FP: <strong>{predResult.val_metrics_at_thr.confusion_matrix[0][1]}</strong></div>
                        <div className="p-2.5 rounded-xl bg-[#ffd46e]/40">FN: <strong>{predResult.val_metrics_at_thr.confusion_matrix[1][0]}</strong></div>
                        <div className="p-2.5 rounded-xl bg-[#ef4a23]/20">TP: <strong>{predResult.val_metrics_at_thr.confusion_matrix[1][1]}</strong></div>
                      </div>
                    </div>
                  </div>

                  {/* Part C1: Local SHAP Attribution */}
                  <div className="bg-white rounded-2xl border border-[#141110]/12 p-5 shadow-sm space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#141110]/10 pb-3">
                      <div>
                        <div className="inline-flex items-center gap-1.5 text-[11px] font-mono uppercase text-[#ef4a23] font-semibold">
                          <Sparkles className="w-3.5 h-3.5" /> Part C1 · Local SHAP Feature Contributions
                        </div>
                        <h3 className="font-bold text-base mt-0.5">{predResult.shap.method}</h3>
                      </div>
                      <span className="font-mono text-[11px] px-2.5 py-1 rounded-md bg-[#faf3e4]">
                        Base E[f(X)] = {predResult.shap.base_value}
                      </span>
                    </div>

                    <div className="h-64">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={predResult.shap.top_contributions} layout="vertical" margin={{ top: 5, right: 24, left: 20, bottom: 5 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="rgba(20,17,16,0.08)" />
                          <XAxis type="number" tick={{ fontSize: 11, fill: '#141110' }} />
                          <YAxis type="category" dataKey="feature" width={155} tick={{ fontSize: 11, fill: '#141110' }} />
                          <Tooltip formatter={(v) => [`${v > 0 ? '+' : ''}${v}`, 'SHAP (log-odds)']} />
                          <ReferenceLine x={0} stroke="#141110" strokeWidth={1.5} />
                          <Bar dataKey="shap_value" radius={[4, 4, 4, 4]}>
                            {predResult.shap.top_contributions.map((entry, idx) => (
                              <Cell key={idx} fill={entry.shap_value >= 0 ? '#ef4a23' : '#0284c7'} />
                            ))}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </>
              )}
            </div>
          </div>
        )}

        {/* ================================================================
            TAB 2: PART C2 — PREDICTION-RELIABILITY CHECKER
            ================================================================ */}
        {activeTab === 'reliability' && meta && (
          <div className="space-y-6">
            {predResult && (
              <div className="bg-white rounded-2xl border border-[#141110]/12 p-5 shadow-sm space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#141110]/10 pb-3">
                  <div>
                    <div className="text-[11px] font-mono uppercase text-[#ef4a23] font-semibold">Part C2 · Three-Signal Reliability Audit</div>
                    <h2 className="font-bold text-lg">Selected Row ({feederId} · {date} · Block {block})</h2>
                  </div>
                  <span className={`px-4 py-1.5 rounded-xl font-mono text-sm font-bold ${
                    predResult.reliability.badge === 'Reliable' ? 'bg-[#dcfce7] text-[#166534]'
                    : predResult.reliability.badge === 'Caution' ? 'bg-[#fef3c7] text-[#92400e]'
                    : 'bg-[#fee2e2] text-[#991b1b]'
                  }`}>
                    {predResult.reliability.badge.toUpperCase()} ({predResult.reliability.n_signals} / 3 Signals Triggered)
                  </span>
                </div>

                <div className="grid md:grid-cols-3 gap-4">
                  <div className={`p-4 rounded-xl border ${predResult.reliability.sig_ood ? 'bg-[#fef2f2] border-[#ef4a23]' : 'bg-[#faf3e4] border-[#141110]/15'}`}>
                    <div className="font-mono text-[11px] uppercase text-[#141110]/60">Signal 1: Isolation Forest OOD</div>
                    <div className="text-2xl font-extrabold mt-1">{predResult.reliability.ood_score}</div>
                    <div className="text-xs font-mono mt-1">
                      Val 5th-pct cutoff: {predResult.reliability.ood_caution_thr} · <strong>{predResult.reliability.sig_ood ? 'OOD FLAGGED' : 'IN-DISTRIBUTION'}</strong>
                    </div>
                  </div>
                  <div className={`p-4 rounded-xl border ${predResult.reliability.sig_disagree ? 'bg-[#fef2f2] border-[#ef4a23]' : 'bg-[#faf3e4] border-[#141110]/15'}`}>
                    <div className="font-mono text-[11px] uppercase text-[#141110]/60">Signal 2: 6-Model Prob Std</div>
                    <div className="text-2xl font-extrabold mt-1">{predResult.reliability.model_std}</div>
                    <div className="text-xs font-mono mt-1">
                      Val 90th-pct cutoff: {predResult.reliability.sigma_thr} · <strong>{predResult.reliability.sig_disagree ? 'HIGH DISAGREEMENT' : 'CONSENSUS'}</strong>
                    </div>
                  </div>
                  <div className={`p-4 rounded-xl border ${predResult.reliability.sig_margin ? 'bg-[#fef2f2] border-[#ef4a23]' : 'bg-[#faf3e4] border-[#141110]/15'}`}>
                    <div className="font-mono text-[11px] uppercase text-[#141110]/60">Signal 3: Margin |p - τ|</div>
                    <div className="text-2xl font-extrabold mt-1">{predResult.reliability.dist_to_thr}</div>
                    <div className="text-xs font-mono mt-1">
                      Delta δ = {predResult.reliability.delta_thr} · <strong>{predResult.reliability.sig_margin ? 'BORDERLINE' : 'CLEAR MARGIN'}</strong>
                    </div>
                  </div>
                </div>
              </div>
            )}

            <div className="grid lg:grid-cols-2 gap-6">
              <div className="bg-white rounded-2xl border border-[#141110]/12 p-5 shadow-sm space-y-3">
                <h3 className="font-bold text-base">Test Set Coverage &amp; Cohort Breakdown (Checks 1–3)</h3>
                <div className="grid grid-cols-3 gap-3 text-center">
                  {Object.entries(meta.c2_reliability.coverage).map(([k, v]) => (
                    <div key={k} className="p-3 rounded-xl bg-[#faf3e4]">
                      <div className="text-[11px] font-mono text-[#141110]/60">{k}</div>
                      <div className="text-xl font-extrabold">{v}%</div>
                    </div>
                  ))}
                </div>
                <table className="w-full text-xs text-left border-collapse mt-2">
                  <thead>
                    <tr className="border-b border-[#141110]/15 font-mono text-[11px] text-[#141110]/60">
                      <th className="py-2">Cohort</th><th>N</th><th>Pos / Neg</th><th>Cal Brier ↓</th><th>PR-AUC ↑</th><th>F1 ↑</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[
                      { label: 'Reliable (0 signals)', d: meta.c2_reliability.reliable, cls: 'text-[#15803d]' },
                      { label: 'Caution (1 signal)', d: meta.c2_reliability.caution, cls: 'text-[#b45309]' },
                      { label: 'Unreliable (2-3 / OOD)', d: meta.c2_reliability.unreliable, cls: 'text-[#ef4a23]' },
                      { label: 'Combined Flagged', d: meta.c2_reliability.flagged, cls: 'text-[#991b1b]' },
                    ].map((row) => (
                      <tr key={row.label} className="border-b border-[#141110]/10">
                        <td className={`py-2 font-semibold ${row.cls}`}>{row.label}</td>
                        <td className="font-mono">{row.d.count}</td>
                        <td className="font-mono">{row.d.positives} / {row.d.negatives}</td>
                        <td className="font-mono">{row.d.brier_cal}</td>
                        <td className="font-mono">{row.d.pr_auc ?? '—'}</td>
                        <td className="font-mono">{row.d.f1}</td>
                      </tr>
                    ))}
                    <tr>
                      <td className="py-2 text-[#141110]/65">Random-Flag Control (Cal Brier)</td>
                      <td>—</td><td>—</td>
                      <td className="font-mono">{meta.c2_reliability.random_control.rel_brier_cal} vs {meta.c2_reliability.random_control.flg_brier_cal}</td>
                      <td>—</td><td>—</td>
                    </tr>
                  </tbody>
                </table>
                <div className="text-[11px] font-mono text-[#141110]/65 pt-1">
                  IsolationForest score direction (higher=inlier): Train mean {meta.c2_reliability.ood_direction_check.train_mean} &gt; Val 5% {meta.c2_reliability.ood_direction_check.val_5pct_caution} &gt; Val 1% {meta.c2_reliability.ood_direction_check.val_1pct_extreme}.
                </div>
              </div>

              <div className="bg-white rounded-2xl border border-[#141110]/12 p-5 shadow-sm space-y-4">
                <div>
                  <h3 className="font-bold text-base mb-2">Check 4: Monthly Flag Rate vs. Summer Trip Surge (Nov 2025 – Jun 2026)</h3>
                  <div className="h-52">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={meta.c2_reliability.monthly_tracking}>
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(20,17,16,0.08)" />
                        <XAxis dataKey="month" tick={{ fontSize: 11 }} />
                        <YAxis tick={{ fontSize: 11 }} unit="%" />
                        <Tooltip />
                        <Legend />
                        <Line type="monotone" dataKey="flag_rate_pct" name="Reliability Flagged (%)" stroke="#f59e0b" strokeWidth={2.5} />
                        <Line type="monotone" dataKey="trip_rate_pct" name="Actual Trip Rate (%)" stroke="#ef4a23" strokeWidth={2.5} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
                <div className="overflow-x-auto">
                  <div className="font-mono text-[11px] uppercase text-[#141110]/60 mb-1">
                    Rule 6: Validation Calibration Comparability Audit (Raw Balanced → Train-CV Platt Calibrated)
                  </div>
                  <table className="w-full text-[11px] text-left border-collapse">
                    <thead>
                      <tr className="border-b border-[#141110]/15 font-mono text-[#141110]/60">
                        <th className="py-1.5">Model</th><th>Raw Mean</th><th>Raw Brier</th><th>Cal Mean</th><th>Cal Brier ↓</th><th>Cal ECE ↓</th>
                      </tr>
                    </thead>
                    <tbody>
                      {meta.c2_reliability.calibration_audit.map((ca) => (
                        <tr key={ca.Model} className="border-b border-[#141110]/10">
                          <td className="py-1.5 font-semibold">{ca.Model}</td>
                          <td className="font-mono">{ca.Raw_Mean_Prob}</td>
                          <td className="font-mono">{ca.Raw_Brier}</td>
                          <td className="font-mono">{ca.Cal_Mean_Prob}</td>
                          <td className="font-mono font-bold text-[#15803d]">{ca.Cal_Brier}</td>
                          <td className="font-mono">{ca.Cal_ECE}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* ================================================================
            TAB 3: 6-MODEL BENCHMARK (PART A4 & A5)
            ================================================================ */}
        {activeTab === 'benchmark' && meta && (
          <div className="space-y-6">
            <div className="bg-white rounded-2xl border border-[#141110]/12 p-5 shadow-sm overflow-x-auto">
              <div className="mb-4">
                <h2 className="font-bold text-lg">Untouched Test Set Evaluation (May–Jun 2026 · Random PR-AUC Baseline = {(meta.test_positive_rate * 100).toFixed(2)}%)</h2>
                <p className="text-xs text-[#141110]/65">
                  All 6 distinct algorithms trained on `2025-03-08..2026-02-28` inside scikit-learn Pipelines, tuned &amp; thresholded strictly on `2026-03..04` validation.
                </p>
              </div>
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-[#141110]/15 font-mono text-[11px] uppercase text-[#141110]/60">
                    <th className="py-2.5 px-3">Algorithm</th><th>Family</th><th>PR-AUC ★</th><th>ROC-AUC</th><th>F1</th><th>Precision</th><th>Recall</th><th>Raw Brier</th><th>Cal Brier ↓</th><th>Val τ</th><th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {meta.comparison.map((m) => (
                    <tr key={m.Model} className={`border-b border-[#141110]/10 ${m.Model === selectedModel ? 'bg-[#ffd46e]/35 font-semibold' : ''}`}>
                      <td className="py-2.5 px-3">
                        {m.Model}
                        {m.Selected && <span className="ml-2 px-2 py-0.5 rounded bg-[#141110] text-[#ffd46e] font-mono text-[10px]">Selected</span>}
                      </td>
                      <td className="py-2.5 px-3 text-[#141110]/70">{m.Family}</td>
                      <td className="py-2.5 px-3 font-mono font-bold">{m.PR_AUC.toFixed(4)}</td>
                      <td className="py-2.5 px-3 font-mono">{m.ROC_AUC.toFixed(4)}</td>
                      <td className="py-2.5 px-3 font-mono">{m.F1.toFixed(4)}</td>
                      <td className="py-2.5 px-3 font-mono">{m.Precision.toFixed(4)}</td>
                      <td className="py-2.5 px-3 font-mono">{m.Recall.toFixed(4)}</td>
                      <td className="py-2.5 px-3 font-mono text-[#141110]/65">{m.Brier_Raw.toFixed(4)}</td>
                      <td className="py-2.5 px-3 font-mono font-semibold text-[#15803d]">{m.Brier_Cal.toFixed(4)}</td>
                      <td className="py-2.5 px-3 font-mono">{m.Val_Thr.toFixed(3)}</td>
                      <td className="py-2.5 px-3">
                        <button
                          type="button"
                          onClick={() => { setSelectedModel(m.Model); setActiveTab('predict'); }}
                          className="px-2.5 py-1 rounded-md bg-[#ef4a23] text-white text-[11px] font-semibold cursor-pointer"
                        >
                          Use
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="grid md:grid-cols-2 gap-6">
              <div className="bg-white rounded-2xl border border-[#141110]/12 p-5 shadow-sm">
                <h3 className="font-bold text-sm mb-2">PR-AUC &amp; F1 Score Comparison</h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={meta.comparison}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(20,17,16,0.08)" />
                      <XAxis dataKey="Model" tick={{ fontSize: 10 }} />
                      <YAxis tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend />
                      <Bar dataKey="PR_AUC" name="Test PR-AUC" fill="#ef4a23" radius={[6, 6, 0, 0]} />
                      <Bar dataKey="F1" name="Test F1" fill="#141110" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="bg-white rounded-2xl border border-[#141110]/12 p-5 shadow-sm">
                <h3 className="font-bold text-sm mb-2">PR Curve — Final Selected Model ({meta.final_model_name})</h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={meta.pr_curves[meta.final_model_name]}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(20,17,16,0.08)" />
                      <XAxis dataKey="recall" type="number" domain={[0, 1]} tick={{ fontSize: 11 }} label={{ value: 'Recall', position: 'insideBottom', offset: -2, fontSize: 11 }} />
                      <YAxis dataKey="precision" type="number" domain={[0, 1]} tick={{ fontSize: 11 }} label={{ value: 'Precision', angle: -90, position: 'insideLeft', fontSize: 11 }} />
                      <Tooltip />
                      <Line type="monotone" dataKey="precision" stroke="#15803d" strokeWidth={2.5} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="bg-white rounded-2xl border border-[#141110]/12 p-5 shadow-sm">
                <h3 className="font-bold text-sm mb-2">ROC Curve — Final Selected Model ({meta.final_model_name})</h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={meta.roc_curves[meta.final_model_name]}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(20,17,16,0.08)" />
                      <XAxis dataKey="fpr" type="number" domain={[0, 1]} tick={{ fontSize: 11 }} label={{ value: 'FPR', position: 'insideBottom', offset: -2, fontSize: 11 }} />
                      <YAxis dataKey="tpr" type="number" domain={[0, 1]} tick={{ fontSize: 11 }} label={{ value: 'TPR', angle: -90, position: 'insideLeft', fontSize: 11 }} />
                      <Tooltip />
                      <Line type="monotone" dataKey="tpr" stroke="#ef4a23" strokeWidth={2.5} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* ================================================================
            TAB 4: PART C1 — GLOBAL SHAP & FOUR QUANTITATIVE CHECKS
            ================================================================ */}
        {activeTab === 'shap_global' && meta && (
          <div className="space-y-6">
            <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="bg-white rounded-2xl border border-[#141110]/12 p-4">
                <div className="font-mono text-[11px] uppercase text-[#141110]/60">Check 1: Additivity (Explicit Output Spaces)</div>
                <div className="text-lg font-extrabold mt-1">LGB (log-odds) {meta.c1_shap_checks.additivity_err_lgb.toExponential(1)}</div>
                <div className="text-[11px] font-mono text-[#15803d] mt-1">
                  LR (log-odds) {meta.c1_shap_checks.additivity_err_lr.toExponential(1)} · RF (prob) {meta.c1_shap_checks.additivity_err_rf.toExponential(1)} (&lt; 1e-5)
                </div>
              </div>
              <div className="bg-white rounded-2xl border border-[#141110]/12 p-4">
                <div className="font-mono text-[11px] uppercase text-[#141110]/60">Check 2: Spearman ρ vs Perm</div>
                <div className="text-2xl font-extrabold mt-1">{meta.c1_shap_checks.spearman_rho}</div>
                <div className="text-xs font-mono text-[#141110]/65 mt-1">Validation PR-AUC Importance</div>
              </div>
              <div className="bg-white rounded-2xl border border-[#141110]/12 p-4">
                <div className="font-mono text-[11px] uppercase text-[#141110]/60">Check 3: Drop Top-5 SHAP</div>
                <div className="text-2xl font-extrabold mt-1 text-[#ef4a23]">{meta.c1_shap_checks.drop_top5_pr_auc}</div>
                <div className="text-xs font-mono text-[#141110]/65 mt-1">Base Val PR-AUC: {meta.c1_shap_checks.base_val_pr_auc}</div>
              </div>
              <div className="bg-white rounded-2xl border border-[#141110]/12 p-4">
                <div className="font-mono text-[11px] uppercase text-[#141110]/60">Check 3: Drop 5 Random</div>
                <div className="text-2xl font-extrabold mt-1">{meta.c1_shap_checks.drop_rand5_pr_auc}</div>
                <div className="text-xs font-mono text-[#141110]/65 mt-1">Top-5 removal hurts far more</div>
              </div>
            </div>

            <div className="bg-white rounded-2xl border border-[#141110]/12 p-5 shadow-sm">
              <h3 className="font-bold text-base mb-3">Global Top-12 Mean |SHAP| Drivers (Check 4: Domain Plausibility)</h3>
              <div className="h-80">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={meta.c1_shap_checks.global_top12} layout="vertical" margin={{ left: 30, right: 20 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(20,17,16,0.08)" />
                    <XAxis type="number" tick={{ fontSize: 11 }} />
                    <YAxis type="category" dataKey="feature" width={160} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Bar dataKey="mean_abs_shap" name="Mean |SHAP|" fill="#141110" radius={[0, 6, 6, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        )}

        {/* ================================================================
            TAB 5: REUSED SECONDARY CONTROL ROOM (NON-GRADED)
            ================================================================ */}
        {activeTab === 'reused' && meta && (
          <div className="bg-white rounded-2xl border border-[#141110]/12 p-6 shadow-sm space-y-4">
            <div className="p-3.5 rounded-xl bg-[#ffd46e]/35 border border-[#141110]/15 text-xs font-semibold">
              Secondary Reused Hackathon Modules (Not Graded for AIC354 Part A–C): Task B Demand Forecast &amp; Task C CP-SAT Shedding Schedule from Technoverse 5.0.
            </div>
            {meta.reused_control_room?.available ? (
              <>
                <div className="grid sm:grid-cols-2 gap-4">
                  <div className="p-4 rounded-xl bg-[#faf3e4]">
                    <div className="font-mono text-[11px] uppercase text-[#141110]/60">Reused Task B Mean Demand</div>
                    <div className="text-2xl font-extrabold">{meta.reused_control_room.mean_demand_mw} MW</div>
                  </div>
                  <div className="p-4 rounded-xl bg-[#faf3e4]">
                    <div className="font-mono text-[11px] uppercase text-[#141110]/60">Reused Task C Total Planned Shed Hours</div>
                    <div className="text-2xl font-extrabold">{meta.reused_control_room.total_shed_hours} hrs</div>
                  </div>
                </div>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={meta.reused_control_room.sample_f01_w0}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(20,17,16,0.08)" />
                      <XAxis dataKey="hour" tick={{ fontSize: 11 }} />
                      <YAxis tick={{ fontSize: 11 }} unit=" MW" />
                      <Tooltip />
                      <Bar dataKey="demand_mw" name="Forecast Demand (MW)">
                        {meta.reused_control_room.sample_f01_w0.map((r, i) => (
                          <Cell key={i} fill={r.shed === 1 ? '#ef4a23' : '#141110'} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </>
            ) : (
              <p className="text-xs text-[#141110]/70">No reused submission files found locally.</p>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
