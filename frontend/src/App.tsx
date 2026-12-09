import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Clock,
  Download,
  FileAudio,
  History,
  Layers,
  Loader2,
  Mic2,
  Play,
  Plus,
  RefreshCw,
  Sparkles,
  Trash2,
  Volume2,
  Wand2,
} from "lucide-react";
import {
  ExperimentSummary,
  fetchExperimentsSummary,
  fetchHealth,
  fetchHistory,
  fetchJobStatus,
  getDownloadUrl,
  HealthResponse,
  JobStatus,
  LanguageOption,
  regenerateJobParagraph,
  submitBatchSynthesis,
  submitSynthesis,
} from "./api";

interface BatchDraftItem {
  id: string;
  title: string;
  text: string;
  language: LanguageOption;
}

const SAMPLE_SCRIPTS: Record<LanguageOption, string> = {
  English:
    "Most people wait for permission before they start building something meaningful.\n\nIf you focus on solving one real problem every single day, compounding takes care of the rest.",
  Hindi:
    "ज़िंदगी में सबसे बड़ी गलती यह होती है कि हम सही समय का इंतज़ार करते रहते हैं।\n\nअगर आप आज से शुरुआत करें और हर दिन एक प्रतिशत बेहतर बनें, तो कुछ ही महीनों में फर्क साफ दिखने लगता है।",
  Hinglish:
    "Dekho, agar aapko real growth chahiye toh consistency sabse bada unfair advantage hai.\n\nLog short-term results ke peeche bhaagte hain, lekin jo banda roz apna kaam quietly karta rehta hai, wahi long run mein jeetta hai.",
};

/**
 * Format seconds into a human-readable mm:ss or seconds readout.
 * @param seconds - Duration in seconds.
 * @returns Formatted duration label.
 */
function formatDuration(seconds?: number | null): string {
  if (seconds == null || Number.isNaN(seconds)) return "--";
  if (seconds < 60) return `${seconds.toFixed(1)}s`;
  const mins = Math.floor(seconds / 60);
  const rem = Math.round(seconds % 60);
  return `${mins}m ${rem.toString().padStart(2, "0")}s`;
}

/**
 * Estimate word and paragraph counts for long-form YouTube script planning.
 * @param text - Raw input script text.
 * @returns Word count, paragraph count, and approximate speaking minutes at 150 WPM.
 */
function computeScriptStats(text: string): {
  words: number;
  paragraphs: number;
  estMinutes: string;
} {
  const trimmed = text.trim();
  if (!trimmed) return { words: 0, paragraphs: 0, estMinutes: "0.0" };
  const words = trimmed.split(/\s+/).filter(Boolean).length;
  const paragraphs = trimmed.split(/\n\s*\n/).filter((p) => p.trim().length > 0).length;
  return {
    words,
    paragraphs,
    estMinutes: (words / 150).toFixed(1),
  };
}

/**
 * Status badge styling helper for synthesis job states.
 * @param status - Current job lifecycle state.
 * @returns Tailwind utility classes for badge background and text color.
 */
function getStatusBadgeClass(status: JobStatus["status"]): string {
  switch (status) {
    case "completed":
      return "bg-emerald-500/15 text-emerald-300 border-emerald-500/30";
    case "running":
      return "bg-sky-500/15 text-sky-300 border-sky-500/30";
    case "failed":
      return "bg-rose-500/15 text-rose-300 border-rose-500/30";
    default:
      return "bg-amber-500/15 text-amber-300 border-amber-500/30";
  }
}

/**
 * Main Raj Shamani Neural TTS Studio application component.
 * @returns Rendered full-stack TTS studio interface.
 */
export function App(): React.ReactElement {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [experiments, setExperiments] = useState<ExperimentSummary | null>(null);
  const [history, setHistory] = useState<JobStatus[]>([]);
  const [activeJob, setActiveJob] = useState<JobStatus | null>(null);

  const [mode, setMode] = useState<"single" | "batch">("single");
  const [scriptText, setScriptText] = useState<string>(SAMPLE_SCRIPTS.Hinglish);
  const [language, setLanguage] = useState<LanguageOption>("Hinglish");
  const [speed, setSpeed] = useState<number>(1.0);
  const [sampleRate, setSampleRate] = useState<24000 | 44100 | 48000>(48000);
  const [seed, setSeed] = useState<number>(42);

  const [batchItems, setBatchItems] = useState<BatchDraftItem[]>([
    {
      id: "batch-1",
      title: "YouTube Intro Hook",
      text: SAMPLE_SCRIPTS.Hinglish,
      language: "Hinglish",
    },
    {
      id: "batch-2",
      title: "Hindi Closing CTA",
      text: SAMPLE_SCRIPTS.Hindi,
      language: "Hindi",
    },
  ]);

  const [paragraphEdits, setParagraphEdits] = useState<Record<number, string>>({});
  const [regeneratingIdx, setRegeneratingIdx] = useState<number | null>(null);
  const [audioRevision, setAudioRevision] = useState<number>(0);

  const [submitting, setSubmitting] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const pollTimerRef = useRef<number | null>(null);

  const scriptStats = useMemo(() => computeScriptStats(scriptText), [scriptText]);

  /**
   * Refresh health metadata, verified benchmark summaries, and job history.
   */
  const loadInitialData = useCallback(async () => {
    try {
      const [h, exp, hist] = await Promise.all([
        fetchHealth(),
        fetchExperimentsSummary(),
        fetchHistory(),
      ]);
      setHealth(h);
      setExperiments(exp);
      setHistory(hist.jobs);
      if (!activeJob && hist.jobs.length > 0) {
        setActiveJob(hist.jobs[0]);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to connect to TTS backend");
    }
  }, [activeJob]);

  useEffect(() => {
    void loadInitialData();
  }, [loadInitialData]);

  // Synchronize editable paragraph drafts whenever the inspected job changes.
  useEffect(() => {
    if (!activeJob) return;
    const drafts: Record<number, string> = {};
    activeJob.paragraphs.forEach((p, idx) => {
      drafts[idx] = p;
    });
    setParagraphEdits(drafts);
  }, [activeJob?.job_id, activeJob?.paragraphs.length]);

  // Poll active queued/running jobs until completion or failure.
  useEffect(() => {
    if (pollTimerRef.current) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }

    if (!activeJob || (activeJob.status !== "queued" && activeJob.status !== "running")) {
      return;
    }

    pollTimerRef.current = window.setInterval(async () => {
      try {
        const latest = await fetchJobStatus(activeJob.job_id);
        setActiveJob(latest);
        setHistory((prev) =>
          prev.some((j) => j.job_id === latest.job_id)
            ? prev.map((j) => (j.job_id === latest.job_id ? latest : j))
            : [latest, ...prev]
        );
        if (latest.status === "completed" || latest.status === "failed") {
          setAudioRevision((r) => r + 1);
          if (pollTimerRef.current) {
            window.clearInterval(pollTimerRef.current);
            pollTimerRef.current = null;
          }
        }
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : "Job polling error");
      }
    }, 1200);

    return () => {
      if (pollTimerRef.current) {
        window.clearInterval(pollTimerRef.current);
        pollTimerRef.current = null;
      }
    };
  }, [activeJob?.job_id, activeJob?.status]);

  /**
   * Submit the current single script for asynchronous TTS synthesis.
   */
  const handleSubmitSingle = async (): Promise<void> => {
    if (!scriptText.trim()) {
      setErrorMsg("Please enter a script before generating audio.");
      return;
    }
    setSubmitting(true);
    setErrorMsg(null);
    try {
      const job = await submitSynthesis({
        text: scriptText,
        language,
        speed,
        sample_rate: sampleRate,
        seed,
      });
      setActiveJob(job);
      setHistory((prev) => [job, ...prev]);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Synthesis request failed");
    } finally {
      setSubmitting(false);
    }
  };

  /**
   * Submit all non-empty items in the batch narration queue.
   */
  const handleSubmitBatch = async (): Promise<void> => {
    const valid = batchItems.filter((item) => item.text.trim().length > 0);
    if (valid.length === 0) {
      setErrorMsg("Add at least one non-empty script to the batch queue.");
      return;
    }
    setSubmitting(true);
    setErrorMsg(null);
    try {
      const result = await submitBatchSynthesis(
        valid.map((item, idx) => ({
          title: item.title.trim() || `Batch Item ${idx + 1}`,
          text: item.text,
          language: item.language,
          speed,
          sample_rate: sampleRate,
          seed: seed + idx,
        }))
      );
      if (result.jobs.length > 0) {
        setActiveJob(result.jobs[0]);
        setHistory((prev) => [...result.jobs, ...prev]);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Batch submission failed");
    } finally {
      setSubmitting(false);
    }
  };

  /**
   * Re-synthesize an individual edited paragraph and refresh the full stitched audio.
   * @param idx - Zero-based paragraph index inside activeJob.
   */
  const handleRegenerateParagraph = async (idx: number): Promise<void> => {
    if (!activeJob) return;
    setRegeneratingIdx(idx);
    setErrorMsg(null);
    try {
      const updated = await regenerateJobParagraph(
        activeJob.job_id,
        idx,
        paragraphEdits[idx],
        seed + idx + 1
      );
      setActiveJob(updated);
      setHistory((prev) => prev.map((j) => (j.job_id === updated.job_id ? updated : j)));
      setAudioRevision((r) => r + 1);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Paragraph regeneration failed");
    } finally {
      setRegeneratingIdx(null);
    }
  };

  /**
   * Add a blank script row to the batch queue.
   */
  const handleAddBatchItem = (): void => {
    setBatchItems((prev) => [
      ...prev,
      {
        id: `batch-${Date.now()}`,
        title: `Segment ${prev.length + 1}`,
        text: "",
        language,
      },
    ]);
  };

  const baselineAll = experiments?.baseline_eval?.summary?.all;

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Top Studio Header */}
      <header className="border-b border-slate-800/80 bg-slate-900/70 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-500/20 text-indigo-400 ring-1 ring-indigo-500/30">
              <Mic2 className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-semibold tracking-tight text-white">
                Raj Shamani Neural TTS Studio
              </h1>
              <p className="text-xs text-slate-400">
                VoxCPM2 Single-Speaker Narration Engine · English, Hindi & Hinglish
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 text-xs">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-800/80 px-3 py-1 text-slate-300">
              <Activity className="h-3.5 w-3.5 text-emerald-400" />
              {health ? health.model_id : "Connecting..."}
            </span>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 ${
                health?.lora_loaded
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                  : "border-amber-500/30 bg-amber-500/10 text-amber-300"
              }`}
            >
              <Sparkles className="h-3.5 w-3.5" />
              {health?.lora_loaded
                ? "LoRA Adapter Active"
                : health?.remote_worker_url
                ? "Remote Worker Connected"
                : "Baseline / LoRA Pending Colab Resume"}
            </span>
            <button
              type="button"
              onClick={() => void loadInitialData()}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-slate-300 transition hover:bg-slate-700"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Refresh
            </button>
          </div>
        </div>
      </header>

      {/* Verified Dataset & Baseline Benchmark Strip */}
      <section className="border-b border-slate-800/60 bg-slate-900/40">
        <div className="mx-auto grid max-w-7xl grid-cols-2 gap-3 px-6 py-3 sm:grid-cols-4">
          <div className="rounded-lg border border-slate-800 bg-slate-900/70 px-3.5 py-2">
            <div className="text-[11px] uppercase tracking-wider text-slate-400">
              Curated Dataset
            </div>
            <div className="mt-0.5 text-sm font-semibold text-white">
              {experiments?.dataset?.num_segments ?? 884} clips ·{" "}
              {experiments?.dataset?.total_duration_hours?.toFixed(2) ?? "3.85"} hrs
            </div>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-900/70 px-3.5 py-2">
            <div className="text-[11px] uppercase tracking-wider text-slate-400">
              Dataset Quality
            </div>
            <div className="mt-0.5 text-sm font-semibold text-white">
              {experiments?.dataset?.mean_snr_db?.toFixed(1) ?? "35.5"} dB SNR ·{" "}
              {experiments?.dataset?.mean_speaker_similarity?.toFixed(3) ?? "0.687"} ECAPA
            </div>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-900/70 px-3.5 py-2">
            <div className="text-[11px] uppercase tracking-wider text-slate-400">
              VoxCPM2 Baseline WER
            </div>
            <div className="mt-0.5 text-sm font-semibold text-white">
              {baselineAll ? `${(baselineAll.mean_wer * 100).toFixed(2)}%` : "7.78%"} (14 prompts)
            </div>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-900/70 px-3.5 py-2">
            <div className="text-[11px] uppercase tracking-wider text-slate-400">
              Baseline Speaker Sim
            </div>
            <div className="mt-0.5 text-sm font-semibold text-white">
              {baselineAll ? baselineAll.mean_speaker_similarity.toFixed(4) : "0.5874"} cosine
            </div>
          </div>
        </div>
      </section>

      {/* Main Studio Grid */}
      <main className="mx-auto grid max-w-7xl grid-cols-1 gap-6 px-6 py-6 lg:grid-cols-12">
        {/* Left/Center Composer & Job Inspector */}
        <div className="space-y-6 lg:col-span-8">
          {errorMsg && (
            <div className="flex items-start gap-2.5 rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
              <span>{errorMsg}</span>
            </div>
          )}

          {/* Composer Card */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 shadow-xl">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div className="inline-flex rounded-xl border border-slate-800 bg-slate-950 p-1">
                <button
                  type="button"
                  onClick={() => setMode("single")}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-medium transition ${
                    mode === "single"
                      ? "bg-indigo-500 text-white shadow"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  <Wand2 className="h-3.5 w-3.5" />
                  Single Script
                </button>
                <button
                  type="button"
                  onClick={() => setMode("batch")}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-medium transition ${
                    mode === "batch"
                      ? "bg-indigo-500 text-white shadow"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  <Layers className="h-3.5 w-3.5" />
                  Batch Queue ({batchItems.length})
                </button>
              </div>

              {mode === "single" && (
                <div className="flex items-center gap-1.5 text-xs">
                  <span className="text-slate-400">Samples:</span>
                  {(["English", "Hindi", "Hinglish"] as LanguageOption[]).map((lang) => (
                    <button
                      key={lang}
                      type="button"
                      onClick={() => {
                        setLanguage(lang);
                        setScriptText(SAMPLE_SCRIPTS[lang]);
                      }}
                      className="rounded-md border border-slate-700 bg-slate-800 px-2.5 py-1 text-slate-300 transition hover:border-indigo-500/50 hover:text-white"
                    >
                      {lang}
                    </button>
                  ))}
                </div>
              )}
            </div>

            {mode === "single" ? (
              <div className="space-y-4">
                <textarea
                  value={scriptText}
                  onChange={(e) => setScriptText(e.target.value)}
                  rows={7}
                  placeholder="Paste your YouTube narration script here (English, Hindi Devanagari, or Hinglish)..."
                  className="w-full rounded-xl border border-slate-700 bg-slate-950/80 p-4 text-sm leading-relaxed text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
                />
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
                  <span>
                    {scriptStats.words} words · {scriptStats.paragraphs} paragraphs · ~
                    {scriptStats.estMinutes} min narration
                  </span>
                  <span>Separate paragraphs with a blank line for per-paragraph editing</span>
                </div>
              </div>
            ) : (
              <div className="space-y-3">
                {batchItems.map((item, idx) => (
                  <div
                    key={item.id}
                    className="rounded-xl border border-slate-800 bg-slate-950/70 p-3.5"
                  >
                    <div className="mb-2 flex flex-wrap items-center gap-2">
                      <input
                        type="text"
                        value={item.title}
                        onChange={(e) =>
                          setBatchItems((prev) =>
                            prev.map((row) =>
                              row.id === item.id ? { ...row, title: e.target.value } : row
                            )
                          )
                        }
                        placeholder={`Script ${idx + 1} title`}
                        className="flex-1 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-white focus:border-indigo-500 focus:outline-none"
                      />
                      <select
                        value={item.language}
                        onChange={(e) =>
                          setBatchItems((prev) =>
                            prev.map((row) =>
                              row.id === item.id
                                ? { ...row, language: e.target.value as LanguageOption }
                                : row
                            )
                          )
                        }
                        className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200"
                      >
                        <option value="English">English</option>
                        <option value="Hindi">Hindi</option>
                        <option value="Hinglish">Hinglish</option>
                      </select>
                      <button
                        type="button"
                        onClick={() =>
                          setBatchItems((prev) => prev.filter((row) => row.id !== item.id))
                        }
                        className="rounded-lg border border-slate-700 p-1.5 text-slate-400 hover:border-rose-500/40 hover:text-rose-300"
                        title="Remove script"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                    <textarea
                      rows={3}
                      value={item.text}
                      onChange={(e) =>
                        setBatchItems((prev) =>
                          prev.map((row) =>
                            row.id === item.id ? { ...row, text: e.target.value } : row
                          )
                        )
                      }
                      placeholder="Enter narration text..."
                      className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
                    />
                  </div>
                ))}
                <button
                  type="button"
                  onClick={handleAddBatchItem}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-dashed border-slate-700 px-3 py-2 text-xs text-slate-300 hover:border-indigo-500 hover:text-indigo-300"
                >
                  <Plus className="h-3.5 w-3.5" />
                  Add Script to Batch
                </button>
              </div>
            )}

            {/* Controls Row */}
            <div className="mt-5 grid grid-cols-1 gap-4 border-t border-slate-800 pt-4 sm:grid-cols-4">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-400">Language</label>
                <select
                  value={language}
                  onChange={(e) => setLanguage(e.target.value as LanguageOption)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                >
                  <option value="English">English</option>
                  <option value="Hindi">Hindi</option>
                  <option value="Hinglish">Hinglish</option>
                </select>
              </div>

              <div>
                <label className="mb-1 block text-xs font-medium text-slate-400">
                  Speaking Speed ({speed.toFixed(2)}x)
                </label>
                <input
                  type="range"
                  min={0.75}
                  max={1.35}
                  step={0.05}
                  value={speed}
                  onChange={(e) => setSpeed(Number(e.target.value))}
                  className="mt-2 w-full accent-indigo-500"
                />
              </div>

              <div>
                <label className="mb-1 block text-xs font-medium text-slate-400">Sample Rate</label>
                <select
                  value={sampleRate}
                  onChange={(e) =>
                    setSampleRate(Number(e.target.value) as 24000 | 44100 | 48000)
                  }
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                >
                  <option value={24000}>24,000 Hz</option>
                  <option value={44100}>44,100 Hz</option>
                  <option value={48000}>48,000 Hz (Studio)</option>
                </select>
              </div>

              <div>
                <label className="mb-1 block text-xs font-medium text-slate-400">Seed</label>
                <input
                  type="number"
                  value={seed}
                  onChange={(e) => setSeed(Number(e.target.value) || 0)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                />
              </div>
            </div>

            <div className="mt-5 flex justify-end">
              <button
                type="button"
                disabled={submitting}
                onClick={() =>
                  void (mode === "single" ? handleSubmitSingle() : handleSubmitBatch())
                }
                className="inline-flex items-center gap-2 rounded-xl bg-indigo-500 px-5 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-500/20 transition hover:bg-indigo-400 disabled:cursor-not-allowed disabled:opacity-60"
              >
                {submitting ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Play className="h-4 w-4" />
                )}
                {mode === "single" ? "Generate Speech" : "Run Batch Queue"}
              </button>
            </div>
          </div>

          {/* Active Job Output & Paragraph Studio */}
          {activeJob && (
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 shadow-xl">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <div className="flex items-center gap-2">
                    <FileAudio className="h-4 w-4 text-indigo-400" />
                    <h2 className="text-sm font-semibold text-white">{activeJob.title}</h2>
                    <span
                      className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium capitalize ${getStatusBadgeClass(
                        activeJob.status
                      )}`}
                    >
                      {activeJob.status}
                    </span>
                  </div>
                  <p className="mt-1 text-xs text-slate-400">{activeJob.message}</p>
                </div>

                {activeJob.status === "completed" && (
                  <div className="flex items-center gap-2">
                    {activeJob.outputs?.wav && (
                      <a
                        href={getDownloadUrl(activeJob.job_id, "wav")}
                        download
                        className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
                      >
                        <Download className="h-3.5 w-3.5" />
                        WAV
                      </a>
                    )}
                    {activeJob.outputs?.mp3 && (
                      <a
                        href={getDownloadUrl(activeJob.job_id, "mp3")}
                        download
                        className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-500"
                      >
                        <Download className="h-3.5 w-3.5" />
                        MP3
                      </a>
                    )}
                  </div>
                )}
              </div>

              {(activeJob.status === "queued" || activeJob.status === "running") && (
                <div className="mt-4">
                  <div className="mb-1 flex justify-between text-xs text-slate-400">
                    <span>Synthesizing audio...</span>
                    <span>{Math.round(activeJob.progress * 100)}%</span>
                  </div>
                  <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className="h-full rounded-full bg-indigo-500 transition-all duration-300"
                      style={{ width: `${Math.max(8, Math.round(activeJob.progress * 100))}%` }}
                    />
                  </div>
                </div>
              )}

              {activeJob.status === "failed" && activeJob.error && (
                <div className="mt-4 rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200">
                  {activeJob.error}
                </div>
              )}

              {activeJob.status === "completed" && activeJob.outputs?.wav && (
                <div className="mt-4 space-y-4">
                  <div className="rounded-xl border border-slate-800 bg-slate-950 p-3.5">
                    <div className="mb-2 flex items-center justify-between text-xs text-slate-400">
                      <span className="inline-flex items-center gap-1.5 text-slate-300">
                        <Volume2 className="h-3.5 w-3.5 text-indigo-400" />
                        Master Output ({activeJob.sample_rate.toLocaleString()} Hz ·{" "}
                        {activeJob.language})
                      </span>
                      <span>
                        Duration: {formatDuration(activeJob.total_duration_sec)} · Gen Time:{" "}
                        {formatDuration(activeJob.generation_time_sec)}
                      </span>
                    </div>
                    <audio
                      key={`${activeJob.job_id}-${audioRevision}`}
                      controls
                      className="w-full"
                      src={`${getDownloadUrl(activeJob.job_id, "wav")}?rev=${audioRevision}`}
                    />
                  </div>

                  {/* Per-Paragraph Editor & Regeneration */}
                  {activeJob.paragraphs.length > 0 && (
                    <div className="space-y-2.5">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                        Paragraph-Level Prosody Editor ({activeJob.paragraphs.length})
                      </h3>
                      {activeJob.paragraphs.map((paragraph, idx) => (
                        <div
                          key={`${activeJob.job_id}-p-${idx}`}
                          className="rounded-xl border border-slate-800 bg-slate-950/60 p-3"
                        >
                          <div className="mb-2 flex items-center justify-between">
                            <span className="text-xs font-medium text-slate-400">
                              Paragraph {idx + 1}
                            </span>
                            <button
                              type="button"
                              disabled={regeneratingIdx === idx}
                              onClick={() => void handleRegenerateParagraph(idx)}
                              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs text-slate-200 transition hover:border-indigo-500/50 hover:text-white disabled:opacity-50"
                            >
                              {regeneratingIdx === idx ? (
                                <Loader2 className="h-3 w-3 animate-spin" />
                              ) : (
                                <RefreshCw className="h-3 w-3" />
                              )}
                              Regenerate Paragraph
                            </button>
                          </div>
                          <textarea
                            rows={2}
                            value={paragraphEdits[idx] ?? paragraph}
                            onChange={(e) =>
                              setParagraphEdits((prev) => ({ ...prev, [idx]: e.target.value }))
                            }
                            className="w-full rounded-lg border border-slate-800 bg-slate-900 px-3 py-2 text-xs text-slate-200 focus:border-indigo-500 focus:outline-none"
                          />
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Right Sidebar: Synthesis History */}
        <aside className="lg:col-span-4">
          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 shadow-xl">
            <div className="mb-4 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <History className="h-4 w-4 text-indigo-400" />
                <h2 className="text-sm font-semibold text-white">Synthesis History</h2>
              </div>
              <span className="rounded-full bg-slate-800 px-2 py-0.5 text-xs text-slate-400">
                {history.length}
              </span>
            </div>

            {history.length === 0 ? (
              <p className="rounded-xl border border-dashed border-slate-800 p-6 text-center text-xs text-slate-500">
                No synthesis jobs yet. Submit a script to generate Raj Shamani voice narration.
              </p>
            ) : (
              <div className="max-h-[620px] space-y-2.5 overflow-y-auto pr-1">
                {history.map((job) => {
                  const isSelected = activeJob?.job_id === job.job_id;
                  return (
                    <button
                      key={job.job_id}
                      type="button"
                      onClick={() => setActiveJob(job)}
                      className={`w-full rounded-xl border p-3 text-left transition ${
                        isSelected
                          ? "border-indigo-500/60 bg-indigo-500/10"
                          : "border-slate-800 bg-slate-950/60 hover:border-slate-700"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="truncate text-xs font-semibold text-slate-100">
                          {job.title}
                        </span>
                        <span
                          className={`inline-flex shrink-0 items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] capitalize ${getStatusBadgeClass(
                            job.status
                          )}`}
                        >
                          {job.status === "completed" ? (
                            <CheckCircle2 className="h-2.5 w-2.5" />
                          ) : (
                            <Clock className="h-2.5 w-2.5" />
                          )}
                          {job.status}
                        </span>
                      </div>
                      <div className="mt-1.5 flex items-center justify-between text-[11px] text-slate-400">
                        <span>
                          {job.language} · {(job.sample_rate / 1000).toFixed(1)}kHz
                        </span>
                        <span>{formatDuration(job.total_duration_sec)}</span>
                      </div>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        </aside>
      </main>
    </div>
  );
}

export default App;
