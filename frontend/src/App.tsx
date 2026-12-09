import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertCircle,
  AudioLines,
  BarChart3,
  CheckCircle2,
  Clock,
  Dices,
  Download,
  FileAudio,
  History,
  Layers,
  Loader2,
  Mic2,
  Pause,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  Search,
  Sparkles,
  Trash2,
  Volume2,
  Wand2,
  X,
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

type NavTab = "speech" | "batch" | "history" | "benchmarks";
type RightPanelTab = "settings" | "history";

interface BatchDraftItem {
  id: string;
  title: string;
  text: string;
  language: LanguageOption;
}

const SAMPLE_SCRIPTS: Record<LanguageOption, string> = {
  Hinglish:
    "Dekho, agar aapko real growth chahiye toh consistency sabse bada unfair advantage hai.\n\nLog short-term results ke peeche bhaagte hain, lekin jo banda roz apna kaam quietly karta rehta hai, wahi long run mein jeetta hai.",
  English:
    "Most people wait for permission before they start building something meaningful.\n\nIf you focus on solving one real problem every single day, compounding takes care of the rest.",
  Hindi:
    "ज़िंदगी में सबसे बड़ी गलती यह होती है कि हम सही समय का इंतज़ार करते रहते हैं।\n\nअगर आप आज से शुरुआत करें और हर दिन एक प्रतिशत बेहतर बनें, तो कुछ ही महीनों में फर्क साफ दिखने लगता है।",
};

/**
 * Format seconds into mm:ss or a compact seconds label.
 * @param seconds - Duration in seconds.
 * @returns Human-readable duration string.
 */
function formatDuration(seconds?: number | null): string {
  if (seconds == null || Number.isNaN(seconds)) return "--:--";
  if (seconds < 60 && seconds > 0 && seconds < 10) {
    return `0:0${Math.floor(seconds)}`;
  }
  const total = Math.max(0, Math.round(seconds));
  const mins = Math.floor(total / 60);
  const rem = total % 60;
  return `${mins}:${rem.toString().padStart(2, "0")}`;
}

/**
 * Compute character, word, paragraph, and speaking time estimates for a script.
 * @param text - Raw script input.
 * @returns Script statistics for the composer footer.
 */
function computeScriptStats(text: string): {
  chars: number;
  words: number;
  paragraphs: number;
  estMinutes: string;
} {
  const trimmed = text.trim();
  if (!trimmed) return { chars: 0, words: 0, paragraphs: 0, estMinutes: "0.0" };
  const words = trimmed.split(/\s+/).filter(Boolean).length;
  const paragraphs = trimmed.split(/\n\s*\n/).filter((p) => p.trim().length > 0).length;
  return {
    chars: text.length,
    words,
    paragraphs,
    estMinutes: (words / 150).toFixed(1),
  };
}

/**
 * Return ElevenLabs-style subtle status pill classes for a job state.
 * @param status - Job lifecycle state.
 * @returns Tailwind class string.
 */
function getStatusBadgeClass(status: JobStatus["status"]): string {
  switch (status) {
    case "completed":
      return "bg-emerald-500/10 text-emerald-400 border-emerald-500/20";
    case "running":
      return "bg-sky-500/10 text-sky-400 border-sky-500/20";
    case "failed":
      return "bg-rose-500/10 text-rose-400 border-rose-500/20";
    default:
      return "bg-amber-500/10 text-amber-400 border-amber-500/20";
  }
}

/**
 * Clamp backend progress (0..100) safely for progress bars and labels.
 * @param progress - Progress value from backend.
 * @returns Integer percentage between 0 and 100.
 */
function normalizeProgress(progress: number): number {
  if (Number.isNaN(progress)) return 0;
  return Math.min(100, Math.max(0, Math.round(progress)));
}

/**
 * Main Raj Shamani Voice Studio application styled after ElevenLabs.
 * @returns Rendered studio interface.
 */
export function App(): React.ReactElement {
  const [navTab, setNavTab] = useState<NavTab>("speech");
  const [rightTab, setRightTab] = useState<RightPanelTab>("settings");

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [experiments, setExperiments] = useState<ExperimentSummary | null>(null);
  const [history, setHistory] = useState<JobStatus[]>([]);
  const [activeJob, setActiveJob] = useState<JobStatus | null>(null);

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

  const [historySearch, setHistorySearch] = useState<string>("");
  const [paragraphEdits, setParagraphEdits] = useState<Record<number, string>>({});
  const [regeneratingIdx, setRegeneratingIdx] = useState<number | null>(null);
  const [audioRevision, setAudioRevision] = useState<number>(0);

  const [submitting, setSubmitting] = useState<boolean>(false);
  const [refreshing, setRefreshing] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Audio player state
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [audioCurrentTime, setAudioCurrentTime] = useState<number>(0);
  const [audioDuration, setAudioDuration] = useState<number>(0);

  const pollTimerRef = useRef<number | null>(null);
  const scriptStats = useMemo(() => computeScriptStats(scriptText), [scriptText]);

  /**
   * Fetch backend health, benchmark summaries, and persisted job history.
   */
  const loadInitialData = useCallback(async () => {
    setRefreshing(true);
    try {
      const [h, exp, hist] = await Promise.all([
        fetchHealth(),
        fetchExperimentsSummary(),
        fetchHistory(),
      ]);
      setHealth(h);
      setExperiments(exp);
      setHistory(hist.jobs);
      setActiveJob((prev) => {
        if (!prev) return hist.jobs[0] ?? null;
        const updated = hist.jobs.find((j) => j.job_id === prev.job_id);
        return updated ?? prev;
      });
      setErrorMsg(null);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to connect to TTS backend");
    } finally {
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void loadInitialData();
  }, [loadInitialData]);

  // Keep paragraph draft editors synchronized with the selected job.
  useEffect(() => {
    if (!activeJob) return;
    const drafts: Record<number, string> = {};
    activeJob.paragraphs.forEach((p, idx) => {
      drafts[idx] = p;
    });
    setParagraphEdits(drafts);
  }, [activeJob?.job_id, activeJob?.paragraphs.length]);

  // Reset audio playback state when switching jobs or regenerating audio.
  useEffect(() => {
    setIsPlaying(false);
    setAudioCurrentTime(0);
    setAudioDuration(0);
  }, [activeJob?.job_id, audioRevision]);

  // Poll queued or running jobs until completion or failure.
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
   * Submit the main Text-to-Speech script for synthesis.
   */
  const handleSubmitSingle = async (): Promise<void> => {
    if (!scriptText.trim()) {
      setErrorMsg("Please enter a script before generating speech.");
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
   * Submit all non-empty scripts in the batch queue.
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
        setNavTab("speech");
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Batch submission failed");
    } finally {
      setSubmitting(false);
    }
  };

  /**
   * Regenerate an edited paragraph inside the active job.
   * @param idx - Zero-based paragraph index.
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
   * Add a new blank script card to the batch queue.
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

  /**
   * Toggle play/pause on the sticky bottom audio player.
   */
  const togglePlayPause = (): void => {
    const el = audioRef.current;
    if (!el) return;
    if (el.paused) {
      void el.play().catch((err) => {
        setErrorMsg(err instanceof Error ? err.message : "Unable to play audio");
      });
    } else {
      el.pause();
    }
  };

  const activeAudioFormat: "wav" | "mp3" | null = activeJob?.outputs?.wav
    ? "wav"
    : activeJob?.outputs?.mp3
    ? "mp3"
    : null;

  const activeAudioSrc =
    activeJob && activeJob.status === "completed" && activeAudioFormat
      ? `${getDownloadUrl(activeJob.job_id, activeAudioFormat)}?rev=${audioRevision}`
      : undefined;

  const filteredHistory = useMemo(() => {
    const q = historySearch.trim().toLowerCase();
    if (!q) return history;
    return history.filter(
      (job) =>
        job.title.toLowerCase().includes(q) ||
        job.language.toLowerCase().includes(q) ||
        job.status.toLowerCase().includes(q)
    );
  }, [history, historySearch]);

  const baselineAll = experiments?.baseline_eval?.summary?.all;
  const loraAll = experiments?.lora_eval?.summary?.all;

  return (
    <div className="flex min-h-screen bg-[#09090b] text-zinc-100">
      {/* Left Navigation Sidebar (ElevenLabs-style) */}
      <aside className="hidden w-64 shrink-0 flex-col border-r border-white/[0.08] bg-[#0c0c0f] md:flex">
        <div className="flex h-16 items-center gap-3 border-b border-white/[0.06] px-5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-white text-zinc-950 shadow-sm">
            <AudioLines className="h-4 w-4" />
          </div>
          <div className="min-w-0">
            <div className="truncate text-sm font-semibold tracking-tight text-white">
              Raj Shamani
            </div>
            <div className="text-[11px] text-zinc-500">Voice Studio · VoxCPM2</div>
          </div>
        </div>

        <nav className="flex-1 space-y-1 p-3">
          <div className="px-3 pb-1.5 pt-2 text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
            Create
          </div>
          <button
            type="button"
            onClick={() => setNavTab("speech")}
            className={`flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium transition ${
              navTab === "speech"
                ? "bg-white/[0.08] text-white"
                : "text-zinc-400 hover:bg-white/[0.04] hover:text-zinc-200"
            }`}
          >
            <Wand2 className="h-4 w-4" />
            Text to Speech
          </button>
          <button
            type="button"
            onClick={() => setNavTab("batch")}
            className={`flex w-full items-center justify-between rounded-lg px-3 py-2 text-sm font-medium transition ${
              navTab === "batch"
                ? "bg-white/[0.08] text-white"
                : "text-zinc-400 hover:bg-white/[0.04] hover:text-zinc-200"
            }`}
          >
            <span className="flex items-center gap-2.5">
              <Layers className="h-4 w-4" />
              Projects & Batch
            </span>
            <span className="rounded-md bg-white/[0.07] px-1.5 py-0.5 text-[11px] text-zinc-400">
              {batchItems.length}
            </span>
          </button>

          <div className="px-3 pb-1.5 pt-4 text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
            Library & Model
          </div>
          <button
            type="button"
            onClick={() => setNavTab("history")}
            className={`flex w-full items-center justify-between rounded-lg px-3 py-2 text-sm font-medium transition ${
              navTab === "history"
                ? "bg-white/[0.08] text-white"
                : "text-zinc-400 hover:bg-white/[0.04] hover:text-zinc-200"
            }`}
          >
            <span className="flex items-center gap-2.5">
              <History className="h-4 w-4" />
              History
            </span>
            <span className="rounded-md bg-white/[0.07] px-1.5 py-0.5 text-[11px] text-zinc-400">
              {history.length}
            </span>
          </button>
          <button
            type="button"
            onClick={() => setNavTab("benchmarks")}
            className={`flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium transition ${
              navTab === "benchmarks"
                ? "bg-white/[0.08] text-white"
                : "text-zinc-400 hover:bg-white/[0.04] hover:text-zinc-200"
            }`}
          >
            <BarChart3 className="h-4 w-4" />
            Voice & Metrics
          </button>
        </nav>

        {/* Engine Status Footer */}
        <div className="border-t border-white/[0.06] p-3">
          <div className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-3">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 text-xs font-medium text-zinc-200">
                <span
                  className={`h-2 w-2 rounded-full ${
                    health ? "bg-emerald-400" : "bg-amber-400 animate-pulse"
                  }`}
                />
                {health ? "Engine Online" : "Connecting..."}
              </span>
              <button
                type="button"
                onClick={() => void loadInitialData()}
                className="rounded-md p-1 text-zinc-400 transition hover:bg-white/[0.08] hover:text-white"
                title="Refresh status"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${refreshing ? "animate-spin" : ""}`} />
              </button>
            </div>
            <div className="mt-2 truncate font-mono text-[11px] text-zinc-500">
              {health?.model_id ?? "openbmb/VoxCPM2"}
            </div>
            <div className="mt-1.5 flex items-center gap-1.5 text-[11px]">
              <Sparkles
                className={`h-3 w-3 ${
                  health?.lora_loaded ? "text-emerald-400" : "text-amber-400"
                }`}
              />
              <span className={health?.lora_loaded ? "text-emerald-300" : "text-zinc-400"}>
                {health?.lora_loaded
                  ? "LoRA Adapter Active"
                  : health?.remote_worker_url
                  ? "Remote GPU Worker"
                  : "Baseline Mode"}
              </span>
            </div>
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top Header */}
        <header className="flex h-16 shrink-0 items-center justify-between border-b border-white/[0.08] bg-[#09090b]/90 px-4 backdrop-blur md:px-8">
          <div className="flex items-center gap-3">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-white text-zinc-950 md:hidden">
              <AudioLines className="h-4 w-4" />
            </div>
            <div>
              <h1 className="text-base font-semibold tracking-tight text-white">
                {navTab === "speech" && "Text to Speech"}
                {navTab === "batch" && "Projects & Batch Queue"}
                {navTab === "history" && "Generation History"}
                {navTab === "benchmarks" && "Voice Profile & Benchmarks"}
              </h1>
              <p className="hidden text-xs text-zinc-500 sm:block">
                Neural voice synthesis in English, Hindi, and Hinglish
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {/* Mobile nav pills */}
            <div className="flex items-center gap-1 rounded-lg border border-white/[0.08] bg-white/[0.03] p-1 md:hidden">
              {(
                [
                  ["speech", "TTS"],
                  ["batch", "Batch"],
                  ["history", "History"],
                  ["benchmarks", "Stats"],
                ] as Array<[NavTab, string]>
              ).map(([tab, label]) => (
                <button
                  key={tab}
                  type="button"
                  onClick={() => setNavTab(tab)}
                  className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                    navTab === tab ? "bg-white text-zinc-950" : "text-zinc-400"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            <div className="hidden items-center gap-2 rounded-full border border-white/[0.08] bg-white/[0.03] px-3 py-1.5 text-xs text-zinc-300 sm:flex">
              <Activity className="h-3.5 w-3.5 text-emerald-400" />
              <span>{sampleRate / 1000} kHz</span>
              <span className="text-zinc-600">·</span>
              <span>{language}</span>
            </div>
          </div>
        </header>

        {/* Error Alert */}
        {errorMsg && (
          <div className="mx-4 mt-4 flex items-center justify-between gap-3 rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-200 md:mx-8">
            <div className="flex items-center gap-2.5">
              <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
              <span>{errorMsg}</span>
            </div>
            <button
              type="button"
              onClick={() => setErrorMsg(null)}
              className="rounded-lg p-1 text-rose-300 transition hover:bg-rose-500/20"
              aria-label="Dismiss error"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        )}

        {/* Workspace Content */}
        <main className={`flex-1 p-4 md:p-8 ${activeJob ? "pb-32" : "pb-10"}`}>
          {/* VIEW 1: TEXT TO SPEECH (ElevenLabs Split Pane) */}
          {navTab === "speech" && (
            <div className="mx-auto grid max-w-6xl grid-cols-1 gap-6 lg:grid-cols-12">
              {/* Main Editor Column */}
              <div className="space-y-6 lg:col-span-8">
                <div className="flex flex-col rounded-2xl border border-white/[0.08] bg-[#111115] shadow-2xl">
                  {/* Voice & Sample Bar */}
                  <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.06] px-5 py-3.5">
                    <div className="flex items-center gap-2.5">
                      <div className="flex h-8 w-8 items-center justify-center rounded-full bg-gradient-to-br from-amber-400 to-orange-500 text-xs font-bold text-zinc-950">
                        RS
                      </div>
                      <div>
                        <div className="flex items-center gap-1.5 text-sm font-medium text-white">
                          Raj Shamani
                          <span className="rounded-full border border-white/[0.1] bg-white/[0.05] px-2 py-0.5 text-[10px] font-medium text-zinc-300">
                            Voice Clone
                          </span>
                        </div>
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="mr-1 text-xs text-zinc-500">Samples:</span>
                      {(["Hinglish", "English", "Hindi"] as LanguageOption[]).map((lang) => (
                        <button
                          key={lang}
                          type="button"
                          onClick={() => {
                            setLanguage(lang);
                            setScriptText(SAMPLE_SCRIPTS[lang]);
                          }}
                          className={`rounded-lg border px-2.5 py-1 text-xs font-medium transition ${
                            language === lang
                              ? "border-white/25 bg-white/[0.09] text-white"
                              : "border-white/[0.06] bg-transparent text-zinc-400 hover:border-white/15 hover:text-zinc-200"
                          }`}
                        >
                          {lang}
                        </button>
                      ))}
                      {scriptText && (
                        <button
                          type="button"
                          onClick={() => setScriptText("")}
                          className="ml-1 rounded-lg px-2 py-1 text-xs text-zinc-500 transition hover:bg-white/[0.05] hover:text-zinc-300"
                        >
                          Clear
                        </button>
                      )}
                    </div>
                  </div>

                  {/* Script Textarea */}
                  <div className="p-5">
                    <textarea
                      value={scriptText}
                      onChange={(e) => setScriptText(e.target.value)}
                      onKeyDown={(e) => {
                        if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
                          e.preventDefault();
                          void handleSubmitSingle();
                        }
                      }}
                      rows={10}
                      maxLength={25000}
                      placeholder="Start typing here or paste any script in English, Hindi, or Hinglish..."
                      className="w-full resize-y bg-transparent text-[15px] leading-relaxed text-zinc-100 placeholder-zinc-600 focus:outline-none"
                    />
                  </div>

                  {/* Editor Footer & Generate CTA */}
                  <div className="flex flex-wrap items-center justify-between gap-3 border-t border-white/[0.06] px-5 py-3.5">
                    <div className="flex flex-wrap items-center gap-3 text-xs text-zinc-500">
                      <span>{scriptStats.chars.toLocaleString()} / 25,000 chars</span>
                      <span>·</span>
                      <span>{scriptStats.words} words</span>
                      <span>·</span>
                      <span>{scriptStats.paragraphs} paragraphs</span>
                      <span>·</span>
                      <span>~{scriptStats.estMinutes} min</span>
                    </div>

                    <div className="flex items-center gap-3">
                      <span className="hidden text-[11px] text-zinc-500 sm:inline">
                        Ctrl + Enter
                      </span>
                      <button
                        type="button"
                        disabled={submitting || !scriptText.trim()}
                        onClick={() => void handleSubmitSingle()}
                        className="inline-flex items-center gap-2 rounded-full bg-white px-5 py-2 text-sm font-semibold text-zinc-950 shadow-lg transition hover:bg-zinc-200 disabled:cursor-not-allowed disabled:opacity-40"
                      >
                        {submitting ? (
                          <Loader2 className="h-4 w-4 animate-spin" />
                        ) : (
                          <Sparkles className="h-4 w-4" />
                        )}
                        {submitting ? "Queuing..." : "Generate speech"}
                      </button>
                    </div>
                  </div>
                </div>

                {/* Paragraph-Level Prosody Editor (when a completed job has paragraphs) */}
                {activeJob &&
                  activeJob.status === "completed" &&
                  activeJob.paragraphs.length > 0 && (
                    <div className="rounded-2xl border border-white/[0.08] bg-[#111115] p-5">
                      <div className="mb-4 flex items-center justify-between">
                        <div>
                          <h2 className="text-sm font-semibold text-white">
                            Paragraph Prosody Studio
                          </h2>
                          <p className="text-xs text-zinc-500">
                            Edit and re-synthesize individual paragraphs of "{activeJob.title}"
                          </p>
                        </div>
                        <span className="rounded-full border border-white/[0.08] bg-white/[0.04] px-2.5 py-0.5 text-xs text-zinc-400">
                          {activeJob.paragraphs.length} segments
                        </span>
                      </div>

                      <div className="space-y-3">
                        {activeJob.paragraphs.map((paragraph, idx) => (
                          <div
                            key={`${activeJob.job_id}-p-${idx}`}
                            className="rounded-xl border border-white/[0.06] bg-[#0c0c0f] p-3.5"
                          >
                            <div className="mb-2 flex items-center justify-between">
                              <span className="text-xs font-medium text-zinc-400">
                                Paragraph {idx + 1}
                              </span>
                              <button
                                type="button"
                                disabled={regeneratingIdx === idx}
                                onClick={() => void handleRegenerateParagraph(idx)}
                                className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.1] bg-white/[0.04] px-2.5 py-1 text-xs font-medium text-zinc-200 transition hover:bg-white/[0.1] disabled:opacity-50"
                              >
                                {regeneratingIdx === idx ? (
                                  <Loader2 className="h-3 w-3 animate-spin" />
                                ) : (
                                  <RefreshCw className="h-3 w-3" />
                                )}
                                Regenerate
                              </button>
                            </div>
                            <textarea
                              rows={2}
                              value={paragraphEdits[idx] ?? paragraph}
                              onChange={(e) =>
                                setParagraphEdits((prev) => ({ ...prev, [idx]: e.target.value }))
                              }
                              className="w-full rounded-lg border border-white/[0.06] bg-[#141419] px-3 py-2 text-xs leading-relaxed text-zinc-200 focus:border-white/25 focus:outline-none"
                            />
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
              </div>

              {/* Right Settings & History Drawer */}
              <div className="lg:col-span-4">
                <div className="rounded-2xl border border-white/[0.08] bg-[#111115] p-5">
                  {/* Tabs */}
                  <div className="mb-5 grid grid-cols-2 rounded-xl border border-white/[0.06] bg-[#09090b] p-1">
                    <button
                      type="button"
                      onClick={() => setRightTab("settings")}
                      className={`rounded-lg py-1.5 text-xs font-medium transition ${
                        rightTab === "settings"
                          ? "bg-white/[0.1] text-white"
                          : "text-zinc-500 hover:text-zinc-300"
                      }`}
                    >
                      Settings
                    </button>
                    <button
                      type="button"
                      onClick={() => setRightTab("history")}
                      className={`rounded-lg py-1.5 text-xs font-medium transition ${
                        rightTab === "history"
                          ? "bg-white/[0.1] text-white"
                          : "text-zinc-500 hover:text-zinc-300"
                      }`}
                    >
                      History ({history.length})
                    </button>
                  </div>

                  {rightTab === "settings" ? (
                    <div className="space-y-6">
                      {/* Voice Identity Card */}
                      <div>
                        <label className="mb-2 block text-xs font-medium text-zinc-400">
                          Voice
                        </label>
                        <div className="flex items-center justify-between rounded-xl border border-white/[0.08] bg-[#0c0c0f] p-3">
                          <div className="flex items-center gap-3">
                            <div className="flex h-9 w-9 items-center justify-center rounded-full bg-gradient-to-br from-amber-400 to-orange-500 text-xs font-bold text-zinc-950">
                              RS
                            </div>
                            <div>
                              <div className="text-sm font-medium text-white">Raj Shamani</div>
                              <div className="text-[11px] text-zinc-500">
                                Conversational · Podcast & YouTube
                              </div>
                            </div>
                          </div>
                          <Mic2 className="h-4 w-4 text-zinc-500" />
                        </div>
                      </div>

                      {/* Language Selector */}
                      <div>
                        <label className="mb-2 block text-xs font-medium text-zinc-400">
                          Language / Accent
                        </label>
                        <div className="grid grid-cols-3 gap-1.5 rounded-xl border border-white/[0.06] bg-[#09090b] p-1">
                          {(["Hinglish", "English", "Hindi"] as LanguageOption[]).map((lang) => (
                            <button
                              key={lang}
                              type="button"
                              onClick={() => setLanguage(lang)}
                              className={`rounded-lg py-1.5 text-xs font-medium transition ${
                                language === lang
                                  ? "bg-white text-zinc-950 shadow-sm"
                                  : "text-zinc-400 hover:text-zinc-200"
                              }`}
                            >
                              {lang}
                            </button>
                          ))}
                        </div>
                      </div>

                      {/* Speed Slider */}
                      <div>
                        <div className="mb-2 flex items-center justify-between">
                          <label className="text-xs font-medium text-zinc-400">Speed</label>
                          <div className="flex items-center gap-2">
                            <span className="font-mono text-xs text-zinc-200">
                              {speed.toFixed(2)}x
                            </span>
                            {speed !== 1.0 && (
                              <button
                                type="button"
                                onClick={() => setSpeed(1.0)}
                                className="text-zinc-500 transition hover:text-white"
                                title="Reset speed to 1.00x"
                              >
                                <RotateCcw className="h-3 w-3" />
                              </button>
                            )}
                          </div>
                        </div>
                        <input
                          type="range"
                          min={0.75}
                          max={1.35}
                          step={0.05}
                          value={speed}
                          onChange={(e) => setSpeed(Number(e.target.value))}
                          className="studio-slider w-full"
                        />
                        <div className="mt-1.5 flex justify-between text-[11px] text-zinc-500">
                          <span>Slower</span>
                          <span>Normal</span>
                          <span>Faster</span>
                        </div>
                      </div>

                      {/* Sample Rate */}
                      <div>
                        <label className="mb-2 block text-xs font-medium text-zinc-400">
                          Audio Quality
                        </label>
                        <div className="grid grid-cols-3 gap-1.5">
                          {([24000, 44100, 48000] as const).map((sr) => (
                            <button
                              key={sr}
                              type="button"
                              onClick={() => setSampleRate(sr)}
                              className={`rounded-lg border py-2 text-xs font-medium transition ${
                                sampleRate === sr
                                  ? "border-white/30 bg-white/[0.1] text-white"
                                  : "border-white/[0.06] bg-[#0c0c0f] text-zinc-400 hover:border-white/15"
                              }`}
                            >
                              {sr / 1000} kHz
                            </button>
                          ))}
                        </div>
                      </div>

                      {/* Seed */}
                      <div>
                        <label className="mb-2 block text-xs font-medium text-zinc-400">
                          Prosody Seed
                        </label>
                        <div className="flex items-center gap-2">
                          <input
                            type="number"
                            value={seed}
                            onChange={(e) => setSeed(Math.max(0, Number(e.target.value) || 0))}
                            className="w-full rounded-lg border border-white/[0.08] bg-[#0c0c0f] px-3 py-2 font-mono text-xs text-white focus:border-white/25 focus:outline-none"
                          />
                          <button
                            type="button"
                            onClick={() => setSeed(Math.floor(Math.random() * 10000))}
                            className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-white/[0.08] bg-[#0c0c0f] px-3 py-2 text-xs text-zinc-300 transition hover:bg-white/[0.06] hover:text-white"
                            title="Randomize seed"
                          >
                            <Dices className="h-3.5 w-3.5" />
                            Random
                          </button>
                        </div>
                      </div>
                    </div>
                  ) : (
                    <div className="space-y-2.5">
                      {history.length === 0 ? (
                        <div className="rounded-xl border border-dashed border-white/[0.08] p-8 text-center text-xs text-zinc-500">
                          No generations yet. Type a script and click Generate speech.
                        </div>
                      ) : (
                        <div className="max-h-[460px] space-y-2 overflow-y-auto pr-1">
                          {history.map((job) => {
                            const isSelected = activeJob?.job_id === job.job_id;
                            return (
                              <button
                                key={job.job_id}
                                type="button"
                                onClick={() => setActiveJob(job)}
                                className={`w-full rounded-xl border p-3 text-left transition ${
                                  isSelected
                                    ? "border-white/25 bg-white/[0.07]"
                                    : "border-white/[0.06] bg-[#0c0c0f] hover:border-white/15"
                                }`}
                              >
                                <div className="flex items-center justify-between gap-2">
                                  <span className="truncate text-xs font-medium text-white">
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
                                <div className="mt-1.5 flex items-center justify-between text-[11px] text-zinc-500">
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
                  )}
                </div>
              </div>
            </div>
          )}

          {/* VIEW 2: BATCH QUEUE */}
          {navTab === "batch" && (
            <div className="mx-auto max-w-4xl space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-white/[0.08] bg-[#111115] p-5">
                <div>
                  <h2 className="text-sm font-semibold text-white">Batch Narration Queue</h2>
                  <p className="text-xs text-zinc-500">
                    Queue multiple YouTube hooks, chapters, or CTAs sequentially at {sampleRate / 1000}{" "}
                    kHz ({speed.toFixed(2)}x speed).
                  </p>
                </div>
                <div className="flex items-center gap-2.5">
                  <button
                    type="button"
                    onClick={handleAddBatchItem}
                    className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.12] bg-white/[0.04] px-4 py-2 text-xs font-medium text-zinc-200 transition hover:bg-white/[0.1]"
                  >
                    <Plus className="h-3.5 w-3.5" />
                    Add Script
                  </button>
                  <button
                    type="button"
                    disabled={submitting}
                    onClick={() => void handleSubmitBatch()}
                    className="inline-flex items-center gap-2 rounded-full bg-white px-5 py-2 text-xs font-semibold text-zinc-950 transition hover:bg-zinc-200 disabled:opacity-40"
                  >
                    {submitting ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Play className="h-3.5 w-3.5" />
                    )}
                    Run Batch ({batchItems.length})
                  </button>
                </div>
              </div>

              <div className="space-y-3">
                {batchItems.map((item, idx) => (
                  <div
                    key={item.id}
                    className="rounded-2xl border border-white/[0.08] bg-[#111115] p-4"
                  >
                    <div className="mb-3 flex flex-wrap items-center gap-2.5">
                      <span className="flex h-6 w-6 items-center justify-center rounded-md bg-white/[0.06] font-mono text-[11px] text-zinc-400">
                        {idx + 1}
                      </span>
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
                        className="flex-1 rounded-lg border border-white/[0.08] bg-[#0c0c0f] px-3 py-1.5 text-xs text-white focus:border-white/25 focus:outline-none"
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
                        className="rounded-lg border border-white/[0.08] bg-[#0c0c0f] px-3 py-1.5 text-xs text-zinc-200 focus:outline-none"
                      >
                        <option value="Hinglish">Hinglish</option>
                        <option value="English">English</option>
                        <option value="Hindi">Hindi</option>
                      </select>
                      <button
                        type="button"
                        onClick={() =>
                          setBatchItems((prev) => prev.filter((row) => row.id !== item.id))
                        }
                        className="rounded-lg border border-white/[0.08] p-1.5 text-zinc-400 transition hover:border-rose-500/40 hover:text-rose-300"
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
                      className="w-full rounded-xl border border-white/[0.06] bg-[#0c0c0f] px-3.5 py-2.5 text-xs leading-relaxed text-zinc-200 placeholder-zinc-600 focus:border-white/25 focus:outline-none"
                    />
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* VIEW 3: FULL HISTORY */}
          {navTab === "history" && (
            <div className="mx-auto max-w-5xl space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="relative flex-1 sm:max-w-xs">
                  <Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-zinc-500" />
                  <input
                    type="text"
                    value={historySearch}
                    onChange={(e) => setHistorySearch(e.target.value)}
                    placeholder="Search title, language, or status..."
                    className="w-full rounded-xl border border-white/[0.08] bg-[#111115] py-2 pl-9 pr-3 text-xs text-white placeholder-zinc-500 focus:border-white/25 focus:outline-none"
                  />
                </div>
                <button
                  type="button"
                  onClick={() => void loadInitialData()}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-white/[0.08] bg-[#111115] px-3.5 py-2 text-xs text-zinc-300 transition hover:bg-white/[0.06]"
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${refreshing ? "animate-spin" : ""}`} />
                  Refresh
                </button>
              </div>

              {filteredHistory.length === 0 ? (
                <div className="rounded-2xl border border-dashed border-white/[0.08] bg-[#111115]/50 p-12 text-center text-sm text-zinc-500">
                  No matching synthesis jobs found.
                </div>
              ) : (
                <div className="overflow-hidden rounded-2xl border border-white/[0.08] bg-[#111115]">
                  <div className="divide-y divide-white/[0.06]">
                    {filteredHistory.map((job) => {
                      const isSelected = activeJob?.job_id === job.job_id;
                      return (
                        <div
                          key={job.job_id}
                          className={`flex flex-wrap items-center justify-between gap-4 px-5 py-4 transition ${
                            isSelected ? "bg-white/[0.05]" : "hover:bg-white/[0.02]"
                          }`}
                        >
                          <div className="min-w-0 flex-1">
                            <div className="flex items-center gap-2.5">
                              <FileAudio className="h-4 w-4 shrink-0 text-zinc-400" />
                              <span className="truncate text-sm font-medium text-white">
                                {job.title}
                              </span>
                              <span
                                className={`rounded-full border px-2 py-0.5 text-[10px] capitalize ${getStatusBadgeClass(
                                  job.status
                                )}`}
                              >
                                {job.status}
                              </span>
                            </div>
                            <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-zinc-500">
                              <span>{job.language}</span>
                              <span>·</span>
                              <span>{(job.sample_rate / 1000).toFixed(1)} kHz</span>
                              <span>·</span>
                              <span>Duration: {formatDuration(job.total_duration_sec)}</span>
                            </div>
                          </div>

                          <div className="flex items-center gap-2">
                            <button
                              type="button"
                              onClick={() => setActiveJob(job)}
                              className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.1] bg-white/[0.05] px-3.5 py-1.5 text-xs font-medium text-white transition hover:bg-white/[0.12]"
                            >
                              <Play className="h-3 w-3" />
                              Load
                            </button>
                            {job.status === "completed" && job.outputs?.wav && (
                              <a
                                href={getDownloadUrl(job.job_id, "wav")}
                                download
                                className="inline-flex items-center gap-1 rounded-full border border-white/[0.08] px-3 py-1.5 text-xs text-zinc-300 transition hover:bg-white/[0.08]"
                              >
                                <Download className="h-3 w-3" />
                                WAV
                              </a>
                            )}
                            {job.status === "completed" && job.outputs?.mp3 && (
                              <a
                                href={getDownloadUrl(job.job_id, "mp3")}
                                download
                                className="inline-flex items-center gap-1 rounded-full bg-white px-3 py-1.5 text-xs font-medium text-zinc-950 transition hover:bg-zinc-200"
                              >
                                <Download className="h-3 w-3" />
                                MP3
                              </a>
                            )}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* VIEW 4: VOICE & BENCHMARKS */}
          {navTab === "benchmarks" && (
            <div className="mx-auto max-w-5xl space-y-6">
              <div className="rounded-2xl border border-white/[0.08] bg-[#111115] p-6">
                <div className="flex flex-wrap items-center justify-between gap-4">
                  <div className="flex items-center gap-4">
                    <div className="flex h-14 w-14 items-center justify-center rounded-full bg-gradient-to-br from-amber-400 to-orange-500 text-lg font-bold text-zinc-950">
                      RS
                    </div>
                    <div>
                      <h2 className="text-lg font-semibold text-white">
                        Raj Shamani Neural Voice
                      </h2>
                      <p className="text-xs text-zinc-400">
                        {health?.model_id ?? "openbmb/VoxCPM2"} · Single-Speaker Fine-Tune
                      </p>
                    </div>
                  </div>
                  <span
                    className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium ${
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
                      : "Baseline / LoRA Pending"}
                  </span>
                </div>
              </div>

              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
                <div className="rounded-2xl border border-white/[0.08] bg-[#111115] p-5">
                  <div className="text-xs text-zinc-500">Curated Dataset</div>
                  <div className="mt-2 text-2xl font-semibold text-white">
                    {experiments?.dataset?.num_segments ?? 884}
                  </div>
                  <div className="mt-1 text-xs text-zinc-400">
                    {experiments?.dataset?.total_duration_hours?.toFixed(2) ?? "3.85"} hours of
                    clean speech
                  </div>
                </div>

                <div className="rounded-2xl border border-white/[0.08] bg-[#111115] p-5">
                  <div className="text-xs text-zinc-500">Dataset SNR & ECAPA</div>
                  <div className="mt-2 text-2xl font-semibold text-white">
                    {experiments?.dataset?.mean_snr_db?.toFixed(1) ?? "35.5"} dB
                  </div>
                  <div className="mt-1 text-xs text-zinc-400">
                    Speaker consistency:{" "}
                    {experiments?.dataset?.mean_speaker_similarity?.toFixed(3) ?? "0.687"}
                  </div>
                </div>

                <div className="rounded-2xl border border-white/[0.08] bg-[#111115] p-5">
                  <div className="text-xs text-zinc-500">Baseline WER (14 prompts)</div>
                  <div className="mt-2 text-2xl font-semibold text-white">
                    {baselineAll ? `${(baselineAll.mean_wer * 100).toFixed(2)}%` : "7.78%"}
                  </div>
                  <div className="mt-1 text-xs text-zinc-400">
                    {loraAll?.mean_wer != null
                      ? `LoRA WER: ${(loraAll.mean_wer * 100).toFixed(2)}%`
                      : "Zero-shot VoxCPM2 baseline"}
                  </div>
                </div>

                <div className="rounded-2xl border border-white/[0.08] bg-[#111115] p-5">
                  <div className="text-xs text-zinc-500">Speaker Similarity</div>
                  <div className="mt-2 text-2xl font-semibold text-white">
                    {baselineAll ? baselineAll.mean_speaker_similarity.toFixed(4) : "0.5874"}
                  </div>
                  <div className="mt-1 text-xs text-zinc-400">
                    {loraAll?.mean_speaker_similarity != null
                      ? `LoRA Sim: ${loraAll.mean_speaker_similarity.toFixed(4)}`
                      : "ECAPA-TDNN cosine score"}
                  </div>
                </div>
              </div>
            </div>
          )}
        </main>

        {/* Sticky Bottom ElevenLabs-Style Audio Player Bar */}
        {activeJob && (
          <div className="fixed bottom-0 left-0 right-0 z-30 border-t border-white/[0.08] bg-[#0c0c0f]/95 px-4 py-3 backdrop-blur-xl md:left-64 md:px-8">
            <audio
              ref={audioRef}
              key={`${activeJob.job_id}-${audioRevision}`}
              src={activeAudioSrc}
              onPlay={() => setIsPlaying(true)}
              onPause={() => setIsPlaying(false)}
              onEnded={() => setIsPlaying(false)}
              onTimeUpdate={(e) => setAudioCurrentTime(e.currentTarget.currentTime)}
              onLoadedMetadata={(e) => setAudioDuration(e.currentTarget.duration)}
            />

            <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4">
              {/* Left: Track Info */}
              <div className="flex min-w-0 items-center gap-3">
                {activeJob.status === "completed" && activeAudioSrc ? (
                  <button
                    type="button"
                    onClick={togglePlayPause}
                    className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-white text-zinc-950 shadow transition hover:scale-105 hover:bg-zinc-200"
                    aria-label={isPlaying ? "Pause" : "Play"}
                  >
                    {isPlaying ? (
                      <Pause className="h-4 w-4 fill-current" />
                    ) : (
                      <Play className="ml-0.5 h-4 w-4 fill-current" />
                    )}
                  </button>
                ) : activeJob.status === "failed" ? (
                  <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-rose-500/20 text-rose-400">
                    <AlertCircle className="h-5 w-5" />
                  </div>
                ) : (
                  <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-white/[0.08] text-white">
                    <Loader2 className="h-4 w-4 animate-spin" />
                  </div>
                )}

                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <span className="max-w-[220px] truncate text-sm font-medium text-white sm:max-w-xs">
                      {activeJob.title}
                    </span>
                    <span
                      className={`rounded-full border px-2 py-0.5 text-[10px] capitalize ${getStatusBadgeClass(
                        activeJob.status
                      )}`}
                    >
                      {activeJob.status}
                    </span>
                  </div>
                  <div className="truncate text-xs text-zinc-500">
                    {activeJob.status === "failed"
                      ? activeJob.error || activeJob.message
                      : activeJob.status === "completed"
                      ? `${activeJob.language} · ${(activeJob.sample_rate / 1000).toFixed(1)} kHz`
                      : activeJob.message}
                  </div>
                </div>
              </div>

              {/* Center: Seek Bar or Synthesis Progress */}
              <div className="flex min-w-[200px] flex-1 items-center gap-3">
                {activeJob.status === "queued" || activeJob.status === "running" ? (
                  <div className="w-full">
                    <div className="mb-1 flex justify-between text-[11px] text-zinc-400">
                      <span>Synthesizing...</span>
                      <span className="font-mono">{normalizeProgress(activeJob.progress)}%</span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/[0.08]">
                      <div
                        className="h-full rounded-full bg-white transition-all duration-300"
                        style={{ width: `${Math.max(6, normalizeProgress(activeJob.progress))}%` }}
                      />
                    </div>
                  </div>
                ) : activeJob.status === "completed" && activeAudioSrc ? (
                  <>
                    <span className="w-10 text-right font-mono text-[11px] text-zinc-400">
                      {formatDuration(audioCurrentTime)}
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={audioDuration || activeJob.total_duration_sec || 100}
                      step={0.1}
                      value={audioCurrentTime}
                      onChange={(e) => {
                        const val = Number(e.target.value);
                        setAudioCurrentTime(val);
                        if (audioRef.current) {
                          audioRef.current.currentTime = val;
                        }
                      }}
                      className="studio-slider flex-1"
                    />
                    <span className="w-10 font-mono text-[11px] text-zinc-400">
                      {formatDuration(audioDuration || activeJob.total_duration_sec)}
                    </span>
                  </>
                ) : null}
              </div>

              {/* Right: Download Actions */}
              {activeJob.status === "completed" && (
                <div className="flex items-center gap-2">
                  <Volume2 className="hidden h-4 w-4 text-zinc-500 sm:block" />
                  {activeJob.outputs?.wav && (
                    <a
                      href={getDownloadUrl(activeJob.job_id, "wav")}
                      download
                      className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.12] bg-white/[0.04] px-3.5 py-1.5 text-xs font-medium text-zinc-200 transition hover:bg-white/[0.1]"
                    >
                      <Download className="h-3.5 w-3.5" />
                      WAV
                    </a>
                  )}
                  {activeJob.outputs?.mp3 && (
                    <a
                      href={getDownloadUrl(activeJob.job_id, "mp3")}
                      download
                      className="inline-flex items-center gap-1.5 rounded-full bg-white px-3.5 py-1.5 text-xs font-semibold text-zinc-950 transition hover:bg-zinc-200"
                    >
                      <Download className="h-3.5 w-3.5" />
                      MP3
                    </a>
                  )}
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;
