/**
 * Typed HTTP client helpers for communicating with the FastAPI TTS backend.
 */

export type LanguageOption = "English" | "Hindi" | "Hinglish";

export interface JobStatus {
  job_id: string;
  title: string;
  status: "queued" | "running" | "completed" | "failed";
  progress: number;
  message: string;
  language: string;
  speed: number;
  sample_rate: number;
  created_at: string;
  total_duration_sec?: number | null;
  generation_time_sec?: number | null;
  paragraphs: string[];
  outputs: Record<string, string>;
  error?: string | null;
}

export interface HealthResponse {
  status: string;
  model_id: string;
  lora_checkpoint_path: string;
  lora_loaded: boolean;
  remote_worker_url: string | null;
  sample_rate: number;
}

export interface ExperimentSummary {
  dataset?: {
    total_duration_minutes?: number;
    total_duration_hours?: number;
    num_segments?: number;
    mean_snr_db?: number;
    mean_speaker_similarity?: number;
  } | null;
  baseline_eval?: {
    summary?: Record<
      string,
      {
        count: number;
        mean_wer: number;
        mean_cer: number;
        mean_speaker_similarity: number;
        mean_rtf: number;
        mean_snr_db: number;
      }
    >;
  } | null;
  lora_eval?: {
    summary?: Record<string, Record<string, number>>;
  } | null;
}

/**
 * Parse FastAPI error payloads into human-readable messages.
 * @param res - Failed HTTP response object.
 * @param fallback - Fallback message if body cannot be parsed.
 * @returns Clean error message string.
 */
async function extractErrorMessage(res: Response, fallback: string): Promise<string> {
  try {
    const text = await res.text();
    if (!text) return `${fallback} (${res.status})`;
    const parsed = JSON.parse(text) as { detail?: unknown; message?: string };
    if (typeof parsed.detail === "string") return parsed.detail;
    if (Array.isArray(parsed.detail)) {
      return parsed.detail
        .map((item: { msg?: string; loc?: unknown[] }) => item.msg || JSON.stringify(item))
        .join("; ");
    }
    if (typeof parsed.message === "string") return parsed.message;
    return text;
  } catch {
    return `${fallback} (${res.status})`;
  }
}

/**
 * Fetch API health and active model/LoRA worker status.
 * @returns Backend health and adapter availability metadata.
 */
export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch("/health");
  if (!res.ok) throw new Error(await extractErrorMessage(res, "Health check failed"));
  return res.json();
}

/**
 * Fetch verified dataset statistics and evaluation benchmarks for the Studio header.
 * @returns Dataset metrics and baseline/LoRA evaluation summaries.
 */
export async function fetchExperimentsSummary(): Promise<ExperimentSummary> {
  const res = await fetch("/experiments/summary");
  if (!res.ok) throw new Error(await extractErrorMessage(res, "Failed loading experiment summary"));
  return res.json();
}

/**
 * Submit a single or long-form script synthesis job.
 * @param payload - Script text and audio synthesis parameters.
 * @returns Initial queued job metadata.
 */
export async function submitSynthesis(payload: {
  text: string;
  language: LanguageOption;
  speed: number;
  sample_rate: 24000 | 44100 | 48000;
  seed: number;
}): Promise<JobStatus> {
  const res = await fetch("/synthesize", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await extractErrorMessage(res, "Synthesis request failed"));
  return res.json();
}

/**
 * Submit multiple named scripts in one batch narration queue.
 * @param items - Array of titled scripts with synthesis settings.
 * @returns Batch submission result containing queued jobs.
 */
export async function submitBatchSynthesis(
  items: Array<{
    title: string;
    text: string;
    language: LanguageOption;
    speed: number;
    sample_rate: 24000 | 44100 | 48000;
    seed: number;
  }>
): Promise<{ count: number; jobs: JobStatus[] }> {
  const res = await fetch("/synthesize/batch", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ items }),
  });
  if (!res.ok) throw new Error(await extractErrorMessage(res, "Batch synthesis failed"));
  return res.json();
}

/**
 * Poll status and progress of an active or completed synthesis job.
 * @param jobId - Unique synthesis job identifier.
 * @returns Latest job status snapshot.
 */
export async function fetchJobStatus(jobId: string): Promise<JobStatus> {
  const res = await fetch(`/jobs/${jobId}`);
  if (!res.ok) throw new Error(`Failed loading job ${jobId}`);
  return res.json();
}

/**
 * Re-synthesize a single edited paragraph inside a completed job and re-stitch full audio.
 * @param jobId - Target job ID.
 * @param paragraphIdx - Zero-based paragraph index.
 * @param text - Optional updated paragraph text.
 * @param seed - Random seed for prosody variation.
 * @returns Updated job metadata with refreshed WAV/MP3 outputs.
 */
export async function regenerateJobParagraph(
  jobId: string,
  paragraphIdx: number,
  text?: string,
  seed: number = 99
): Promise<JobStatus> {
  const res = await fetch(`/jobs/${jobId}/regenerate-paragraph`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ paragraph_idx: paragraphIdx, text, seed }),
  });
  if (!res.ok) throw new Error(await extractErrorMessage(res, "Paragraph regeneration failed"));
  return res.json();
}

/**
 * Load all persisted synthesis jobs ordered newest first.
 * @returns List of previous and active jobs.
 */
export async function fetchHistory(): Promise<{ jobs: JobStatus[] }> {
  const res = await fetch("/history");
  if (!res.ok) throw new Error(`Failed loading history (${res.status})`);
  return res.json();
}

/**
 * Build direct download URL for a generated job waveform.
 * @param jobId - Completed job identifier.
 * @param fmt - Output format ("wav" or "mp3").
 * @returns Endpoint path for downloading or streaming audio.
 */
export function getDownloadUrl(jobId: string, fmt: "wav" | "mp3"): string {
  return `/jobs/${jobId}/download/${fmt}`;
}
