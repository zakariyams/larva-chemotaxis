import type { EnvironmentConfig, TrainingRun } from "./types";

export async function api<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as { detail?: unknown } | null;
    const detail = typeof body?.detail === "string" ? body.detail : Array.isArray(body?.detail) ? "Invalid settings." : null;
    throw new Error(detail ?? `Request failed (${response.status})`);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export const ACTIVE_STATUSES = ["queued", "training", "evaluating"];
export const isActive = (run?: TrainingRun) => !!run && ACTIVE_STATUSES.includes(run.status);
export const isReplayable = (run: TrainingRun) => run.checkpoint && ["completed", "stopped", "interrupted"].includes(run.status);
/** Unfinished runs with a saved checkpoint can continue training (then get evaluated). */
export const canResume = (run: TrainingRun) => run.checkpoint && ["interrupted", "stopped", "failed"].includes(run.status);
export const pct = (value?: number | null) => (value == null ? "—" : `${Math.round(100 * value)}%`);
export const shortSteps = (steps: number) =>
  steps >= 1_000_000 ? `${(steps / 1_000_000).toFixed(1)}M` : steps >= 1000 ? `${Math.round(steps / 1000)}k` : `${steps}`;
export const sensoryLabel = (run: TrainingRun) => (run.sensory_transform === "log" ? "Log odor" : "Raw odor");

export const STATUS_LABELS: Record<string, string> = {
  queued: "Queued", training: "Training", evaluating: "Evaluating", completed: "Completed",
  stopped: "Stopped", failed: "Failed", interrupted: "Interrupted",
};

export const GRADE_HELP =
  "Grade = share of the reward gap between the random agent and a perfect instant find that this agent closes. " +
  "Random is pooled over every evaluated run in the same arena. Really good ≥ 0.75 · Good ≥ 0.30 · Bad < 0.30. " +
  "A hand-written odor-following rule scores about 0.87.";

/** Arena settings equal apart from the seed. */
export const sameArena = (a?: EnvironmentConfig | null, b?: EnvironmentConfig) => !!a && !!b &&
  (Object.keys(a) as (keyof EnvironmentConfig)[]).every((key) => key === "seed" || a[key] === b[key]);
