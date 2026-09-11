import { useEffect, useState } from "react";
import { Play, Square, Download, FlaskConical } from "lucide-react";
import type { EnvironmentConfig } from "./types";

type Summary = { episodes: number; success_rate: number; mean_reward: number; mean_steps: number; successful_mean_steps: number | null };
type Run = {
  id: string; status: string; created_at: string; timesteps: number; planned_timesteps: number;
  episodes: number; elapsed_seconds: number; checkpoint: boolean; message?: string;
  recent_success_rate?: number | null; recent_mean_reward?: number | null;
  evaluation_done: number; evaluation_episodes: number; parameter_count?: number;
  evaluation?: { ppo: Summary; random: Summary };
  history: { episode: number; reward: number; success: boolean; timesteps: number }[];
};
const active = (run?: Run) => !!run && ["queued", "training", "evaluating"].includes(run.status);
const labels: Record<string, string> = { queued: "Starting worker", training: "Training PPO", evaluating: "Evaluating saved policy", completed: "Completed", stopped: "Stopped", failed: "Failed", interrupted: "Interrupted" };
async function request<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(`/api/training/${path}`, body === undefined ? undefined : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const value = await response.json();
  if (!response.ok) throw new Error(typeof value.detail === "string" ? value.detail : "Invalid training settings.");
  return value;
}
const percent = (value?: number | null) => value == null ? "—" : `${(100 * value).toFixed(1)}%`;

export function TrainingPanel({ config, hasDraftChanges }: { config: EnvironmentConfig; hasDraftChanges: boolean }) {
  const [runs, setRuns] = useState<Run[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [available, setAvailable] = useState(false);
  const [budget, setBudget] = useState(100000);
  const [seed, setSeed] = useState(42);
  const [episodes, setEpisodes] = useState(50);
  const [pending, setPending] = useState(false);
  const [stopRequested, setStopRequested] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [connected, setConnected] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  useEffect(() => {
    let disposed = false;
    let timer: number;
    const poll = async () => {
      try {
        const data = await request<{ available: boolean; runs: Run[] }>("runs");
        if (!disposed) { setRuns(data.runs); setAvailable(data.available); setError(null); setConnected(true); }
      } catch (caught) {
        if (!disposed) { setError((caught as Error).message); setConnected(false); }
      } finally {
        if (!disposed) timer = window.setTimeout(poll, 1500);
      }
    };
    void poll();
    return () => { disposed = true; window.clearTimeout(timer); };
  }, []);
  const run = runs.find((item) => item.id === selected) ?? runs[0];
  const busy = runs.some(active);
  const progress = run ? Math.min(100, 100 * run.timesteps / run.planned_timesteps) : 0;
  const start = async () => {
    setPending(true); setActionError(null);
    try {
      const created = await request<Run>("runs", { environment: config, total_timesteps: budget, seed, evaluation_episodes: episodes });
      setRuns((current) => [created, ...current]); setSelected(created.id);
    } catch (caught) { setActionError((caught as Error).message); }
    finally { setPending(false); }
  };
  const stop = async () => {
    if (!run) return;
    setPending(true); setActionError(null);
    try { await request(`runs/${run.id}/stop`, {}); setStopRequested(run.id); }
    catch (caught) { setActionError((caught as Error).message); }
    finally { setPending(false); }
  };
  const link = (name: string) => `/api/training/runs/${run?.id}/files/${name}`;
  return <section className="training-panel" aria-labelledby="training-title">
    <div className="training-heading">
      <div><span className="eyebrow">01 / CONVENTIONAL BASELINE</span><h2 id="training-title"><FlaskConical size={22} /> Train & evaluate</h2></div>
      <span className="training-badge">PPO · MLP · CPU</span>
    </div>
    <p className="training-intro">Learn from left and right odor readings. Each run saves its settings and policy, then compares PPO with a random agent on new episode seeds.</p>
    <ol className="training-flow"><li><strong>1. Configure</strong><span>Apply arena settings</span></li><li><strong>2. Train</strong><span>Collect steps and update policy</span></li><li><strong>3. Evaluate</strong><span>New seeds · no learning</span></li></ol>
    <div className="training-config-summary">Next run · applied arena: <strong>{config.arena_width} × {config.arena_height}</strong> · {config.max_steps} steps/episode · {config.observation_mode === "odor" ? "2 odor inputs" : "Position debug"} · odor {config.odor_enabled ? "on" : "off"} · <a href="#environment-designer">Edit environment</a></div>
    {hasDraftChanges && <p className="training-notice">Unapplied changes in the designer. Apply & reset before starting a new run.</p>}
    {config.observation_mode !== "odor" && <p className="training-notice">Select Bilateral odor and apply it to train this baseline.</p>}
    {!config.odor_enabled && <p className="training-notice">Odor is disabled: this run will be a zero-input ablation.</p>}
    {!available && connected && <p className="training-notice">PPO dependencies are missing. Install the project requirements and restart the server.</p>}
    <form onSubmit={(event) => { event.preventDefault(); void start(); }}>
      <fieldset className="training-fields" disabled={pending || busy}>
        <label>Training steps<input type="number" min="1024" max="10000000" required value={budget} onChange={(e) => setBudget(Number(e.target.value))} /><small>Rounded up to full 1,024-step rollouts</small></label>
        <label>Training seed<input type="number" min="0" max="999999" required value={seed} onChange={(e) => setSeed(Number(e.target.value))} /><small>Controls initialization and training</small></label>
        <label>Evaluation episodes<input type="number" min="1" max="1000" required value={episodes} onChange={(e) => setEpisodes(Number(e.target.value))} /><small>Per policy, using the same new seeds</small></label>
      </fieldset>
      <div className="training-actions"><button className="primary-control" type="submit" disabled={pending || busy || !available || !connected || hasDraftChanges || config.observation_mode !== "odor"}><Play size={16} />{busy ? "Run in progress" : "Start training"}</button><span>Runs independently of the random-agent arena below.</span></div>
    </form>
    {(error || actionError) && <p className="error-banner" role="alert">{error || actionError}</p>}
    {run ? <div className="training-results">
      <div className="training-run-selector"><label htmlFor="saved-run">Saved runs</label><select id="saved-run" value={run.id} onChange={(e) => setSelected(e.target.value)}>{runs.map((item) => <option key={item.id} value={item.id}>{new Date(item.created_at).toLocaleString()} · {labels[item.status]} · {item.id.slice(0, 6)}</option>)}</select></div>
      <p className="training-progress-label">This run uses its saved settings. Changes to the environment designer apply only to new runs.</p>
      <div className="training-status" role="status"><strong>{stopRequested === run.id && active(run) ? "Stopping · saving policy…" : labels[run.status] ?? run.status}</strong><span>{run.elapsed_seconds.toFixed(0)} s elapsed</span>{active(run) && <button className="icon-control" disabled={pending || stopRequested === run.id || !connected} onClick={() => void stop()}><Square size={14} /> Stop run</button>}</div>
      <progress className="training-progress" value={progress} max="100" aria-label="Training steps completed" />
      <p className="training-progress-label">{run.timesteps.toLocaleString()} / {run.planned_timesteps.toLocaleString()} training steps · {run.episodes} completed episodes{run.status === "evaluating" && ` · Evaluation ${run.evaluation_done}/${run.evaluation_episodes}`}</p>
      <div className="training-metrics"><article><span>Training success · last 100</span><strong>{percent(run.recent_success_rate)}</strong></article><article><span>Training reward · last 100</span><strong>{run.recent_mean_reward?.toFixed(2) ?? "—"}</strong></article><article><span>Policy + value parameters</span><strong>{run.parameter_count?.toLocaleString() ?? "—"}</strong></article></div>
      {run.history.length > 1 && <div className="training-chart"><svg viewBox="0 0 600 100" role="img" aria-label="Training episode reward, recent 100 episodes"><polyline fill="none" stroke="currentColor" strokeWidth="2" points={run.history.map((point, i) => { const values = run.history.map((p) => p.reward); const min = Math.min(...values); const max = Math.max(...values); return `${i * 600 / (values.length - 1)},${90 - (point.reward - min) / Math.max(0.01, max - min) * 80}`; }).join(" ")} /></svg><small>Episode reward · recent {run.history.length} episodes · {Math.min(...run.history.map((p) => p.reward)).toFixed(2)} to {Math.max(...run.history.map((p) => p.reward)).toFixed(2)} · auto-scaled</small></div>}
      {run.evaluation ? <div className="training-evaluation"><h3>Held-out evaluation</h3><p>Saved PPO policy, deterministic actions. Random policy tested on identical episode seeds. No weight updates.</p><div className="training-table-wrap"><table><thead><tr><th>Policy</th><th>Success</th><th>Mean reward</th><th>Steps to fruit¹</th></tr></thead><tbody>{(["ppo", "random"] as const).map((name) => { const result = run.evaluation![name]; return <tr key={name}><th>{name === "ppo" ? "PPO / MLP" : "Random"}</th><td>{percent(result.success_rate)}</td><td>{result.mean_reward.toFixed(2)}</td><td>{result.successful_mean_steps?.toFixed(1) ?? "No successes"}</td></tr>; })}</tbody></table></div><small>¹ Successful episodes only. {run.evaluation.ppo.episodes} episodes per policy. One run does not establish a reliable advantage.</small></div> : <p className="training-empty">Evaluation results appear after training finishes. Training statistics above are not held-out performance.</p>}
      {run.message && <p className={run.status === "failed" ? "error-banner" : "training-notice"}>{run.message}</p>}
      <div className="training-downloads"><Download size={16} /><a href={link("config.json")}>Run settings</a><a href={link("status.json")}>Status & metrics</a>{run.episodes > 0 && <a href={link("episodes.csv")}>Episode CSV</a>}{run.checkpoint && <a href={link("model.zip")}>Policy checkpoint</a>}{run.evaluation && <a href={link("evaluation.json")}>Evaluation JSON</a>}<a href={link("worker.log")}>Worker log</a></div>
    </div> : <div className="training-empty">No training runs yet. Start a baseline to track learning here; the arena preview uses a random agent.</div>}
  </section>;
}
