import { useEffect, useMemo, useState } from "react";
import { Download, FlaskConical, Play, RotateCcw, Square, Trash2 } from "lucide-react";
import type { AgentKind, EnvironmentConfig, EvalSummary, TrainingRun } from "./types";
import { GRADE_HELP, STATUS_LABELS, api, canResume, isActive, pct, sensoryLabel, shortSteps } from "./lib";

type Sensory = "log" | "linear" | "both";
type CurvePoint = { t: number; success: number; reward: number };

function parseSeeds(text: string): number[] | null {
  const parts = text.split(/[\s,;]+/).filter(Boolean);
  if (!parts.length) return null;
  const seeds = parts.map(Number);
  if (seeds.some((s) => !Number.isInteger(s) || s < 0 || s > 999999)) return null;
  return [...new Set(seeds)];
}

function LearningCurve({ run }: { run: TrainingRun }) {
  const [points, setPoints] = useState<CurvePoint[]>([]);
  useEffect(() => {
    let disposed = false; let timer: number | undefined;
    const load = async () => {
      try {
        const data = await api<{ points: CurvePoint[] }>(`/api/training/runs/${run.id}/curve`);
        if (!disposed) setPoints(data.points);
      } catch { /* shown as empty */ }
      finally { if (!disposed && isActive(run)) timer = window.setTimeout(load, 3000); }
    };
    setPoints([]); void load();
    return () => { disposed = true; window.clearTimeout(timer); };
  }, [run.id, run.status]);
  const W = 300, H = 118, L = 30, R = 8, T = 8, B = 20;
  const maxT = Math.max(run.planned_timesteps, points.at(-1)?.t ?? 1);
  const x = (t: number) => L + (t / maxT) * (W - L - R);
  const y = (v: number) => T + (1 - v) * (H - T - B);
  const random = run.grade?.random_success ?? run.evaluation?.random.success_rate;
  const last = points.at(-1);
  return <figure className="curve">
    <figcaption>Training success <small>rolling 50 episodes</small></figcaption>
    {points.length < 2 ? <p className="panel-note">{isActive(run) ? "Waiting for the first episodes…" : "No training episodes recorded."}</p> :
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Training success rate reaching ${pct(last?.success)}`}>
        {[0, 0.5, 1].map((v) => <g key={v}><line x1={L} x2={W - R} y1={y(v)} y2={y(v)} className="curve-grid" /><text x={L - 5} y={y(v) + 3} className="curve-axis" textAnchor="end">{v * 100}%</text></g>)}
        {random != null && <><line x1={L} x2={W - R} y1={y(random)} y2={y(random)} className="curve-random" /><text x={W - R} y={y(random) - 4} className="curve-axis" textAnchor="end">random {pct(random)}</text></>}
        <polyline className="curve-line" points={points.map((p) => `${x(p.t)},${y(p.success)}`).join(" ")} />
        {last && <circle cx={x(last.t)} cy={y(last.success)} r="3" className="curve-dot" />}
        <text x={L} y={H - 5} className="curve-axis">0</text>
        <text x={W - R} y={H - 5} className="curve-axis" textAnchor="end">{Math.round(maxT / 1000)}k steps</text>
      </svg>}
  </figure>;
}

function EvalTable({ run }: { run: TrainingRun }) {
  const rows: [string, EvalSummary | undefined][] = [["Sampled", run.evaluation?.ppo_stochastic], ["Most-likely", run.evaluation?.ppo], ["Random", run.evaluation?.random]];
  return <table className="eval-table">
    <thead><tr><th>Held-out</th><th>Success</th><th>Steps to fruit</th></tr></thead>
    <tbody>{rows.filter(([, r]) => r).map(([name, r]) => <tr key={name}><th>{name}</th><td>{pct(r!.success_rate)}</td><td>{r!.successful_mean_steps?.toFixed(0) ?? "—"}</td></tr>)}</tbody>
  </table>;
}

function RunDetails({ run, busy, onDelete, onTrainAgain, onResume }: {
  run: TrainingRun; busy: boolean; onDelete: () => void; onTrainAgain: () => void; onResume: () => void;
}) {
  const link = (name: string) => `/api/training/runs/${run.id}/files/${name}`;
  const grade = run.grade;
  return <section className="run-details">
    <div className="details-head">
      <div><strong>Seed {run.training_seed ?? "—"} · {sensoryLabel(run)}</strong><small>{new Date(run.created_at).toLocaleString()} · {run.id.slice(0, 6)}</small></div>
      <span className={`grade-chip big ${grade?.level ?? (isActive(run) ? "active" : "none")}`} title={GRADE_HELP}>{grade?.label ?? STATUS_LABELS[run.status] ?? run.status}</span>
    </div>
    {grade && <p className="grade-line" title={GRADE_HELP}>
      Closes <strong>{Math.round(100 * Math.max(0, grade.skill))}%</strong> of the gap from random to perfect
      <small> ({grade.mode === "sampled" ? "sampled actions" : "most-likely action"}{grade.low_confidence ? " · few test episodes" : ""})</small>
    </p>}
    {isActive(run) && <progress className="training-progress" value={run.timesteps} max={run.planned_timesteps} aria-label="Training progress" />}
    {canResume(run) && <div className="resume-card">
      <span>{STATUS_LABELS[run.status] ?? run.status} at {shortSteps(run.timesteps)} of {shortSteps(run.planned_timesteps)} steps.
        {run.checkpoint_timesteps != null ? ` Last checkpoint: ${shortSteps(run.checkpoint_timesteps)}.` : ""}</span>
      <button className="icon-control" onClick={onResume} disabled={busy}><Play size={13} /> Resume</button>
    </div>}
    <LearningCurve run={run} />
    {run.evaluation ? <EvalTable run={run} /> : !isActive(run) && <p className="panel-note">Not evaluated.</p>}
    {run.status === "failed" && run.message && <p className="error-banner">{run.message}</p>}
    <details className="more">
      <summary>More</summary>
      <dl>
        <dt>Status</dt><dd>{STATUS_LABELS[run.status] ?? run.status}</dd>
        <dt>Training steps</dt><dd>{run.timesteps.toLocaleString()} / {run.planned_timesteps.toLocaleString()}</dd>
        <dt>Episodes</dt><dd>{run.episodes.toLocaleString()}</dd>
        <dt>Time</dt><dd>{Math.round(run.elapsed_seconds)} s</dd>
        {run.parameter_count != null && <><dt>Parameters</dt><dd>{run.parameter_count.toLocaleString()}</dd></>}
        {grade && <><dt>Random baseline</dt><dd>{pct(grade.random_success)} over {grade.random_episodes} episodes</dd></>}
      </dl>
      {run.message && run.status !== "failed" && <p className="panel-note">{run.message}</p>}
      <div className="downloads"><Download size={13} /><a href={link("config.json")}>Settings</a><a href={link("status.json")}>Status</a>
        {run.episodes > 0 && <a href={link("episodes.csv")}>Episodes</a>}{run.checkpoint && <a href={link("model.zip")}>Checkpoint</a>}
        {run.evaluation && <a href={link("evaluation.json")}>Evaluation</a>}</div>
      <div className="more-actions">
        <button className="icon-control" onClick={onTrainAgain} disabled={busy || !run.environment}><RotateCcw size={14} /> Train again</button>
        <button className="icon-control danger" onClick={onDelete} disabled={busy || isActive(run)}><Trash2 size={14} /> Delete</button>
      </div>
    </details>
  </section>;
}

export function TrainPanel({ agent, runs, available, config, hasDraftChanges, selected, onStarted, onDelete }: {
  agent?: AgentKind; runs: TrainingRun[]; available: boolean; config: EnvironmentConfig; hasDraftChanges: boolean; selected?: TrainingRun;
  onStarted: (firstRunId: string) => void; onDelete: (run: TrainingRun) => void;
}) {
  const [seedsText, setSeedsText] = useState("0, 1, 2");
  const [sensory, setSensory] = useState<Sensory>("log");
  const [steps, setSteps] = useState(100000);
  const [episodes, setEpisodes] = useState(100);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const seeds = useMemo(() => parseSeeds(seedsText), [seedsText]);
  const count = (seeds?.length ?? 0) * (sensory === "both" ? 2 : 1);
  const minutes = Math.max(1, Math.round(count * (steps / 100000) * 1.5));
  const active = runs.filter(isActive);
  const current = active.find((run) => run.status !== "queued") ?? active[0];
  const trainable = agent?.trainable && agent.status === "ready";
  const blocked = !trainable ? "Pick PPO · MLP or a connectome agent on the left to train it."
    : !available ? "PPO dependencies are missing on the server." : hasDraftChanges ? "Apply or discard the environment changes first."
    : config.observation_mode !== "odor" ? "Training needs the Bilateral odor observation." : null;

  const train = async (body: Record<string, unknown>) => {
    setPending(true); setError(null);
    try {
      const created = await api<{ runs: TrainingRun[] }>("/api/training/runs", { method: "POST", body: JSON.stringify(body) });
      onStarted(created.runs[0].id);
    } catch (caught) { setError((caught as Error).message); }
    finally { setPending(false); }
  };
  const start = () => seeds && agent && train({ environment: config, total_timesteps: steps, seeds, evaluation_episodes: episodes,
    sensory_transform: sensory, agent: agent.id });
  const trainAgain = (run: TrainingRun) => train({ environment: run.environment, total_timesteps: run.planned_timesteps,
    seeds: [run.training_seed ?? 0], evaluation_episodes: run.evaluation_episodes, sensory_transform: run.sensory_transform === "log" ? "log" : "linear",
    agent: run.agent ?? "ppo_mlp" });
  const resume = async (run: TrainingRun) => {
    setPending(true); setError(null);
    try { await api(`/api/training/runs/${run.id}/resume`, { method: "POST", body: "{}" }); onStarted(run.id); }
    catch (caught) { setError((caught as Error).message); }
    finally { setPending(false); }
  };
  const stop = async () => {
    if (!current) return;
    setPending(true);
    try { await api(`/api/training/runs/${current.id}/stop`, { method: "POST", body: "{}" }); }
    catch (caught) { setError((caught as Error).message); }
    finally { setPending(false); }
  };

  return <section className="side-panel train-panel" aria-label="Training">
    <h2 className="panel-label"><FlaskConical size={14} /> Train {trainable ? agent!.label : "an agent"}</h2>
    {current ? <div className="batch-card" role="status">
      <div><strong>{STATUS_LABELS[current.status]} · seed {current.training_seed} · {sensoryLabel(current)}</strong>
        <small>{current.batch_size && current.batch_size > 1 ? `Run ${(current.batch_index ?? 0) + 1} of ${current.batch_size} · ` : ""}{current.timesteps.toLocaleString()} / {current.planned_timesteps.toLocaleString()} steps</small></div>
      <progress className="training-progress" value={current.status === "evaluating" ? current.evaluation_done : current.timesteps}
        max={current.status === "evaluating" ? current.evaluation_episodes : current.planned_timesteps} />
      <button className="icon-control" onClick={() => void stop()} disabled={pending}><Square size={13} /> Stop{active.length > 1 ? " all" : ""}</button>
    </div> :
    <form className="train-form" onSubmit={(e) => { e.preventDefault(); void start(); }}>
      <label>Seeds<input value={seedsText} onChange={(e) => setSeedsText(e.target.value)} placeholder="0, 1, 2" aria-invalid={!seeds} /></label>
      <label>Odor input<select value={sensory} onChange={(e) => setSensory(e.target.value as Sensory)}>
        <option value="log">Log odor (fixed)</option><option value="linear">Raw odor (pre-fix)</option><option value="both">Both, to compare</option>
      </select></label>
      <details className="more">
        <summary>Advanced</summary>
        <label>Training steps<input type="number" min="1024" max="10000000" value={steps} onChange={(e) => setSteps(Number(e.target.value))} /></label>
        <label>Test episodes per policy<input type="number" min="1" max="1000" value={episodes} onChange={(e) => setEpisodes(Number(e.target.value))} /></label>
      </details>
      <button className="primary-control" type="submit" disabled={pending || !seeds || !!blocked || count > 20}>
        <Play size={15} /> Train {count > 1 ? `${count} runs` : "1 run"}{agent?.id === "ppo_random_graph" && count > 0 ? " · one shuffle per seed" : ""}
      </button>
      <small className="panel-note">{!seeds ? "Enter seeds as numbers, e.g. 0, 1, 2." : count > 20 ? "At most 20 runs at once." : blocked ?? `About ${minutes} min in the background. Uses the current arena.`}</small>
    </form>}
    {error && <p className="error-banner" role="alert">{error}</p>}
    {selected ? <RunDetails run={selected} busy={pending || !!current} onDelete={() => onDelete(selected)}
      onTrainAgain={() => void trainAgain(selected)} onResume={() => void resume(selected)} />
      : <p className="panel-note">Select a run on the left to see its grade, learning curve and test results.</p>}
  </section>;
}
