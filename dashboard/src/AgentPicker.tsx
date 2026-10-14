import { Bot, Dices, Info, Network, Play, Shuffle, Trash2 } from "lucide-react";
import type { AgentKind, Controller, TrainingRun } from "./types";
import { GRADE_HELP, STATUS_LABELS, isActive, isReplayable, pct, sensoryLabel, shortSteps } from "./lib";

const ICONS: Record<string, typeof Bot> = { random: Dices, ppo_mlp: Bot, ppo_bio: Network, ppo_random_graph: Shuffle, dqn_mlp: Bot };

function runSummary(run: TrainingRun) {
  if (isActive(run)) {
    if (run.status === "queued") return `Queued · run ${(run.batch_index ?? 0) + 1} of ${run.batch_size ?? 1}`;
    if (run.status === "evaluating") return `Evaluating ${run.evaluation_done}/${run.evaluation_episodes}`;
    return `Training ${Math.round((100 * run.timesteps) / Math.max(1, run.planned_timesteps))}%`;
  }
  if (run.grade) return `${pct(run.grade.policy_success)} vs ${pct(run.grade.random_success)} random`;
  if (run.checkpoint && run.checkpoint_timesteps != null && run.checkpoint_timesteps < run.planned_timesteps)
    return `${STATUS_LABELS[run.status] ?? run.status} · saved at ${shortSteps(run.checkpoint_timesteps)}, can resume`;
  return run.checkpoint ? `${STATUS_LABELS[run.status] ?? run.status} · not evaluated` : STATUS_LABELS[run.status] ?? run.status;
}

export function RunsPanel({ kinds, runs, agentTab, controller, selectedRunId, busy, onAgentTab, onSelectRun, onDelete, onClearAll }: {
  kinds: AgentKind[]; runs: TrainingRun[]; agentTab: string; controller?: Controller; selectedRunId: string | null; busy: boolean;
  onAgentTab: (kind: string) => void; onSelectRun: (run: TrainingRun) => void;
  onDelete: (run: TrainingRun) => void; onClearAll: () => void;
}) {
  const runsFor = (kind: string) => runs.filter((run) => (run.agent ?? "ppo_mlp") === kind);
  const tab = kinds.find((kind) => kind.id === agentTab);
  const list = tab?.trainable ? runsFor(agentTab) : [];
  return <section className="side-panel runs-panel" aria-label="Agents and runs">
    <h2 className="panel-label">Agent</h2>
    <div className="agent-list" role="radiogroup" aria-label="Agent">
      {kinds.map((kind) => {
        const Icon = ICONS[kind.id] ?? Bot;
        const count = kind.trainable ? runsFor(kind.id).length : null;
        return <button key={kind.id} role="radio" aria-checked={agentTab === kind.id} title={kind.description}
          className={`agent-option ${agentTab === kind.id ? "on" : ""}`} disabled={kind.status !== "ready" || busy}
          onClick={() => onAgentTab(kind.id)}>
          <Icon size={16} /><span>{kind.label}</span>
          <em>{kind.status === "planned" ? "soon" : count ?? ""}</em>
        </button>;
      })}
    </div>

    {agentTab === "random" ? (
      <p className="panel-note">The random agent is driving the arena. Every grade is measured against it.</p>
    ) : <>
      <div className="panel-label-row">
        <h2 className="panel-label">Runs</h2>
        <span className="grade-legend" title={GRADE_HELP}>
          <i className="dot really_good" />Really good <i className="dot good" />Good <i className="dot bad" />Bad <Info size={13} />
        </span>
      </div>
      {list.length === 0 ? <p className="panel-note">No runs yet. Train one with the panel on the right.</p> :
        <ul className="run-list">
          {list.map((run) => {
            const level = run.grade?.level ?? (isActive(run) ? "active" : "none");
            const inArena = controller?.run_id === run.id;
            return <li key={run.id} className={`run-row grade-${level} ${selectedRunId === run.id ? "selected" : ""} ${inArena ? "in-arena" : ""}`}>
              <button className="run-main" onClick={() => onSelectRun(run)} disabled={busy}
                title={isReplayable(run) ? "Show details and load into the arena" : "Show details"}>
                <span className="run-top">
                  <strong>Seed {run.training_seed ?? "—"} · {sensoryLabel(run)}</strong>
                  <span className={`grade-chip ${level}`}>{run.grade?.label ?? STATUS_LABELS[run.status] ?? run.status}</span>
                </span>
                <small>{shortSteps(isActive(run) ? run.planned_timesteps : run.timesteps)} steps · {runSummary(run)}</small>
                {inArena && <span className="arena-tag"><Play size={10} /> In the arena</span>}
              </button>
              <button className="row-delete" onClick={() => onDelete(run)} disabled={busy || isActive(run)} aria-label="Delete run" title="Delete run"><Trash2 size={14} /></button>
            </li>;
          })}
        </ul>}
      {runs.length > 0 && <button className="danger-link" onClick={onClearAll} disabled={busy || runs.some(isActive)}>
        <Trash2 size={13} /> Clear all runs
      </button>}
    </>}
  </section>;
}
