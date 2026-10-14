import { ChevronLeft, ChevronRight, Dna, MoveUp, Pause, Play, RotateCcw, Settings2, StepForward, Wifi } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import type { AgentKind, AgentSelection, EnvironmentConfig, EnvironmentSnapshot, TrailPoint, TrainingRun } from "./types";
import { registerDashboardTools } from "./webmcp";
import { ArenaView } from "./Arena";
import { RunsPanel } from "./AgentPicker";
import { TrainPanel } from "./TrainingPanel";
import { SettingsDrawer } from "./SettingsDrawer";
import { DEFAULT_CONFIG, difficultyScore } from "./environment";
import { GRADE_HELP, api, isActive, isReplayable, sameArena, sensoryLabel } from "./lib";

const RANDOM_SELECTION: AgentSelection = { kind: "random", runId: null, deterministic: false };

function App() {
  const [draft, setDraft] = useState<EnvironmentConfig>(DEFAULT_CONFIG);
  const [activeConfig, setActiveConfig] = useState<EnvironmentConfig>(DEFAULT_CONFIG);
  const [snapshot, setSnapshot] = useState<EnvironmentSnapshot | null>(null);
  const [trail, setTrail] = useState<TrailPoint[]>([]);
  const [running, setRunning] = useState(false);
  const [speed, setSpeed] = useState(10);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [kinds, setKinds] = useState<AgentKind[]>([]);
  const [runs, setRuns] = useState<TrainingRun[]>([]);
  const [available, setAvailable] = useState(false);
  const [connected, setConnected] = useState(false);
  const [agentTab, setAgentTab] = useState("ppo_mlp");
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const sessionIdRef = useRef<string | null>(null);
  const busyRef = useRef(false);
  const draftRef = useRef<EnvironmentConfig>(draft);
  const snapshotRef = useRef<EnvironmentSnapshot | null>(snapshot);
  const agentRef = useRef<AgentSelection>(RANDOM_SELECTION);

  useEffect(() => { draftRef.current = draft; }, [draft]);
  useEffect(() => { snapshotRef.current = snapshot; }, [snapshot]);

  // ---- Saved runs: poll quickly while training, slowly otherwise.
  const refreshRuns = useCallback(async () => {
    try {
      const data = await api<{ available: boolean; runs: TrainingRun[] }>("/api/training/runs");
      setRuns(data.runs); setAvailable(data.available); setConnected(true);
      return data.runs;
    } catch { setConnected(false); return null; }
  }, []);
  const anyActive = runs.some(isActive);
  useEffect(() => {
    let disposed = false; let timer: number;
    const poll = async () => { await refreshRuns(); if (!disposed) timer = window.setTimeout(poll, anyActive ? 1500 : 5000); };
    void poll();
    return () => { disposed = true; window.clearTimeout(timer); };
  }, [refreshRuns, anyActive]);
  useEffect(() => { api<{ agents: AgentKind[] }>("/api/agents").then((d) => setKinds(d.agents)).catch(() => undefined); }, []);

  // ---- Arena session and the agent driving it.
  const attachAgent = useCallback((sessionId: string, selection: AgentSelection) =>
    api<EnvironmentSnapshot>(`/api/sessions/${sessionId}/agent`, {
      method: "POST",
      body: JSON.stringify({ kind: selection.kind, run_id: selection.runId, deterministic: selection.deterministic }),
    }), []);

  const createEnvironment = useCallback(async (config: EnvironmentConfig) => {
    setLoading(true); setRunning(false); setError(null);
    const previousId = sessionIdRef.current;
    try {
      const created = await api<EnvironmentSnapshot>("/api/sessions", { method: "POST", body: JSON.stringify(config) });
      sessionIdRef.current = created.session_id;
      let ready = created;
      if (agentRef.current.kind !== "random") {
        try { ready = await attachAgent(created.session_id, agentRef.current); }
        catch (caught) {
          agentRef.current = RANDOM_SELECTION;
          setError(`${(caught as Error).message} The arena fell back to the random agent.`);
        }
      }
      setSnapshot(ready); setTrail([{ x: ready.agent.x, y: ready.agent.y }]); setActiveConfig(config);
      if (previousId) void api(`/api/sessions/${previousId}`, { method: "DELETE" }).catch(() => undefined);
      return ready;
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not create the environment.");
      return null;
    } finally { setLoading(false); }
  }, [attachAgent]);

  const selectAgent = useCallback(async (selection: AgentSelection, environment?: EnvironmentConfig) => {
    setRunning(false); setError(null);
    const previous = agentRef.current;
    agentRef.current = selection;
    if (environment) { setDraft(environment); await createEnvironment(environment); return; }
    const sessionId = sessionIdRef.current;
    if (!sessionId) return;
    try { setSnapshot(await attachAgent(sessionId, selection)); }
    catch (caught) { agentRef.current = previous; setError((caught as Error).message); }
  }, [attachAgent, createEnvironment]);

  useEffect(() => {
    void createEnvironment(DEFAULT_CONFIG);
    return () => { const id = sessionIdRef.current; if (id) void fetch(`/api/sessions/${id}`, { method: "DELETE" }); };
  }, [createEnvironment]);

  const stepOnce = useCallback(async (action: number | null = null) => {
    const sessionId = sessionIdRef.current;
    if (!sessionId || busyRef.current) return null;
    busyRef.current = true;
    try {
      const next = await api<EnvironmentSnapshot>(`/api/sessions/${sessionId}/step`, { method: "POST", body: JSON.stringify({ action }) });
      if (sessionIdRef.current !== sessionId) return null;
      setSnapshot(next);
      setTrail((current) => [...current, { x: next.agent.x, y: next.agent.y }].slice(-240));
      if (next.done) setRunning(false);
      return next;
    } catch (caught) {
      setRunning(false); setError(caught instanceof Error ? caught.message : "Simulation step failed.");
      return null;
    } finally { busyRef.current = false; }
  }, []);

  useEffect(() => {
    if (!running || snapshot?.done) return;
    const timer = window.setInterval(() => void stepOnce(null), 1000 / speed);
    return () => window.clearInterval(timer);
  }, [running, snapshot?.done, speed, stepOnce]);

  const resetEpisode = useCallback(async () => {
    const sessionId = sessionIdRef.current;
    if (!sessionId) return null;
    setRunning(false); setError(null);
    try {
      const next = await api<EnvironmentSnapshot>(`/api/sessions/${sessionId}/reset`, { method: "POST", body: JSON.stringify({ seed: null }) });
      setSnapshot(next); setTrail([{ x: next.agent.x, y: next.agent.y }]);
      return next;
    } catch (caught) { setError(caught instanceof Error ? caught.message : "Could not reset the episode."); return null; }
  }, []);

  useEffect(() => registerDashboardTools({
    configure: async (changes) => {
      const nextConfig = { ...draftRef.current, ...changes };
      setDraft(nextConfig);
      const created = await createEnvironment(nextConfig);
      return created ? { difficulty: difficultyScore(nextConfig) } : null;
    },
    step: (action) => stepOnce(({ random: null, forward: 0, left: 1, right: 2 } as const)[action]),
    reset: resetEpisode,
    read: () => snapshotRef.current,
  }), [createEnvironment, resetEpisode, stepOnce]);

  // ---- Run actions.
  const controller = snapshot?.controller;
  const trained = !!controller && controller.kind !== "random";
  const loadedRun = runs.find((run) => run.id === controller?.run_id);
  // Details always belong to the agent tab on the left.
  const tabRuns = runs.filter((run) => (run.agent ?? "ppo_mlp") === agentTab);
  const selectedRun = tabRuns.find((run) => run.id === selectedRunId)
    ?? tabRuns.find((run) => run.status === "training" || run.status === "evaluating") ?? tabRuns.find(isActive)
    ?? tabRuns.find((run) => run.id === controller?.run_id) ?? tabRuns[0];

  const onAgentTab = (kind: string) => {
    setAgentTab(kind);
    if (kind === "random") void selectAgent(RANDOM_SELECTION);
  };
  const onSelectRun = (run: TrainingRun) => {
    setSelectedRunId(run.id);
    if (isReplayable(run) && controller?.run_id !== run.id) {
      void selectAgent({ kind: run.agent ?? "ppo_mlp", runId: run.id, deterministic: controller?.deterministic ?? false }, run.environment ?? undefined);
    }
  };
  const onDelete = async (run: TrainingRun) => {
    if (!window.confirm(`Delete the run for seed ${run.training_seed} (${sensoryLabel(run)})? This cannot be undone.`)) return;
    try {
      await api(`/api/training/runs/${run.id}`, { method: "DELETE" });
      if (controller?.run_id === run.id) await selectAgent(RANDOM_SELECTION);
      if (selectedRunId === run.id) setSelectedRunId(null);
      await refreshRuns();
    } catch (caught) { setError((caught as Error).message); }
  };
  const onClearAll = async () => {
    if (!window.confirm(`Delete all ${runs.length} runs, including their checkpoints? This cannot be undone.`)) return;
    try {
      await api("/api/training/runs", { method: "DELETE" });
      if (trained) await selectAgent(RANDOM_SELECTION);
      setSelectedRunId(null);
      await refreshRuns();
    } catch (caught) { setError((caught as Error).message); }
  };

  const hasDraftChanges = JSON.stringify(draft) !== JSON.stringify(activeConfig);
  const arenaMismatch = trained && loadedRun?.environment && !sameArena(loadedRun.environment, activeConfig);
  const status = snapshot?.done ? (snapshot.target_reached ? "Fruit found" : snapshot.poisoned ? "Poisoned" : "Out of steps") : running ? "Running" : "Paused";
  const agentName = trained ? `${controller!.label} · seed ${loadedRun?.training_seed ?? "?"} · ${loadedRun ? sensoryLabel(loadedRun) : ""}` : "Random agent";

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-mark"><Dna size={18} /></div>
        <strong className="brand-name">Drosophila Navigation Lab</strong>
        <button className={`topbar-button ${hasDraftChanges ? "dirty" : ""}`} onClick={() => setDrawerOpen(true)}>
          <Settings2 size={16} /> Environment{hasDraftChanges && <i className="dirty-dot" aria-label="unapplied changes" />}
        </button>
        <div className={`connection-state ${error || !connected ? "fault" : ""}`}>
          <Wifi size={14} /><span>{!connected ? "Server offline" : loading ? "Connecting" : "Connected"}</span>
        </div>
      </header>

      <main className="workspace">
        <RunsPanel kinds={kinds} runs={runs} agentTab={agentTab} controller={controller} selectedRunId={selectedRun?.id ?? null}
          busy={loading} onAgentTab={onAgentTab} onSelectRun={onSelectRun} onDelete={(run) => void onDelete(run)} onClearAll={() => void onClearAll()} />

        <section className="stage" aria-label="Arena">
          <div className="stage-head">
            <div className="stage-title">
              <strong>{agentName}</strong>
              {loadedRun?.grade && <span className={`grade-chip ${loadedRun.grade.level}`} title={GRADE_HELP}>{loadedRun.grade.label}</span>}
            </div>
            <span className={`episode-state ${snapshot?.done ? (snapshot.target_reached ? "found" : snapshot.poisoned ? "poisoned" : "complete") : ""}`}><span className="pulse-dot" />{status}</span>
          </div>
          {error && <div className="error-banner stage-banner">{error}</div>}
          {arenaMismatch && <div className="notice-banner">This arena differs from the run's training settings, so this tests generalization.</div>}
          <div className="simulation-card">
            <ArenaView snapshot={snapshot} trail={trail} config={activeConfig} />
            <div className="arena-toolbar">
              <button className="primary-control" onClick={() => setRunning((v) => !v)} disabled={!snapshot || snapshot.done || loading}>
                {running ? <Pause size={17} /> : <Play size={17} />}{running ? "Pause" : "Run"}
              </button>
              <button className="icon-control" onClick={() => void stepOnce(null)} disabled={running || !snapshot || snapshot.done} title="One step"><StepForward size={17} /></button>
              <button className="icon-control" onClick={() => void resetEpisode()} disabled={!snapshot} title="New episode"><RotateCcw size={16} /><span>New episode</span></button>
              {trained && <div className="segmented" role="radiogroup" aria-label="Action selection">
                <button role="radio" aria-checked={!controller!.deterministic} className={!controller!.deterministic ? "on" : ""}
                  onClick={() => void selectAgent({ kind: controller!.kind, runId: controller!.run_id, deterministic: false })}
                  title="Sample actions from the policy, as in training">Sampled</button>
                <button role="radio" aria-checked={controller!.deterministic} className={controller!.deterministic ? "on" : ""}
                  onClick={() => void selectAgent({ kind: controller!.kind, runId: controller!.run_id, deterministic: true })}
                  title="Always take the most likely action; can get stuck at walls">Most-likely</button>
              </div>}
              <label className="speed-control"><span>Speed</span>
                <input type="range" min="1" max="40" value={speed} onChange={(e) => setSpeed(Number(e.target.value))} aria-label="Simulation speed" /></label>
            </div>
          </div>
          <div className="telemetry-strip">
            <span><em>Step</em>{snapshot?.step ?? 0}<small>/{snapshot?.max_steps ?? activeConfig.max_steps}</small></span>
            <span><em>Distance</em>{snapshot?.distance_to_target.toFixed(2) ?? "—"}</span>
            <span><em>Reward</em><b className={(snapshot?.total_reward ?? 0) < 0 ? "negative" : "positive"}>{snapshot?.total_reward.toFixed(2) ?? "0.00"}</b></span>
            <span><em>Odor L · R</em>{snapshot?.sensors ? `${snapshot.sensors.left.toFixed(3)} · ${snapshot.sensors.right.toFixed(3)}` : "off"}</span>
            <span className="manual" aria-label="Manual step">
              <button onClick={() => void stepOnce(1)} disabled={running || snapshot?.done} title="Turn left"><ChevronLeft size={15} /></button>
              <button onClick={() => void stepOnce(0)} disabled={running || snapshot?.done} title="Forward"><MoveUp size={15} /></button>
              <button onClick={() => void stepOnce(2)} disabled={running || snapshot?.done} title="Turn right"><ChevronRight size={15} /></button>
            </span>
          </div>
        </section>

        <TrainPanel agent={kinds.find((kind) => kind.id === agentTab)} runs={runs} available={available} config={activeConfig} hasDraftChanges={hasDraftChanges} selected={selectedRun}
          onStarted={(id) => { setSelectedRunId(id); void refreshRuns(); }} onDelete={(run) => void onDelete(run)} />
      </main>

      <SettingsDrawer open={drawerOpen} draft={draft} hasChanges={hasDraftChanges} loading={loading}
        onChange={(key, value) => setDraft((current) => ({ ...current, [key]: value }))} onLoad={setDraft}
        onApply={() => { void createEnvironment(draft); setDrawerOpen(false); }} onClose={() => setDrawerOpen(false)} />
    </div>
  );
}

export default App;
