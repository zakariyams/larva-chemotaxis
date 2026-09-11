import {
  Activity,
  Atom,
  ChevronLeft,
  ChevronRight,
  CircleDot,
  Dna,
  Gauge,
  MoveUp,
  Pause,
  Play,
  RotateCcw,
  SlidersHorizontal,
  StepForward,
  Target,
  Wifi,
  Zap,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type {
  EnvironmentConfig,
  EnvironmentSnapshot,
  TrailPoint,
} from "./types";
import { registerDashboardTools } from "./webmcp";
import { TrainingPanel } from "./TrainingPanel";

const DEFAULT_CONFIG: EnvironmentConfig = {
  arena_width: 10,
  arena_height: 10,
  max_steps: 200,
  move_distance: 0.25,
  turn_angle_degrees: 15,
  fruit_radius: 0.5,
  observation_mode: "odor",
  odor_enabled: true,
  odor_decay: 0.5,
  odor_noise_std: 0,
  odor_sensor_offset: 0.15,
  target_reward: 1,
  step_penalty: -0.01,
  seed: 42,
};

const PRESETS: Array<{
  name: string;
  note: string;
  accent: string;
  config: Partial<EnvironmentConfig>;
}> = [
  {
    name: "Baseline",
    note: "Reference task",
    accent: "#65e6cf",
    config: DEFAULT_CONFIG,
  },
  {
    name: "Long range",
    note: "Larger search field",
    accent: "#70a8ff",
    config: {
      arena_width: 20,
      arena_height: 14,
      max_steps: 350,
      fruit_radius: 0.42,
      odor_decay: 0.58,
      odor_noise_std: 0.015,
    },
  },
  {
    name: "Sparse signal",
    note: "Weak odor gradient",
    accent: "#ffb65f",
    config: {
      arena_width: 22,
      arena_height: 16,
      max_steps: 260,
      move_distance: 0.3,
      fruit_radius: 0.32,
      odor_decay: 0.9,
      odor_noise_std: 0.05,
      odor_sensor_offset: 0.12,
    },
  },
  {
    name: "Abyss",
    note: "Severe benchmark",
    accent: "#ff6e80",
    config: {
      arena_width: 32,
      arena_height: 22,
      max_steps: 180,
      move_distance: 0.25,
      fruit_radius: 0.2,
      odor_decay: 1.15,
      odor_noise_std: 0.1,
      odor_sensor_offset: 0.1,
      step_penalty: -0.02,
    },
  },
];

async function api<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as { detail?: string } | null;
    throw new Error(body?.detail ?? `Request failed (${response.status})`);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

function difficultyScore(config: EnvironmentConfig): number {
  const area = (config.arena_width * config.arena_height) / 100;
  const target = 0.5 / config.fruit_radius;
  const budget = 200 / config.max_steps;
  const signal = config.odor_enabled
    ? 1 + config.odor_decay * 0.75 + config.odor_noise_std * 7
    : 4;
  const stride = 0.25 / config.move_distance;
  return Math.max(1, Math.min(100, Math.round(18 * Math.sqrt(area * target * budget * signal * stride))));
}

function difficultyLabel(score: number): string {
  if (score < 25) return "Gentle";
  if (score < 45) return "Balanced";
  if (score < 65) return "Demanding";
  if (score < 82) return "Severe";
  return "Extreme";
}

function SliderField({
  label,
  value,
  min,
  max,
  step,
  unit,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  unit?: string;
  onChange: (value: number) => void;
}) {
  const percentage = ((value - min) / (max - min)) * 100;
  return (
    <label className="slider-field">
      <span className="field-label">{label}</span>
      <span className="value-shell">
        <input
          className="number-input"
          type="number"
          min={min}
          max={max}
          step={step}
          value={value}
          onChange={(event) => onChange(Number(event.target.value))}
          aria-label={label}
        />
        {unit && <span>{unit}</span>}
      </span>
      <input
        className="range-input"
        style={{ "--range-progress": `${percentage}%` } as React.CSSProperties}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
        aria-label={`${label} slider`}
      />
    </label>
  );
}

function Toggle({
  checked,
  onChange,
  label,
  detail,
}: {
  checked: boolean;
  onChange: (value: boolean) => void;
  label: string;
  detail: string;
}) {
  return (
    <label className="toggle-row">
      <span>
        <strong>{label}</strong>
        <small>{detail}</small>
      </span>
      <input type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} />
      <span className="toggle" aria-hidden="true"><span /></span>
    </label>
  );
}

function ArenaView({
  snapshot,
  trail,
  config,
}: {
  snapshot: EnvironmentSnapshot | null;
  trail: TrailPoint[];
  config: EnvironmentConfig;
}) {
  const arena = snapshot?.arena ?? { width: config.arena_width, height: config.arena_height };
  const worldToView = (x: number, y: number) => ({
    x: 38 + (x / arena.width) * 924,
    y: 680 - (y / arena.height) * 640,
  });
  const agent = snapshot ? worldToView(snapshot.agent.x, snapshot.agent.y) : { x: 500, y: 360 };
  const fruit = snapshot ? worldToView(snapshot.fruit.x, snapshot.fruit.y) : { x: 760, y: 180 };
  const radiusScale = Math.min(924 / arena.width, 640 / arena.height);
  const fruitRadius = Math.max(8, (snapshot?.fruit.radius ?? config.fruit_radius) * radiusScale);
  const heatRadius = Math.min(430, Math.max(80, 260 / Math.max(0.2, config.odor_decay)));
  const sensorLeft = snapshot?.sensors
    ? worldToView(snapshot.sensors.left_position[0], snapshot.sensors.left_position[1])
    : null;
  const sensorRight = snapshot?.sensors
    ? worldToView(snapshot.sensors.right_position[0], snapshot.sensors.right_position[1])
    : null;
  const trailPoints = trail.map((point) => {
    const converted = worldToView(point.x, point.y);
    return `${converted.x},${converted.y}`;
  }).join(" ");
  const headingDegrees = snapshot ? -(snapshot.agent.heading * 180) / Math.PI : 0;

  return (
    <div className="arena-wrap">
      <svg className="arena-svg" viewBox="0 0 1000 720" role="img" aria-label="Live navigation arena">
        <defs>
          <radialGradient id="odorBloom">
            <stop offset="0%" stopColor="#ffcf66" stopOpacity="0.43" />
            <stop offset="36%" stopColor="#e88069" stopOpacity="0.18" />
            <stop offset="100%" stopColor="#71d9d4" stopOpacity="0" />
          </radialGradient>
          <radialGradient id="targetCore">
            <stop offset="0%" stopColor="#fff1c9" />
            <stop offset="35%" stopColor="#ffb45c" />
            <stop offset="100%" stopColor="#ff596c" />
          </radialGradient>
          <filter id="agentGlow" x="-80%" y="-80%" width="260%" height="260%">
            <feGaussianBlur stdDeviation="8" result="blur" />
            <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
          </filter>
          <clipPath id="arenaClip"><rect x="38" y="40" width="924" height="640" rx="18" /></clipPath>
        </defs>
        <rect x="38" y="40" width="924" height="640" rx="18" className="arena-floor" />
        <g clipPath="url(#arenaClip)">
          {config.odor_enabled && <circle cx={fruit.x} cy={fruit.y} r={heatRadius} fill="url(#odorBloom)" />}
          {Array.from({ length: 11 }, (_, index) => (
            <line key={`v${index}`} x1={38 + index * 92.4} y1="40" x2={38 + index * 92.4} y2="680" className="grid-line" />
          ))}
          {Array.from({ length: 9 }, (_, index) => (
            <line key={`h${index}`} x1="38" y1={40 + index * 80} x2="962" y2={40 + index * 80} className="grid-line" />
          ))}
          {trailPoints && <polyline points={trailPoints} className="trail-line" />}
          <circle cx={fruit.x} cy={fruit.y} r={fruitRadius * 2.2} className="target-pulse" />
          <circle cx={fruit.x} cy={fruit.y} r={fruitRadius} fill="url(#targetCore)" className="target-core" />
          <line x1={fruit.x - 10} y1={fruit.y} x2={fruit.x + 10} y2={fruit.y} className="target-cross" />
          <line x1={fruit.x} y1={fruit.y - 10} x2={fruit.x} y2={fruit.y + 10} className="target-cross" />
          {sensorLeft && sensorRight && (
            <g className="sensors">
              <line x1={agent.x} y1={agent.y} x2={sensorLeft.x} y2={sensorLeft.y} />
              <line x1={agent.x} y1={agent.y} x2={sensorRight.x} y2={sensorRight.y} />
              <circle cx={sensorLeft.x} cy={sensorLeft.y} r="5" className="sensor-left" />
              <circle cx={sensorRight.x} cy={sensorRight.y} r="5" className="sensor-right" />
            </g>
          )}
          <g transform={`translate(${agent.x} ${agent.y}) rotate(${headingDegrees})`} className="agent-glyph">
            <circle r="25" className="agent-aura" />
            <path d="M 24 0 L -15 -14 L -8 0 L -15 14 Z" filter="url(#agentGlow)" />
            <circle cx="1" cy="0" r="4" />
            <line x1="24" y1="0" x2="38" y2="0" />
          </g>
        </g>
        <rect x="38" y="40" width="924" height="640" rx="18" className="arena-border" />
        <text x="55" y="66" className="axis-label">N</text>
        <text x="55" y="662" className="axis-label">0,0</text>
        <text x="945" y="662" textAnchor="end" className="axis-label">{arena.width} × {arena.height} units</text>
      </svg>
      {!snapshot && <div className="arena-loading"><Atom size={22} /> Initializing environment</div>}
    </div>
  );
}

function App() {
  const [draft, setDraft] = useState<EnvironmentConfig>(DEFAULT_CONFIG);
  const [activeConfig, setActiveConfig] = useState<EnvironmentConfig>(DEFAULT_CONFIG);
  const [snapshot, setSnapshot] = useState<EnvironmentSnapshot | null>(null);
  const [trail, setTrail] = useState<TrailPoint[]>([]);
  const [running, setRunning] = useState(false);
  const [speed, setSpeed] = useState(8);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const sessionIdRef = useRef<string | null>(null);
  const busyRef = useRef(false);
  const draftRef = useRef<EnvironmentConfig>(draft);
  const snapshotRef = useRef<EnvironmentSnapshot | null>(snapshot);

  useEffect(() => {
    draftRef.current = draft;
  }, [draft]);

  useEffect(() => {
    snapshotRef.current = snapshot;
  }, [snapshot]);

  const update = <K extends keyof EnvironmentConfig>(key: K, value: EnvironmentConfig[K]) => {
    setDraft((current) => ({ ...current, [key]: value }));
  };

  const createEnvironment = useCallback(async (config: EnvironmentConfig) => {
    setLoading(true);
    setRunning(false);
    setError(null);
    const previousId = sessionIdRef.current;
    try {
      const created = await api<EnvironmentSnapshot>("/api/sessions", {
        method: "POST",
        body: JSON.stringify(config),
      });
      sessionIdRef.current = created.session_id;
      setSnapshot(created);
      setTrail([{ x: created.agent.x, y: created.agent.y }]);
      setActiveConfig(config);
      if (previousId) void api(`/api/sessions/${previousId}`, { method: "DELETE" }).catch(() => undefined);
      return created;
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not create the environment.");
      return null;
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void createEnvironment(DEFAULT_CONFIG);
    return () => {
      const sessionId = sessionIdRef.current;
      if (sessionId) void fetch(`/api/sessions/${sessionId}`, { method: "DELETE" });
    };
  }, [createEnvironment]);

  const stepOnce = useCallback(async (action: number | null = null) => {
    const sessionId = sessionIdRef.current;
    if (!sessionId || busyRef.current) return null;
    busyRef.current = true;
    try {
      const next = await api<EnvironmentSnapshot>(`/api/sessions/${sessionId}/step`, {
        method: "POST",
        body: JSON.stringify({ action }),
      });
      if (sessionIdRef.current !== sessionId) return null;
      setSnapshot(next);
      setTrail((current) => [...current, { x: next.agent.x, y: next.agent.y }].slice(-180));
      if (next.done) setRunning(false);
      return next;
    } catch (caught) {
      setRunning(false);
      setError(caught instanceof Error ? caught.message : "Simulation step failed.");
      return null;
    } finally {
      busyRef.current = false;
    }
  }, []);

  useEffect(() => {
    if (!running || snapshot?.done) return;
    const timer = window.setInterval(() => void stepOnce(null), 1000 / speed);
    return () => window.clearInterval(timer);
  }, [running, snapshot?.done, speed, stepOnce]);

  const resetEpisode = useCallback(async () => {
    const sessionId = sessionIdRef.current;
    if (!sessionId) return null;
    setRunning(false);
    setError(null);
    try {
      const next = await api<EnvironmentSnapshot>(`/api/sessions/${sessionId}/reset`, {
        method: "POST",
        body: JSON.stringify({ seed: null }),
      });
      setSnapshot(next);
      setTrail([{ x: next.agent.x, y: next.agent.y }]);
      return next;
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not reset the episode.");
      return null;
    }
  }, []);

  useEffect(() => registerDashboardTools({
    configure: async (changes) => {
      const nextConfig = { ...draftRef.current, ...changes };
      setDraft(nextConfig);
      const created = await createEnvironment(nextConfig);
      return created ? { difficulty: difficultyScore(nextConfig) } : null;
    },
    step: (action) => {
      const actionMap = { random: null, forward: 0, left: 1, right: 2 } as const;
      return stepOnce(actionMap[action]);
    },
    reset: resetEpisode,
    read: () => snapshotRef.current,
  }), [createEnvironment, resetEpisode, stepOnce]);

  const score = useMemo(() => difficultyScore(draft), [draft]);
  const odorDelta = snapshot?.sensors
    ? Math.abs(snapshot.sensors.left - snapshot.sensors.right)
    : 0;
  const progress = snapshot ? (snapshot.step / snapshot.max_steps) * 100 : 0;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-mark"><Dna size={22} /></div>
        <div className="brand-copy">
          <strong>Drosophila Navigation Lab</strong>
          <span>Training & environment control deck</span>
        </div>
        <div className="topbar-separator" />
        <div className="run-context">
          <span>PROTOCOL</span>
          <strong>ODOR-NAV / V1</strong>
        </div>
        <div className={`connection-state ${error ? "fault" : ""}`}>
          <Wifi size={15} />
          <span>{error ? "Bridge error" : loading ? "Connecting" : "Python linked"}</span>
        </div>
      </header>

      <main className="workspace">
        <section className="simulation-column">
          <TrainingPanel config={activeConfig} hasDraftChanges={JSON.stringify(draft) !== JSON.stringify(activeConfig)} />
          <div className="section-heading">
            <div>
              <span className="eyebrow">RANDOM AGENT PREVIEW · NO LEARNING</span>
              <h1>Arena observatory</h1>
            </div>
            <div className={`episode-state ${snapshot?.done ? "complete" : ""}`}>
              <span className="pulse-dot" />
              {snapshot?.done ? (snapshot.target_reached ? "Target acquired" : "Budget exhausted") : running ? "Agent running" : "Agent paused"}
            </div>
          </div>

          <div className="simulation-card">
            <ArenaView snapshot={snapshot} trail={trail} config={activeConfig} />
            <div className="arena-toolbar">
              <button className="primary-control" onClick={() => setRunning((value) => !value)} disabled={!snapshot || snapshot.done || loading}>
                {running ? <Pause size={18} /> : <Play size={18} />}
                {running ? "Pause preview" : "Run random agent"}
              </button>
              <button className="icon-control" onClick={() => void stepOnce(null)} disabled={running || !snapshot || snapshot.done} title="One random-agent step">
                <StepForward size={18} /><span>Step</span>
              </button>
              <button className="icon-control" aria-label="Reset preview episode" onClick={() => void resetEpisode()} disabled={!snapshot}>
                <RotateCcw size={17} /><span>Reset</span>
              </button>
              <div className="speed-control">
                <span>SIM RATE</span>
                <input type="range" min="1" max="30" value={speed} onChange={(event) => setSpeed(Number(event.target.value))} aria-label="Simulation speed" />
                <strong>{speed}×</strong>
              </div>
            </div>
          </div>

          <div className="telemetry-grid">
            <article>
              <span><Activity size={15} /> EPISODE / STEP</span>
              <strong>{snapshot?.episode ?? "—"}<small> / {snapshot?.step ?? 0}</small></strong>
              <div className="micro-progress"><span style={{ width: `${progress}%` }} /></div>
            </article>
            <article>
              <span><Target size={15} /> TARGET RANGE</span>
              <strong>{snapshot?.distance_to_target.toFixed(2) ?? "—"}<small> units</small></strong>
              <em>{snapshot ? `${Math.max(0, snapshot.max_steps - snapshot.step)} steps remain` : "Waiting for state"}</em>
            </article>
            <article>
              <span><CircleDot size={15} /> ODOR ASYMMETRY</span>
              <strong>{snapshot?.sensors ? odorDelta.toFixed(4) : "OFF"}</strong>
              <em>{snapshot?.sensors ? `L ${snapshot.sensors.left.toFixed(3)}  ·  R ${snapshot.sensors.right.toFixed(3)}` : "No chemosensory input"}</em>
            </article>
            <article>
              <span><Zap size={15} /> TOTAL REWARD</span>
              <strong className={(snapshot?.total_reward ?? 0) < 0 ? "negative" : "positive"}>{snapshot?.total_reward.toFixed(2) ?? "0.00"}</strong>
              <em>Last step {snapshot?.last_reward.toFixed(2) ?? "0.00"}</em>
            </article>
          </div>

          <div className="manual-strip">
            <div>
              <span className="eyebrow">MANUAL PROBE</span>
              <p>Override the random policy for a single diagnostic action.</p>
            </div>
            <div className="action-cluster">
              <button onClick={() => void stepOnce(1)} disabled={running || snapshot?.done}><ChevronLeft size={19} /> Left</button>
              <button onClick={() => void stepOnce(0)} disabled={running || snapshot?.done}><MoveUp size={19} /> Forward</button>
              <button onClick={() => void stepOnce(2)} disabled={running || snapshot?.done}>Right <ChevronRight size={19} /></button>
            </div>
          </div>
        </section>

        <aside className="control-panel" id="environment-designer">
          <div className="panel-heading">
            <div><SlidersHorizontal size={18} /><span>ENVIRONMENT DESIGNER</span></div>
            <button className="apply-button" onClick={() => void createEnvironment(draft)} disabled={loading}>
              {loading ? "Applying…" : "Apply & reset"}
            </button>
          </div>

          {error && <div className="error-banner">{error}</div>}

          <section className="difficulty-card">
            <div>
              <span>ESTIMATED DIFFICULTY</span>
              <strong>{difficultyLabel(score)}</strong>
            </div>
            <div className="difficulty-ring" style={{ "--difficulty": `${score * 3.6}deg` } as React.CSSProperties}>
              <span>{score}</span><small>/100</small>
            </div>
          </section>

          <section className="preset-section">
            <div className="control-title"><span>Challenge presets</span><small>Load, inspect, then apply</small></div>
            <div className="preset-grid">
              {PRESETS.map((preset) => (
                <button key={preset.name} onClick={() => setDraft({ ...DEFAULT_CONFIG, ...preset.config })} style={{ "--preset-accent": preset.accent } as React.CSSProperties}>
                  <span>{preset.name}</span><small>{preset.note}</small>
                </button>
              ))}
            </div>
          </section>

          <section className="control-section">
            <div className="control-title"><span>Arena geometry</span><small>Search-space dimensions</small></div>
            <div className="field-grid two-up">
              <SliderField label="Width" value={draft.arena_width} min={2} max={50} step={1} unit="u" onChange={(value) => update("arena_width", value)} />
              <SliderField label="Height" value={draft.arena_height} min={2} max={50} step={1} unit="u" onChange={(value) => update("arena_height", value)} />
            </div>
            <SliderField label="Episode budget" value={draft.max_steps} min={10} max={1000} step={10} unit="steps" onChange={(value) => update("max_steps", value)} />
            <SliderField label="Target radius" value={draft.fruit_radius} min={0.1} max={3} step={0.05} unit="u" onChange={(value) => update("fruit_radius", value)} />
          </section>

          <section className="control-section">
            <div className="control-title"><span>Agent kinematics</span><small>Motion resolution</small></div>
            <SliderField label="Forward stride" value={draft.move_distance} min={0.05} max={2} step={0.05} unit="u" onChange={(value) => update("move_distance", value)} />
            <SliderField label="Turn angle" value={draft.turn_angle_degrees} min={1} max={90} step={1} unit="deg" onChange={(value) => update("turn_angle_degrees", value)} />
          </section>

          <section className="control-section">
            <div className="control-title"><span>Chemosensory field</span><small>Signal quality and reach</small></div>
            <Toggle checked={draft.odor_enabled} onChange={(value) => update("odor_enabled", value)} label="Odor enabled" detail="Disable for an observation ablation" />
            <SliderField label="Signal decay" value={draft.odor_decay} min={0} max={2} step={0.05} onChange={(value) => update("odor_decay", value)} />
            <SliderField label="Measurement noise" value={draft.odor_noise_std} min={0} max={0.3} step={0.005} unit="σ" onChange={(value) => update("odor_noise_std", value)} />
            <SliderField label="Sensor offset" value={draft.odor_sensor_offset} min={0} max={1} step={0.025} unit="u" onChange={(value) => update("odor_sensor_offset", value)} />
          </section>

          <section className="control-section">
            <div className="control-title"><span>Reward & observation</span><small>Experimental protocol</small></div>
            <div className="select-row">
              <label htmlFor="observation">Observation channel</label>
              <select id="observation" value={draft.observation_mode} onChange={(event) => update("observation_mode", event.target.value as "odor" | "position")}>
                <option value="odor">Bilateral odor</option>
                <option value="position">Position debug</option>
              </select>
            </div>
            <div className="field-grid two-up">
              <SliderField label="Target reward" value={draft.target_reward} min={0.1} max={10} step={0.1} onChange={(value) => update("target_reward", value)} />
              <SliderField label="Step penalty" value={draft.step_penalty} min={-0.2} max={0} step={0.005} onChange={(value) => update("step_penalty", value)} />
            </div>
            <label className="seed-field">
              <span>Reproducibility seed</span>
              <input type="number" min="0" value={draft.seed ?? ""} onChange={(event) => update("seed", event.target.value === "" ? null : Number(event.target.value))} />
            </label>
          </section>

          <div className="science-note">
            <Gauge size={18} />
            <p><strong>Control reminder</strong> Apply identical environment settings and evaluation seeds across MLP, biological, and randomized-topology agents.</p>
          </div>
        </aside>
      </main>
    </div>
  );
}

export default App;
