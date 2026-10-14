import { X } from "lucide-react";
import type { EnvironmentConfig } from "./types";
import { DEFAULT_CONFIG, PRESETS, difficultyLabel, difficultyScore } from "./environment";
import { SliderField, Toggle } from "./widgets";

export function SettingsDrawer({ open, draft, hasChanges, loading, onChange, onLoad, onApply, onClose }: {
  open: boolean; draft: EnvironmentConfig; hasChanges: boolean; loading: boolean;
  onChange: <K extends keyof EnvironmentConfig>(key: K, value: EnvironmentConfig[K]) => void;
  onLoad: (config: EnvironmentConfig) => void; onApply: () => void; onClose: () => void;
}) {
  const score = difficultyScore(draft);
  return <>
    <div className={`drawer-scrim ${open ? "open" : ""}`} onClick={onClose} aria-hidden="true" />
    <aside className={`settings-drawer ${open ? "open" : ""}`} aria-label="Environment settings" aria-hidden={!open}>
      <header className="drawer-head">
        <div><strong>Environment</strong><small>Difficulty: {difficultyLabel(score)} · {score}/100</small></div>
        <button className="ghost-icon" onClick={onClose} aria-label="Close settings"><X size={18} /></button>
      </header>
      <div className="drawer-body">
        <section className="drawer-section">
          <h3>Presets</h3>
          <div className="preset-grid">
            {PRESETS.map((preset) => (
              <button key={preset.name} onClick={() => onLoad({ ...DEFAULT_CONFIG, ...preset.config })} style={{ "--preset-accent": preset.accent } as React.CSSProperties}>
                <span>{preset.name}</span><small>{preset.note}</small>
              </button>
            ))}
          </div>
        </section>
        <section className="drawer-section">
          <h3>Arena</h3>
          <div className="field-grid two-up">
            <SliderField label="Width" value={draft.arena_width} min={2} max={50} step={1} unit="u" onChange={(v) => onChange("arena_width", v)} />
            <SliderField label="Height" value={draft.arena_height} min={2} max={50} step={1} unit="u" onChange={(v) => onChange("arena_height", v)} />
          </div>
          <SliderField label="Episode budget" value={draft.max_steps} min={10} max={1000} step={10} unit="steps" onChange={(v) => onChange("max_steps", v)} />
          <SliderField label="Target radius" value={draft.fruit_radius} min={0.1} max={3} step={0.05} unit="u" onChange={(v) => onChange("fruit_radius", v)} />
        </section>
        <section className="drawer-section">
          <h3>Movement</h3>
          <SliderField label="Forward stride" value={draft.move_distance} min={0.05} max={2} step={0.05} unit="u" onChange={(v) => onChange("move_distance", v)} />
          <SliderField label="Turn angle" value={draft.turn_angle_degrees} min={1} max={90} step={1} unit="deg" onChange={(v) => onChange("turn_angle_degrees", v)} />
        </section>
        <section className="drawer-section">
          <h3>Odor</h3>
          <Toggle checked={draft.odor_enabled} onChange={(v) => onChange("odor_enabled", v)} label="Odor enabled" detail="Off = zero-input ablation" />
          <SliderField label="Signal decay" value={draft.odor_decay} min={0} max={2} step={0.05} onChange={(v) => onChange("odor_decay", v)} />
          <SliderField label="Measurement noise" value={draft.odor_noise_std} min={0} max={0.3} step={0.005} unit="σ" onChange={(v) => onChange("odor_noise_std", v)} />
          <SliderField label="Sensor offset" value={draft.odor_sensor_offset} min={0} max={1} step={0.025} unit="u" onChange={(v) => onChange("odor_sensor_offset", v)} />
        </section>
        <section className="drawer-section">
          <h3>Odor identity</h3>
          <Toggle checked={draft.receptor_channels > 0} label="Receptor channels"
            detail="21 larval receptor types per side instead of one odor value"
            onChange={(v) => { onChange("receptor_channels", v ? 21 : 0); if (!v) onChange("poison_enabled", false); }} />
          <Toggle checked={draft.poison_enabled} label="Poison source"
            detail={draft.receptor_channels > 0 ? "Second, terminal source the agent must avoid" : "Needs receptor channels to be told apart"}
            onChange={(v) => { if (draft.receptor_channels > 0) onChange("poison_enabled", v); }} />
          {draft.poison_enabled && <>
            <SliderField label="Odor similarity" value={draft.odor_similarity} min={0} max={1} step={0.05} onChange={(v) => onChange("odor_similarity", v)} />
            <SliderField label="Poison reward" value={draft.poison_reward} min={-20} max={-0.5} step={0.5} onChange={(v) => onChange("poison_reward", v)} />
            {draft.poison_reward >= draft.max_steps * draft.step_penalty &&
              <p className="notice-banner">Poison must cost more than a timeout ({(draft.max_steps * draft.step_penalty).toFixed(2)}), or it becomes an exit.</p>}
          </>}
        </section>
        <details className="drawer-section">
          <summary>Rewards, observation and seed</summary>
          <div className="select-row">
            <label htmlFor="observation">Observation</label>
            <select id="observation" value={draft.observation_mode} onChange={(e) => onChange("observation_mode", e.target.value as "odor" | "position")}>
              <option value="odor">Bilateral odor</option>
              <option value="position">Position debug</option>
            </select>
          </div>
          <div className="field-grid two-up">
            <SliderField label="Target reward" value={draft.target_reward} min={0.1} max={10} step={0.1} onChange={(v) => onChange("target_reward", v)} />
            <SliderField label="Step penalty" value={draft.step_penalty} min={-0.2} max={0} step={0.005} onChange={(v) => onChange("step_penalty", v)} />
          </div>
          <label className="seed-field">
            <span>Arena seed</span>
            <input type="number" min="0" value={draft.seed ?? ""} onChange={(e) => onChange("seed", e.target.value === "" ? null : Number(e.target.value))} />
          </label>
        </details>
      </div>
      <footer className="drawer-foot">
        <span>{hasChanges ? "Unapplied changes" : "Applied to the arena"}</span>
        <button className="primary-control" onClick={onApply} disabled={loading || !hasChanges}>{loading ? "Applying…" : "Apply & reset"}</button>
      </footer>
    </aside>
  </>;
}
