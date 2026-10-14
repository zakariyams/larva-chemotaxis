export type ObservationMode = "odor" | "position";

export interface EnvironmentConfig {
  arena_width: number;
  arena_height: number;
  max_steps: number;
  move_distance: number;
  turn_angle_degrees: number;
  fruit_radius: number;
  observation_mode: ObservationMode;
  odor_enabled: boolean;
  odor_decay: number;
  odor_noise_std: number;
  odor_sensor_offset: number;
  target_reward: number;
  step_penalty: number;
  receptor_channels: number;
  poison_enabled: boolean;
  poison_reward: number;
  odor_similarity: number;
  seed: number | null;
}

export interface SensorSnapshot {
  left: number;
  right: number;
  left_position: [number, number];
  right_position: [number, number];
}

export interface EnvironmentSnapshot {
  session_id: string;
  episode: number;
  step: number;
  max_steps: number;
  total_reward: number;
  last_reward: number;
  terminated: boolean;
  truncated: boolean;
  done: boolean;
  target_reached: boolean;
  poisoned?: boolean;
  last_action?: number;
  agent: { x: number; y: number; heading: number };
  fruit: { x: number; y: number; radius: number };
  poison?: { x: number; y: number; radius: number } | null;
  distance_to_target: number;
  sensors: SensorSnapshot | null;
  arena: { width: number; height: number };
  observation: number[];
  controller?: Controller;
}

export interface Controller {
  kind: string;
  label: string;
  run_id: string | null;
  deterministic: boolean;
  sensory_transform?: string;
}

export interface AgentSelection {
  kind: string;
  runId: string | null;
  deterministic: boolean;
}

export interface TrailPoint {
  x: number;
  y: number;
}

export interface EvalSummary {
  episodes: number;
  success_rate: number;
  mean_reward: number;
  mean_steps: number;
  successful_mean_steps: number | null;
}

export interface Grade {
  level: "bad" | "good" | "really_good";
  label: string;
  skill: number;
  mode: "sampled" | "most_likely";
  policy_success: number;
  policy_reward: number;
  random_success: number;
  random_reward: number;
  random_episodes: number;
  low_confidence: boolean;
}

export interface TrainingRun {
  id: string;
  status: string;
  created_at: string;
  timesteps: number;
  planned_timesteps: number;
  episodes: number;
  elapsed_seconds: number;
  checkpoint: boolean;
  message?: string;
  recent_success_rate?: number | null;
  evaluation_done: number;
  evaluation_episodes: number;
  parameter_count?: number;
  evaluation?: { ppo: EvalSummary; ppo_stochastic?: EvalSummary; random: EvalSummary };
  agent?: string;
  sensory_transform?: string;
  training_seed?: number;
  environment?: EnvironmentConfig | null;
  grade?: Grade | null;
  batch_id?: string;
  batch_index?: number;
  batch_size?: number;
  checkpoint_timesteps?: number;
  resume_count?: number;
}

export interface AgentKind {
  id: string;
  label: string;
  status: "ready" | "planned";
  trainable: boolean;
  description: string;
}
