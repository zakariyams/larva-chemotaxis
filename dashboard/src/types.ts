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
  last_action?: number;
  agent: { x: number; y: number; heading: number };
  fruit: { x: number; y: number; radius: number };
  distance_to_target: number;
  sensors: SensorSnapshot | null;
  arena: { width: number; height: number };
  observation: number[];
}

export interface TrailPoint {
  x: number;
  y: number;
}
