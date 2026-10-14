import type { EnvironmentConfig } from "./types";

export const DEFAULT_CONFIG: EnvironmentConfig = {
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
  receptor_channels: 0,
  poison_enabled: false,
  poison_reward: -5,
  odor_similarity: 0,
  seed: 42,
};

export const PRESETS: Array<{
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

export function difficultyScore(config: EnvironmentConfig): number {
  const area = (config.arena_width * config.arena_height) / 100;
  const target = 0.5 / config.fruit_radius;
  const budget = 200 / config.max_steps;
  const signal = config.odor_enabled
    ? 1 + config.odor_decay * 0.75 + config.odor_noise_std * 7
    : 4;
  const stride = 0.25 / config.move_distance;
  return Math.max(1, Math.min(100, Math.round(18 * Math.sqrt(area * target * budget * signal * stride))));
}

export function difficultyLabel(score: number): string {
  if (score < 25) return "Gentle";
  if (score < 45) return "Balanced";
  if (score < 65) return "Demanding";
  if (score < 82) return "Severe";
  return "Extreme";
}
