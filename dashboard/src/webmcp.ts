import type { EnvironmentConfig, EnvironmentSnapshot } from "./types";

interface ModelTool {
  name: string;
  title: string;
  description: string;
  inputSchema: Record<string, unknown>;
  annotations: { readOnlyHint: boolean; untrustedContentHint: boolean };
  execute(input: unknown): unknown | Promise<unknown>;
}

interface ModelContext {
  registerTool(tool: ModelTool, options?: { signal?: AbortSignal }): void | Promise<void>;
}

declare global {
  interface Document {
    readonly modelContext?: ModelContext;
  }
}

interface DashboardToolActions {
  configure(changes: Partial<EnvironmentConfig>): Promise<{ difficulty: number } | null>;
  step(action: "random" | "forward" | "left" | "right"): Promise<EnvironmentSnapshot | null>;
  reset(): Promise<EnvironmentSnapshot | null>;
  read(): EnvironmentSnapshot | null;
}

export function registerDashboardTools(actions: DashboardToolActions): () => void {
  const context = document.modelContext;
  if (!context?.registerTool) return () => undefined;
  const lifecycle = new AbortController();
  const register = (tool: ModelTool) => {
    try {
      void Promise.resolve(context.registerTool(tool, { signal: lifecycle.signal })).catch(() => undefined);
    } catch {
      // WebMCP is optional and must never prevent the dashboard from running.
    }
  };

  register({
    name: "configure_navigation_environment",
    title: "Configure navigation environment",
    description: "Apply one or more difficulty settings and reset the visible Drosophila navigation environment.",
    inputSchema: {
      type: "object",
      properties: {
        arena_width: { type: "number", minimum: 2, maximum: 50 },
        arena_height: { type: "number", minimum: 2, maximum: 50 },
        max_steps: { type: "integer", minimum: 10, maximum: 1000 },
        move_distance: { type: "number", minimum: 0.05, maximum: 2 },
        turn_angle_degrees: { type: "number", minimum: 1, maximum: 90 },
        fruit_radius: { type: "number", minimum: 0.1, maximum: 3 },
        observation_mode: { type: "string", enum: ["odor", "position"] },
        odor_enabled: { type: "boolean" },
        odor_decay: { type: "number", minimum: 0, maximum: 2 },
        odor_noise_std: { type: "number", minimum: 0, maximum: 0.3 },
        odor_sensor_offset: { type: "number", minimum: 0, maximum: 1 },
        target_reward: { type: "number", minimum: 0.1, maximum: 10 },
        step_penalty: { type: "number", minimum: -0.2, maximum: 0 },
        receptor_channels: { type: "integer", enum: [0, 21] },
        poison_enabled: { type: "boolean" },
        poison_reward: { type: "number", minimum: -20, maximum: -0.5 },
        odor_similarity: { type: "number", minimum: 0, maximum: 1 },
        seed: { type: ["integer", "null"], minimum: 0 },
      },
      additionalProperties: false,
    },
    annotations: { readOnlyHint: false, untrustedContentHint: false },
    execute: async (input) => {
      const result = await actions.configure(input as Partial<EnvironmentConfig>);
      if (!result) throw new Error("Environment configuration failed.");
      return { status: "configured", difficulty: result.difficulty };
    },
  });

  register({
    name: "step_navigation_environment",
    title: "Step navigation environment",
    description: "Advance the visible environment once with a random or explicit movement action.",
    inputSchema: {
      type: "object",
      properties: { action: { type: "string", enum: ["random", "forward", "left", "right"] } },
      required: ["action"],
      additionalProperties: false,
    },
    annotations: { readOnlyHint: false, untrustedContentHint: false },
    execute: async (input) => {
      const { action } = input as { action: "random" | "forward" | "left" | "right" };
      const result = await actions.step(action);
      if (!result) throw new Error("The environment could not be stepped.");
      return { step: result.step, reward: result.last_reward, done: result.done };
    },
  });

  register({
    name: "reset_navigation_episode",
    title: "Reset navigation episode",
    description: "Reset the current visible episode while preserving its environment settings.",
    inputSchema: { type: "object", properties: {}, additionalProperties: false },
    annotations: { readOnlyHint: false, untrustedContentHint: false },
    execute: async () => {
      const result = await actions.reset();
      if (!result) throw new Error("The episode could not be reset.");
      return { episode: result.episode, step: result.step };
    },
  });

  register({
    name: "read_navigation_state",
    title: "Read navigation state",
    description: "Read the visible episode number, step, reward, distance, and completion state.",
    inputSchema: { type: "object", properties: {}, additionalProperties: false },
    annotations: { readOnlyHint: true, untrustedContentHint: false },
    execute: () => {
      const state = actions.read();
      if (!state) return { status: "initializing" };
      return {
        episode: state.episode,
        step: state.step,
        total_reward: state.total_reward,
        distance_to_target: state.distance_to_target,
        done: state.done,
      };
    },
  });

  return () => lifecycle.abort();
}
