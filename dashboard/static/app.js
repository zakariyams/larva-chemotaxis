const $ = (id) => document.getElementById(id);
const escape = (value) =>
  String(value).replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const order = [
  "random",
  "ppo_mlp",
  "ppo_bio",
  "ppo_random_graph",
  "dqn_mlp",
  "odor_rule",
  "informed_rule",
];
let catalog, recording;
let episode = 0;
let selectedAgent = "random";
let selectedRun = null;
let deterministic = false;
let frameIndex = 0;
let timer = null;
let loading = false;
let requestNumber = 0;
let requestController;

async function api(path, signal) {
  const response = await fetch(path, { signal });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(
      typeof body.detail === "string"
        ? body.detail
        : `Request failed (${response.status}).`,
    );
  }
  return response.json();
}

function showError(error) {
  $("error").textContent = error?.message || "";
  $("error").hidden = !error;
}

function stop() {
  clearInterval(timer);
  timer = null;
  $("play").textContent = "Run";
  updateStatus();
}

function updateStatus() {
  if (!recording) return;
  const finished = frameIndex === recording.frames.length - 1;
  $("episode-status").className =
    `episode-state ${finished ? recording.outcome : ""}`;
  $("episode-status").textContent = finished
    ? { fruit: "Fruit found", poison: "Poisoned", timeout: "Out of steps" }[
        recording.outcome
      ]
    : timer
      ? "Running"
      : "Paused";
  $("play").disabled = loading;
  $("step").disabled = loading || finished || !!timer;
}

function renderAgents() {
  $("agent-list").innerHTML = order
    .map((id) => catalog.agents.find((a) => a.id === id))
    .filter((agent) => agent?.available)
    .map(
      (agent) =>
        `<button data-agent="${agent.id}" aria-pressed="${agent.id === selectedAgent}" ${loading ? "disabled" : ""}>${escape(agent.label)}</button>`,
    )
    .join("");
  const runs = catalog.runs.filter((run) => run.agent === selectedAgent);
  $("run-field").hidden = !runs.length;
  $("run").innerHTML = runs
    .map(
      (run) =>
        `<option value="${escape(run.id)}">${escape(run.experiment)} · seed ${run.seed}</option>`,
    )
    .join("");
  $("run").value = selectedRun || "";
  $("run").disabled = loading;
  $("policy-field").hidden = !selectedRun;
  $("policy").value = String(deterministic);
  $("policy").disabled = loading;
}

function busy(value) {
  loading = value;
  $("arena-loading").hidden = !value;
  for (const id of ["next", "restart", "step", "play", "timeline"])
    $(id).disabled = value || !recording;
  renderAgents();
  updateStatus();
}

async function loadEpisode() {
  if (!catalog) return;
  stop();
  showError(null);
  const request = ++requestNumber;
  requestController?.abort();
  requestController = new AbortController();
  busy(true);
  const params = new URLSearchParams({
    agent: selectedAgent,
    seed: 100,
    episode,
    deterministic,
  });
  if (selectedRun) params.set("run_id", selectedRun);
  try {
    const next = await api(`/api/replay?${params}`, requestController.signal);
    if (request !== requestNumber) return;
    recording = next;
    frameIndex = 0;
    $("timeline").max = next.frames.length - 1;
    $("arena-size").textContent =
      `${next.config.arena_width} × ${next.config.arena_height} units`;
    $("rewards").textContent =
      `Fruit +${next.config.target_reward} · poison ${next.config.poison_reward} · step ${next.config.step_penalty}`;
    setupArena();
    drawFrame();
  } catch (error) {
    if (error.name !== "AbortError") {
      showError(error);
      if (recording) {
        selectedAgent = recording.agent;
        selectedRun = recording.run_id;
        deterministic = recording.deterministic;
        episode = recording.episode;
      }
    }
  } finally {
    if (request === requestNumber) busy(false);
  }
}

const point = ([x, y]) => [
  38 + (x / recording.config.arena_width) * 924,
  680 - (y / recording.config.arena_height) * 640,
];
function setupArena() {
  const start = recording.frames[0];
  const radius = Math.max(
    8,
    recording.config.fruit_radius *
      Math.min(
        924 / recording.config.arena_width,
        640 / recording.config.arena_height,
      ),
  );
  const source = (position, fruit) => {
    if (!position) return "";
    const [x, y] = point(position);
    // Source graphics from the original dashboard (67ff352, Arena.tsx).
    return `<g transform="translate(${x} ${y})"><title>${fruit ? "Fruit" : "Poison"}</title>${fruit ? `<circle r="${radius * 2.2}" class="target-ring"/><circle r="${radius}" fill="url(#targetCore)" class="target-core"/><path d="M-10 0H10M0 -10V10" class="target-cross"/>` : `<g class="poison-glyph"><circle r="${radius}"/><path d="M-8 -8 8 8M-8 8 8 -8"/></g>`}</g>`;
  };
  // Original dashboard's illustrative odor fields, beneath the grid and sources.
  // Actual receptor readings still come directly from the Python environment.
  const heatRadius = Math.min(
    430,
    Math.max(80, 260 / Math.max(0.2, recording.config.odor_decay)),
  );
  const odorField = (position, gradient) => {
    if (!position) return "";
    const [x, y] = point(position);
    return `<circle cx="${x}" cy="${y}" r="${heatRadius}" fill="url(#${gradient})" aria-hidden="true"/>`;
  };
  const grid =
    Array.from(
      { length: 11 },
      (_, i) =>
        `<line x1="${38 + i * 92.4}" y1="40" x2="${38 + i * 92.4}" y2="680" class="grid-line"/>`,
    ).join("") +
    Array.from(
      { length: 9 },
      (_, i) =>
        `<line x1="38" y1="${40 + i * 80}" x2="962" y2="${40 + i * 80}" class="grid-line"/>`,
    ).join("");
  $("world").innerHTML =
    `${odorField(start.fruit_position, "odorBloom")}${odorField(start.poison_position, "poisonBloom")}${grid}<polyline id="trail" class="trail-line"/>${source(start.fruit_position, true)}${source(start.poison_position, false)}<g id="sensors"><line id="sensor-link" stroke="#8ba5b0" stroke-width="1.5" stroke-dasharray="4 4"/><circle id="sensor-left" r="5" fill="var(--accent)"/><circle id="sensor-right" r="5" fill="#0a1921" stroke="var(--accent)" stroke-width="2"/></g><g id="fly" class="agent-glyph"><path d="M24 0-15 -14-8 0-15 14Z"/><circle cx="1" r="4" fill="#0a1921"/><line x1="24" x2="38"/></g>`;
}

function drawFrame() {
  if (!recording) return;
  const frame = recording.frames[frameIndex];
  const [x, y] = point(frame.agent_position);
  $("fly").setAttribute(
    "transform",
    `translate(${x} ${y}) rotate(${(-frame.heading * 180) / Math.PI})`,
  );
  $("trail").setAttribute(
    "points",
    recording.frames
      .slice(0, frameIndex + 1)
      .map((f) => point(f.agent_position).join(","))
      .join(" "),
  );
  const offset = recording.config.odor_sensor_offset;
  const left = point([
    frame.agent_position[0] - Math.sin(frame.heading) * offset,
    frame.agent_position[1] + Math.cos(frame.heading) * offset,
  ]);
  const right = point([
    frame.agent_position[0] + Math.sin(frame.heading) * offset,
    frame.agent_position[1] - Math.cos(frame.heading) * offset,
  ]);
  for (const [id, p] of [
    ["sensor-left", left],
    ["sensor-right", right],
  ]) {
    $(id).setAttribute("cx", p[0]);
    $(id).setAttribute("cy", p[1]);
  }
  for (const [key, value] of Object.entries({
    x1: left[0],
    y1: left[1],
    x2: right[0],
    y2: right[1],
  }))
    $("sensor-link").setAttribute(key, value);
  $("metric-step").textContent =
    `${frame.steps} / ${recording.config.max_steps}`;
  $("metric-reward").textContent = frame.total_reward.toFixed(2);
  $("last-action").textContent =
    frame.action === null ? "—" : ["Forward", "Left", "Right"][frame.action];
  $("timeline").value = frameIndex;
  const half = frame.observation.length / 2;
  const total = (values) =>
    values.reduce((sum, value) => sum + value, 0).toFixed(3);
  $("odor-left").textContent = total(frame.observation.slice(0, half));
  $("odor-right").textContent = total(frame.observation.slice(half));
  updateStatus();
}

function play() {
  if (!recording || loading) return;
  if (timer) {
    stop();
    return;
  }
  if (frameIndex === recording.frames.length - 1) {
    frameIndex = 0;
    drawFrame();
  }
  $("play").textContent = "Pause";
  timer = setInterval(
    () => {
      frameIndex = Math.min(frameIndex + 1, recording.frames.length - 1);
      drawFrame();
      if (frameIndex === recording.frames.length - 1) stop();
    },
    1000 / Number($("speed").value),
  );
  updateStatus();
}

$("agent-list").addEventListener("click", (event) => {
  const button = event.target.closest("[data-agent]");
  if (!button || button.disabled || button.dataset.agent === selectedAgent)
    return;
  selectedAgent = button.dataset.agent;
  const run = catalog.runs.find((r) => r.agent === selectedAgent);
  selectedRun = run?.id || null;
  void loadEpisode();
});
$("run").addEventListener("change", () => {
  selectedRun = $("run").value;
  void loadEpisode();
});
$("policy").addEventListener("change", () => {
  deterministic = $("policy").value === "true";
  void loadEpisode();
});
$("play").addEventListener("click", play);
$("step").addEventListener("click", () => {
  if (recording && frameIndex < recording.frames.length - 1) {
    frameIndex++;
    drawFrame();
  }
});
$("restart").addEventListener("click", () => {
  stop();
  frameIndex = 0;
  drawFrame();
});
$("timeline").addEventListener("input", () => {
  stop();
  frameIndex = Number($("timeline").value);
  drawFrame();
});
$("speed").addEventListener("input", () => {
  if (timer) {
    stop();
    play();
  }
});
$("next").addEventListener("click", () => {
  episode = (episode + 1) % 1000;
  void loadEpisode();
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stop();
});
document.addEventListener("keydown", (event) => {
  if (event.code === "Space" && event.target === document.body && recording) {
    event.preventDefault();
    play();
  }
});

try {
  catalog = await api("/api/catalog");
  renderAgents();
  await loadEpisode();
} catch (error) {
  showError(error);
  $("arena-loading").hidden = true;
}
