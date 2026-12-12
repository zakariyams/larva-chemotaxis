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
let progress = 0; // 0–1 between frameIndex and the next frame
let lastTick = 0;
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
  cancelAnimationFrame(timer);
  timer = null;
  if (progress) {
    progress = 0;
    if (recording) drawFrame();
  }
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

// The square plate photo's molded grid spans 7.3%–92.6% of the image; the
// simulated arena is mapped onto that square so the grid and arena line up.
const PLATE = { x: 73, y: 73, size: 853 };
// Display length in arena units. Drawn larger than life (a real 3rd-instar
// larva is ~4 mm on a 120 mm plate) so it stays visible.
const LARVA_LENGTH = 1.25;
const LARVA_PIXELS = 684; // tail-to-head length in the straight sprites
// Sprite geometry: size, head-tip anchor and head direction (deg, up = left).
const POSES = {
  rest: { w: 689, h: 160, tx: 685.2, ty: 80.8, angle: 0 },
  "wave-0": { w: 689, h: 160, tx: 684.4, ty: 83.6, angle: -0.8 },
  "wave-1": { w: 689, h: 174, tx: 684.4, ty: 91.2, angle: -0.8 },
  "wave-2": { w: 689, h: 162, tx: 684.4, ty: 83.6, angle: -0.7 },
  "wave-3": { w: 657, h: 160, tx: 652.4, ty: 82.8, angle: -0.6 },
  "bend-l1": { w: 690, h: 237, tx: 682.4, ty: 39.6, angle: 29.8 },
  "bend-l2": { w: 641, h: 384, tx: 630.4, ty: 23.2, angle: 66.6 },
  "bend-r1": { w: 687, h: 227, tx: 683.6, ty: 185.2, angle: -26.7 },
  "bend-r2": { w: 640, h: 299, tx: 595.6, ty: 295.6, angle: -67 },
};
const FORWARD = 0;
const LEFT = 1;
const unit = () =>
  PLATE.size /
  Math.max(recording.config.arena_width, recording.config.arena_height);
const point = ([x, y]) => [
  PLATE.x + x * unit(),
  PLATE.y + PLATE.size - y * unit(),
];

function setupArena() {
  const start = recording.frames[0];
  const u = unit();
  const radius = Math.max(8, recording.config.fruit_radius * u);
  const source = (position, fruit) => {
    if (!position) return "";
    const [x, y] = point(position);
    // Filter-paper disc slightly larger than the capture radius.
    const size = radius * 2.5;
    const name = fruit ? "fruit" : "poison";
    return `<g transform="translate(${x} ${y})" filter="url(#shadow)"><title>${fruit ? "Fruit" : "Poison"}</title><image href="/static/assets/${name}.webp" x="${-size / 2}" y="${-size / 2}" width="${size}" height="${size}"/></g>`;
  };
  // Illustrative odor fields (not receptor heatmaps); actual receptor readings
  // still come directly from the Python environment.
  const heatRadius = Math.min(
    430,
    Math.max(80, 260 / Math.max(0.2, recording.config.odor_decay)),
  );
  const odorField = (position, gradient) => {
    if (!position) return "";
    const [x, y] = point(position);
    return `<circle cx="${x}" cy="${y}" r="${heatRadius}" fill="url(#${gradient})" class="odor-field" aria-hidden="true"/>`;
  };
  // Every pose is drawn once and toggled, so switching never flickers. Each is
  // anchored at its head tip and rotated so the head points along +x.
  const s = (LARVA_LENGTH * u) / LARVA_PIXELS;
  const poses = Object.entries(POSES)
    .map(
      ([name, p]) =>
        `<g class="larva-pose" data-pose="${name}" transform="rotate(${p.angle})"><image href="/static/assets/larva-${name}.webp" x="${-p.tx * s}" y="${-p.ty * s}" width="${p.w * s}" height="${p.h * s}"/></g>`,
    )
    .join("");
  $("world").innerHTML =
    `${odorField(start.fruit_position, "odorBloom")}${odorField(start.poison_position, "poisonBloom")}<polyline id="trail" class="trail-line" filter="url(#soft)"/>${source(start.fruit_position, true)}${source(start.poison_position, false)}<g id="fly" filter="url(#shadow)">${poses}</g><g id="sensors"><circle id="sensor-left" r="3.5" class="sensor sensor-left"/><circle id="sensor-right" r="3.5" class="sensor sensor-right"/></g>`;
  $("scale-bar").innerHTML =
    `<line x1="${PLATE.x}" y1="962" x2="${PLATE.x + u}" y2="962"/><text x="${PLATE.x + u + 10}" y="967">1 unit</text>`;
}

// Which body pose to show. `action` is the step being shown (or in progress),
// `previous` the step before it: repeated turns bend the body further.
function poseFor(action, previous, moving, t) {
  if (action === FORWARD)
    return moving ? `wave-${Math.min(3, Math.floor(t * 4))}` : "rest";
  if (action === null || action === undefined) return "rest";
  const side = action === LEFT ? "l" : "r";
  return `bend-${side}${previous === action ? 2 : 1}`;
}

function drawFrame() {
  if (!recording) return;
  const frames = recording.frames;
  const frame = frames[frameIndex];
  const next = progress > 0 ? frames[frameIndex + 1] : null;
  const t = next ? progress : 0;
  const position = next
    ? frame.agent_position.map(
        (v, i) => v + (next.agent_position[i] - v) * t,
      )
    : frame.agent_position;
  let heading = frame.heading;
  if (next) {
    const delta =
      ((next.heading - frame.heading + 3 * Math.PI) % (2 * Math.PI)) - Math.PI;
    heading += delta * t;
  }
  const pose = next
    ? poseFor(next.action, frame.action, true, t)
    : poseFor(frame.action, frames[frameIndex - 1]?.action, false, 0);
  const [x, y] = point(position);
  $("fly").setAttribute(
    "transform",
    `translate(${x} ${y}) rotate(${(-heading * 180) / Math.PI})`,
  );
  for (const node of $("fly").children)
    node.style.visibility = node.dataset.pose === pose ? "visible" : "hidden";
  $("trail").setAttribute(
    "points",
    frames
      .slice(0, frameIndex + 1)
      .map((f) => f.agent_position)
      .concat(next ? [position] : [])
      .map((p) => point(p).join(","))
      .join(" "),
  );
  const offset = recording.config.odor_sensor_offset;
  const left = point([
    position[0] - Math.sin(heading) * offset,
    position[1] + Math.cos(heading) * offset,
  ]);
  const right = point([
    position[0] + Math.sin(heading) * offset,
    position[1] - Math.cos(heading) * offset,
  ]);
  for (const [id, p] of [
    ["sensor-left", left],
    ["sensor-right", right],
  ]) {
    $(id).setAttribute("cx", p[0]);
    $(id).setAttribute("cy", p[1]);
  }
  // Readouts stay tied to the recorded step.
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

function tick(now) {
  const last = recording.frames.length - 1;
  progress += ((now - lastTick) / 1000) * Number($("speed").value);
  lastTick = now;
  while (progress >= 1 && frameIndex < last) {
    frameIndex++;
    progress -= 1;
  }
  if (frameIndex >= last) {
    progress = 0;
    drawFrame();
    stop();
    return;
  }
  drawFrame();
  timer = requestAnimationFrame(tick);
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
  lastTick = performance.now();
  timer = requestAnimationFrame(tick);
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
