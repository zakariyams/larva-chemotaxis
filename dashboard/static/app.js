const $ = (id) => document.getElementById(id);
const escape = (value) =>
  String(value).replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const descriptions = {
  random: "Random actions.",
  odor_rule: "Follows total odor; cannot distinguish fruit from poison.",
  informed_rule: "Uses known odor profiles to follow fruit.",
  ppo_mlp: "PPO with a 64 × 64 MLP actor.",
  ppo_bio: "PPO with the 140-neuron biological connectome.",
  ppo_random_graph: "PPO with a degree-preserving shuffled connectome.",
  dqn_mlp: "DQN with a 64 × 64 Q-network.",
};
const order = [
  "random",
  "ppo_mlp",
  "ppo_bio",
  "ppo_random_graph",
  "dqn_mlp",
  "odor_rule",
  "informed_rule",
];
let catalog, report, recording, runDetails;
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
  $("play").textContent = "▶ Run";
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
    .map((id) => {
      const agent = catalog.agents.find((a) => a.id === id);
      const runs = catalog.runs.filter((run) => run.agent === id);
      return `<button class="agent-option ${id === selectedAgent ? "selected" : ""}" data-agent="${id}" aria-pressed="${id === selectedAgent}" ${!agent.available || loading ? "disabled" : ""} title="${escape(agent.available ? descriptions[id] : "No completed checkpoints")}"><span>${escape(agent.label)}</span>${order.indexOf(id) > 0 && order.indexOf(id) < 5 ? `<small>${runs.length}</small>` : ""}</button>`;
    })
    .join("");
  const runs = catalog.runs.filter((run) => run.agent === selectedAgent);
  $("run-list").innerHTML = runs.length
    ? runs
        .map(
          (run) =>
            `<button class="run-row ${run.id === selectedRun ? "selected" : ""}" data-run="${escape(run.id)}" ${loading ? "disabled" : ""}><strong>Seed ${run.seed} · ${(run.timesteps / 1000).toFixed(0)}k steps</strong><small>${escape(run.experiment)}</small></button>`,
        )
        .join("")
    : '<p class="panel-note">No saved runs.</p>';
  $("agent-description").textContent = descriptions[selectedAgent];
  $("action-mode").hidden = !selectedRun;
  $("seed").disabled = loading || !!selectedRun;
  document.querySelectorAll("[data-mode]").forEach((button) => {
    const on = deterministic === (button.dataset.mode === "greedy");
    button.classList.toggle("on", on);
    button.setAttribute("aria-pressed", on);
    button.disabled = loading;
  });
}

function busy(value) {
  loading = value;
  $("arena-loading").hidden = !value;
  for (const id of [
    "load",
    "next",
    "restart",
    "step",
    "play",
    "timeline",
    "episode",
  ])
    $(id).disabled =
      value ||
      (!recording &&
        ["next", "restart", "step", "play", "timeline"].includes(id));
  renderAgents();
  updateStatus();
}

async function loadEpisode() {
  if (!catalog) return;
  if (!$("episode-form").checkValidity()) {
    showError(new Error("Seed: 0–999999. Episode: 0–999. Use whole numbers."));
    return;
  }
  stop();
  showError(null);
  const request = ++requestNumber;
  requestController?.abort();
  requestController = new AbortController();
  busy(true);
  const params = new URLSearchParams({
    agent: selectedAgent,
    seed: $("seed").value,
    episode: $("episode").value,
    deterministic,
  });
  if (selectedRun) params.set("run_id", selectedRun);
  try {
    const next = await api(`/api/replay?${params}`, requestController.signal);
    if (request !== requestNumber) return;
    recording = next;
    frameIndex = 0;
    runDetails = null;
    $("seed").value = next.training_seed;
    $("episode").value = next.episode;
    $("connection").textContent = "Connected";
    $("active-agent").textContent =
      `${catalog.agents.find((a) => a.id === next.agent).label}${next.run_id ? ` · seed ${next.training_seed}` : ""}`;
    $("episode-seed").textContent = next.seed;
    $("timeline").max = next.frames.length - 1;
    $("arena-size").textContent =
      `${next.config.arena_width} × ${next.config.arena_height} units`;
    $("arena-limit").textContent = `${next.config.max_steps} steps`;
    $("arena-reward").textContent =
      `${next.config.target_reward} / ${next.config.poison_reward} / ${next.config.step_penalty}`;
    const configLabels = {
      arena_width: "Width",
      arena_height: "Height",
      max_steps: "Step limit",
      move_distance: "Stride",
      turn_angle: "Turn (rad)",
      fruit_radius: "Source radius",
      poison_enabled: "Poison",
      odor_decay: "Odor decay",
      odor_noise_std: "Odor noise",
      odor_sensor_offset: "Sensor offset",
      receptor_channels: "Channels / side",
      odor_similarity: "Odor similarity",
    };
    $("environment-details").innerHTML = Object.entries(configLabels)
      .map(
        ([key, label]) =>
          `<dt>${label}</dt><dd>${escape(next.config[key])}</dd>`,
      )
      .join("");
    setupArena();
    drawFrame();
    renderDetails();
    if (next.run_id) {
      runDetails = await api(
        `/api/runs/${encodeURIComponent(next.run_id)}`,
        requestController.signal,
      );
      if (request !== requestNumber) return;
      renderDetails();
    }
  } catch (error) {
    if (error.name !== "AbortError") {
      showError(error);
      if (!recording) $("connection").textContent = "Offline";
      if (
        recording &&
        (selectedAgent !== recording.agent || selectedRun !== recording.run_id)
      ) {
        selectedAgent = recording.agent;
        selectedRun = recording.run_id;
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
    const contours = [2, 4, 6]
      .map(
        (scale) =>
          `<circle r="${radius * scale}" fill="none" stroke="var(--accent)" stroke-width="1" opacity="${0.22 / scale}"/>`,
      )
      .join("");
    return `<g transform="translate(${x} ${y})"><g class="odor-field">${contours}</g>${fruit ? `<circle r="${radius}" fill="var(--accent)"/><path d="M-10 0H10M0 -10V10" stroke="#101713" stroke-width="2"/>` : `<circle r="${radius}" fill="none" stroke="#c8d1cb" stroke-width="1"/><rect x="${-radius * 0.55}" y="${-radius * 0.55}" width="${radius * 1.1}" height="${radius * 1.1}" fill="none" stroke="#c8d1cb" stroke-width="2"/><path d="M-8 -8 8 8M-8 8 8 -8" stroke="#c8d1cb" stroke-width="2"/>`}</g>`;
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
    `${grid}${source(start.fruit_position, true)}${source(start.poison_position, false)}<polyline id="trail" class="trail-line"/><g id="sensors"><line id="sensor-link" stroke="#a1afa6" stroke-width="1.5" stroke-dasharray="4 4"/><circle id="sensor-left" r="5" fill="var(--accent)"/><circle id="sensor-right" r="5" fill="#111914" stroke="var(--accent)" stroke-width="2"/></g><g id="fly" class="agent-glyph"><path d="M24 0-15 -14-8 0-15 14Z"/><circle cx="1" r="4" fill="#101713"/><line x1="24" x2="38"/></g>`;
  toggleFields();
}

function toggleFields() {
  document.querySelectorAll(".odor-field").forEach((group) => {
    group.style.display = $("show-fields").checked ? "" : "none";
  });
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
  $("timeline-value").textContent =
    `${frameIndex} / ${recording.frames.length - 1}`;
  const half = frame.observation.length / 2;
  const totals = [0, 0];
  for (let side = 0; side < 2; side++) {
    const values = frame.observation.slice(side * half, (side + 1) * half);
    const parent = $(side ? "right-receptors" : "left-receptors");
    if (parent.children.length !== half)
      parent.innerHTML = values.map(() => "<span><i></i></span>").join("");
    values.forEach((value, i) => {
      parent.children[i].firstChild.style.height =
        `${(Math.log1p(99 * value) / Math.log(100)) * 100}%`;
      parent.children[i].title =
        `Receptor ${catalog.receptors[i] ?? i + 1}: ${value.toFixed(6)}`;
      totals[side] += value;
    });
    $(side ? "right-value" : "left-value").textContent =
      totals[side].toFixed(3);
    parent.setAttribute(
      "aria-label",
      `${side ? "Right" : "Left"} antenna: ${totals[side].toFixed(3)} total concentration`,
    );
  }
  $("odor-totals").textContent = totals
    .map((value) => value.toFixed(3))
    .join(" · ");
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
  $("play").textContent = "Ⅱ Pause";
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

const rate = (pair) =>
  `${(pair[0] * 100).toFixed(1)}% ± ${(pair[1] * 100).toFixed(1)}`;
function renderDetails() {
  if (!catalog || !recording || !report) return;
  $("details-heading").textContent = catalog.agents.find(
    (a) => a.id === recording.agent,
  ).label;
  $("training-curve").hidden = !runDetails?.curve.length;
  let rows;
  if (recording.run_id) {
    const run = catalog.runs.find((r) => r.id === recording.run_id);
    $("run-description").textContent =
      `${run.experiment} · seed ${run.seed} · ${run.timesteps.toLocaleString()} steps`;
    $("evaluation-heading").textContent = "Held-out · selected run";
    rows = Object.entries(runDetails?.evaluation || {}).map(([key, value]) => ({
      label:
        { ppo: "Most-likely", ppo_stochastic: "Sampled", random: "Random" }[
          key
        ] || key,
      fruit: value.success_rate,
      poison: value.poison_rate,
      steps: value.successful_mean_steps,
    }));
    if (runDetails?.curve.length) {
      const curve = runDetails.curve;
      const max = Math.max(1, ...curve.map((p) => p[0]));
      $("curve").innerHTML =
        '<path d="M30 10H295M30 60H295M30 110H295" stroke="#283a2f"/><text x="0" y="14" fill="#a1afa6" font-size="9">100%</text><text x="8" y="114" fill="#a1afa6" font-size="9">0%</text>' +
        `<polyline points="${curve.map(([steps, success]) => `${30 + (steps / max) * 265},${110 - success * 100}`).join(" ")}" fill="none" stroke="#9fd0b4" stroke-width="2"/>`;
    }
  } else {
    $("run-description").textContent = "Study seeds 100–104";
    $("evaluation-heading").textContent = "Held-out · study mean";
    const baseline = report.references.find((r) => r.key === recording.agent);
    rows = baseline
      ? [
          {
            label: "Baseline",
            fruit: baseline.success_rate[0],
            poison: baseline.poison_rate[0],
            steps: baseline.successful_mean_steps[0],
          },
        ]
      : [];
  }
  $("agent-evaluation").innerHTML = rows.length
    ? rows
        .map(
          (row) =>
            `<tr><td>${escape(row.label)}</td><td>${(row.fruit * 100).toFixed(0)}%</td><td>${(row.poison * 100).toFixed(0)}%</td><td>${row.steps == null ? "—" : row.steps.toFixed(0)}</td></tr>`,
        )
        .join("")
    : '<tr><td colspan="4">No evaluation saved.</td></tr>';
}

function renderResults() {
  if (!report || !catalog) return;
  const policy = $("result-policy").value;
  const seen = new Set();
  const rows = report.conditions.map((c) => {
    const tuned = seen.has(c.agent);
    seen.add(c.agent);
    return {
      label: catalog.agents.find((a) => a.id === c.agent).label,
      detail: c.label,
      kind: tuned ? "tuned" : "default",
      fruit: c[`${policy}.success_rate`],
      poison: c[`${policy}.poison_rate`],
      timeout: c[`${policy}.timeout_rate`],
      steps: c[`${policy}.successful_mean_steps`],
    };
  });
  rows.push(
    ...report.references.map((r) => ({
      label: r.label,
      detail: "",
      kind: "baseline",
      fruit: r.success_rate,
      poison: r.poison_rate,
      timeout: r.timeout_rate,
      steps: r.successful_mean_steps,
    })),
  );
  $("results-table").innerHTML = rows
    .map(
      (r) =>
        `<tr><td title="${escape(r.detail)}">${escape(r.label)} <small>${r.kind}</small></td><td>${rate(r.fruit)}</td><td>${rate(r.poison)}</td><td>${rate(r.timeout)}</td><td>${r.steps[0] == null ? "—" : `${r.steps[0].toFixed(1)} ± ${r.steps[1].toFixed(1)}`}</td></tr>`,
    )
    .join("");
}

$("agent-list").addEventListener("click", (event) => {
  const button = event.target.closest("[data-agent]");
  if (!button || button.disabled || button.dataset.agent === selectedAgent)
    return;
  selectedAgent = button.dataset.agent;
  const run = catalog.runs.find((r) => r.agent === selectedAgent);
  selectedRun = run?.id || null;
  if (run) $("seed").value = run.seed;
  void loadEpisode();
});
$("run-list").addEventListener("click", (event) => {
  const button = event.target.closest("[data-run]");
  if (!button || button.disabled) return;
  selectedRun = button.dataset.run;
  $("seed").value = catalog.runs.find((run) => run.id === selectedRun).seed;
  void loadEpisode();
});
$("action-mode").addEventListener("click", (event) => {
  const button = event.target.closest("[data-mode]");
  if (!button || button.disabled) return;
  deterministic = button.dataset.mode === "greedy";
  void loadEpisode();
});
$("episode-form").addEventListener("submit", (event) => {
  event.preventDefault();
  void loadEpisode();
});
// Keep API validation feedback in the dashboard when loading a draft seed.
$("load").addEventListener("click", (event) => {
  event.preventDefault();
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
$("show-fields").addEventListener("change", toggleFields);
$("next").addEventListener("click", () => {
  $("episode").value =
    (Number(recording?.episode ?? $("episode").value) + 1) % 1000;
  void loadEpisode();
});
$("result-policy").addEventListener("change", renderResults);
for (const [button, dialog] of [
  ["results-open", "results-dialog"],
  ["environment-open", "environment-dialog"],
])
  $(button).addEventListener("click", () => {
    stop();
    $(dialog).showModal();
  });
document
  .querySelectorAll("[data-close]")
  .forEach((button) =>
    button.addEventListener("click", () => $(button.dataset.close).close()),
  );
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
  report = await api("/api/results");
  renderResults();
  renderDetails();
} catch (error) {
  showError(error);
  $("connection").textContent = "Offline";
  $("arena-loading").hidden = true;
}
