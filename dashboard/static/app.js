const $ = (id) => document.getElementById(id);
const escape = (text) =>
  String(text).replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const descriptions = {
  informed_rule: [
    "Knows the odor profiles",
    "The informed rule knows the two odor profiles and follows the fruit component. It is a hand-coded baseline.",
    "A little extra knowledge",
  ],
  odor_rule: [
    "Follows the stronger smell",
    "This hand-coded rule follows total odor intensity. It cannot distinguish fruit from poison.",
    "Following a simple reflex",
  ],
  random: [
    "No learning, no odor preference",
    "The random agent samples one of the three actions at every step. Odor readings do not influence its decisions.",
    "A reference for chance",
  ],
  ppo_mlp: [
    "PPO · conventional neural network",
    "A trained PPO policy reads the same 42 odor channels through a fixed log-odor stage. Its actor is a 64 × 64 MLP.",
    "Learning from reward",
  ],
  ppo_bio: [
    "PPO · biological brain wiring",
    "A trained PPO actor uses the 140-neuron larval antennal-lobe circuit. It receives odor readings, never the positions shown here.",
    "A circuit inspired by biology",
  ],
  ppo_random_graph: [
    "PPO · degree-preserving shuffle",
    "The biological graph is rewired while preserving each neuron’s in- and out-degree. This controls for the structure of the real wiring.",
    "Testing the wiring",
  ],
  dqn_mlp: [
    "DQN · conventional neural network",
    "The trained DQN policy uses a 64 × 64 Q-network and the same fixed log-odor stage as the PPO agents.",
    "Learning action values",
  ],
};
const symbols = {
  informed_rule: "◎",
  odor_rule: "≈",
  random: "⤨",
  ppo_mlp: "▦",
  ppo_bio: "✳",
  ppo_random_graph: "⤮",
  dqn_mlp: "◇",
};
let catalog, report, recording;
let selectedAgent = "informed_rule";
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
        : `Request failed (${response.status}). Please check the episode settings.`,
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
  $("play").innerHTML = '<span aria-hidden="true">▶</span> Play';
  updateStatus();
}

function updateStatus() {
  if (!recording) return;
  const finished = frameIndex === recording.frames.length - 1;
  const labels = {
    fruit: "Fruit found",
    poison: "Poison reached",
    timeout: "Time limit",
  };
  $("episode-status").className = `pill ${finished ? recording.outcome : ""}`;
  $("episode-status").innerHTML =
    `<span class="status-dot"></span> ${finished ? labels[recording.outcome] : timer ? "Playing" : frameIndex ? "Paused" : "Ready"}`;
  $("play").disabled = loading;
  $("step").disabled = loading || finished || !!timer;
}

function populateAgents() {
  let group = "";
  $("agent-list").innerHTML = catalog.agents
    .map((agent, index) => {
      const heading =
        index === 0
          ? "HAND-CODED BASELINES"
          : index === 3
            ? "LEARNED POLICIES"
            : null;
      if (heading) group = `<div class="group-label">${heading}</div>`;
      else group = "";
      const subtitle =
        index < 3
          ? ["Known odor profiles", "Intensity only", "Chance baseline"][index]
          : agent.available
            ? "Checkpoint available"
            : "Checkpoint required";
      return `${group}<button type="button" class="agent-option ${agent.id === selectedAgent ? "selected" : ""}" data-agent="${agent.id}" aria-pressed="${agent.id === selectedAgent}" ${!agent.available || loading ? "disabled" : ""} title="${escape(descriptions[agent.id][0])}${agent.available ? "" : ". Train or restore a completed run in data/runs, then reload."}"><span class="agent-symbol" aria-hidden="true">${symbols[agent.id]}</span><span><strong>${escape(agent.label.replace(" · Bio connectome", " · Biological").replace(" · Random connectome", " · Rewired"))}</strong><small>${subtitle}</small></span><span class="radio" aria-hidden="true"></span></button>`;
    })
    .join("");
}

function populateCheckpoints() {
  const runs = catalog.runs.filter((run) => run.agent === selectedAgent);
  $("checkpoint-field").hidden = !runs.length;
  $("seed").disabled = !!runs.length;
  $("checkpoint").replaceChildren(
    ...runs.map((run) => {
      const option = document.createElement("option");
      option.value = run.id;
      option.textContent = `${run.experiment} · seed ${run.seed} · ${run.id.slice(0, 6)}`;
      return option;
    }),
  );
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
    "checkpoint",
    "deterministic",
    "episode",
  ])
    $(id).disabled =
      value ||
      (!recording && ["restart", "step", "play", "timeline"].includes(id));
  $("seed").disabled =
    value ||
    !descriptions[selectedAgent] ||
    catalog.runs.some((run) => run.agent === selectedAgent);
  $("load").innerHTML = value
    ? "Loading…"
    : 'Load episode <span aria-hidden="true">↗</span>';
  populateAgents();
  updateStatus();
}

async function loadEpisode() {
  if (
    !$("seed").checkValidity() ||
    !$("episode").reportValidity() ||
    $("seed").value === "" ||
    $("episode").value === ""
  ) {
    showError(
      new Error(
        "Use a whole-number seed from 0 to 999999 and an episode index from 0 to 999.",
      ),
    );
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
    deterministic: $("deterministic").checked,
  });
  if ($("checkpoint").value && !$("checkpoint-field").hidden)
    params.set("run_id", $("checkpoint").value);
  try {
    const next = await api(`/api/replay?${params}`, requestController.signal);
    if (request !== requestNumber) return;
    recording = next;
    frameIndex = 0;
    $("seed").value = next.training_seed;
    $("episode").value = next.episode;
    $("connection").textContent = "Connected";
    $("active-agent").textContent = catalog.agents.find(
      (a) => a.id === next.agent,
    ).label;
    $("agent-description").textContent = descriptions[next.agent][0];
    $("knowledge-text").textContent = descriptions[next.agent][1];
    document.querySelector(".knowledge-note strong").textContent =
      descriptions[next.agent][2];
    $("episode-seed").textContent = next.seed;
    $("timeline").max = next.frames.length - 1;
    $("arena-size").textContent =
      `${next.config.arena_width} × ${next.config.arena_height}`;
    $("arena-limit").textContent = `${next.config.max_steps} steps`;
    $("arena-reward").textContent =
      `${next.config.target_reward > 0 ? "+" : ""}${next.config.target_reward} fruit · ${next.config.poison_reward} poison`;
    setupArena();
    drawFrame();
  } catch (error) {
    if (error.name !== "AbortError") {
      showError(error);
      if (!recording) $("connection").textContent = "Unavailable";
      if (recording && selectedAgent !== recording.agent) {
        selectedAgent = recording.agent;
        populateCheckpoints();
        if (recording.run_id) $("checkpoint").value = recording.run_id;
      }
    }
  } finally {
    if (request === requestNumber) busy(false);
  }
}

function setupArena() {
  const {
    arena_width: width,
    arena_height: height,
    fruit_radius: radius,
  } = recording.config;
  const start = recording.frames[0];
  $("arena").setAttribute(
    "viewBox",
    `-0.6 -0.5 ${width + 1.2} ${height + 1.1}`,
  );
  $("arena-background").setAttribute("width", width);
  $("arena-background").setAttribute("height", height);
  document.querySelector("#arena-clip rect").setAttribute("width", width);
  document.querySelector("#arena-clip rect").setAttribute("height", height);
  const source = (position, fruit) => {
    if (!position) return "";
    const [x, y] = [position[0], height - position[1]];
    const color = fruit ? "#81a46e" : "#c18d73";
    return `<g transform="translate(${x} ${y})"><g class="odor-field"><circle r="${Math.max(width, height) * 0.52}" fill="url(#${fruit ? "fruit" : "poison"}-glow)"/>${[1.3, 2.3, 3.3].map((r) => `<circle r="${r}" fill="none" stroke="${color}" stroke-width=".012" opacity=".16"/>`).join("")}</g><circle r="${radius}" fill="${fruit ? "#e1ead6" : "#f1dfd3"}" fill-opacity=".9" stroke="${color}" stroke-width=".02"/><circle r=".13" fill="${color}"/>${fruit ? '<path d="M0 -.1Q.05 -.33.19 -.29" fill="none" stroke="#5c7d49" stroke-width=".035"/>' : '<path d="M-.08 -.08.08 .08M.08 -.08-.08 .08" stroke="#fff" stroke-width=".035"/>'}<text y="${-radius - 0.2}" text-anchor="middle" fill="${fruit ? "#6c845b" : "#ad7d66"}" font-size=".16" font-family="inherit">${fruit ? "FRUIT" : "POISON"}</text></g>`;
  };
  $("world").innerHTML =
    `<rect width="${width}" height="${height}" fill="url(#dots)"/>${source(start.fruit_position, true)}${source(start.poison_position, false)}<polyline id="trail" fill="none" stroke="#7b8b73" stroke-width=".035" stroke-dasharray=".065 .07" stroke-linecap="round" opacity=".85"/><circle cx="${start.agent_position[0]}" cy="${height - start.agent_position[1]}" r=".055" fill="#85917b"/><g id="fly"><circle r=".3" fill="#687888" opacity=".08"/><ellipse cx="-.04" cy="-.10" rx=".17" ry=".09" fill="#d2d8d0" stroke="#7d8b78" stroke-width=".017" transform="rotate(20)"/><ellipse cx="-.04" cy=".10" rx=".17" ry=".09" fill="#d2d8d0" stroke="#7d8b78" stroke-width=".017" transform="rotate(-20)"/><ellipse cx="-.04" rx=".17" ry=".06" fill="#4b5e50"/><circle cx=".12" r=".06" fill="#3e5344"/><path d="M.15 -.03.23 -.10M.15 .03.23 .10" stroke="#4b5e50" stroke-width=".02" stroke-linecap="round"/></g>`;
  const labels = [];
  for (let i = 0; i <= 5; i++) {
    labels.push(
      `<text x="${(width * i) / 5}" y="${height + 0.3}" text-anchor="middle">${((width * i) / 5).toFixed(0)}</text>`,
    );
    labels.push(
      `<text x="-.25" y="${height * (1 - i / 5) + 0.05}" text-anchor="middle">${((height * i) / 5).toFixed(0)}</text>`,
    );
  }
  $("axis-labels").innerHTML = labels.join("");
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
  const height = recording.config.arena_height;
  $("fly").setAttribute(
    "transform",
    `translate(${frame.agent_position[0]} ${height - frame.agent_position[1]}) rotate(${(-frame.heading * 180) / Math.PI})`,
  );
  $("trail").setAttribute(
    "points",
    recording.frames
      .slice(0, frameIndex + 1)
      .map((f) => `${f.agent_position[0]},${height - f.agent_position[1]}`)
      .join(" "),
  );
  $("metric-step").innerHTML =
    `${frame.steps}<span> / ${recording.config.max_steps}</span>`;
  $("metric-reward").textContent = frame.total_reward.toFixed(2);
  $("last-action").textContent =
    frame.action === null
      ? "Ready to explore"
      : ["↑ Forward", "↶ Turn left", "↷ Turn right"][frame.action];
  $("timeline").value = frameIndex;
  $("timeline-value").textContent =
    `${frameIndex} / ${recording.frames.length - 1}`;
  const half = frame.observation.length / 2;
  const totals = [0, 0];
  for (let side = 0; side < 2; side++) {
    const values = frame.observation.slice(side * half, (side + 1) * half);
    const parent = $(side ? "right-receptors" : "left-receptors");
    if (parent.children.length !== half) {
      parent.replaceChildren(
        ...values.map(() => {
          const span = document.createElement("span");
          span.append(document.createElement("i"));
          return span;
        }),
      );
    }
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
      `${side ? "Right" : "Left"} antenna: total concentration ${totals[side].toFixed(3)}. Logarithmic bar heights; hover for raw concentrations.`,
    );
  }
  const total = totals[0] + totals[1];
  $("balance-marker").style.left = `${total ? (totals[1] / total) * 100 : 50}%`;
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
  $("play").innerHTML = '<span aria-hidden="true">Ⅱ</span> Pause';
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

const percent = (pair) =>
  `${(pair[0] * 100).toFixed(1)}% ± ${(pair[1] * 100).toFixed(1)}`;
function renderResults() {
  if (!report) return;
  const policy = $("result-policy").value;
  const count = {};
  const rows = report.conditions.map((condition) => {
    const tuned = !!count[condition.agent];
    count[condition.agent] = 1;
    return {
      label: catalog.agents.find((a) => a.id === condition.agent).label,
      tuned,
      detail: condition.label,
      fruit: condition[`${policy}.success_rate`],
      poison: condition[`${policy}.poison_rate`],
      timeout: condition[`${policy}.timeout_rate`],
      steps: condition[`${policy}.successful_mean_steps`],
    };
  });
  const baselineRows = report.references.map((reference) => ({
    label: reference.label,
    detail: "Hand-coded baseline",
    fruit: reference.success_rate,
    poison: reference.poison_rate,
    timeout: reference.timeout_rate,
    steps: reference.successful_mean_steps,
  }));
  $("mlp-result").textContent =
    `${Math.round(report.conditions[0]["ppo_stochastic.success_rate"][0] * 100)}%`;
  $("outcome-chart").innerHTML = [...rows, ...baselineRows]
    .map(
      (row, index) =>
        `${index === rows.length ? '<div class="chart-separator"></div>' : ""}<div class="chart-row"><span title="${escape(row.detail)}">${escape(row.label)}${row.tuned ? "<small>tuned</small>" : ""}</span><div class="outcome-track" role="img" aria-label="${escape(row.label)}${row.tuned ? " tuned" : ""}: fruit ${percent(row.fruit)}, poison ${percent(row.poison)}, time limit ${percent(row.timeout)}"><span class="fruit-color" style="width:${row.fruit[0] * 100}%"></span><span class="poison-color" style="width:${row.poison[0] * 100}%"></span><span class="timeout-color" style="width:${row.timeout[0] * 100}%"></span></div><strong>${Math.round(row.fruit[0] * 100)}%</strong></div>`,
    )
    .join("");
  $("results-table").innerHTML = [...rows, ...baselineRows]
    .map(
      (row) =>
        `<tr><td title="${escape(row.detail)}">${escape(row.label)}<small>${row.tuned ? "tuned" : row.detail === "Hand-coded baseline" ? "baseline" : "default"}</small></td><td>${percent(row.fruit)}</td><td>${percent(row.poison)}</td><td>${percent(row.timeout)}</td><td>${row.steps[0] == null ? "—" : `${row.steps[0].toFixed(1)} ± ${row.steps[1].toFixed(1)}`}</td></tr>`,
    )
    .join("");
}

function route() {
  const view = ["simulation", "results", "about"].includes(
    location.hash.slice(1),
  )
    ? location.hash.slice(1)
    : "simulation";
  if (view !== "simulation") stop();
  for (const id of ["simulation", "results", "about"])
    $(id).hidden = id !== view;
  document.querySelectorAll(".nav-link").forEach((link) => {
    const active = link.hash === `#${view}`;
    link.classList.toggle("active", active);
    if (active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
}

$("agent-list").addEventListener("click", (event) => {
  const button = event.target.closest("[data-agent]");
  if (!button || button.disabled || button.dataset.agent === selectedAgent)
    return;
  selectedAgent = button.dataset.agent;
  populateCheckpoints();
  void loadEpisode();
});
$("load").addEventListener("click", loadEpisode);
$("checkpoint").addEventListener("change", loadEpisode);
$("deterministic").addEventListener("change", loadEpisode);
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
$("speed").addEventListener("change", () => {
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
window.addEventListener("hashchange", route);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stop();
});
document.addEventListener("keydown", (event) => {
  if (
    event.code === "Space" &&
    event.target === document.body &&
    !$("simulation").hidden &&
    recording
  ) {
    event.preventDefault();
    play();
  }
});

route();
try {
  catalog = await api("/api/catalog");
  populateAgents();
  await loadEpisode();
} catch (error) {
  showError(error);
  $("connection").textContent = "Unavailable";
  $("arena-loading").hidden = true;
}
try {
  report = await api("/api/results");
  renderResults();
} catch (error) {
  showError(error);
}
