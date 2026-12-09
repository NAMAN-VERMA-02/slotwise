// Replay controller: loads the exported traces, drives playback, computes
// live KPIs and the heatmap from the trace itself.
import { Floor, heatColor } from "./floor.js";

const MOVE = 0, PICK = 1, WAIT = 2, SETUP = 3;
const LABELS = {
  random: "Random", category: "Category", abc: "ABC velocity", cooccurrence: "Co-occurrence",
  s_shape: "S-shape", largest_gap: "Largest gap", tsp: "TSP",
};

const state = { slotting: "cooccurrence", policy: "largest_gap", view: "after", tick: 0, playing: true, speed: 30 };
let scene, floor, trace, stats;

const $ = (sel) => document.querySelector(sel);

async function main() {
  const res = await fetch("data/scene.json");
  if (!res.ok) throw new Error(`data/scene.json: HTTP ${res.status}. Run scripts/export_ui.py first.`);
  scene = await res.json();
  floor = new Floor($("#floor"), scene.layout);
  floor.setPickerCount(scene.sim.pickers);
  buildControls();
  $("#scrub").max = scene.sim.ticks - 1;
  window.addEventListener("resize", resize);
  resize();
  loadScenario();
  document.body.classList.remove("loading");
  requestAnimationFrame(loop);
}

// --- scenario --------------------------------------------------------------

function scenarioKey() {
  return `${state.view === "before" ? "random" : state.slotting}/${state.policy}`;
}

function loadScenario() {
  const key = scenarioKey();
  const bytes = Uint8Array.from(atob(scene.scenarios[key].trace), (c) => c.charCodeAt(0));
  trace = new Int16Array(bytes.buffer);
  stats = cumulativeStats(trace, scene.sim.pickers);
  const slotting = key.split("/")[0];
  floor.setFaceLoad(scene.scenarios[slotting].faceLoad);
  $("#scenario-name").textContent = `${LABELS[slotting]} · ${LABELS[state.policy]}`;
  renderManifest();
  printLabel();
  draw(true);
}

// Per tick, running totals of distance, picking, waiting and completed orders.
function cumulativeStats(tr, n) {
  const ticks = tr.length / (3 * n);
  const out = { dist: new Float64Array(ticks), pick: new Float64Array(ticks), wait: new Float64Array(ticks), orders: new Float64Array(ticks) };
  let dist = 0, pick = 0, wait = 0, orders = 0;
  for (let t = 0; t < ticks; t++) {
    for (let k = 0; k < n; k++) {
      const i = (t * n + k) * 3;
      const s = tr[i + 2];
      if (t > 0) {
        const j = ((t - 1) * n + k) * 3;
        dist += Math.abs(tr[i] - tr[j]) + Math.abs(tr[i + 1] - tr[j + 1]);
        if (s === SETUP && tr[j + 2] !== SETUP) orders++;
      }
      if (s === PICK) pick++;
      if (s === WAIT) wait++;
    }
    out.dist[t] = dist; out.pick[t] = pick; out.wait[t] = wait; out.orders[t] = orders;
  }
  return out;
}

function heatUntil(t) {
  const n = scene.sim.pickers;
  const counts = new Map();
  for (let u = 0; u <= t; u++) {
    for (let k = 0; k < n; k++) {
      const i = (u * n + k) * 3;
      const key = `${trace[i]},${trace[i + 1]}`;
      counts.set(key, (counts.get(key) || 0) + 1);
    }
  }
  return counts;
}

// --- rendering ---------------------------------------------------------------

let lastHeatTick = -1, heatCounts = new Map();

function draw(resetHeat = false) {
  const n = scene.sim.pickers;
  const t = Math.floor(state.tick);
  const f = state.tick - t;
  const t2 = Math.min(t + 1, scene.sim.ticks - 1);
  const pos = [];
  for (let k = 0; k < n; k++) {
    const a = (t * n + k) * 3, b = (t2 * n + k) * 3;
    pos.push([trace[a] + (trace[b] - trace[a]) * f, trace[a + 1] + (trace[b + 1] - trace[a + 1]) * f, trace[a + 2]]);
  }
  floor.setPickers(pos);
  if (resetHeat || t < lastHeatTick) {
    heatCounts = heatUntil(t);
  } else {
    for (let u = lastHeatTick + 1; u <= t; u++) {
      for (let k = 0; k < n; k++) {
        const i = (u * n + k) * 3;
        const key = `${trace[i]},${trace[i + 1]}`;
        heatCounts.set(key, (heatCounts.get(key) || 0) + 1);
      }
    }
  }
  if (t !== lastHeatTick || resetHeat) floor.setHeat(heatCounts);
  lastHeatTick = t;
  renderKpis(t, pos);
  $("#scrub").value = t;
  $("#clock").textContent = clock(t);
}

function renderKpis(t, pos) {
  const n = scene.sim.pickers;
  const hours = Math.max(t, 1) * n / 3600;
  const orders = stats.orders[t];
  const set = (id, v) => { $(id).textContent = v; };
  set("#kpi-dist", orders ? (stats.dist[t] / orders).toFixed(0) : "—");
  set("#kpi-pph", t > 60 ? (stats.pick[t] / scene.sim.pickS / hours).toFixed(0) : "—");
  set("#kpi-wait", orders ? (stats.wait[t] / orders).toFixed(1) : "—");
  set("#kpi-share", `${((100 * stats.wait[t]) / (Math.max(t, 1) * n)).toFixed(1)}%`);
  set("#kpi-orders", orders.toFixed(0));
  const counts = [0, 0, 0, 0];
  pos.forEach((p) => counts[p[2]]++);
  set("#now-move", counts[MOVE]); set("#now-pick", counts[PICK]);
  set("#now-wait", counts[WAIT]); set("#now-setup", counts[SETUP]);
}

// Re-print the KPI label line by line: the signature move.
function printLabel() {
  const label = $("#label");
  label.classList.remove("print");
  void label.offsetWidth; // restart the CSS animation
  label.classList.add("print");
}

function renderManifest() {
  const runs = scene.benchmark.agent.filter((r) => r.policy === state.policy && r.pickers === scene.sim.pickers);
  const current = scenarioKey().split("/")[0];
  const best = Math.max(...runs.map((r) => r.picks_per_picker_hour));
  $("#manifest-policy").textContent = LABELS[state.policy];
  $("#manifest tbody").innerHTML = scene.strategies.map((s) => {
    const r = runs.find((x) => x.strategy === s);
    const walk = scene.benchmark.static[`${s}/${state.policy}`].mean_m;
    return `<tr class="${s === current ? "current" : ""}">
      <th scope="row">${LABELS[s]}</th>
      <td>${walk.toFixed(0)}</td>
      <td class="${r.picks_per_picker_hour === best ? "best" : ""}">${r.picks_per_picker_hour.toFixed(0)}</td>
      <td>${r.wait_per_order_s.toFixed(0)}</td></tr>`;
  }).join("");
  const m = scene.benchmark.meta;
  $("#manifest-note").textContent =
    `Walk: mean of ${m.heldout.toLocaleString()} held-out orders, one picker. Picks/h and wait: ${m.workload} orders, ${scene.sim.pickers} pickers. From results/benchmark.json.`;
}

function clock(t) {
  const m = Math.floor(t / 60), s = t % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

// --- controls ----------------------------------------------------------------

function buildControls() {
  segmented("#slotting", scene.strategies.filter((s) => s !== "random"), "slotting");
  segmented("#policy", scene.policies, "policy");
  segmented("#view", ["before", "after"], "view", { before: "Before · random", after: "After" });
  segmented("#speed", [1, 10, 30, 60], "speed", { 1: "1×", 10: "10×", 30: "30×", 60: "60×" });
  $("#play").addEventListener("click", () => setPlaying(!state.playing));
  $("#scrub").addEventListener("input", (e) => { state.tick = Number(e.target.value); draw(); });
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" && e.target.type !== "range") return;
    if (e.key === " ") { e.preventDefault(); setPlaying(!state.playing); }
    if (e.key.toLowerCase() === "b") choose("view", state.view === "after" ? "before" : "after");
  });
  const legend = $("#heat-ramp");
  legend.style.background = `linear-gradient(90deg, ${[0, 0.25, 0.5, 0.75, 1].map((t) => `#${heatColor(t).getHexString()}`).join(",")})`;
}

function segmented(sel, values, key, names = LABELS) {
  const group = $(sel);
  group.innerHTML = values.map((v) =>
    `<button type="button" role="radio" data-value="${v}" aria-checked="${state[key] === v}">${names[v]}</button>`).join("");
  group.addEventListener("click", (e) => {
    const btn = e.target.closest("button");
    if (btn) choose(key, typeof state[key] === "number" ? Number(btn.dataset.value) : btn.dataset.value);
  });
}

function choose(key, value) {
  state[key] = value;
  if (key === "slotting") state.view = "after";
  document.querySelectorAll("[role=radiogroup]").forEach((g) => {
    const k = g.dataset.key;
    g.querySelectorAll("button").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.value) === String(state[k])));
  });
  if (key !== "speed") loadScenario(); // same clock, new scenario: a fair side-by-side
}

function setPlaying(on) {
  state.playing = on;
  $("#play").setAttribute("aria-pressed", String(on));
  $("#play").setAttribute("aria-label", on ? "Pause" : "Play");
}

function resize() {
  const box = $("#floor").parentElement.getBoundingClientRect();
  floor.resize(box.width, box.height);
}

let last = performance.now();
function loop(now) {
  const dt = Math.min((now - last) / 1000, 0.1);
  last = now;
  if (state.playing) {
    state.tick += dt * state.speed;
    if (state.tick >= scene.sim.ticks - 1) { state.tick = 0; lastHeatTick = -1; heatCounts = new Map(); }
    draw();
  }
  floor.render();
  requestAnimationFrame(loop);
}

main().catch((err) => {
  document.body.classList.remove("loading");
  $("#error").hidden = false;
  $("#error-text").textContent = err.message;
});
