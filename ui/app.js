// Benchmark replay: the 20-aisle floor, four slotting strategies x three
// routing policies, replayed from traces exported by scripts/export_ui.py.
import { Floor } from "./floor.js";
import { Replay, decodeTrace } from "./replay.js";
import { $, segmented, syncRadios, printLabel, renderKpis, paintHeatLegend, playback } from "./controls.js";

const LABELS = {
  random: "Random", category: "Category", abc: "ABC velocity", cooccurrence: "Co-occurrence",
  s_shape: "S-shape", largest_gap: "Largest gap", tsp: "TSP",
  before: "Before · random", after: "After", 1: "1×", 10: "10×", 30: "30×", 60: "60×",
};

const state = { slotting: "cooccurrence", policy: "largest_gap", view: "after", tick: 0, playing: true, speed: 30 };
let scene, floor, replay;

async function main() {
  const res = await fetch("data/scene.json");
  if (!res.ok) throw new Error(`data/scene.json: HTTP ${res.status}. Run scripts/export_ui.py first.`);
  scene = await res.json();
  floor = new Floor($("#floor"));
  const { pitch, aisles } = scene.layout;
  const labels = Array.from({ length: aisles }, (_, a) => [a * pitch + 1, -1.6, String(a + 1).padStart(2, "0")]);
  floor.setMap(scene.grid, labels);
  const reload = (key) => { if (key !== "speed") loadScenario(); }; // same clock, new scenario
  segmented("#slotting", scene.strategies.filter((s) => s !== "random"), state, "slotting", LABELS,
    (key) => { state.view = "after"; syncRadios(state); reload(key); });
  segmented("#policy", scene.policies, state, "policy", LABELS, reload);
  segmented("#view", ["before", "after"], state, "view", LABELS, reload);
  segmented("#speed", [1, 10, 30, 60], state, "speed", LABELS, reload);
  document.addEventListener("keydown", (e) => {
    if (e.key.toLowerCase() === "b" && e.target.tagName !== "INPUT") {
      state.view = state.view === "after" ? "before" : "after";
      syncRadios(state);
      loadScenario();
    }
  });
  paintHeatLegend();
  $("#scrub").max = scene.sim.ticks - 1;
  const tick = playback(state, () => scene.sim.ticks, draw);
  window.addEventListener("resize", resize);
  resize();
  loadScenario();
  document.body.classList.remove("loading");
  const loop = (now) => { tick(now); floor.render(); requestAnimationFrame(loop); };
  requestAnimationFrame(loop);
}

function scenarioKey() {
  return `${state.view === "before" ? "random" : state.slotting}/${state.policy}`;
}

function loadScenario() {
  const key = scenarioKey();
  replay = new Replay(decodeTrace(scene.scenarios[key].trace), scene.sim.pickers);
  const slotting = key.split("/")[0];
  floor.setFaceLoad(scene.scenarios[slotting].faceLoad);
  $("#scenario-name").textContent = `${LABELS[slotting]} · ${LABELS[state.policy]}`;
  renderManifest(slotting);
  printLabel();
  draw();
}

function draw() {
  const t = Math.floor(state.tick);
  const pos = replay.positions(state.tick);
  floor.setPickers(pos);
  floor.setHeat(replay.heatAt(t));
  renderKpis(replay, t, scene.sim.pickS, pos);
  $("#scrub").value = t;
}

function renderManifest(current) {
  const runs = scene.benchmark.agent.filter((r) => r.policy === state.policy && r.pickers === scene.sim.pickers);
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
  $("#manifest-note").textContent = `Walk: mean of ${m.heldout.toLocaleString()} held-out orders, one picker. `
    + `Picks/h and wait: ${m.workload} orders, ${scene.sim.pickers} pickers. From results/benchmark.json.`;
}

function resize() {
  const box = $("#floor").parentElement.getBoundingClientRect();
  floor.resize(box.width, box.height);
}

main().catch((err) => {
  document.body.classList.remove("loading");
  $("#error").hidden = false;
  $("#error-text").textContent = err.message;
});
