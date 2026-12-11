// Floor builder: draw a warehouse on a 1 m grid, then let the Python server
// slot real SKUs onto it and run the picker agents with collision re-routing
// off and on. Map rows: rows[y][x], row 0 is the front of the building.
import { Floor } from "./floor.js";
import { Replay, decodeTrace } from "./replay.js";
import { $, segmented, syncRadios, printLabel, renderKpis, paintHeatLegend, playback } from "./controls.js";

const LABELS = {
  random: "Random", category: "Category", abc: "ABC", cooccurrence: "Co-occurrence",
  nearest: "Greedy route", tsp: "TSP route",
  "#": "Rack", ".": "Floor", X: "Wall", D: "Drop point",
  plan: "Plan", "3d": "3D replay", off: "Off", on: "On",
  1: "1×", 10: "10×", 30: "30×", 60: "60×",
};
const COLORS = { ".": "#e9ebe6", "#": "#c9ccc4", X: "#6b7177", D: "#16181a", narrow: "#f7e3d3", grid: "#d4d7d0" };

const state = {
  rows: [], tool: "#", strategy: "cooccurrence", policy: "tsp", view: "plan",
  reroute: "on", tick: 0, playing: true, speed: 30, result: null, dirty: false,
};
let floor, replay;

async function main() {
  floor = new Floor($("#floor"));
  segmented("#tool", ["#", ".", "X", "D"], state, "tool", LABELS);
  segmented("#strategy", ["random", "category", "abc", "cooccurrence"], state, "strategy", LABELS);
  segmented("#policy", ["nearest", "tsp"], state, "policy", LABELS);
  segmented("#view", ["plan", "3d"], state, "view", LABELS, showView);
  segmented("#reroute", ["off", "on"], state, "reroute", LABELS, loadRun);
  segmented("#speed", [1, 10, 30, 60], state, "speed", LABELS);
  paintHeatLegend();
  const tick = playback(state, () => replay?.ticks ?? 0, draw);
  $("#preset").addEventListener("submit", (e) => { e.preventDefault(); generate(); });
  $("#simulate").addEventListener("click", simulate);
  $("#apply-text").addEventListener("click", applyText);
  bindPainting();
  window.addEventListener("resize", resize);
  await generate();
  document.body.classList.remove("loading");
  const loop = (now) => {
    tick(now);
    if (state.view === "3d") floor.render();
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}

// --- talking to the server -------------------------------------------------------

async function api(path, body) {
  let res;
  try {
    res = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  } catch {
    throw new Error("Could not reach the slotwise server.");
  }
  const json = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(json.error || ([404, 405].includes(res.status) ? "This needs the slotwise server, which the online demo does not run. Clone the repo and run it locally." : `The server answered ${res.status}.`));
  return json;
}

async function generate() {
  const params = new URLSearchParams(new FormData($("#preset")));
  const { rows } = await api(`/api/preset?${params}`);
  setRows(rows);
}

async function simulate() {
  const button = $("#simulate");
  button.disabled = true;
  status(`Slotting ${state.strategy === "random" ? "SKUs at random" : "49,688 SKUs"} and running the pickers twice…`);
  try {
    const result = await api("/api/simulate", {
      rows: state.rows.map((r) => r.join("")), strategy: state.strategy, policy: state.policy,
      pickers: Number($("#pickers").value), orders: Number($("#orders").value),
    });
    state.result = result;
    state.dirty = false;
    floor.setMap(result.rows);
    floor.setFaceLoad(result.faceLoad);
    $("#results").hidden = false;
    renderCompare(result);
    status(`Ran ${result.orders} held-out orders with ${result.pickers} pickers. Each rack cell holds ${result.capacity} SKUs.`);
    state.view = "3d";
    syncRadios(state);
    showView();
    loadRun();
  } catch (err) {
    status(err.message, true);
  } finally {
    button.disabled = false;
  }
}

function status(text, isError = false) {
  const el = $("#status");
  el.textContent = text;
  el.classList.toggle("is-error", isError);
}

// --- replay ------------------------------------------------------------------------

function loadRun() {
  if (!state.result) return;
  const run = state.result.runs[state.reroute];
  replay = new Replay(decodeTrace(run.trace), state.result.pickers);
  state.tick = Math.min(state.tick, replay.ticks - 1);
  $("#scrub").max = replay.ticks - 1;
  $("#scenario-name").textContent = `${LABELS[state.strategy]} · ${LABELS[state.policy]} · re-routing ${state.reroute}`;
  printLabel();
  draw();
}

function draw() {
  if (!replay) return;
  const t = Math.floor(state.tick);
  const pos = replay.positions(state.tick);
  floor.setPickers(pos);
  floor.setHeat(replay.heatAt(t));
  renderKpis(replay, t, state.result.pickS, pos);
  $("#scrub").value = t;
}

function renderCompare(result) {
  const off = result.runs.off.kpi, on = result.runs.on.kpi;
  const rows = [
    ["Walk per order", "distance_per_order_m", "m", 1, false],
    ["Wait per order", "wait_per_order_s", "s", 1, false],
    ["Picks / picker-hour", "picks_per_picker_hour", "", 1, true],
    ["Energy per order", "energy_per_order_wh", "Wh", 2, false],
    ["Time to finish", "makespan_min", "min", 1, false],
    ["Detours taken", "reroutes", "", 0, null],
  ];
  $("#compare tbody").innerHTML = rows.map(([name, key, unit, dp, higherIsBetter]) => {
    const a = off[key], b = on[key];
    const pct = a ? (100 * (b - a)) / a : 0;
    const better = higherIsBetter === null || Math.abs(pct) < 0.05 ? "" : (pct > 0) === higherIsBetter ? "better" : "worse";
    const change = higherIsBetter === null || !a ? "" : `${pct > 0 ? "+" : ""}${pct.toFixed(1)}%`;
    return `<tr><th scope="row">${name}</th><td>${a.toFixed(dp)} ${unit}</td><td>${b.toFixed(dp)} ${unit}</td>
      <td class="${better}">${change}</td></tr>`;
  }).join("");
}

// --- the plan editor --------------------------------------------------------------

function setRows(rows) {
  state.rows = rows.map((r) => [...r]);
  markDirty();
  drawPlan();
  $("#map-text").value = [...rows].reverse().join("\n");
}

function markDirty() {
  if (state.result) {
    state.dirty = true;
    status("The map changed since the last run. Run again to see the new floor.");
  }
}

function applyText() {
  const lines = $("#map-text").value.split("\n").map((l) => l.trimEnd()).filter(Boolean).reverse();
  const width = Math.max(...lines.map((l) => l.length));
  const bad = lines.join("").replace(/[.#XD]/g, "");
  if (!lines.length || bad) {
    status(bad ? `Unknown cell kinds: ${[...new Set(bad)].join(" ")}. Use . # X D.` : "The map is empty.", true);
    return;
  }
  setRows(lines.map((l) => l.padEnd(width, ".")));
  status("Applied the text map.");
}

function isNarrow(x, y) {
  const walk = (cx, cy) => ".D".includes(state.rows[cy]?.[cx] ?? "X");
  if (state.rows[y][x] !== ".") return false;
  return (!walk(x - 1, y) && !walk(x + 1, y)) || (!walk(x, y - 1) && !walk(x, y + 1));
}

let geom = { cell: 10, ox: 0, oy: 0 };

function drawPlan() {
  const canvas = $("#plan");
  const box = canvas.parentElement.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio, 2);
  canvas.width = box.width * dpr;
  canvas.height = box.height * dpr;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#f4f5f2";
  ctx.fillRect(0, 0, box.width, box.height);
  const h = state.rows.length, w = state.rows[0]?.length ?? 0;
  if (!w) return;
  const top = 72, bottom = 96; // room for the title and the legend
  const cell = Math.max(2, Math.floor(Math.min((box.width - 40) / w, (box.height - top - bottom) / h)));
  geom = { cell, ox: Math.floor((box.width - cell * w) / 2), oy: top + Math.floor((box.height - top - bottom - cell * h) / 2) };
  let narrow = 0, racks = 0, drops = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const kind = state.rows[y][x];
      const n = isNarrow(x, y);
      narrow += n; racks += kind === "#"; drops += kind === "D";
      ctx.fillStyle = n ? COLORS.narrow : COLORS[kind];
      const [px, py] = toPixel(x, y);
      ctx.fillRect(px, py, cell, cell);
      if (cell >= 6) {
        ctx.strokeStyle = kind === "#" ? "#16181a" : COLORS.grid;
        ctx.lineWidth = kind === "#" ? 1 : 0.5;
        ctx.strokeRect(px + 0.5, py + 0.5, cell - 1, cell - 1);
      }
    }
  }
  $("#plan-stats").textContent = `${w} × ${h} m · ${racks} rack cells · ${drops} drop point${drops === 1 ? "" : "s"} · ${narrow} narrow cells`;
}

// Row 0 (the front) is drawn at the bottom, like a floor plan seen from the dock.
function toPixel(x, y) {
  return [geom.ox + x * geom.cell, geom.oy + (state.rows.length - 1 - y) * geom.cell];
}

function toCell(px, py) {
  const x = Math.floor((px - geom.ox) / geom.cell);
  const y = state.rows.length - 1 - Math.floor((py - geom.oy) / geom.cell);
  return x >= 0 && y >= 0 && y < state.rows.length && x < state.rows[0].length ? [x, y] : null;
}

function bindPainting() {
  const canvas = $("#plan");
  let painting = false;
  const paint = (e) => {
    const r = canvas.getBoundingClientRect();
    const c = toCell(e.clientX - r.left, e.clientY - r.top);
    if (!c || state.rows[c[1]][c[0]] === state.tool) return;
    state.rows[c[1]][c[0]] = state.tool;
    markDirty();
    drawPlan();
    $("#map-text").value = state.rows.map((row) => row.join("")).reverse().join("\n");
  };
  canvas.addEventListener("pointerdown", (e) => { painting = true; canvas.setPointerCapture(e.pointerId); paint(e); });
  canvas.addEventListener("pointermove", (e) => { if (painting) paint(e); });
  canvas.addEventListener("pointerup", () => { painting = false; });
}

function showView() {
  const plan = state.view === "plan";
  if (!plan && !state.result) {
    state.view = "plan";
    syncRadios(state);
    status("Run a simulation first to see the 3D replay.");
    return;
  }
  $("#plan").hidden = !plan;
  $("#floor").hidden = plan;
  $("#plan-legend").hidden = !plan;
  $("#run-legend").hidden = plan;
  resize();
}

function resize() {
  const box = $("#floor").parentElement.getBoundingClientRect();
  floor.resize(box.width, box.height);
  if (state.view === "plan") drawPlan();
}

main().catch((err) => {
  document.body.classList.remove("loading");
  $("#error").hidden = false;
  $("#error-text").textContent = err.message;
});
