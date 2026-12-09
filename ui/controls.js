// UI pieces shared by the replay page and the floor builder.
import { heatColor } from "./floor.js";
import { MOVE, PICK, WAIT, SETUP, clock } from "./replay.js";

export const $ = (sel) => document.querySelector(sel);

// A row of radio buttons bound to state[key]; onChange runs after the update.
export function segmented(sel, values, state, key, names, onChange) {
  const group = $(sel);
  group.dataset.key = key;
  group.innerHTML = values.map((v) =>
    `<button type="button" role="radio" data-value="${v}" aria-checked="${state[key] === v}">${names[v] ?? v}</button>`).join("");
  group.addEventListener("click", (e) => {
    const btn = e.target.closest("button");
    if (!btn) return;
    state[key] = typeof state[key] === "number" ? Number(btn.dataset.value) : btn.dataset.value;
    syncRadios(state);
    onChange?.(key);
  });
}

export function syncRadios(state) {
  document.querySelectorAll("[role=radiogroup][data-key]").forEach((g) => {
    g.querySelectorAll("button").forEach((b) =>
      b.setAttribute("aria-checked", String(b.dataset.value) === String(state[g.dataset.key])));
  });
}

// Re-print the KPI label line by line, like a thermal label printer.
export function printLabel() {
  const label = $("#label");
  label.classList.remove("print");
  void label.offsetWidth; // restart the CSS animation
  label.classList.add("print");
}

export function renderKpis(replay, t, pickS, positions) {
  const k = replay.kpis(t, pickS);
  const set = (id, v) => { const el = $(id); if (el) el.textContent = v; };
  set("#kpi-dist", k.distPerOrder === null ? "—" : k.distPerOrder.toFixed(0));
  set("#kpi-pph", k.picksPerHour === null ? "—" : k.picksPerHour.toFixed(0));
  set("#kpi-wait", k.waitPerOrder === null ? "—" : k.waitPerOrder.toFixed(1));
  set("#kpi-share", `${(100 * k.blockedShare).toFixed(1)}%`);
  set("#kpi-orders", k.orders.toFixed(0));
  const counts = [0, 0, 0, 0];
  positions.forEach((p) => counts[p[2]]++);
  set("#now-move", counts[MOVE]); set("#now-pick", counts[PICK]);
  set("#now-wait", counts[WAIT]); set("#now-setup", counts[SETUP]);
  set("#clock", clock(t));
}

export function paintHeatLegend() {
  const stops = [0, 0.25, 0.5, 0.75, 1].map((t) => `#${heatColor(t).getHexString()}`);
  $("#heat-ramp").style.background = `linear-gradient(90deg, ${stops.join(",")})`;
}

// Playback: play/pause, scrubber, speed; calls draw(tick) every frame while playing.
export function playback(state, getTicks, draw) {
  const setPlaying = (on) => {
    state.playing = on;
    $("#play").setAttribute("aria-pressed", String(on));
    $("#play").setAttribute("aria-label", on ? "Pause" : "Play");
  };
  $("#play").addEventListener("click", () => setPlaying(!state.playing));
  $("#scrub").addEventListener("input", (e) => { state.tick = Number(e.target.value); draw(); });
  document.addEventListener("keydown", (e) => {
    if (e.key === " " && !["INPUT", "TEXTAREA", "BUTTON", "SELECT"].includes(e.target.tagName)) {
      e.preventDefault();
      setPlaying(!state.playing);
    }
  });
  let last = performance.now();
  return (now) => {
    // rAF timestamps can precede the performance.now() taken at start-up.
    const dt = Math.min(Math.max((now - last) / 1000, 0), 0.1);
    last = now;
    const ticks = getTicks();
    if (state.playing && ticks) {
      state.tick += dt * state.speed;
      if (state.tick >= ticks - 1) state.tick = 0;
      draw();
    }
  };
}
