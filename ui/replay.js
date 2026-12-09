// Playback of a simulation trace: per tick and picker, [x, y, state] as int16.
// Everything shown live (positions, heat, KPIs) is derived from the trace.
export const MOVE = 0, PICK = 1, WAIT = 2, SETUP = 3;

export function decodeTrace(b64) {
  const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
  return new Int16Array(bytes.buffer);
}

export class Replay {
  constructor(trace, pickers) {
    this.trace = trace;
    this.n = pickers;
    this.ticks = trace.length / (3 * pickers);
    this.totals = this.runningTotals();
    this.heat = new Map();
    this.heatTick = -1;
  }

  at(t, k) {
    return (t * this.n + k) * 3;
  }

  // Running totals per tick: metres walked, picking / waiting seconds, orders done.
  runningTotals() {
    const tr = this.trace, n = this.n;
    const out = { dist: new Float64Array(this.ticks), pick: new Float64Array(this.ticks),
      wait: new Float64Array(this.ticks), orders: new Float64Array(this.ticks) };
    let dist = 0, pick = 0, wait = 0, orders = 0;
    for (let t = 0; t < this.ticks; t++) {
      for (let k = 0; k < n; k++) {
        const i = this.at(t, k), s = tr[i + 2];
        if (t > 0) {
          const j = this.at(t - 1, k);
          dist += Math.abs(tr[i] - tr[j]) + Math.abs(tr[i + 1] - tr[j + 1]);
          if (s === SETUP && tr[j + 2] !== SETUP) orders++; // a new order starts: the last one is done
        }
        if (s === PICK) pick++;
        if (s === WAIT) wait++;
      }
      out.dist[t] = dist; out.pick[t] = pick; out.wait[t] = wait; out.orders[t] = orders;
    }
    return out;
  }

  // Picker positions at fractional tick time, interpolated between cells.
  positions(time) {
    const t = Math.min(Math.floor(time), this.ticks - 1);
    const t2 = Math.min(t + 1, this.ticks - 1);
    const f = time - t, tr = this.trace;
    const out = [];
    for (let k = 0; k < this.n; k++) {
      const a = this.at(t, k), b = this.at(t2, k);
      out.push([tr[a] + (tr[b] - tr[a]) * f, tr[a + 1] + (tr[b + 1] - tr[a + 1]) * f, tr[a + 2]]);
    }
    return out;
  }

  // Picker-seconds per cell up to tick t; incremental when moving forward.
  heatAt(t) {
    if (t < this.heatTick) { this.heat = new Map(); this.heatTick = -1; }
    for (let u = this.heatTick + 1; u <= t; u++) {
      for (let k = 0; k < this.n; k++) {
        const i = this.at(u, k);
        const key = `${this.trace[i]},${this.trace[i + 1]}`;
        this.heat.set(key, (this.heat.get(key) || 0) + 1);
      }
    }
    this.heatTick = t;
    return this.heat;
  }

  kpis(t, pickS) {
    t = Math.min(Math.max(t, 0), this.ticks - 1);
    const s = this.totals, orders = s.orders[t];
    const hours = Math.max(t, 1) * this.n / 3600;
    return {
      orders,
      distPerOrder: orders ? s.dist[t] / orders : null,
      picksPerHour: t > 60 ? s.pick[t] / pickS / hours : null,
      waitPerOrder: orders ? s.wait[t] / orders : null,
      blockedShare: s.wait[t] / (Math.max(t, 1) * this.n),
    };
  }
}

export function clock(t) {
  const m = Math.floor(t / 60), s = Math.floor(t % 60);
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}
