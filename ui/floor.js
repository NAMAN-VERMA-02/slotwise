// The 3D pick floor: racks, aisle traffic heatmap and picker agents.
// Sim coordinates are metres: aisle a runs along x = a * pitch, y = 0 is the
// front cross aisle, y = length the back one. Three.js uses X = x, Z = -y.
import * as THREE from "./vendor/three.module.js";
import { OrbitControls } from "./vendor/OrbitControls.js";

const INK = new THREE.Color("#16181a");
const RACK = new THREE.Color("#d9dbd6");
const FLOOR = new THREE.Color("#eceeea");
const PICKER = { move: "#ef6a12", pick: "#16181a", wait: "#d7261e", setup: "#8a8f94" };
// Traffic ramp: floor grey -> blue -> deep navy.
const HEAT_STOPS = ["#eceeea", "#b9cdf7", "#5b86ea", "#1f4fd1", "#0b2470"].map((c) => new THREE.Color(c));

export function heatColor(t, out = new THREE.Color()) {
  const x = Math.min(Math.max(t, 0), 1) * (HEAT_STOPS.length - 1);
  const i = Math.min(Math.floor(x), HEAT_STOPS.length - 2);
  return out.copy(HEAT_STOPS[i]).lerp(HEAT_STOPS[i + 1], x - i);
}

export class Floor {
  constructor(canvas, layout) {
    this.layout = layout;
    this.width = (layout.aisles - 1) * layout.pitch;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor("#f4f5f2");
    this.scene = new THREE.Scene();
    this.center = new THREE.Vector3(this.width / 2, 0, -layout.length / 2);
    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, -500, 500);
    this.camera.position.set(this.center.x - 40, 52, this.center.z + 46);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.target.copy(this.center);
    this.controls.enableDamping = true;
    this.controls.maxPolarAngle = Math.PI / 2.4;
    this.controls.minZoom = 0.6;
    this.controls.maxZoom = 4;
    this.scene.add(new THREE.HemisphereLight("#ffffff", "#c9ccc4", 2.2));
    const sun = new THREE.DirectionalLight("#ffffff", 1.6);
    sun.position.set(-30, 60, 40);
    this.scene.add(sun);
    this.buildFloor();
    this.buildRacks();
    this.buildHeatCells();
    this.buildLabels();
    this.pickers = [];
  }

  buildFloor() {
    const { length } = this.layout;
    const pad = 4;
    const geo = new THREE.PlaneGeometry(this.width + 2 * pad, length + 2 * pad + 6);
    const mesh = new THREE.Mesh(geo, new THREE.MeshLambertMaterial({ color: FLOOR }));
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.set(this.width / 2, -0.02, -length / 2 + 3);
    this.scene.add(mesh);
    // Depot pad in front of aisle 1.
    const depot = new THREE.Mesh(new THREE.BoxGeometry(4, 0.08, 3), new THREE.MeshLambertMaterial({ color: INK }));
    depot.position.set(-3.6, 0.04, 0);
    this.scene.add(depot);
  }

  buildRacks() {
    const { aisles, bays, pitch } = this.layout;
    const count = aisles * 2 * bays;
    const geo = new THREE.BoxGeometry(0.9, 2.2, 0.96);
    geo.translate(0, 1.1, 0);
    this.racks = new THREE.InstancedMesh(geo, new THREE.MeshLambertMaterial(), count);
    const m = new THREE.Matrix4();
    for (let face = 0; face < count; face++) {
      const aisleSide = Math.floor(face / bays);
      const bay = face % bays;
      const aisle = Math.floor(aisleSide / 2);
      const side = aisleSide % 2 ? 1 : -1;
      m.makeTranslation(aisle * pitch + side * 1.05, 0, -(bay + 1));
      this.racks.setMatrixAt(face, m);
      this.racks.setColorAt(face, RACK);
    }
    this.scene.add(this.racks);
  }

  // Shade each rack face by how many held-out picks it serves (0-255).
  setFaceLoad(load) {
    const c = new THREE.Color();
    load.forEach((v, face) => {
      const t = Math.sqrt(v / 255); // sqrt so the long tail stays visible
      this.racks.setColorAt(face, c.copy(RACK).lerp(INK, 0.85 * t));
    });
    this.racks.instanceColor.needsUpdate = true;
  }

  buildHeatCells() {
    const { aisles, pitch, length } = this.layout;
    this.cellIndex = new Map(); // "x,y" -> instance
    const cells = [];
    for (let a = 0; a < aisles; a++) for (let y = 1; y < length; y++) cells.push([a * pitch, y]);
    for (let x = 0; x <= this.width; x++) cells.push([x, 0], [x, length]);
    const geo = new THREE.PlaneGeometry(0.96, 0.96);
    geo.rotateX(-Math.PI / 2);
    this.heat = new THREE.InstancedMesh(geo, new THREE.MeshBasicMaterial(), cells.length);
    const m = new THREE.Matrix4();
    cells.forEach(([x, y], i) => {
      this.cellIndex.set(`${x},${y}`, i);
      m.makeTranslation(x, 0.01, -y);
      this.heat.setMatrixAt(i, m);
      this.heat.setColorAt(i, FLOOR);
    });
    this.scene.add(this.heat);
  }

  // counts: Map "x,y" -> picker-seconds; colour relative to the busiest cell.
  setHeat(counts) {
    let max = 1;
    for (const v of counts.values()) max = Math.max(max, v);
    const c = new THREE.Color();
    for (const [key, i] of this.cellIndex) {
      const v = counts.get(key) || 0;
      this.heat.setColorAt(i, heatColor(Math.sqrt(v / max), c));
    }
    this.heat.instanceColor.needsUpdate = true;
  }

  buildLabels() {
    // Aisle numbers stencilled on the floor in front of each aisle.
    for (let a = 0; a < this.layout.aisles; a++) {
      const tex = labelTexture(String(a + 1).padStart(2, "0"), 64);
      const mat = new THREE.MeshBasicMaterial({ map: tex, transparent: true });
      const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1.6, 1.6), mat);
      mesh.rotation.x = -Math.PI / 2;
      mesh.position.set(a * this.layout.pitch, 0.02, 1.4);
      this.scene.add(mesh);
    }
    const depot = new THREE.Mesh(new THREE.PlaneGeometry(3.6, 1.2),
      new THREE.MeshBasicMaterial({ map: labelTexture("DEPOT", 40, "#f4f5f2", 4), transparent: true }));
    depot.rotation.x = -Math.PI / 2;
    depot.position.set(-3.6, 0.1, 0);
    this.scene.add(depot);
  }

  setPickerCount(n) {
    const body = new THREE.CapsuleGeometry(0.34, 0.9, 4, 12);
    body.translate(0, 0.8, 0);
    while (this.pickers.length < n) {
      const mesh = new THREE.Mesh(body, new THREE.MeshLambertMaterial({ color: PICKER.move }));
      this.scene.add(mesh);
      this.pickers.push(mesh);
    }
  }

  // positions: [[x, y, state], ...] already interpolated.
  setPickers(positions) {
    const names = ["move", "pick", "wait", "setup"];
    positions.forEach(([x, y, state], k) => {
      const mesh = this.pickers[k];
      mesh.position.set(x, 0, -y);
      mesh.material.color.set(PICKER[names[state]]);
    });
  }

  resize(w, h) {
    this.renderer.setSize(w, h, false);
    const span = Math.max(this.width, this.layout.length) * 0.62;
    const aspect = w / h;
    Object.assign(this.camera, { left: -span * aspect, right: span * aspect, top: span, bottom: -span });
    this.camera.updateProjectionMatrix();
  }

  render() {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}

function labelTexture(text, size, color = "#16181a", scale = 1) {
  const canvas = document.createElement("canvas");
  canvas.width = 128 * scale;
  canvas.height = 128 * (scale > 1 ? 1.33 : 1);
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = color;
  ctx.font = `700 ${size * (scale > 1 ? 2 : 1.4)}px "Barlow Condensed", sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, canvas.width / 2, canvas.height / 2);
  const tex = new THREE.CanvasTexture(canvas);
  tex.anisotropy = 4;
  return tex;
}
