// The 3D pick floor for any grid map: racks, walls, drop points, aisle
// traffic heatmap and picker agents. Map rows are text: rows[y][x], row 0 is
// the front. Cells: "." floor, "#" rack, "X" wall, "D" drop point.
// Three.js uses X = x, Z = -y, one unit per metre.
import * as THREE from "./vendor/three.module.js";
import { OrbitControls } from "./vendor/OrbitControls.js";

const INK = new THREE.Color("#16181a");
const RACK = new THREE.Color("#d9dbd6");
const FLOOR = new THREE.Color("#eceeea");
const PICKER = ["#ef6a12", "#16181a", "#d7261e", "#8a8f94"]; // move, pick, wait, at drop
const HEAT_STOPS = ["#eceeea", "#b9cdf7", "#5b86ea", "#1f4fd1", "#0b2470"].map((c) => new THREE.Color(c));

export function heatColor(t, out = new THREE.Color()) {
  const x = Math.min(Math.max(t, 0), 1) * (HEAT_STOPS.length - 1);
  const i = Math.min(Math.floor(x), HEAT_STOPS.length - 2);
  return out.copy(HEAT_STOPS[i]).lerp(HEAT_STOPS[i + 1], x - i);
}

export function cellsOf(rows, kinds) {
  const out = [];
  rows.forEach((row, y) => [...row].forEach((c, x) => { if (kinds.includes(c)) out.push([x, y]); }));
  return out;
}

export class Floor {
  constructor(canvas) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor("#f4f5f2");
    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, -500, 500);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.maxPolarAngle = Math.PI / 2.4;
    this.controls.minZoom = 0.5;
    this.controls.maxZoom = 6;
    this.size = [1, 1];
    this.pickers = [];
  }

  // Build (or rebuild) the scene for a map. labels: optional [[x, y, text], ...].
  setMap(rows, labels = []) {
    this.rows = rows;
    this.w = rows[0].length;
    this.h = rows.length;
    this.scene = new THREE.Scene();
    this.scene.add(new THREE.HemisphereLight("#ffffff", "#c9ccc4", 2.2));
    const sun = new THREE.DirectionalLight("#ffffff", 1.6);
    sun.position.set(-30, 60, 40);
    this.scene.add(sun);
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(this.w + 4, this.h + 6), new THREE.MeshLambertMaterial({ color: FLOOR }));
    ground.rotation.x = -Math.PI / 2;
    ground.position.set((this.w - 1) / 2, -0.02, -(this.h - 1) / 2 + 1);
    this.scene.add(ground);
    this.racks = this.blocks(cellsOf(rows, "#"), 1.1, 0.9, RACK);
    this.blocks(cellsOf(rows, "X"), 2.4, 1, new THREE.Color("#6b7177"));
    this.blocks(cellsOf(rows, "D"), 0.12, 1, INK);
    this.buildHeatCells();
    labels.forEach(([x, y, text]) => this.floorLabel(text, x, y));
    this.pickers = [];
    this.frame();
  }

  blocks(cells, height, size, color) {
    if (!cells.length) return null;
    const geo = new THREE.BoxGeometry(size, height, size);
    geo.translate(0, height / 2, 0);
    const mesh = new THREE.InstancedMesh(geo, new THREE.MeshLambertMaterial(), cells.length);
    const m = new THREE.Matrix4();
    cells.forEach(([x, y], i) => {
      mesh.setMatrixAt(i, m.makeTranslation(x, 0, -y));
      mesh.setColorAt(i, color);
    });
    this.scene.add(mesh);
    return mesh;
  }

  // Shade each rack cell (row-major order) by the held-out picks it serves, 0-255.
  setFaceLoad(load) {
    const c = new THREE.Color();
    load.forEach((v, i) => this.racks.setColorAt(i, c.copy(RACK).lerp(INK, 0.9 * (v / 255))));
    this.racks.instanceColor.needsUpdate = true;
  }

  buildHeatCells() {
    const cells = cellsOf(this.rows, ".");
    this.cellIndex = new Map();
    const geo = new THREE.PlaneGeometry(0.96, 0.96);
    geo.rotateX(-Math.PI / 2);
    this.heat = new THREE.InstancedMesh(geo, new THREE.MeshBasicMaterial(), Math.max(cells.length, 1));
    const m = new THREE.Matrix4();
    cells.forEach(([x, y], i) => {
      this.cellIndex.set(`${x},${y}`, i);
      this.heat.setMatrixAt(i, m.makeTranslation(x, 0.01, -y));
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
      this.heat.setColorAt(i, heatColor(Math.sqrt((counts.get(key) || 0) / max), c));
    }
    this.heat.instanceColor.needsUpdate = true;
  }

  floorLabel(text, x, y) {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 128;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#16181a";
    ctx.font = '700 80px "Barlow Condensed", sans-serif';
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, 64, 64);
    const mat = new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(canvas), transparent: true });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1.6, 1.6), mat);
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.set(x, 0.02, -y);
    this.scene.add(mesh);
  }

  // positions: [[x, y, state], ...], already interpolated between ticks.
  setPickers(positions) {
    const body = new THREE.CapsuleGeometry(0.38, 0.8, 4, 16);
    body.translate(0, 0.8, 0);
    while (this.pickers.length < positions.length) {
      const mesh = new THREE.Mesh(body, new THREE.MeshLambertMaterial());
      this.scene.add(mesh);
      this.pickers.push(mesh);
    }
    positions.forEach(([x, y, state], k) => {
      this.pickers[k].position.set(x, 0, -y);
      this.pickers[k].material.color.set(PICKER[state]);
    });
  }

  // Isometric view fitted to the whole map.
  frame() {
    const cx = (this.w - 1) / 2, cz = -(this.h - 1) / 2;
    const r = Math.max(this.w, this.h);
    this.controls.target.set(cx, 0, cz);
    this.camera.position.set(cx - 0.45 * r, 1.1 * r, cz + 0.75 * r);
    this.camera.zoom = 1;
    this.resize(...this.size);
  }

  resize(w, h) {
    this.size = [w, h];
    this.renderer.setSize(w, h, false);
    if (!this.rows) return;
    // Fit the map's diagonal in the shorter screen side.
    const aspect = w / h;
    const half = Math.hypot(this.w, this.h) * 0.4;
    const vert = aspect >= 1 ? half : half / aspect;
    Object.assign(this.camera, { left: -vert * aspect, right: vert * aspect, top: vert, bottom: -vert });
    this.camera.updateProjectionMatrix();
  }

  render() {
    if (!this.scene) return;
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
