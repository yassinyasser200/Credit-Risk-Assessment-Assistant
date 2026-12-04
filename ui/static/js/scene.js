// Background 3D scene: a particle nebula around an "agent core" with three tool satellites
// (ML, ChromaDB, Neo4j). The UI drives it: thinking state, tool pulses replayed from the
// agent's iteration summary, and camera transitions between views.
import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

const gsap = window.gsap;

export const TOOL_COLORS = { ml: 0x8b5cf6, rag: 0x0ea5c6, neo4j: 0x10b981 };

// Camera stations per view: [camera position, look-at target]
const STATIONS = {
  landing:   { pos: [0, 0.6, 9.5],  look: [0, 0, 0] },
  assistant: { pos: [-5.5, 1.4, 8], look: [-2.2, 0, 0] },
  scenario:  { pos: [6, 3.2, 7.5],  look: [1.5, 0, 0] },
  graph:     { pos: [0, 9, 6],      look: [0, 0, 0] },
  insights:  { pos: [7.5, -1.5, 6], look: [2, 0.5, 0] },
  system:    { pos: [-3, -4.5, 7],  look: [0, 0, 0] },
};

function softDotTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const g = c.getContext('2d');
  const grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grad.addColorStop(0, 'rgba(255,255,255,1)');
  grad.addColorStop(0.25, 'rgba(255,255,255,0.65)');
  grad.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = grad;
  g.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export class AgentScene {
  constructor(canvas, { reducedMotion = false } = {}) {
    this.canvas = canvas;
    this.reducedMotion = reducedMotion;
    this.thinking = 0;          // 0..1 eased intensity
    this.thinkingTarget = 0;
    this.pointer = new THREE.Vector2();
    this.lookTarget = new THREE.Vector3(0, 0, 0);
    this.clock = new THREE.Clock();
    this.beams = [];
    this.ok = this._init();
  }

  _init() {
    try {
      this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true, powerPreference: 'high-performance' });
    } catch (e) {
      console.warn('WebGL unavailable, 3D background disabled', e);
      return false;
    }
    const r = this.renderer;
    r.setPixelRatio(Math.min(window.devicePixelRatio, 1.75));
    r.setSize(window.innerWidth, window.innerHeight);
    r.toneMapping = THREE.ACESFilmicToneMapping;
    r.toneMappingExposure = 1.0;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x050814);
    this.scene.fog = new THREE.FogExp2(0x050814, 0.028);

    this.camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.1, 400);
    const s = STATIONS.landing;
    this.camera.position.set(...s.pos);
    this.lookTarget.set(...s.look);

    this.scene.add(new THREE.AmbientLight(0x8090ff, 0.35));
    const key = new THREE.PointLight(0x9f8cff, 30, 40);
    key.position.set(4, 5, 6);
    this.scene.add(key);
    const rim = new THREE.PointLight(0x22d3ee, 20, 40);
    rim.position.set(-6, -3, -4);
    this.scene.add(rim);

    this._buildNebula();
    this._buildCore();
    this._buildSatellites();
    this._buildGrid();

    this.composer = new EffectComposer(r);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloom = new UnrealBloomPass(new THREE.Vector2(window.innerWidth, window.innerHeight), 0.85, 0.6, 0.15);
    this.composer.addPass(this.bloom);
    this.composer.addPass(new OutputPass());

    window.addEventListener('resize', () => this._resize());
    window.addEventListener('pointermove', (e) => {
      this.pointer.set((e.clientX / window.innerWidth) * 2 - 1, (e.clientY / window.innerHeight) * 2 - 1);
    });
    document.addEventListener('visibilitychange', () => { this.hidden = document.hidden; });
    this._loop = this._loop.bind(this);
    requestAnimationFrame(this._loop);
    return true;
  }

  _buildNebula() {
    const count = this.reducedMotion ? 1500 : 3200;
    const pos = new Float32Array(count * 3);
    const col = new Float32Array(count * 3);
    const palette = [new THREE.Color(0x8b5cf6), new THREE.Color(0x0ea5c6), new THREE.Color(0x10b981), new THREE.Color(0x94a3ff)];
    for (let i = 0; i < count; i++) {
      // a flattened spiral disc plus a sparse halo
      const halo = Math.random() < 0.3;
      const radius = halo ? 18 + Math.random() * 50 : 5 + Math.pow(Math.random(), 0.7) * 30;
      const arm = (i % 3) * (Math.PI * 2 / 3);
      const angle = arm + radius * 0.18 + (Math.random() - 0.5) * 0.9;
      const y = (Math.random() - 0.5) * (halo ? 40 : 3.5 + radius * 0.08);
      pos[i * 3] = Math.cos(angle) * radius;
      pos[i * 3 + 1] = y;
      pos[i * 3 + 2] = Math.sin(angle) * radius;
      const c = palette[i % palette.length].clone().lerp(new THREE.Color(0xffffff), Math.random() * 0.35);
      col.set([c.r, c.g, c.b], i * 3);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
    const mat = new THREE.PointsMaterial({
      size: 0.16, map: softDotTexture(), vertexColors: true, transparent: true, opacity: 0.85,
      depthWrite: false, blending: THREE.AdditiveBlending, sizeAttenuation: true,
    });
    this.nebula = new THREE.Points(geo, mat);
    this.nebula.rotation.x = 0.35;
    this.scene.add(this.nebula);
  }

  _buildCore() {
    this.core = new THREE.Group();
    const shell = new THREE.Mesh(
      new THREE.IcosahedronGeometry(1.45, 1),
      new THREE.MeshBasicMaterial({ color: 0xa5b4fc, wireframe: true, transparent: true, opacity: 0.55 }));
    const inner = new THREE.Mesh(
      new THREE.IcosahedronGeometry(1.0, 3),
      new THREE.MeshStandardMaterial({ color: 0x1e1b4b, emissive: 0x6d5dfc, emissiveIntensity: 1.1,
        metalness: 0.3, roughness: 0.25, flatShading: true }));
    const glow = new THREE.Mesh(
      new THREE.SphereGeometry(0.55, 32, 32),
      new THREE.MeshBasicMaterial({ color: 0xe0e7ff }));
    this.core.add(shell, inner, glow);
    this.coreShell = shell;
    this.coreInner = inner;
    this.coreGlow = glow;

    this.rings = [];
    const ringColors = [0x8b5cf6, 0x0ea5c6, 0x10b981];
    ringColors.forEach((c, i) => {
      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(2.1 + i * 0.35, 0.012, 8, 160),
        new THREE.MeshBasicMaterial({ color: c, transparent: true, opacity: 0.55 }));
      ring.rotation.set(Math.PI / 2 + i * 0.5, i * 0.7, 0);
      this.core.add(ring);
      this.rings.push(ring);
    });
    this.scene.add(this.core);
  }

  _buildSatellites() {
    this.satellites = {};
    const defs = [
      ['ml', 0, new THREE.OctahedronGeometry(0.34, 0)],
      ['rag', (Math.PI * 2) / 3, new THREE.BoxGeometry(0.42, 0.42, 0.42)],
      ['neo4j', (Math.PI * 4) / 3, new THREE.DodecahedronGeometry(0.3, 0)],
    ];
    for (const [key, phase, geo] of defs) {
      const color = TOOL_COLORS[key];
      const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
        color, emissive: color, emissiveIntensity: 0.9, metalness: 0.4, roughness: 0.3 }));
      const halo = new THREE.Mesh(new THREE.SphereGeometry(0.6, 24, 24),
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.08, depthWrite: false }));
      mesh.add(halo);
      const orbit = new THREE.Mesh(new THREE.TorusGeometry(4.2, 0.006, 6, 200),
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.16 }));
      orbit.rotation.x = Math.PI / 2;
      this.scene.add(orbit, mesh);
      this.satellites[key] = { mesh, halo, phase, pulse: 0, color };
    }
  }

  _buildGrid() {
    const grid = new THREE.PolarGridHelper(26, 24, 14, 96, 0x1e2a5a, 0x111a3a);
    grid.position.y = -4.2;
    grid.material.transparent = true;
    grid.material.opacity = 0.45;
    this.scene.add(grid);
    this.grid = grid;
  }

  _resize() {
    if (!this.renderer) return;
    const w = window.innerWidth, h = window.innerHeight;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
    this.composer.setSize(w, h);
  }

  // ---------------------------------------------------------------- public API
  goTo(view, duration = 1.6) {
    if (!this.ok) return;
    const st = STATIONS[view] || STATIONS.assistant;
    const d = this.reducedMotion ? 0 : duration;
    gsap.to(this.camera.position, { x: st.pos[0], y: st.pos[1], z: st.pos[2], duration: d, ease: 'power3.inOut' });
    gsap.to(this.lookTarget, { x: st.look[0], y: st.look[1], z: st.look[2], duration: d, ease: 'power3.inOut' });
  }

  warpIn() {
    if (!this.ok) return Promise.resolve();
    return new Promise((resolve) => {
      if (this.reducedMotion) { this.goTo('assistant', 0); resolve(); return; }
      const tl = gsap.timeline({ onComplete: resolve });
      tl.to(this.camera.position, { z: 3.2, y: 0.2, duration: 0.9, ease: 'power2.in' })
        .to(this.bloom, { strength: 2.2, duration: 0.6, ease: 'power2.in' }, 0.2)
        .add(() => this.goTo('assistant', 1.4))
        .to(this.bloom, { strength: 0.85, duration: 1.2, ease: 'power2.out' });
    });
  }

  setThinking(on) { this.thinkingTarget = on ? 1 : 0; }

  pulseTool(key, status = 'ok') {
    const sat = this.satellites?.[key];
    if (!sat) return;
    sat.pulse = 1;
    this._beam(sat, status);
  }

  flashCore(color = 0xffffff) {
    if (!this.ok) return;
    const m = this.coreGlow.material;
    const target = new THREE.Color(color);
    gsap.fromTo(m.color, { r: target.r, g: target.g, b: target.b },
      { r: 0.88, g: 0.9, b: 1, duration: 1.2, ease: 'power2.out' });
    gsap.fromTo(this.core.scale, { x: 1.25, y: 1.25, z: 1.25 }, { x: 1, y: 1, z: 1, duration: 0.9, ease: 'elastic.out(1, 0.5)' });
  }

  // Replay the agent's iteration summary as satellite pulses, one cycle at a time.
  replay(summary = []) {
    if (!this.ok) return;
    let delay = 0;
    for (const row of summary) {
      setTimeout(() => {
        if (row.action === 'tool_call' && row.tool_key) this.pulseTool(row.tool_key, row.status);
        else this.flashCore(row.action === 'ask_user' ? 0xfbbf24 : 0xa5b4fc);
      }, delay);
      delay += this.reducedMotion ? 0 : 520;
    }
  }

  _beam(sat, status) {
    const start = sat.mesh.position.clone();
    const end = new THREE.Vector3(0, 0, 0);
    const mid = start.clone().lerp(end, 0.5).add(new THREE.Vector3(0, 1.4, 0));
    const curve = new THREE.QuadraticBezierCurve3(start, mid, end);
    const color = status === 'error' ? 0xf87171 : sat.color;
    const geo = new THREE.TubeGeometry(curve, 40, 0.025, 6, false);
    const mat = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.95 });
    const tube = new THREE.Mesh(geo, mat);
    const spark = new THREE.Mesh(new THREE.SphereGeometry(0.09, 12, 12), new THREE.MeshBasicMaterial({ color: 0xffffff }));
    this.scene.add(tube, spark);
    const beam = { tube, spark, curve, t: 0 };
    this.beams.push(beam);
    gsap.to(beam, { t: 1, duration: 0.9, ease: 'power2.inOut', onComplete: () => this.flashCore(color) });
    gsap.to(mat, { opacity: 0, duration: 0.6, delay: 0.9, onComplete: () => {
      this.scene.remove(tube, spark);
      geo.dispose(); mat.dispose();
      this.beams = this.beams.filter((b) => b !== beam);
    } });
  }

  _loop() {
    requestAnimationFrame(this._loop);
    if (this.hidden) return;
    const dt = Math.min(this.clock.getDelta(), 0.05);
    const t = this.clock.elapsedTime;
    const motion = this.reducedMotion ? 0.15 : 1;

    this.thinking += (this.thinkingTarget - this.thinking) * Math.min(1, dt * 3);
    const th = this.thinking;

    this.nebula.rotation.y += dt * 0.012 * motion * (1 + th * 3);
    this.core.rotation.y += dt * (0.25 + th * 1.6) * motion;
    this.core.rotation.x = Math.sin(t * 0.3) * 0.15;
    this.coreShell.rotation.z -= dt * (0.15 + th * 1.2) * motion;
    this.coreInner.material.emissiveIntensity = 1.0 + th * (0.8 + Math.sin(t * 8) * 0.5);
    this.rings.forEach((ring, i) => {
      ring.rotation.z += dt * (0.2 + i * 0.12) * (1 + th * 4) * motion;
      const s = 1 + th * 0.12 * Math.sin(t * 4 + i);
      ring.scale.setScalar(s);
    });
    const breathe = 1 + Math.sin(t * 1.6) * 0.03 + th * 0.06 * Math.sin(t * 9);
    this.coreGlow.scale.setScalar(breathe);

    for (const sat of Object.values(this.satellites)) {
      const a = sat.phase + t * 0.22 * motion * (1 + th * 1.5);
      sat.mesh.position.set(Math.cos(a) * 4.2, Math.sin(a * 2 + sat.phase) * 0.6, Math.sin(a) * 4.2);
      sat.mesh.rotation.x += dt * 0.8;
      sat.mesh.rotation.y += dt * 1.1;
      sat.pulse = Math.max(0, sat.pulse - dt * 0.9);
      sat.mesh.scale.setScalar(1 + sat.pulse * 0.9);
      sat.halo.material.opacity = 0.08 + sat.pulse * 0.4;
    }
    for (const b of this.beams) b.spark.position.copy(b.curve.getPoint(b.t));

    // gentle parallax around the current station
    const px = this.pointer.x * 0.35 * motion, py = -this.pointer.y * 0.25 * motion;
    this.camera.position.x += (px - (this._px || 0));
    this.camera.position.y += (py - (this._py || 0));
    this._px = px; this._py = py;
    this.camera.lookAt(this.lookTarget);

    this.composer.render();
  }
}
