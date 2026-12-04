// Interactive 3D view of lending-policy graph facts.
// Input is ONLY what query_lending_graph returned through the agent (entities + relationships);
// nothing is added. A small force simulation lays the nodes out in 3D.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';

// Categorical slots (validated reference palette, dark steps) + a distinct shape per label,
// so identity never relies on colour alone.
export const LABEL_STYLE = {
  LoanProduct:          { color: 0x338ced, css: '#338ced', shape: 'sphere',  name: 'Loan product' },
  EligibilityCondition: { color: 0xe76624, css: '#e76624', shape: 'box',     name: 'Eligibility condition' },
  RequiredDocument:     { color: 0x00a888, css: '#00a888', shape: 'octa',    name: 'Required document' },
  Policy:               { color: 0xd28e05, css: '#d28e05', shape: 'dodeca',  name: 'Policy' },
  FinancialConcept:     { color: 0xe24d8b, css: '#e24d8b', shape: 'torus',   name: 'Financial concept' },
};
const FALLBACK = { color: 0x9c9c9c, css: '#9c9c9c', shape: 'sphere', name: 'Other' };

function geometryFor(shape) {
  switch (shape) {
    case 'box': return new THREE.BoxGeometry(0.62, 0.62, 0.62);
    case 'octa': return new THREE.OctahedronGeometry(0.46);
    case 'dodeca': return new THREE.DodecahedronGeometry(0.44);
    case 'torus': return new THREE.TorusKnotGeometry(0.26, 0.09, 64, 8);
    default: return new THREE.SphereGeometry(0.42, 32, 32);
  }
}

export class GraphView {
  constructor(container, { onSelect, reducedMotion = false } = {}) {
    this.container = container;
    this.onSelect = onSelect || (() => {});
    this.reducedMotion = reducedMotion;
    this.nodes = new Map();   // id -> {data, mesh, label, pos, vel}
    this.edges = [];          // {source, target, type, line}
    this.raycaster = new THREE.Raycaster();
    this.mouse = new THREE.Vector2(-10, -10);
    this.hovered = null;
    this.selected = null;
    this.running = false;
    this.ok = this._init();
  }

  _init() {
    try {
      this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch (e) {
      return false;
    }
    const { clientWidth: w, clientHeight: h } = this.container;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(w || 600, h || 400);
    this.renderer.setClearColor(0x000000, 0);
    this.container.appendChild(this.renderer.domElement);

    this.labels = new CSS2DRenderer();
    this.labels.setSize(w || 600, h || 400);
    this.labels.domElement.className = 'graph-labels';
    this.container.appendChild(this.labels.domElement);

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(50, (w || 600) / (h || 400), 0.1, 200);
    this.camera.position.set(0, 4, 16);
    this.controls = new OrbitControls(this.camera, this.labels.domElement);
    this.controls.enableDamping = true;
    this.controls.autoRotate = !this.reducedMotion;
    this.controls.autoRotateSpeed = 0.6;
    this.controls.minDistance = 4;
    this.controls.maxDistance = 60;

    this.scene.add(new THREE.AmbientLight(0xffffff, 0.55));
    const d = new THREE.DirectionalLight(0xffffff, 1.6);
    d.position.set(5, 8, 6);
    this.scene.add(d);
    const p = new THREE.PointLight(0x8b5cf6, 25, 40);
    p.position.set(-6, -4, 4);
    this.scene.add(p);

    const el = this.labels.domElement;
    el.addEventListener('pointermove', (e) => {
      const r = el.getBoundingClientRect();
      this.mouse.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    });
    el.addEventListener('pointerleave', () => this.mouse.set(-10, -10));
    el.addEventListener('click', (e) => {
      // raycast at the click point itself (hover is only refreshed once per frame)
      const r = el.getBoundingClientRect();
      const p = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      this.raycaster.setFromCamera(p, this.camera);
      const hit = this.raycaster.intersectObjects([...this.nodes.values()].map((n) => n.hit), false)[0];
      this.select(hit ? hit.object.userData.id : null);
    });

    this._ro = new ResizeObserver(() => this.resize());
    this._ro.observe(this.container);
    this._tick = this._tick.bind(this);
    return true;
  }

  resize() {
    if (!this.ok) return;
    const w = this.container.clientWidth, h = this.container.clientHeight;
    if (!w || !h) return;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
    this.labels.setSize(w, h);
  }

  start() {
    if (!this.ok || this.running) return;
    this.running = true;
    this.resize();
    requestAnimationFrame(this._tick);
  }

  stop() { this.running = false; }

  // Merge graph facts from one or more agent results.
  setData(entities, relationships) {
    if (!this.ok) return;
    for (const e of entities) {
      if (!e?.id || this.nodes.has(e.id)) continue;
      const style = LABEL_STYLE[e.label] || FALLBACK;
      const mesh = new THREE.Mesh(geometryFor(style.shape), new THREE.MeshStandardMaterial({
        color: style.color, emissive: style.color, emissiveIntensity: 0.35, metalness: 0.2, roughness: 0.35 }));
      mesh.userData.id = e.id;
      // a larger invisible sphere makes small nodes easy to hover and click
      const hit = new THREE.Mesh(new THREE.SphereGeometry(0.85, 12, 12), new THREE.MeshBasicMaterial({ visible: false }));
      hit.userData.id = e.id;
      mesh.add(hit);
      const tag = document.createElement('div');
      tag.className = 'graph-tag';
      tag.innerHTML = `<span class="dot" style="background:${style.css}"></span>${escapeHtml(e.name || e.id)}`;
      const label = new CSS2DObject(tag);
      label.position.set(0, 0.75, 0);
      mesh.add(label);
      const r = 6;
      const pos = new THREE.Vector3((Math.random() - 0.5) * r, (Math.random() - 0.5) * r, (Math.random() - 0.5) * r);
      mesh.position.copy(pos);
      mesh.scale.setScalar(0.01);
      this.scene.add(mesh);
      this.nodes.set(e.id, { data: e, mesh, hit, label, pos, vel: new THREE.Vector3() });
      if (window.gsap) window.gsap.to(mesh.scale, { x: 1, y: 1, z: 1, duration: this.reducedMotion ? 0 : 0.8, ease: 'back.out(2)', delay: Math.random() * 0.4 });
      else mesh.scale.setScalar(1);
    }
    const key = (r) => `${r.source}|${r.type}|${r.target}`;
    const have = new Set(this.edges.map(key));
    for (const rel of relationships) {
      if (!rel || have.has(key(rel)) || !this.nodes.has(rel.source) || !this.nodes.has(rel.target)) continue;
      have.add(key(rel));
      const geo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]);
      const line = new THREE.Line(geo, new THREE.LineBasicMaterial({ color: 0x8090c0, transparent: true, opacity: 0.55 }));
      const cone = new THREE.Mesh(new THREE.ConeGeometry(0.09, 0.28, 10),
        new THREE.MeshBasicMaterial({ color: 0xa0b0e0, transparent: true, opacity: 0.8 }));
      this.scene.add(line, cone);
      this.edges.push({ ...rel, line, cone });
    }
    this.alpha = 1;  // re-heat the simulation
  }

  clear() {
    for (const n of this.nodes.values()) { n.mesh.remove(n.label); n.label.element.remove(); this.scene.remove(n.mesh); }
    for (const e of this.edges) this.scene.remove(e.line, e.cone);
    this.nodes.clear();
    this.edges = [];
    this.selected = null;
  }

  counts() { return { nodes: this.nodes.size, edges: this.edges.length }; }

  select(id) {
    this.selected = id;
    for (const [nid, n] of this.nodes) {
      const linked = id && (nid === id || this.edges.some((e) => (e.source === id && e.target === nid) || (e.target === id && e.source === nid)));
      n.mesh.material.emissiveIntensity = !id ? 0.35 : nid === id ? 1.2 : linked ? 0.6 : 0.08;
      n.mesh.material.opacity = 1;
      n.label.element.classList.toggle('dim', Boolean(id) && !linked);
    }
    for (const e of this.edges) {
      const on = id && (e.source === id || e.target === id);
      e.line.material.opacity = !id ? 0.55 : on ? 1 : 0.12;
      e.line.material.color.set(on ? 0xffffff : 0x8090c0);
    }
    if (!id) return this.onSelect(null);
    const n = this.nodes.get(id);
    const out = this.edges.filter((e) => e.source === id).map((e) => ({ type: e.type, other: this.nodes.get(e.target)?.data }));
    const inc = this.edges.filter((e) => e.target === id).map((e) => ({ type: e.type, other: this.nodes.get(e.source)?.data }));
    this.onSelect({ node: n.data, outgoing: out, incoming: inc });
  }

  _simulate(dt) {
    const nodes = [...this.nodes.values()];
    if (!nodes.length || this.alpha < 0.002) return;
    const k = 2.6;
    for (let i = 0; i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        const a = nodes[i], b = nodes[j];
        const d = a.pos.clone().sub(b.pos);
        const dist = Math.max(d.length(), 0.3);
        const f = (k * k) / (dist * dist) * 0.9;
        d.normalize().multiplyScalar(f);
        a.vel.add(d); b.vel.sub(d);
      }
    }
    for (const e of this.edges) {
      const a = this.nodes.get(e.source), b = this.nodes.get(e.target);
      const d = b.pos.clone().sub(a.pos);
      const dist = d.length();
      const f = (dist - k * 1.4) * 0.08;
      d.normalize().multiplyScalar(f);
      a.vel.add(d); b.vel.sub(d);
    }
    const centroid = new THREE.Vector3();
    for (const n of nodes) {
      n.vel.add(n.pos.clone().multiplyScalar(-0.04));  // gravity towards the centre
      n.vel.multiplyScalar(0.82);
      n.pos.add(n.vel.clone().multiplyScalar(this.alpha * Math.min(dt * 60, 2) * 0.12));
      centroid.add(n.pos);
    }
    centroid.divideScalar(nodes.length);
    let radius = 1;
    for (const n of nodes) {
      n.pos.sub(centroid);                              // keep the graph centred on the orbit target
      n.mesh.position.copy(n.pos);
      radius = Math.max(radius, n.pos.length());
    }
    // ease the camera out/in so every node stays in view
    const want = Math.max(9, radius * 2.3 + 2);
    const dir = this.camera.position.clone().normalize();
    const dist = this.camera.position.length();
    this.camera.position.copy(dir.multiplyScalar(dist + (want - dist) * 0.05));
    this.alpha *= 0.992;
  }

  _tick() {
    if (!this.running) return;
    requestAnimationFrame(this._tick);
    const dt = 1 / 60;
    this._simulate(dt);
    for (const e of this.edges) {
      const a = this.nodes.get(e.source).mesh.position, b = this.nodes.get(e.target).mesh.position;
      const arr = e.line.geometry.attributes.position.array;
      arr[0] = a.x; arr[1] = a.y; arr[2] = a.z; arr[3] = b.x; arr[4] = b.y; arr[5] = b.z;
      e.line.geometry.attributes.position.needsUpdate = true;
      const dir = b.clone().sub(a);
      const len = dir.length();
      dir.normalize();
      e.cone.position.copy(a.clone().add(dir.clone().multiplyScalar(Math.max(len - 0.62, len * 0.5))));
      e.cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
    }
    for (const n of this.nodes.values()) n.mesh.rotation.y += 0.01;

    this.raycaster.setFromCamera(this.mouse, this.camera);
    const hits = this.raycaster.intersectObjects([...this.nodes.values()].map((n) => n.hit), false);
    const id = hits[0]?.object.userData.id || null;
    if (id !== this.hovered) {
      if (this.hovered && this.nodes.get(this.hovered)) this.nodes.get(this.hovered).label.element.classList.remove('hover');
      this.hovered = id;
      if (id) this.nodes.get(id).label.element.classList.add('hover');
      this.labels.domElement.style.cursor = id ? 'pointer' : 'grab';
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    this.labels.render(this.scene, this.camera);
  }
}

export function escapeHtml(s) {
  return String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
