import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const COLORS = {
  base: new THREE.Color('#8ea2bd'),
  matched: new THREE.Color('#59c7b4'),
  unmatched: new THREE.Color('#d8697a'),
  touched: new THREE.Color('#ffd166'),
  partner: new THREE.Color('#7be0c9'),
  plane: new THREE.Color('#5a9bff'),
  locked: new THREE.Color('#b487ff'),
};

export class SculptViewport {
  constructor(canvas, { onStroke, onHoverProbe, onStats }) {
    this.canvas = canvas;
    this.onStroke = onStroke;
    this.onHoverProbe = onHoverProbe;
    this.onStats = onStats;

    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(42, 1, 0.01, 100);
    this.camera.position.set(1.6, 2.1, 2.4);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.target.set(0, 0.25, 0);
    this.controls.mouseButtons = {
      LEFT: null,
      MIDDLE: THREE.MOUSE.ROTATE,
      RIGHT: THREE.MOUSE.ROTATE,
    };
    this.controls.touches = { ONE: null, TWO: THREE.TOUCH.DOLLY_ROTATE };

    this.scene.add(new THREE.HemisphereLight('#cfe0ff', '#20242c', 1.15));
    const key = new THREE.DirectionalLight('#ffffff', 2.0);
    key.position.set(2.4, 3.4, 1.8);
    this.scene.add(key);
    const rim = new THREE.DirectionalLight('#88b9ff', 0.9);
    rim.position.set(-2.6, 1.2, -2.2);
    this.scene.add(rim);
    const fill = new THREE.DirectionalLight('#ffd9b0', 0.35);
    fill.position.set(0, -2, 1.5);
    this.scene.add(fill);

    this.grid = new THREE.GridHelper(6, 24, 0x2a3342, 0x1e2530);
    this.grid.position.y = -0.03;
    this.scene.add(this.grid);

    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();
    this.mesh = null;
    this.wireframe = null;
    this.lockMask = null;
    this.planeGroup = new THREE.Group();
    this.scene.add(this.planeGroup);

    this.hoverRing = new THREE.Mesh(
      new THREE.RingGeometry(0.9, 1, 48),
      new THREE.MeshBasicMaterial({ color: '#cfe9ff', transparent: true, opacity: 0.55, side: THREE.DoubleSide, depthTest: false })
    );
    this.hoverRing.visible = false;
    this.hoverRing.renderOrder = 20;
    this.scene.add(this.hoverRing);

    this.brushActive = false;
    this.hovering = false;
    this.hoverPoint = null;
    this.lastFrame = performance.now();
    this.fpsAccum = 0;
    this.fpsFrames = 0;

    this._bindPointer();
    this._resizeObserver = new ResizeObserver(() => this.resize());
    this._resizeObserver.observe(canvas.parentElement);
    this.resize();
    this._loop();
  }

  setModel(model, engine) {
    this.model = model;
    this.engine = engine;
    if (this.mesh) {
      this.scene.remove(this.mesh);
      this.mesh.geometry.dispose();
      this.mesh.material.dispose();
    }
    if (this.wireframe) {
      this.scene.remove(this.wireframe);
      this.wireframe.geometry.dispose();
      this.wireframe.material.dispose();
      this.wireframe = null;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(engine.positions, 3));
    geo.setIndex(new THREE.BufferAttribute(engine.indices, 1));
    geo.computeVertexNormals();
    geo.addGroup(0, engine.indices.length, 0);

    const mat = new THREE.MeshStandardMaterial({
      color: COLORS.base,
      roughness: 0.62,
      metalness: 0.08,
      vertexColors: true,
      flatShading: false,
      side: THREE.DoubleSide,
      polygonOffset: true,
      polygonOffsetFactor: 1,
      polygonOffsetUnits: 1,
    });
    geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(engine.positions.length).fill(0.56), 3));
    this.mesh = new THREE.Mesh(geo, mat);
    this.mesh.frustumCulled = false;
    this.scene.add(this.mesh);

    this.refreshColors();
    this._fitCamera();
    this._rebuildPlane();
  }

  _fitCamera() {
    const box = new THREE.Box3().setFromObject(this.mesh);
    const sphere = box.getBoundingSphere(new THREE.Sphere());
    this.controls.target.copy(sphere.center);
    const dist = sphere.radius / Math.sin((this.camera.fov * Math.PI) / 360) * 1.05;
    const dir = new THREE.Vector3(0.62, 0.72, 0.9).normalize();
    this.camera.position.copy(sphere.center).addScaledVector(dir, dist);
    this.camera.near = Math.max(0.01, dist * 0.02);
    this.camera.far = dist * 8;
    this.camera.updateProjectionMatrix();
    this.controls.update();
  }

  setSymmetryVisual(localTransforms) {
    this.localTransforms = localTransforms;
    this._rebuildPlane();
  }

  _rebuildPlane() {
    while (this.planeGroup.children.length) {
      const c = this.planeGroup.children.pop();
      c.geometry?.dispose();
      c.material?.dispose();
    }
    if (!this.model || !this.localTransforms) return;
    const box = new THREE.Box3().setFromObject(this.mesh);
    const size = box.getSize(new THREE.Vector3());
    const span = Math.max(size.x, size.y, size.z) * 1.35;
    for (let k = 1; k < this.localTransforms.length; k++) {
      const m = this.localTransforms[k].clone().premultiply(this.engine.worldMatrix);
      const isMirror = m.determinant() < 0;
      if (isMirror) {
        const normal = new THREE.Vector3(m.elements[0], m.elements[1], m.elements[2]).normalize();
        const point = new THREE.Vector3().setFromMatrixPosition(m);
        const geo = new THREE.PlaneGeometry(span, span);
        const mat = new THREE.MeshBasicMaterial({
          color: COLORS.plane, transparent: true, opacity: 0.06, side: THREE.DoubleSide, depthWrite: false,
        });
        const plane = new THREE.Mesh(geo, mat);
        const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), normal);
        plane.quaternion.copy(q);
        plane.position.copy(point);
        this.planeGroup.add(plane);
        const edges = new THREE.LineSegments(
          new THREE.EdgesGeometry(geo),
          new THREE.LineBasicMaterial({ color: COLORS.plane, transparent: true, opacity: 0.24 })
        );
        edges.quaternion.copy(q);
        edges.position.copy(point);
        this.planeGroup.add(edges);
      } else {
        const axisPoint = new THREE.Vector3().setFromMatrixPosition(m);
        const yAxis = new THREE.Vector3(m.elements[4], m.elements[5], m.elements[6]).normalize();
        const pts = [axisPoint.clone().addScaledVector(yAxis, -span / 2), axisPoint.clone().addScaledVector(yAxis, span / 2)];
        const geo = new THREE.BufferGeometry().setFromPoints(pts);
        this.planeGroup.add(new THREE.Line(geo, new THREE.LineDashedMaterial({
          color: COLORS.plane, transparent: true, opacity: 0.5, dashSize: 0.06, gapSize: 0.04,
        })));
        this.planeGroup.children.at(-1).computeLineDistances();
      }
    }
  }

  refreshColors({ matchedMask = null, strokeReport = null, showUnmatched = true } = {}) {
    if (!this.mesh) return;
    const attr = this.mesh.geometry.getAttribute('color');
    const colors = attr.array;
    const count = colors.length / 3;
    const base = COLORS.base;
    for (let v = 0; v < count; v++) {
      let r = base.r, g = base.g, b = base.b;
      if (this.lockMask && this.lockMask[v]) {
        r = COLORS.locked.r; g = COLORS.locked.g; b = COLORS.locked.b;
      } else if (matchedMask && matchedMask.unmatched[v] && showUnmatched) {
        r = COLORS.unmatched.r; g = COLORS.unmatched.g; b = COLORS.unmatched.b;
      } else if (matchedMask && matchedMask.matched[v]) {
        const c = matchedMask.confidence[v];
        const t = 0.28 + 0.32 * c;
        r = base.r + (COLORS.matched.r - base.r) * t;
        g = base.g + (COLORS.matched.g - base.g) * t;
        b = base.b + (COLORS.matched.b - base.b) * t;
      }
      colors[v * 3] = r;
      colors[v * 3 + 1] = g;
      colors[v * 3 + 2] = b;
    }
    if (strokeReport) {
      for (const v of strokeReport.directVertices) {
        colors[v * 3] = COLORS.touched.r;
        colors[v * 3 + 1] = COLORS.touched.g;
        colors[v * 3 + 2] = COLORS.touched.b;
      }
      for (const v of strokeReport.targetVertices) {
        colors[v * 3] = COLORS.partner.r;
        colors[v * 3 + 1] = COLORS.partner.g;
        colors[v * 3 + 2] = COLORS.partner.b;
      }
    }
    attr.needsUpdate = true;
  }

  refreshGeometry() {
    if (!this.mesh) return;
    this.mesh.geometry.getAttribute('position').needsUpdate = true;
    this.mesh.geometry.computeVertexNormals();
    this.mesh.geometry.computeBoundingSphere();
  }

  _updateRaycast(event) {
    const rect = this.canvas.getBoundingClientRect();
    this.pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hit = this.raycaster.intersectObject(this.mesh, false)[0];
    return hit || null;
  }

  _bindPointer() {
    let dragging = false;
    let lastX = 0;
    let lastY = 0;

    const toWorld = (hit) => [hit.point.x, hit.point.y, hit.point.z];

    this.canvas.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      const hit = this._updateRaycast(e);
      if (!hit) return;
      this.canvas.setPointerCapture(e.pointerId);
      dragging = true;
      this.brushActive = true;
      lastX = e.clientX;
      lastY = e.clientY;
      this.onStroke?.('begin', { point: toWorld(hit), hit });
    });

    this.canvas.addEventListener('pointermove', (e) => {
      const hit = this._updateRaycast(e);
      this.hovering = !!hit;
      if (hit) {
        this.hoverPoint = toWorld(hit);
        this.hoverRing.visible = true;
        this.hoverRing.position.copy(hit.point);
        this.hoverRing.quaternion.copy(this.camera.quaternion);
        this.onHoverProbe?.(hit);
      } else {
        this.hoverPoint = null;
        this.hoverRing.visible = false;
        this.onHoverProbe?.(null);
      }
      if (dragging) {
        const dx = e.clientX - lastX;
        const dy = e.clientY - lastY;
        lastX = e.clientX;
        lastY = e.clientY;
        if (hit) this.onStroke?.('move', { point: toWorld(hit), hit, dx, dy });
      }
    });

    const end = (e) => {
      if (!dragging) return;
      dragging = false;
      this.brushActive = false;
      this.onStroke?.('end', { point: this.hoverPoint, hit: null });
      try { this.canvas.releasePointerCapture(e.pointerId); } catch { /* pointer already released */ }
    };
    this.canvas.addEventListener('pointerup', end);
    this.canvas.addEventListener('pointercancel', end);
    this.canvas.addEventListener('pointerleave', () => {
      this.hoverRing.visible = false;
      this.hoverPoint = null;
    });
  }

  setBrushRadius(r) {
    this.brushRadius = r;
    this.hoverRing.scale.setScalar(r / ((this.hoverRing.geometry.parameters.outerRadius + this.hoverRing.geometry.parameters.innerRadius) / 2));
  }

  setLockMask(mask) {
    this.lockMask = mask;
    this.refreshColors({ matchedMask: null, strokeReport: null, showUnmatched: true });
  }

  resize() {
    const parent = this.canvas.parentElement;
    if (!parent) return;
    const w = parent.clientWidth;
    const h = parent.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  _loop = () => {
    requestAnimationFrame(this._loop);
    const now = performance.now();
    const dt = now - this.lastFrame;
    this.lastFrame = now;
    this.fpsAccum += dt;
    this.fpsFrames++;
    if (this.fpsAccum > 500) {
      this.onStats?.({ fps: Math.round((this.fpsFrames * 1000) / this.fpsAccum) });
      this.fpsAccum = 0;
      this.fpsFrames = 0;
    }
    if (this.brushRadius) {
      const s = this.brushRadius / 1.06;
      this.hoverRing.scale.setScalar(s);
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  };
}
