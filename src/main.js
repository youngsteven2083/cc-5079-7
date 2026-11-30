import * as THREE from 'three';
import { SculptViewport } from './render/viewport.js';
import { CorrespondencePanel } from './ui/correspondencePanel.js';
import { SculptEngine } from './core/sculpt.js';
import { buildAllModels } from './core/models.js';
import { buildSymmetricTransforms, DEDUP_POLICIES } from './core/correspondence.js';
import {
  buildLockedTabReference,
  deriveVertexPairs,
  mappingDistances,
  mirrorDisplacementDifference,
  enumerateNearAxisPseudoPairs,
  missingCorrespondenceViolations,
  evaluateReference,
  corruptPairIndices,
  corruptNormalTransform,
  REFERENCE_THRESHOLDS,
} from './core/reference.js';

const state = {
  modelName: 'dense-bilateral',
  mode: 'mirror',
  mirrorAxis: [1, 0, 0],
  planeOffset: 0,
  radialAxis: [0, 1, 0],
  radialOrder: 4,
  objectRotation: 0,
  objectScale: 1,
  brush: 'inflate',
  brushRadius: 0.22,
  brushStrength: 0.03,
  dedupPolicy: DEDUP_POLICIES.split,
  showUnmatched: true,
  distanceTolerance: 0.02,
  normalToleranceDeg: 29,
  strokeActive: false,
  strokePoint: null,
  lastReport: null,
  matchedMask: null,
  corrStrategy: 'spatial',
  lockRegions: true,
  corruptMode: 'none',
};

const REFERENCE_MODEL = 'locked-tab-reference';

const els = {};
for (const id of [
  'scene', 'result-canvas', 'status-model', 'status-counts', 'status-fps', 'status-mode',
  'hud-mode', 'hud-brush', 'brush-cursor', 'help-toast',
  'stat-valid', 'stat-strict', 'stat-unmatched', 'stat-ambiguous', 'stat-islands', 'stat-error',
  'coverage-fill', 'coverage-text', 'coverage-note',
  'rep-direct', 'rep-mirror', 'rep-dedup', 'rep-unmatched', 'rep-verts', 'rep-maxdisp',
  'stroke-policy', 'probe-info', 'plane-offset-val', 'plane-offset', 'radial-order-val',
  'radial-order', 'obj-rot-val', 'obj-rot', 'obj-scale-val', 'obj-scale',
  'brush-radius-val', 'brush-radius', 'brush-strength-val', 'brush-strength',
  'tol-dist-val', 'tol-dist', 'tol-normal-val', 'tol-normal', 'dedup-policy',
  'show-unmatched', 'mirror-axis', 'radial-axis', 'btn-reset', 'btn-export',
  'btn-correspondence-view', 'mirror-settings', 'radial-settings', 'symmetry-mode', 'brush-mode',
  'corr-strategy', 'lock-regions', 'corrupt-mode', 'verification-group', 'verification-panel',
  'verdict-pass', 'metric-map-max', 'metric-map-rms', 'metric-disp-rms', 'metric-pseudo',
  'metric-missing', 'metric-lock-force', 'metric-lock-moved', 'verdict-detail',
]) {
  els[id] = document.getElementById(id);
}

let model = null;
let engine = null;
let viewport = null;
let resultPanel = null;
let mismatchTimer = null;

function localTransforms() {
  if (state.mode === 'none') return [new THREE.Matrix4()];
  const params = state.mode === 'mirror'
    ? { origin: [state.planeOffset, 0, 0], normal: state.mirrorAxis }
    : { origin: [0, 0, 0], axis: state.radialAxis, order: state.radialOrder };
  return [new THREE.Matrix4(), ...buildSymmetricTransforms(state.mode, params)];
}

function worldMatrixFromControls() {
  const m = new THREE.Matrix4();
  m.makeRotationY((state.objectRotation * Math.PI) / 180);
  const s = state.objectScale;
  m.scale(new THREE.Vector3(s, s, s));
  return m;
}

function solverOptions() {
  const opts = {
    maxDistanceFactor: state.distanceTolerance,
    normalTolerance: (state.normalToleranceDeg * Math.PI) / 180,
  };
  if (isReferenceModel()) opts.strategy = state.corrStrategy;
  return opts;
}

function isReferenceModel() {
  return state.modelName === REFERENCE_MODEL;
}

// The independent reference fixture backing the verification model. It is built once
// and reused so the topology table and lock mask stay stable across rebuilds.
let referenceFixture = null;
function getReferenceFixture() {
  if (!referenceFixture) referenceFixture = buildLockedTabReference();
  return referenceFixture;
}

function applyCorruption(corr) {
  if (state.corruptMode === 'indices') {
    corruptPairIndices(corr.records, { fraction: 0.3 });
  } else if (state.corruptMode === 'normals') {
    corruptNormalTransform(corr.records, { fraction: 0.3, badAngle: 1.2 });
  }
}

function loadModel(name) {
  state.modelName = name;
  model = buildAllModels().find((m) => m.name === name);
  engine = new SculptEngine({
    positions: new Float32Array(model.positions),
    indices: new Uint32Array(model.indices),
    solverOptions: solverOptions(),
  });
  engine.setWorldMatrix(worldMatrixFromControls());
  engine.setTransforms(localTransforms());
  if (isReferenceModel()) {
    const fx = getReferenceFixture();
    engine.setTopologyPairs(fx.topologyPairs);
    if (state.lockRegions) engine.setLockedVertices(fx.lockedVertices);
  }
  engine.rebuildCorrespondence();
  if (isReferenceModel()) engine.correspondences.forEach(applyCorruption);
  state.lastReport = null;

  if (viewport) {
    viewport.setModel(model, engine);
    viewport.setSymmetryVisual(engine.localTransforms);
    viewport.setBrushRadius(state.brushRadius);
    viewport.setLockMask(isReferenceModel() && state.lockRegions ? getReferenceFixture().lockedVertices : null);
  }
  updateAll();
  refreshPanel();
  updateVerification();
}

function rebuildSymmetry() {
  engine.setWorldMatrix(worldMatrixFromControls());
  engine.setSolverOptions(solverOptions());
  engine.setTransforms(localTransforms());
  if (isReferenceModel()) {
    const fx = getReferenceFixture();
    engine.setTopologyPairs(fx.topologyPairs);
    engine.setLockedVertices(state.lockRegions ? fx.lockedVertices : new Uint8Array(fx.positions.length / 3));
  }
  engine.rebuildCorrespondence();
  if (isReferenceModel()) engine.correspondences.forEach(applyCorruption);
  viewport.setSymmetryVisual(engine.localTransforms);
  updateAll();
  refreshPanel();
  updateVerification();
}

function updateAll() {
  const corr = engine.correspondences[0];
  state.matchedMask = engine.vertexCorrespondenceMask();

  if (corr) {
    const valid = corr.validCount;
    const total = corr.nTri;
    const pct = total ? (100 * valid) / total : 0;
    els['stat-valid'].textContent = `${valid} / ${total}`;
    els['stat-strict'].textContent = `${corr.strictCount}`;
    els['stat-unmatched'].textContent = `${corr.unmatchedCount}`;
    els['stat-ambiguous'].textContent = `${corr.ambiguousCount}`;
    els['stat-islands'].textContent = `${corr.islandCount}`;
    let maxErr = 0;
    for (const r of corr.records) if (r && r.valid && r.distance > maxErr) maxErr = r.distance;
    els['stat-error'].textContent = maxErr ? maxErr.toFixed(4) : '0.0000';
    els['coverage-fill'].style.width = `${pct.toFixed(1)}%`;
    els['coverage-text'].textContent = `覆盖率 ${pct.toFixed(1)}%`;
    els['coverage-note'].textContent = `容差 ${corr.maxDist.toFixed(3)}`;
  } else {
    for (const k of ['stat-valid', 'stat-strict', 'stat-unmatched', 'stat-ambiguous', 'stat-islands', 'stat-error']) els[k].textContent = '—';
    els['coverage-fill'].style.width = '0%';
    els['coverage-text'].textContent = '对称关闭';
    els['coverage-note'].textContent = '无对应';
  }

  const brushLabel = state.brush === 'inflate' ? '隆起' : state.brush === 'grab' ? '拖拽' : '平滑';
  els['hud-brush'].textContent = `${brushLabel} r=${state.brushRadius.toFixed(2)} · ${state.brushStrength >= 0 ? '+' : ''}${state.brushStrength.toFixed(3)}`;
  els['hud-mode'].textContent = state.mode === 'mirror'
    ? `镜面 · ${axisLabel(state.mirrorAxis)} = ${state.planeOffset.toFixed(2)}`
    : state.mode === 'radial'
      ? `旋转 · ${axisLabel(state.radialAxis)} × ${state.radialOrder}`
      : '对称关闭';
  els['status-mode'].textContent = `模式：${state.mode === 'mirror' ? '镜面' : state.mode === 'radial' ? '旋转' : '关闭'}`;
  els['status-model'].textContent = `模型：${model?.meta?.description ? model.name : model?.name ?? '—'}`;
  els['status-counts'].textContent = `顶点 ${engine.positions.length / 3} · 三角 ${engine.indices.length / 3}`;

  viewport?.refreshColors({ matchedMask: state.matchedMask, strokeReport: state.lastReport, showUnmatched: state.showUnmatched });
  viewport?.refreshGeometry();
  viewport?.setBrushRadius(state.brushRadius);
}

function axisLabel(v) {
  if (v[0] === 1) return 'X';
  if (v[1] === 1) return 'Y';
  if (v[2] === 1) return 'Z';
  return `(${v.join(',')})`;
}

function refreshPanel() {
  resultPanel.setState({
    engine,
    correspondence: engine.correspondences[0] || null,
    strokeReport: state.lastReport,
    showUnmatched: state.showUnmatched,
    mode: state.mode,
    planeNormal: state.mirrorAxis,
    planeOrigin: [state.planeOffset, 0, 0],
    radialOrigin: [0, 0, 0],
  });
}

function setStrokeReport(rep) {
  if (!rep) return;
  state.lastReport = rep;
  els['rep-direct'].textContent = `${rep.directSamples}`;
  els['rep-mirror'].textContent = `${rep.mirroredSamples}`;
  els['rep-dedup'].textContent = `${rep.droppedSamples}`;
  els['rep-unmatched'].textContent = `${rep.unmatchedSamples}`;
  els['rep-verts'].textContent = `${rep.touchedVertices.length}`;
  els['rep-maxdisp'].textContent = rep.maxDisplacement ? rep.maxDisplacement.toFixed(4) : '0.0000';
  els['stroke-policy'].textContent = rep.unmatchedSamples > 0
    ? `本笔有 ${rep.unmatchedSamples} 个采样未找到表面对应，保持原位（声明政策：不复制、不覆盖）。`
    : '未受影响区域按声明政策保持：仅本笔覆盖与对应范围发生位移。';
  updateVerification();
}

// Independent acceptance panel. Every number is recomputed from raw geometry and real
// post-edit positions via src/core/reference.js, never read from the solver table.
function updateVerification() {
  const panel = els['verification-panel'];
  const group = els['verification-group'];
  if (!panel) return;
  const active = isReferenceModel() && engine;
  panel.classList.toggle('hidden', !active);
  group.classList.toggle('hidden', !active);
  if (!active) return;

  const fx = getReferenceFixture();
  const corr = engine.correspondences[0];
  if (!corr) {
    els['verdict-pass'].textContent = '对称关闭';
    return;
  }
  const pairs = new Int32Array(corr.nTri).fill(-1);
  corr.records.forEach((r, t) => { if (r && r.valid) pairs[t] = r.targetTriangle; });

  const mapping = mappingDistances({ positions: fx.positions, indices: fx.indices, pairs });
  const pseudo = enumerateNearAxisPseudoPairs({
    positions: fx.positions,
    indices: fx.indices,
    pairs,
    axisBand: REFERENCE_THRESHOLDS.axisBand,
    residualThreshold: REFERENCE_THRESHOLDS.pseudoResidual,
  });
  const missing = missingCorrespondenceViolations({
    records: corr.records,
    topologyPairs: fx.topologyPairs,
    nTri: corr.nTri,
  });

  let dispRms = null;
  if (state.lastReport && state.lastReport.positionsBefore) {
    const diff = mirrorDisplacementDifference({
      positionsBefore: state.lastReport.positionsBefore,
      positionsAfter: engine.positions,
      vertexPairs: deriveVertexPairs(fx),
    });
    dispRms = diff.rms;
  }

  const lock = state.lastReport?.lock;
  const lockSet = new Set(fx.regions.flakeVertices.concat(fx.regions.finVertices, fx.regions.seamPatchVertices));
  const lockMoved = state.lastReport
    ? state.lastReport.touchedVertices.filter((v) => lockSet.has(v)).length
    : 0;

  els['metric-map-max'].textContent = mapping.max.toExponential(2);
  els['metric-map-rms'].textContent = mapping.rms.toExponential(2);
  els['metric-disp-rms'].textContent = dispRms === null ? '待落笔' : dispRms.toExponential(2);
  els['metric-pseudo'].textContent = `${pseudo.pseudo.length}`;
  els['metric-missing'].textContent = `${missing.length}`;
  els['metric-lock-force'].textContent = lock ? lock.forceTotal.toExponential(2) : '待落笔';
  els['metric-lock-moved'].textContent = `${lockMoved}`;

  const verdict = evaluateReference({
    fixture: fx,
    records: corr.records,
    positionsBefore: state.lastReport?.positionsBefore,
    positionsAfter: state.lastReport ? engine.positions : null,
    vertexPairs: state.lastReport ? deriveVertexPairs(fx) : [],
    mappingThreshold: REFERENCE_THRESHOLDS.mappingMax,
    displacementThreshold: REFERENCE_THRESHOLDS.displacementRms,
  });
  const passEl = els['verdict-pass'];
  passEl.textContent = verdict.pass ? '通过' : '失败';
  passEl.className = `v ${verdict.pass ? 'ok' : 'bad'}`;
  els['verdict-detail'].textContent = verdict.pass
    ? `策略：${state.corrStrategy} · 破坏：${state.corruptMode} · 独立参照全部判据通过。`
    : `策略：${state.corrStrategy} · 破坏：${state.corruptMode} · ${verdict.failures.join('；')}`;
}

function probeAt(hit) {
  if (!engine) return;
  if (!hit) {
    els['probe-info'].innerHTML = '在画布上悬停可查看对应；拖动笔刷后会有明细。';
    return;
  }
  const corr = engine.correspondences[0];
  if (!corr) {
    els['probe-info'].innerHTML = '<span class="bad">对称已关闭</span>，笔刷只作用于落笔表面。';
    return;
  }
  const face = hit.face;
  if (!face) return;
  const tri = Math.floor(hit.faceIndex);
  const rec = corr.records[tri];
  const p = hit.point;
  let html = `<div>落点 <b>${p.x.toFixed(3)}, ${p.y.toFixed(3)}, ${p.z.toFixed(3)}</b></div>`;
  html += `<table><tr><td>三角面</td><td>#${tri}</td></tr>`;
  if (rec && rec.valid) {
    html += `<tr><td>对应面</td><td>#${rec.targetTriangle}</td></tr>`;
    html += `<tr><td>投影距离</td><td>${rec.distance.toFixed(4)}</td></tr>`;
    html += `<tr><td>法线夹角</td><td>${((rec.normalAngle * 180) / Math.PI).toFixed(1)}°</td></tr>`;
    html += `<tr><td>置信度</td><td>${(rec.confidence * 100).toFixed(0)}%</td></tr>`;
    html += `<tr><td>阶段</td><td>${rec.stage}</td></tr>`;
    html += `<tr><td>状态</td><td class="ok">已对应</td></tr>`;
  } else if (rec) {
    html += `<tr><td>最近候选</td><td>#${rec.targetTriangle}</td></tr>`;
    html += `<tr><td>投影距离</td><td>${rec.distance.toFixed(4)}</td></tr>`;
    html += `<tr><td>法线夹角</td><td>${((rec.normalAngle * 180) / Math.PI).toFixed(1)}°</td></tr>`;
    const reason = rec.distance > corr.maxDist ? '距离超限' : rec.normalAngle > solverOptions().normalTolerance ? '法线超限' : '拓扑不支持';
    html += `<tr><td>状态</td><td class="bad">缺伴点（${reason}）</td></tr>`;
  } else {
    html += `<tr><td>状态</td><td class="bad">缺伴点（容差内无表面）</td></tr>`;
  }
  html += '</table>';
  els['probe-info'].innerHTML = html;
}

function beginStroke({ point }) {
  state.strokeActive = true;
  state.strokePoint = point;
  els['brush-cursor'].hidden = false;
  doDab(point, [0, 0, 0]);
}

function moveStroke({ point, dx, dy }) {
  if (!state.strokeActive) return;
  let delta = [0, 0, 0];
  if (state.brush === 'grab') {
    const rect = els.scene.getBoundingClientRect();
    const ndcDx = (dx / rect.width) * 2;
    const ndcDy = (dy / rect.height) * 2;
    const right = new THREE.Vector3().setFromMatrixColumn(viewport.camera.matrixWorld, 0);
    const up = new THREE.Vector3().setFromMatrixColumn(viewport.camera.matrixWorld, 1);
    const wpp = viewport.camera.position.distanceTo(new THREE.Vector3(...point)) * Math.tan((viewport.camera.fov * Math.PI) / 360) * 2;
    delta = [
      (right.x * ndcDx + up.x * ndcDy) * wpp * 0.5,
      (right.y * ndcDx + up.y * ndcDy) * wpp * 0.5,
      (right.z * ndcDx + up.z * ndcDy) * wpp * 0.5,
    ];
  }
  // step along if the cursor moved far enough to avoid over-stamping
  const last = state.strokePoint || point;
  const d = Math.hypot(point[0] - last[0], point[1] - last[1], point[2] - last[2]);
  const minStep = state.brushRadius * 0.18;
  if (d < minStep && state.brush !== 'grab') return;
  state.strokePoint = point;
  doDab(point, delta);
}

function endStroke() {
  state.strokeActive = false;
  els['brush-cursor'].hidden = true;
  refreshPanel();
}

function doDab(point, delta) {
  if (state.mode === 'none' && engine.correspondences.length) {
    engine.correspondences = [];
  }
  const rep = engine.dab({
    center: point,
    radius: state.brushRadius,
    strength: state.brushStrength,
    brush: state.brush,
    delta,
    dedupPolicy: state.dedupPolicy,
  });
  setStrokeReport(rep);
  viewport.refreshGeometry();
  viewport.refreshColors({ matchedMask: state.matchedMask, strokeReport: rep, showUnmatched: state.showUnmatched });
  refreshPanel();
  scheduleMismatchCheck();
}

function scheduleMismatchCheck() {
  clearTimeout(mismatchTimer);
  mismatchTimer = setTimeout(() => {
    // Keep per-stroke highlight for a moment, then fade it by re-rendering plain state.
    viewport.refreshColors({ matchedMask: state.matchedMask, strokeReport: state.lastReport, showUnmatched: state.showUnmatched });
  }, 120);
}

function exportCorrespondence() {
  const data = {
    generatedAt: new Date().toISOString(),
    model: state.modelName,
    mode: state.mode,
    mirrorAxis: state.mirrorAxis,
    planeOffset: state.planeOffset,
    radialAxis: state.radialAxis,
    radialOrder: state.radialOrder,
    objectRotationDeg: state.objectRotation,
    objectScale: state.objectScale,
    brush: state.brush,
    brushRadius: state.brushRadius,
    brushStrength: state.brushStrength,
    dedupPolicy: state.dedupPolicy,
    correspondence: engine.exportCorrespondence(),
    lastStroke: state.lastReport
      ? {
        center: state.lastReport.center,
        radius: state.lastReport.radius,
        directSamples: state.lastReport.directSamples,
        mirroredSamples: state.lastReport.mirroredSamples,
        droppedSamples: state.lastReport.droppedSamples,
        unmatchedSamples: state.lastReport.unmatchedSamples,
        touchedVertices: state.lastReport.touchedVertices.length,
        maxDisplacement: state.lastReport.maxDisplacement,
      }
      : null,
  };
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `symmetry-correspondence-${state.modelName}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

function bindUi() {
  document.querySelectorAll('[data-model]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-model]').forEach((b) => b.classList.toggle('active', b === btn));
      loadModel(btn.dataset.model);
    });
  });

  document.querySelectorAll('#symmetry-mode [data-mode]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#symmetry-mode [data-mode]').forEach((b) => b.classList.toggle('active', b === btn));
      state.mode = btn.dataset.mode;
      els['mirror-settings'].classList.toggle('hidden', state.mode !== 'mirror');
      els['radial-settings'].classList.toggle('hidden', state.mode !== 'radial');
      rebuildSymmetry();
    });
  });

  document.querySelectorAll('#brush-mode [data-brush]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#brush-mode [data-brush]').forEach((b) => b.classList.toggle('active', b === btn));
      state.brush = btn.dataset.brush;
      updateAll();
    });
  });

  els['mirror-axis'].addEventListener('change', () => {
    state.mirrorAxis = els['mirror-axis'].value.split(',').map(Number);
    rebuildSymmetry();
  });
  els['plane-offset'].addEventListener('input', () => {
    state.planeOffset = parseFloat(els['plane-offset'].value);
    els['plane-offset-val'].textContent = state.planeOffset.toFixed(2);
    rebuildSymmetry();
  });
  els['radial-axis'].addEventListener('change', () => {
    state.radialAxis = els['radial-axis'].value.split(',').map(Number);
    rebuildSymmetry();
  });
  els['radial-order'].addEventListener('input', () => {
    state.radialOrder = parseInt(els['radial-order'].value, 10);
    els['radial-order-val'].textContent = `${state.radialOrder}`;
    rebuildSymmetry();
  });
  els['obj-rot'].addEventListener('input', () => {
    state.objectRotation = parseFloat(els['obj-rot'].value);
    els['obj-rot-val'].textContent = `${state.objectRotation}°`;
    rebuildSymmetry();
  });
  els['obj-scale'].addEventListener('input', () => {
    state.objectScale = parseFloat(els['obj-scale'].value);
    els['obj-scale-val'].textContent = state.objectScale.toFixed(2);
    rebuildSymmetry();
  });
  els['brush-radius'].addEventListener('input', () => {
    state.brushRadius = parseFloat(els['brush-radius'].value);
    els['brush-radius-val'].textContent = state.brushRadius.toFixed(2);
    updateAll();
  });
  els['brush-strength'].addEventListener('input', () => {
    state.brushStrength = parseFloat(els['brush-strength'].value);
    els['brush-strength-val'].textContent = state.brushStrength.toFixed(3);
    updateAll();
  });
  els['dedup-policy'].addEventListener('change', () => {
    state.dedupPolicy = els['dedup-policy'].value;
  });
  els['show-unmatched'].addEventListener('change', () => {
    state.showUnmatched = els['show-unmatched'].checked;
    viewport.refreshColors({ matchedMask: state.matchedMask, strokeReport: state.lastReport, showUnmatched: state.showUnmatched });
    refreshPanel();
  });
  els['tol-dist'].addEventListener('input', () => {
    state.distanceTolerance = parseFloat(els['tol-dist'].value);
    els['tol-dist-val'].textContent = state.distanceTolerance.toFixed(3);
    rebuildSymmetry();
  });
  els['tol-normal'].addEventListener('input', () => {
    state.normalToleranceDeg = parseFloat(els['tol-normal'].value);
    els['tol-normal-val'].textContent = `${state.normalToleranceDeg}°`;
    rebuildSymmetry();
  });
  els['btn-reset'].addEventListener('click', () => loadModel(state.modelName));
  els['btn-export'].addEventListener('click', exportCorrespondence);
  els['btn-correspondence-view'].addEventListener('click', refreshPanel);

  els['corr-strategy'].addEventListener('change', () => {
    state.corrStrategy = els['corr-strategy'].value;
    rebuildSymmetry();
  });
  els['lock-regions'].addEventListener('change', () => {
    state.lockRegions = els['lock-regions'].checked;
    rebuildSymmetry();
  });
  els['corrupt-mode'].addEventListener('change', () => {
    state.corruptMode = els['corrupt-mode'].value;
    rebuildSymmetry();
  });
}

function init() {
  viewport = new SculptViewport(els.scene, {
    onStroke: (phase, payload) => {
      if (phase === 'begin') beginStroke(payload);
      else if (phase === 'move') moveStroke(payload);
      else endStroke();
    },
    onHoverProbe: (hit) => probeAt(hit),
    onStats: ({ fps }) => { els['status-fps'].textContent = `${fps} fps`; },
  });
  resultPanel = new CorrespondencePanel(els['result-canvas']);
  bindUi();
  loadModel(state.modelName);
  setTimeout(() => els['help-toast'].classList.add('fade'), 4200);
}

window.addEventListener('DOMContentLoaded', init);
if (document.readyState !== 'loading') init();

// Read-only testability surface for canvas E2E: projects a world point through the live
// camera to canvas client coordinates so tests can target small locked features without
// hard-coding screen fractions. No sculpt logic is bypassed; tests still send real events.
window.__symmetrySculpt = {
  engine: () => engine,
  fixture: getReferenceFixture,
  project: (worldPoint) => {
    if (!viewport) return null;
    const v = new THREE.Vector3(...worldPoint).project(viewport.camera);
    const rect = els.scene.getBoundingClientRect();
    return {
      x: rect.left + ((v.x + 1) / 2) * rect.width,
      y: rect.top + ((-v.y + 1) / 2) * rect.height,
      visible: v.z > -1 && v.z < 1,
    };
  },
};
