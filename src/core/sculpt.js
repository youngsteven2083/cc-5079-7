import { Matrix3, Matrix4 } from 'three';
import { SymmetrySolver, DEDUP_POLICIES } from './correspondence.js';
import { buildEdges, vertexNormals, triangleCentroids, triangleNormals, vertexTriangles } from './geometry.js';
import { applyMatrixToNormal, applyMatrixToPosition, applyMatrixToVector } from './math.js';

export const BRUSHES = Object.freeze({
  inflate: '隆起 / 下压（沿法线）',
  grab: '拖拽（沿笔迹位移）',
  smooth: '平滑（邻域均值）',
});

export class SculptEngine {
  constructor({ positions, indices, worldMatrix = new Matrix4(), solverOptions = {} }) {
    this.positions = positions;
    this.indices = indices;
    this.worldMatrix = worldMatrix.clone();
    this.solverOptions = { ...solverOptions };
    this.localTransforms = [new Matrix4()];
    this.correspondences = [];
    this.vertexNeighbours = null;
    this.strokeGeneration = 0;
    this.lastStroke = null;
    this._rebuildGeometryCaches();
  }

  setWorldMatrix(m) {
    this.worldMatrix.copy(m);
    this.normalMatrix = new Matrix3().getNormalMatrix(m);
    this._rebuildGeometryCaches();
    this.correspondences = [];
  }

  setTransforms(localTransforms) {
    this.localTransforms = localTransforms.map((m) => m.clone());
    if (!this.localTransforms.length) this.localTransforms = [new Matrix4()];
    this.correspondences = [];
  }

  setSolverOptions(options) {
    this.solverOptions = { ...this.solverOptions, ...options };
    this.correspondences = [];
  }

  _rebuildGeometryCaches() {
    this.localVertexNormals = vertexNormals(this.positions, this.indices);
    this.worldVertexNormals = new Float64Array(this.localVertexNormals.length);
    for (let i = 0; i < this.localVertexNormals.length; i += 3) {
      const n = applyMatrixToNormal(this.worldMatrix, this.localVertexNormals[i], this.localVertexNormals[i + 1], this.localVertexNormals[i + 2]);
      this.worldVertexNormals[i] = n[0];
      this.worldVertexNormals[i + 1] = n[1];
      this.worldVertexNormals[i + 2] = n[2];
    }
    this.worldCentroids = this._worldCentroids();
    this.localCentroids = triangleCentroids(this.positions, this.indices);
    this.vertexTris = vertexTriangles(this.indices, this.positions.length / 3);
    this.edgeAdjacency = buildEdges(this.indices);
    if (!this.vertexNeighbours) {
      const nb = Array.from({ length: this.positions.length / 3 }, () => new Set());
      for (let t = 0; t < this.indices.length / 3; t++) {
        const a = this.indices[t * 3];
        const b = this.indices[t * 3 + 1];
        const c = this.indices[t * 3 + 2];
        nb[a].add(b); nb[a].add(c);
        nb[b].add(a); nb[b].add(c);
        nb[c].add(a); nb[c].add(b);
      }
      this.vertexNeighbours = nb.map((s) => [...s]);
    }
  }

  _worldCentroids() {
    const local = triangleCentroids(this.positions, this.indices);
    const out = new Float64Array(local.length);
    for (let t = 0; t < local.length / 3; t++) {
      const p = applyMatrixToPosition(this.worldMatrix, local[t * 3], local[t * 3 + 1], local[t * 3 + 2]);
      out[t * 3] = p[0];
      out[t * 3 + 1] = p[1];
      out[t * 3 + 2] = p[2];
    }
    return out;
  }

  refreshGeometryCaches() {
    this._rebuildGeometryCaches();
  }

  worldNormal(triangle) {
    const i0 = this.indices[triangle * 3] * 3;
    const i1 = this.indices[triangle * 3 + 1] * 3;
    const i2 = this.indices[triangle * 3 + 2] * 3;
    const ax = this.positions[i1] - this.positions[i0];
    const ay = this.positions[i1 + 1] - this.positions[i0 + 1];
    const az = this.positions[i1 + 2] - this.positions[i0 + 2];
    const bx = this.positions[i2] - this.positions[i0];
    const by = this.positions[i2 + 1] - this.positions[i0 + 1];
    const bz = this.positions[i2 + 2] - this.positions[i0 + 2];
    let nx = ay * bz - az * by;
    let ny = az * bx - ax * bz;
    let nz = ax * by - ay * bx;
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len; ny /= len; nz /= len;
    const n = applyMatrixToNormal(this.worldMatrix, nx, ny, nz);
    return n;
  }

  rebuildCorrespondence() {
    const solver = new SymmetrySolver(this.solverOptions);
    this.correspondences = [];
    for (let k = 1; k < this.localTransforms.length; k++) {
      const corr = solver.buildCorrespondence({
        positions: this.positions,
        indices: this.indices,
        matrixA: this.worldMatrix,
        symmetryTransform: this.localTransforms[k],
      });
      corr.transformIndex = k;
      this.correspondences.push(corr);
    }
    return this.correspondences;
  }

  // One sculpt dab. The direct footprint is applied to the actual touched surface;
  // each group member additionally maps that footprint through its correspondence.
  dab({
    center,
    radius,
    strength,
    brush = 'inflate',
    delta = [0, 0, 0],
    dedupPolicy = DEDUP_POLICIES.split,
    activeTransform = null,
  }) {
    if (!this.correspondences.length) this.rebuildCorrespondence();
    const nTri = this.indices.length / 3;
    const direct = [];
    const mirrored = [];
    const unmatchedTriangles = new Set();
    const matchedSourceTriangles = new Set();
    const perTransform = this.correspondences.map(() => ({ samples: 0, unmatched: 0, targets: new Set() }));
    const r2 = radius * radius;

    for (let t = 0; t < nTri; t++) {
      const dx = this.worldCentroids[t * 3] - center[0];
      const dy = this.worldCentroids[t * 3 + 1] - center[1];
      const dz = this.worldCentroids[t * 3 + 2] - center[2];
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 > r2) continue;
      const falloff = Math.pow(1 - Math.sqrt(d2) / radius, 2);
      if (falloff <= 0) continue;
      const dir = brush === 'grab'
        ? [delta[0], delta[1], delta[2]]
        : this.worldNormal(t);
      direct.push({
        triangle: t,
        sourceTriangle: t,
        weight: falloff,
        origin: 'direct',
        direction: dir,
        action: 0,
      });
      for (let k = 0; k < this.correspondences.length; k++) {
        const corr = this.correspondences[k];
        const rec = corr.records[t];
        if (!rec || !rec.valid) {
          unmatchedTriangles.add(t);
          perTransform[k].unmatched++;
          continue;
        }
        matchedSourceTriangles.add(t);
        perTransform[k].samples++;
        perTransform[k].targets.add(rec.targetTriangle);
        let mdir;
        if (brush === 'grab') {
          mdir = applyMatrixToVector(corr.matrix, delta[0], delta[1], delta[2]);
        } else {
          mdir = this.worldNormal(rec.targetTriangle);
        }
        mirrored.push({
          triangle: rec.targetTriangle,
          sourceTriangle: t,
          weight: falloff * (0.35 + 0.65 * (rec.confidence ?? 0)),
          origin: 'mirrored',
          direction: mdir,
          action: k + 1,
          point: rec.point,
          bary: rec.bary,
          distance: rec.distance,
          normalAngle: rec.normalAngle,
        });
      }
    }

    const samples = direct.concat(mirrored);
    const dedup = dedupSamples(samples, dedupPolicy);

    // `center` is a world-space point (from the picking ray); symmetry transforms are
    // applied in world space through the correspondence matrix M = A · T · A⁻¹.
    const directCentre = [center[0], center[1], center[2]];
    const centres = [directCentre];
    for (const corr of this.correspondences) {
      centres.push(applyMatrixToPosition(corr.matrix, center[0], center[1], center[2]));
    }
    // A dab is anchored to the surface it was painted on. Vertices on the far side of a
    // thin wall are spatially close but face the opposite way, so they are excluded by
    // normal agreement with the stroke direction (inflate/grab) rather than by distance.
    let strokeNormal = [0, 0, 0];
    let strokeNormalValid = false;
    if (brush !== 'smooth') {
      let bestD = Infinity;
      for (let t = 0; t < this.indices.length / 3; t++) {
        const dx = this.worldCentroids[t * 3] - directCentre[0];
        const dy = this.worldCentroids[t * 3 + 1] - directCentre[1];
        const dz = this.worldCentroids[t * 3 + 2] - directCentre[2];
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < bestD) { bestD = d2; strokeNormal = this.worldNormal(t); strokeNormalValid = true; }
      }
    }
    if (brush === 'grab' && Math.hypot(delta[0], delta[1], delta[2]) > 1e-9) {
      const len = Math.hypot(delta[0], delta[1], delta[2]);
      strokeNormal = [delta[0] / len, delta[1] / len, delta[2] / len];
      strokeNormalValid = true;
    }
    const facesStroke = (v) => {
      if (!strokeNormalValid) return true;
      return (
        this.worldVertexNormals[v * 3] * strokeNormal[0] +
        this.worldVertexNormals[v * 3 + 1] * strokeNormal[1] +
        this.worldVertexNormals[v * 3 + 2] * strokeNormal[2] > 0.16
      );
    };

    // Decide which physical vertices each action may displace. Direct: all vertices near
    // the dab centre. Mirrored action k: vertices belonging to the target triangles that
    // the correspondence actually reached, so a local mirror patch edits only its real
    // counterpart and never the whole other side.
    const directVerts = new Set();
    const nVerts = this.positions.length / 3;
    const vertWorld = new Float64Array(nVerts * 3);
    for (let v = 0; v < nVerts; v++) {
      const p = applyMatrixToPosition(this.worldMatrix, this.positions[v * 3], this.positions[v * 3 + 1], this.positions[v * 3 + 2]);
      vertWorld[v * 3] = p[0]; vertWorld[v * 3 + 1] = p[1]; vertWorld[v * 3 + 2] = p[2];
    }
    const r2v = radius * radius;
    for (let v = 0; v < nVerts; v++) {
      const dx = vertWorld[v * 3] - directCentre[0];
      const dy = vertWorld[v * 3 + 1] - directCentre[1];
      const dz = vertWorld[v * 3 + 2] - directCentre[2];
      if (dx * dx + dy * dy + dz * dz <= r2v && facesStroke(v)) directVerts.add(v);
    }

    const targetVertsPerAction = this.correspondences.map(() => new Set());
    const directVertexCount = new Set();
    const targetVertexCount = new Set();
    for (const s of dedup.kept) {
      const i0 = this.indices[s.triangle * 3];
      const i1 = this.indices[s.triangle * 3 + 1];
      const i2 = this.indices[s.triangle * 3 + 2];
      if (s.origin === 'direct' || s.origin === 'merged') {
        for (const v of [i0, i1, i2]) { directVertexCount.add(v); if (facesStroke(v)) directVerts.add(v); }
      } else {
        const set = targetVertsPerAction[(s.action ?? 1) - 1];
        if (set) for (const v of [i0, i1, i2]) set.add(v);
        for (const v of [i0, i1, i2]) targetVertexCount.add(v);
      }
    }
    for (const v of directVertexCount) targetVertexCount.delete(v);

    const before = new Float32Array(this.positions.length);
    before.set(this.positions);

    let maxDisplacement = 0;
    const touched = new Set();
    const invWorld = this.worldMatrix.clone().invert().elements;
    const falloffAt = (v, centre) => {
      const d = Math.hypot(vertWorld[v * 3] - centre[0], vertWorld[v * 3 + 1] - centre[1], vertWorld[v * 3 + 2] - centre[2]);
      if (d > radius) return 0;
      return Math.pow(1 - d / radius, 2);
    };

    // Expand each mirrored vertex set by one topological ring so the propagated bump has
    // the same smooth falloff as the direct side even when the two sides tessellate
    // differently; the spatial falloff still limits it to the dab radius.
    const growRing = (set, rings = 1) => {
      for (let r = 0; r < rings; r++) {
        const add = [];
        for (const v of set) {
          for (const nb of this.vertexNeighbours[v]) if (!set.has(nb)) add.push(nb);
        }
        for (const v of add) set.add(v);
      }
      return set;
    };
    const actionSets = targetVertsPerAction.map((s) => growRing(s));

    const applyVertex = (v, dir, weight) => {
      const mag = weight * Math.abs(strength);
      if (mag < 1e-8) return;
      const sign = Math.sign(strength) || 1;
      let wx, wy, wz;
      if (brush === 'smooth') {
        let sx = 0, sy = 0, sz = 0, count = 0;
        for (const nb of this.vertexNeighbours[v]) {
          const p = applyMatrixToPosition(this.worldMatrix, this.positions[nb * 3], this.positions[nb * 3 + 1], this.positions[nb * 3 + 2]);
          sx += p[0]; sy += p[1]; sz += p[2]; count++;
        }
        if (!count) return;
        const k = weight * strength * 0.9;
        wx = (sx / count - vertWorld[v * 3]) * k;
        wy = (sy / count - vertWorld[v * 3 + 1]) * k;
        wz = (sz / count - vertWorld[v * 3 + 2]) * k;
      } else {
        wx = dir[0] * mag * sign;
        wy = dir[1] * mag * sign;
        wz = dir[2] * mag * sign;
      }
      const m = Math.hypot(wx, wy, wz);
      if (m > maxDisplacement) maxDisplacement = m;
      const lx = invWorld[0] * wx + invWorld[4] * wy + invWorld[8] * wz;
      const ly = invWorld[1] * wx + invWorld[5] * wy + invWorld[9] * wz;
      const lz = invWorld[2] * wx + invWorld[6] * wy + invWorld[10] * wz;
      this.positions[v * 3] += lx;
      this.positions[v * 3 + 1] += ly;
      this.positions[v * 3 + 2] += lz;
      touched.add(v);
    };

    // Deduplicated direct vertices: one displacement each, never doubled at the centre line.
    for (const v of directVerts) {
      const w = falloffAt(v, directCentre);
      if (w <= 0) continue;
      const dir = brush === 'grab'
        ? [delta[0], delta[1], delta[2]]
        : [this.worldVertexNormals[v * 3], this.worldVertexNormals[v * 3 + 1], this.worldVertexNormals[v * 3 + 2]];
      applyVertex(v, dir, w);
    }

    for (let k = 0; k < actionSets.length; k++) {
      const set = actionSets[k];
      const centre = centres[k + 1];
      const corr = this.correspondences[k];
      for (const v of set) {
        if (directVerts.has(v)) continue;
        if (!facesStroke(v)) continue;
        const w = falloffAt(v, centre);
        if (w <= 0) continue;
        let dir;
        if (brush === 'grab') {
          dir = applyMatrixToVector(corr.matrix, delta[0], delta[1], delta[2]);
        } else {
          dir = [this.worldVertexNormals[v * 3], this.worldVertexNormals[v * 3 + 1], this.worldVertexNormals[v * 3 + 2]];
        }
        applyVertex(v, dir, w);
      }
    }

    this._rebuildGeometryCaches();
    const report = {
      center: [...center],
      radius,
      strength,
      brush,
      directSamples: direct.length,
      mirroredSamples: mirrored.length,
      keptSamples: dedup.kept.length,
      droppedSamples: dedup.dropped.length,
      dedupPolicy,
      unmatchedSamples: unmatchedTriangles.size,
      unmatchedTriangles: [...unmatchedTriangles],
      matchedSourceTriangles: [...matchedSourceTriangles],
      perTransform: perTransform.map((p, i) => ({
        transformIndex: i + 1,
        samples: p.samples,
        unmatched: p.unmatched,
        targetCount: p.targets.size,
      })),
      targetVertices: [...targetVertexCount],
      directVertices: [...directVertexCount],
      touchedVertices: [...touched],
      maxDisplacement,
      positionsBefore: before,
    };
    this.lastStroke = report;
    this.strokeGeneration++;
    return report;
  }

  vertexWorldPosition(v) {
    return applyMatrixToPosition(this.worldMatrix, this.positions[v * 3], this.positions[v * 3 + 1], this.positions[v * 3 + 2]);
  }

  transformPointToWorld(transformIndex, p) {
    if (transformIndex === 0) return applyMatrixToPosition(this.worldMatrix, p[0], p[1], p[2]);
    const corr = this.correspondences[transformIndex - 1];
    if (!corr) return applyMatrixToPosition(this.worldMatrix, p[0], p[1], p[2]);
    return applyMatrixToPosition(corr.matrix, p[0], p[1], p[2]);
  }

  summary() {
    if (!this.correspondences.length) this.rebuildCorrespondence();
    return this.correspondences.map((c) => ({
      transformIndex: c.transformIndex,
      valid: c.validCount,
      strict: c.strictCount,
      unmatched: c.unmatchedCount,
      ambiguous: c.ambiguousCount,
      islands: c.islandCount,
      islandSizes: c.islandSizes,
      maxDist: c.maxDist,
    }));
  }

  // Per-vertex correspondence coverage for rendering. Matched where any active
  // transform has a valid partner, unmatched where the projection had no partner.
  vertexCorrespondenceMask() {
    if (!this.correspondences.length) this.rebuildCorrespondence();
    const nVerts = this.positions.length / 3;
    const matched = new Uint8Array(nVerts);
    const unmatched = new Uint8Array(nVerts);
    const confidence = new Float32Array(nVerts);
    for (const corr of this.correspondences) {
      for (let t = 0; t < this.indices.length / 3; t++) {
        const rec = corr.records[t];
        const i0 = this.indices[t * 3];
        const i1 = this.indices[t * 3 + 1];
        const i2 = this.indices[t * 3 + 2];
        if (rec && rec.valid) {
          for (const v of [i0, i1, i2]) {
            matched[v] = 1;
            confidence[v] = Math.max(confidence[v], rec.confidence ?? 0);
          }
        } else {
          for (const v of [i0, i1, i2]) unmatched[v] = 1;
        }
      }
    }
    for (let v = 0; v < nVerts; v++) if (matched[v]) unmatched[v] = 0;
    return { matched, unmatched, confidence };
  }

  exportCorrespondence() {
    if (!this.correspondences.length) this.rebuildCorrespondence();
    return {
      positions: Array.from(this.positions),
      indices: Array.from(this.indices),
      worldMatrix: this.worldMatrix.toArray(),
      localTransforms: this.localTransforms.map((m) => m.toArray()),
      transforms: this.correspondences.map((c) => ({
        transformIndex: c.transformIndex,
        matrix: c.matrix.toArray(),
        maxDist: c.maxDist,
        valid: c.validCount,
        strict: c.strictCount,
        unmatched: c.unmatchedCount,
        ambiguous: c.ambiguousCount,
        islands: c.islandCount,
        islandSizes: c.islandSizes,
        records: c.records.map((r) => (r ? {
          sourceTriangle: r.sourceTriangle,
          targetTriangle: r.targetTriangle,
          distance: r.distance,
          normalAngle: r.normalAngle,
          valid: r.valid,
          stage: r.stage,
          confidence: r.confidence,
          ambiguous: !!r.ambiguous,
        } : null)),
      })),
    };
  }
}

export function dedupSamples(samples, policy) {
  const groups = new Map();
  for (const s of samples) {
    const list = groups.get(s.triangle);
    if (list) list.push(s);
    else groups.set(s.triangle, [s]);
  }
  const kept = [];
  const dropped = [];
  for (const list of groups.values()) {
    if (list.length === 1) { kept.push(list[0]); continue; }
    if (policy === DEDUP_POLICIES.split) {
      const maxW = Math.max(...list.map((s) => s.weight));
      let sx = 0, sy = 0, sz = 0, sw = 0;
      for (const s of list) {
        sx += s.direction[0] * s.weight;
        sy += s.direction[1] * s.weight;
        sz += s.direction[2] * s.weight;
        sw += s.weight;
      }
      const len = Math.hypot(sx, sy, sz) || 1;
      kept.push({
        ...list[0],
        weight: maxW,
        direction: [sx / len, sy / len, sz / len],
        origin: 'merged',
        mergedFrom: list.length,
      });
      dropped.push(...list.slice(1));
    } else if (policy === DEDUP_POLICIES.direct) {
      const directSample = list.find((s) => s.origin === 'direct');
      const winner = directSample || list.reduce((a, b) => (b.weight > a.weight ? b : a));
      kept.push(winner);
      dropped.push(...list.filter((s) => s !== winner));
    } else {
      let winner = list[0];
      for (const s of list) if (s.weight > winner.weight) winner = s;
      kept.push(winner);
      dropped.push(...list.filter((s) => s !== winner));
    }
  }
  return { kept, dropped };
}

export { DEDUP_POLICIES };
