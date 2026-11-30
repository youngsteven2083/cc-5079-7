import { Matrix4 } from 'three';
import { TriangleBVH } from './bvh.js';
import {
  buildEdges,
  computeBbox,
  interpolateNormalAt,
  transformNormals,
  transformPoints,
  triangleAreas,
  triangleCentroids,
  triangleNormals,
  vertexNormals,
} from './geometry.js';
import { applyMatrixToNormal, mirrorMatrix, rotationMatrix } from './math.js';

export const DEDUP_POLICIES = Object.freeze({
  strongest: 'strongest-weight-wins',
  direct: 'direct-stroke-wins',
  split: 'split-half-to-each-side',
});

export const DEFAULT_OPTIONS = Object.freeze({
  normalTolerance: 0.5,
  maxDistanceFactor: 0.02,
  growthDistanceFactor: 1.15,
  growthNormalFactor: 1.0,
  minNeighbourSupport: 0.34,
  growthHops: 2,
  useTopology: true,
  // 'spatial': geometric BVH projection + normal + neighbour support (default).
  // 'topology': only explicitly supplied pairs are admitted; every face without a
  // declared partner stays unmatched, even if a spatially close pseudo-partner exists.
  strategy: 'spatial',
  dedup: DEDUP_POLICIES.strongest,
});

const IDENTITY = new Matrix4().elements;

export class SymmetrySolver {
  constructor(options = {}) {
    this.options = { ...DEFAULT_OPTIONS, ...options };
  }

  // One correspondence per non-identity symmetry transform. Matching is geometric:
  // mirrored triangle centroid is projected on the actual surface, then validated by
  // distance, normal agreement and topology-derived support. Vertex indices are never
  // used to pair sides, so differing densities are fine.
  buildCorrespondence({ positions, indices, matrixA, symmetryTransform, topologyPairs = null }) {
    const opts = this.options;
    const useTopologyStrategy = opts.strategy === 'topology';
    if (useTopologyStrategy && !topologyPairs) {
      throw new Error("strategy 'topology' requires an explicit topologyPairs table");
    }
    const nTri = indices.length / 3;
    const invA = matrixA.clone().invert();
    const M = matrixA.clone().multiply(symmetryTransform).multiply(invA);

    const world = transformPoints(positions, matrixA);
    const centro = triangleCentroids(world, indices);
    const normals = triangleNormals(world, indices);
    const smoothNormals = vertexNormals(world, indices);
    const areas = triangleAreas(world, indices);
    // Mirror the per-triangle centroids, not the per-vertex buffer: correspondences are
    // evaluated at surface-sample granularity.
    const mirrored = transformPoints(centro, M);
    const mirroredNormals = transformNormals(normals, M);

    const bbox = computeBbox(world);
    const diag = Math.hypot(...bbox.size) || 1;
    const maxDist = Math.max(opts.maxDistanceFactor * diag, 1e-7);
    const growDist = maxDist * opts.growthDistanceFactor;
    const growNormal = opts.normalTolerance * opts.growthNormalFactor;

    const bvh = new TriangleBVH(world, indices);
    const records = new Array(nTri).fill(null);

    for (let t = 0; t < nTri; t++) {
      const mx = mirrored[t * 3];
      const my = mirrored[t * 3 + 1];
      const mz = mirrored[t * 3 + 2];
      let hit;
      if (useTopologyStrategy) {
        const declared = topologyPairs[t];
        // No declared partner: leave the record empty so it is reported as a missing
        // correspondence, even though a spatially close triangle may exist nearby.
        if (declared === undefined || declared === null || declared < 0 || declared === t) continue;
        hit = bvh.closestPoint(mx, my, mz, growDist, (q) => q === declared);
        if (!hit) continue;
      } else {
        hit = bvh.closestPoint(mx, my, mz, growDist, (q) => q !== t);
      }
      if (!hit || hit.triangle === t) continue;
      const q = hit.triangle;
      const minBary = Math.min(hit.bary[0], hit.bary[1], hit.bary[2]);
      const interior = minBary >= 0.06;
      // Compare the mirrored query point against the actual hit location rather than the
      // target triangle's centroid; on a coarse opposite side the centroid is centimetres
      // away from where the surface truly is, which would falsely reject a valid partner.
      const targetNormal = interpolateNormalAt(smoothNormals, indices, q, hit.bary);
      const srcNormal = interpolateNormalAt(smoothNormals, indices, t, [1 / 3, 1 / 3, 1 / 3]);
      const srcNormalMirrored = applyMatrixToNormal(M, srcNormal[0], srcNormal[1], srcNormal[2]);
      const dot =
        srcNormalMirrored[0] * targetNormal[0] +
        srcNormalMirrored[1] * targetNormal[1] +
        srcNormalMirrored[2] * targetNormal[2];
      // `.distance` is the true point-to-surface projection distance; report it instead
      // of the centroid-to-centroid gap used purely for candidate ranking.
      const trueDistance = hit.dist;
      // Signed agreement: a valid mirror partner faces the same way in the target frame.
      // Opposite-facing surfaces (the far side of a thin plate) therefore fail matching.
      const normalAngle = Math.acos(Math.min(1, Math.max(-1, dot)));
      records[t] = {
        sourceTriangle: t,
        targetTriangle: q,
        distance: hit.dist,
        normalAngle,
        interior,
        orientationFlip: dot < 0,
        point: hit.point,
        bary: hit.bary,
        strict: hit.dist <= maxDist && normalAngle <= opts.normalTolerance,
        loose: hit.dist <= growDist && normalAngle <= growNormal,
        valid: false,
        stage: 'projected',
        neighbourSupport: 0,
        confidence: 0,
      };
    }

    const adjacency = buildEdges(indices);
    const strictCount = records.reduce((a, r) => a + (r && r.strict ? 1 : 0), 0);

    if (opts.useTopology) {
      // Topological support: a strict match is trusted only if its neighbours also
      // find nearby, roughly co-planar partners (guards against thin-wall bleed).
      for (let t = 0; t < nTri; t++) {
        const rec = records[t];
        if (!rec || !rec.strict) continue;
        const nbs = adjacency[t];
        if (!nbs.length) {
          rec.neighbourSupport = 1;
          rec.valid = true;
          rec.stage = 'strict';
          continue;
        }
        let ok = 0;
        for (const nb of nbs) {
          const rn = records[nb];
          if (!rn) continue;
          if (rn.targetTriangle === rec.targetTriangle) { ok++; continue; }
          const dx = centro[rn.targetTriangle * 3] - centro[rec.targetTriangle * 3];
          const dy = centro[rn.targetTriangle * 3 + 1] - centro[rec.targetTriangle * 3 + 1];
          const dz = centro[rn.targetTriangle * 3 + 2] - centro[rec.targetTriangle * 3 + 2];
          if (Math.hypot(dx, dy, dz) <= maxDist * 3) ok++;
        }
        rec.neighbourSupport = ok / nbs.length;
        rec.valid = rec.neighbourSupport >= opts.minNeighbourSupport;
        rec.stage = rec.valid ? 'strict' : 'weak-support';
      }

      // Topological region growth. Growing strictly within the source topology can merge
      // two separate mirrored patches that happen to be adjacent, so growth is also gated
      // by position: a grown candidate must sit within its own projection tolerance and
      // must agree in normal with its mirrored source.
      let frontier = [];
      for (let t = 0; t < nTri; t++) if (records[t] && records[t].valid) frontier.push(t);
      for (let hop = 0; hop < opts.growthHops && frontier.length; hop++) {
        const next = [];
        for (const t of frontier) {
          const rec = records[t];
          for (const nb of adjacency[t]) {
            const rn = records[nb];
            if (!rn || rn.valid || !rn.loose) continue;
            // no cross-patch growth
            if (rn.stage === 'projected' && rn.distance > maxDist && rn.normalAngle > opts.normalTolerance) continue;
            rn.valid = true;
            rn.stage = `grown-${hop + 1}`;
            rn.growthSource = t;
            rn.neighbourSupport = Math.max(rn.neighbourSupport, 0.5);
            next.push(nb);
          }
        }
        frontier = next;
      }
    } else {
      for (let t = 0; t < nTri; t++) {
        const rec = records[t];
        if (!rec) continue;
        rec.valid = rec.strict;
        rec.stage = rec.valid ? 'strict' : 'no-topology';
        rec.neighbourSupport = 1;
      }
    }

    for (let t = 0; t < nTri; t++) {
      const rec = records[t];
      if (!rec) continue;
      const distScore = Math.max(0, 1 - rec.distance / growDist);
      const normalScore = Math.max(0, 1 - rec.normalAngle / Math.max(growNormal, 1e-6));
      rec.confidence = rec.valid ? distScore * normalScore * (0.35 + 0.65 * rec.neighbourSupport) : 0;
    }

    const islands = this._islands(records, adjacency, nTri);

    const validMask = new Uint8Array(nTri);
    const targetMask = new Uint8Array(nTri);
    const confidence = new Float32Array(nTri);
    const targetToSource = new Map();
    const unmatched = [];
    let validCount = 0;
    for (let t = 0; t < nTri; t++) {
      const rec = records[t];
      if (rec && rec.valid) {
        validMask[t] = 1;
        targetMask[rec.targetTriangle] = 1;
        confidence[t] = rec.confidence;
        if (!targetToSource.has(rec.targetTriangle)) targetToSource.set(rec.targetTriangle, t);
        validCount++;
      } else if (rec) {
        unmatched.push({
          triangle: t,
          distance: rec.distance,
          normalAngle: rec.normalAngle,
          reason: rec.loose ? 'topology/rejected' : 'no-partner-within-tolerance',
        });
      } else {
        unmatched.push({ triangle: t, distance: Infinity, normalAngle: Infinity, reason: 'no-partner-within-tolerance' });
      }
    }

    // Ambiguity: for a thin structure the mirrored point can sit close to both the
    // intended face and the opposite face. Only count a genuine second sheet, not merely
    // a neighbouring triangle of the same surface.
    let ambiguousCount = 0;
    for (let t = 0; t < nTri; t++) {
      const rec = records[t];
      if (!rec || !rec.valid) continue;
      const alt = bvh.closestPoint(
        mirrored[t * 3], mirrored[t * 3 + 1], mirrored[t * 3 + 2], maxDist,
        (tri) => tri !== rec.targetTriangle && tri !== t
      );
      if (!alt) continue;
      const dx = centro[alt.triangle * 3] - centro[rec.targetTriangle * 3];
      const dy = centro[alt.triangle * 3 + 1] - centro[rec.targetTriangle * 3 + 1];
      const dz = centro[alt.triangle * 3 + 2] - centro[rec.targetTriangle * 3 + 2];
      if (Math.hypot(dx, dy, dz) < maxDist * 3) continue;
      const dot =
        mirroredNormals[t * 3] * normals[alt.triangle * 3] +
        mirroredNormals[t * 3 + 1] * normals[alt.triangle * 3 + 1] +
        mirroredNormals[t * 3 + 2] * normals[alt.triangle * 3 + 2];
      const angle = Math.acos(Math.min(1, Math.max(-1, dot)));
      if (angle <= opts.normalTolerance) {
        rec.ambiguous = true;
        ambiguousCount++;
      }
    }

    return {
      nTri,
      maxDist,
      growDist,
      diag,
      records,
      validMask,
      targetMask,
      confidence,
      targetToSource,
      unmatched,
      unmatchedCount: nTri - validCount,
      validCount,
      strictCount,
      ambiguousCount,
      adjacency,
      islands,
      islandCount: islands.count,
      islandSizes: islands.sizes,
      areas,
      centroids: centro,
      coordsWorld: world,
      normals,
      matrix: M,
      symmetryTransform,
      matrixA: matrixA.clone(),
      matrixAInverse: invA,
    };
  }

  _islands(records, adjacency, nTri) {
    const islandOf = new Int32Array(nTri).fill(-1);
    let count = 0;
    for (let t = 0; t < nTri; t++) {
      if (!records[t] || !records[t].valid || islandOf[t] !== -1) continue;
      const stack = [t];
      islandOf[t] = count;
      while (stack.length) {
        const f = stack.pop();
        for (const nb of adjacency[f]) {
          if (records[nb] && records[nb].valid && islandOf[nb] === -1) {
            islandOf[nb] = count;
            stack.push(nb);
          }
        }
      }
      count++;
    }
    const sizes = new Map();
    for (let t = 0; t < nTri; t++) {
      const id = islandOf[t];
      if (id < 0) continue;
      sizes.set(id, (sizes.get(id) || 0) + 1);
    }
    return {
      islandOf,
      count,
      sizes: [...sizes.entries()].map(([id, size]) => ({ id, size })).sort((a, b) => b.size - a.size),
    };
  }

  // Deduplicate target triangles touched by several symmetry actions of the same stroke.
  // Centre-plane samples are hit by both the direct dab and the mirrored dab.
  dedupSamples(samples, policy = this.options.dedup) {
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
        list.sort((a, b) => b.weight - a.weight || a.triangle - b.triangle);
        const primary = list[0];
        kept.push({ ...primary, weight: primary.weight * 0.5, dedup: 'split' });
        dropped.push({ ...primary, weight: primary.weight * 0.5, dedup: 'split' });
        for (let i = 1; i < list.length; i++) dropped.push(list[i]);
      } else if (policy === DEDUP_POLICIES.direct) {
        list.sort((a, b) => (a.origin === 'direct' ? 0 : 1) - (b.origin === 'direct' ? 0 : 1) || b.weight - a.weight);
        kept.push(list[0]);
        for (let i = 1; i < list.length; i++) dropped.push(list[i]);
      } else {
        list.sort((a, b) => b.weight - a.weight || a.triangle - b.triangle);
        kept.push(list[0]);
        for (let i = 1; i < list.length; i++) dropped.push(list[i]);
      }
    }
    return { kept, dropped, droppedCount: dropped.length, policy };
  }
}

export function buildSymmetricTransforms(mode, params = {}) {
  const origin = params.origin || [0, 0, 0];
  if (mode === 'none') return [];
  if (mode === 'mirror') return [mirrorMatrix(origin, params.normal || [1, 0, 0])];
  if (mode === 'radial') {
    const order = Math.max(2, Math.floor(params.order || 4));
    const axis = params.axis || [0, 1, 0];
    const out = [];
    for (let k = 1; k < order; k++) out.push(rotationMatrix(origin, axis, (2 * Math.PI * k) / order));
    return out;
  }
  throw new Error(`unknown symmetry mode: ${mode}`);
}
