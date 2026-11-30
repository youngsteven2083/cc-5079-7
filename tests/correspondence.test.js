import { describe, it, expect } from 'vitest';
import { Matrix4 } from 'three';
import { buildAllModels, buildDenseBilateral, buildAsymmetricLocal, buildThinPlate, buildRadialBlossom } from '../src/core/models.js';
import { SymmetrySolver, buildSymmetricTransforms, DEDUP_POLICIES } from '../src/core/correspondence.js';
import { SculptEngine } from '../src/core/sculpt.js';
import { mirrorMatrix } from '../src/core/math.js';
import { triangleCentroids, transformPoints } from '../src/core/geometry.js';

function makeSolver(opts = {}) {
  return new SymmetrySolver({ normalTolerance: 0.5, maxDistanceFactor: 0.02, ...opts });
}

function correspondenceFor(model, transform, opts = {}) {
  const solver = makeSolver(opts);
  return solver.buildCorrespondence({
    positions: model.positions,
    indices: model.indices,
    matrixA: new Matrix4(),
    symmetryTransform: transform,
  });
}

describe('correspondence uses actual surface, not vertex index', () => {
  it('matches strongly across sides with different densities', () => {
    const model = buildDenseBilateral();
    const corr = correspondenceFor(model, mirrorMatrix([0, 0, 0], [1, 0, 0]));
    expect(corr.validCount / corr.nTri).toBeGreaterThan(0.9);
    // targets must land on the opposite side for left sources that were matched
    let opposite = 0;
    let checked = 0;
    const cen = corr.centroids;
    for (let t = 0; t < corr.nTri; t++) {
      const rec = corr.records[t];
      if (!rec || !rec.valid || Math.abs(cen[t * 3]) < 0.15) continue;
      checked++;
      if (Math.sign(cen[rec.targetTriangle * 3]) === -Math.sign(cen[t * 3])) opposite++;
    }
    expect(checked).toBeGreaterThan(400);
    expect(opposite / checked).toBeGreaterThan(0.97);
  });

  it('does not pair vertices by array position', () => {
    const model = buildDenseBilateral();
    const corr = correspondenceFor(model, mirrorMatrix([0, 0, 0], [1, 0, 0]));
    // the two sides have different vertex counts, so index pairing is impossible;
    // verified by checking targets are not simply "index + offset"
    let sameIndex = 0;
    for (let t = 0; t < corr.nTri; t++) {
      const rec = corr.records[t];
      if (rec && rec.valid && rec.targetTriangle === t) sameIndex++;
    }
    expect(sameIndex).toBe(0);
  });

  it('projects within tolerance (no false far matches)', () => {
    const model = buildDenseBilateral();
    const corr = correspondenceFor(model, mirrorMatrix([0, 0, 0], [1, 0, 0]));
    for (const rec of corr.records) {
      if (!rec || !rec.valid) continue;
      // grown matches use the (slightly looser) growth tolerance, strict ones the base
      expect(rec.distance).toBeLessThanOrEqual(corr.growDist + 1e-9);
      expect(rec.normalAngle).toBeLessThanOrEqual(0.5 * 1.0 + 1e-9);
    }
  });
});

describe('asymmetric model keeps correspondence local and visible', () => {
  it('finds mirror pairs only in the paired relief regions', () => {
    const model = buildAsymmetricLocal();
    const corr = correspondenceFor(model, mirrorMatrix([0, 0, 0], [1, 0, 0]), {
      normalTolerance: 0.55,
      maxDistanceFactor: 0.025,
    });
    const cen = corr.centroids;
    const nearGem = (x, z) => Math.hypot(Math.abs(x) - 0.62, z - 0.22) < 0.40;
    let gemSrc = 0;
    let gemMatched = 0;
    let offSrc = 0;
    let offMatched = 0;
    for (let t = 0; t < corr.nTri; t++) {
      if (cen[t * 3] >= 0) continue;
      const rec = corr.records[t];
      const matched = !!(rec && rec.valid);
      if (nearGem(cen[t * 3], cen[t * 3 + 2])) {
        gemSrc++;
        if (matched) gemMatched++;
      } else {
        offSrc++;
        if (matched) offMatched++;
      }
    }
    expect(gemMatched / gemSrc).toBeGreaterThan(0.35);
    expect(offMatched / offSrc).toBeLessThan(0.10);
  });

  it('reports unmatched points instead of silently copying', () => {
    const model = buildAsymmetricLocal();
    const corr = correspondenceFor(model, mirrorMatrix([0, 0, 0], [1, 0, 0]), {
      normalTolerance: 0.55,
      maxDistanceFactor: 0.025,
    });
    expect(corr.unmatchedCount).toBeGreaterThan(0.4 * corr.nTri);
    const engine = new SculptEngine({
      positions: new Float32Array(model.positions),
      indices: new Uint32Array(model.indices),
    });
    engine.setTransforms([new Matrix4(), mirrorMatrix([0, 0, 0], [1, 0, 0])]);
    engine.rebuildCorrespondence();
    const mask = engine.vertexCorrespondenceMask();
    let unmatchedVerts = 0;
    for (let v = 0; v < mask.unmatched.length; v++) if (mask.unmatched[v]) unmatchedVerts++;
    expect(unmatchedVerts).toBeGreaterThan(0.4 * (model.positions.length / 3));
  });
});

describe('thin structure never bleeds through to the opposite face', () => {
  it('keeps every matched target on the same face as the source', () => {
    const model = buildThinPlate();
    const corr = correspondenceFor(model, mirrorMatrix([0, 0, 0], [1, 0, 0]));
    const cen = corr.centroids;
    const norm = corr.normals;
    let top = 0;
    let checked = 0;
    for (let t = 0; t < corr.nTri; t++) {
      const rec = corr.records[t];
      if (!rec || !rec.valid) continue;
      checked++;
      const srcUp = norm[t * 3 + 1] > 0;
      const dstUp = norm[rec.targetTriangle * 3 + 1] > 0;
      if (srcUp === dstUp) top++;
    }
    expect(checked).toBeGreaterThan(1000);
    // allow a handful of rim-wall triangles where the wall normal has no strong Y sign
    expect(top / checked).toBeGreaterThan(0.995);
  });

  it('displaces only the painted face and its mirror on the same face', () => {
    const model = buildThinPlate();
    const engine = new SculptEngine({
      positions: new Float32Array(model.positions),
      indices: new Uint32Array(model.indices),
    });
    engine.setTransforms([new Matrix4(), mirrorMatrix([0, 0, 0], [1, 0, 0])]);
    engine.rebuildCorrespondence();
    const topY = 0.018;
    const rep = engine.dab({
      center: [-0.4, topY + 0.01, 0.1],
      radius: 0.2,
      strength: 0.03,
      brush: 'inflate',
    });
    const before = rep.positionsBefore;
    let bottomMoved = 0;
    let topMoved = 0;
    for (let v = 0; v < engine.positions.length / 3; v++) {
      const d = Math.hypot(
        engine.positions[v * 3] - before[v * 3],
        engine.positions[v * 3 + 1] - before[v * 3 + 1],
        engine.positions[v * 3 + 2] - before[v * 3 + 2]
      );
      if (d <= 1e-6) continue;
      if (engine.positions[v * 3 + 1] < 0) bottomMoved++;
      else topMoved++;
    }
    expect(topMoved).toBeGreaterThan(10);
    expect(bottomMoved).toBe(0);
  });
});

describe('off-centre symmetry plane', () => {
  it('matches about a shifted plane when the geometry is symmetric about it', () => {
    // A surface symmetric about x = 0 is not symmetric about x = 0.1. Matching about a
    // shifted plane must therefore drop, proving the plane is honoured rather than ignored.
    const model = buildDenseBilateral();
    const centred = correspondenceFor(model, mirrorMatrix([0, 0, 0], [1, 0, 0]));
    const shifted = correspondenceFor(model, mirrorMatrix([0.1, 0, 0], [1, 0, 0]));
    expect(centred.validCount).toBeGreaterThan(0.9 * centred.nTri);
    expect(shifted.validCount).toBeLessThan(0.5 * centred.validCount);
  });

  it('matches exactly when the model itself is shifted to match the plane', () => {
    const model = buildDenseBilateral();
    // model is symmetric about x = 0; translate it so it is symmetric about x = -0.1,
    // and declare the plane at x = -0.1
    const shiftedPositions = new Float32Array(model.positions);
    for (let i = 0; i < shiftedPositions.length; i += 3) shiftedPositions[i] -= 0.1;
    const solver = makeSolver();
    const corr = solver.buildCorrespondence({
      positions: shiftedPositions,
      indices: model.indices,
      matrixA: new Matrix4(),
      symmetryTransform: mirrorMatrix([-0.1, 0, 0], [1, 0, 0]),
    });
    expect(corr.validCount / corr.nTri).toBeGreaterThan(0.9);
  });
});

describe('duplicate action on the symmetry plane is deduplicated', () => {
  it('centre dab is not displaced twice', () => {
    const model = buildDenseBilateral();
    const engine = new SculptEngine({
      positions: new Float32Array(model.positions),
      indices: new Uint32Array(model.indices),
    });
    engine.setTransforms([new Matrix4(), mirrorMatrix([0, 0, 0], [1, 0, 0])]);
    engine.rebuildCorrespondence();
    // find a centre-plane surface point
    let centre = null;
    let bestX = Infinity;
    for (let t = 0; t < engine.indices.length / 3; t++) {
      const x = engine.worldCentroids[t * 3];
      const y = engine.worldCentroids[t * 3 + 1];
      if (y < 0.3 || y > 0.5) continue;
      if (Math.abs(x) < bestX) {
        bestX = Math.abs(x);
        centre = [engine.worldCentroids[t * 3], y, engine.worldCentroids[t * 3 + 2]];
      }
    }
    expect(centre).not.toBeNull();
    const rep = engine.dab({ center: centre, radius: 0.25, strength: 0.03, brush: 'inflate', dedupPolicy: DEDUP_POLICIES.split });
    expect(rep.droppedSamples).toBeGreaterThan(0);
    expect(rep.maxDisplacement).toBeLessThan(0.03 * 1.05);
    const before = rep.positionsBefore;
    // no vertex on the plane moves more than a single dab's strength
    let maxOnPlane = 0;
    for (let v = 0; v < engine.positions.length / 3; v++) {
      if (Math.abs(before[v * 3]) > 0.01) continue;
      const d = Math.hypot(
        engine.positions[v * 3] - before[v * 3],
        engine.positions[v * 3 + 1] - before[v * 3 + 1],
        engine.positions[v * 3 + 2] - before[v * 3 + 2]
      );
      maxOnPlane = Math.max(maxOnPlane, d);
    }
    expect(maxOnPlane).toBeLessThan(0.03 * 1.05);
  });

  it('dedup policies all yield a single owner per target triangle', () => {
    const model = buildDenseBilateral();
    for (const policy of Object.values(DEDUP_POLICIES)) {
      const engine = new SculptEngine({
        positions: new Float32Array(model.positions),
        indices: new Uint32Array(model.indices),
      });
      engine.setTransforms([new Matrix4(), mirrorMatrix([0, 0, 0], [1, 0, 0])]);
      engine.rebuildCorrespondence();
      const rep = engine.dab({ center: [0, 0.45, 0], radius: 0.2, strength: 0.03, dedupPolicy: policy });
      expect(rep.keptSamples + rep.droppedSamples).toBe(rep.directSamples + rep.mirroredSamples);
      expect(rep.maxDisplacement).toBeLessThanOrEqual(0.03 * 1.05);
    }
  });
});

describe('object transform is applied in the symmetry frame', () => {
  it('object rotation and scale do not break correspondence', () => {
    const model = buildDenseBilateral();
    const world = new Matrix4().makeRotationY(Math.PI / 5);
    world.multiply(new Matrix4().makeScale(1.4, 1.4, 1.4));
    const solver = makeSolver();
    const corr = solver.buildCorrespondence({
      positions: model.positions,
      indices: model.indices,
      matrixA: world,
      symmetryTransform: mirrorMatrix([0, 0, 0], [1, 0, 0]),
    });
    expect(corr.validCount / corr.nTri).toBeGreaterThan(0.9);
  });

  it('displacement in local space matches world-space intent', () => {
    const model = buildDenseBilateral();
    const world = new Matrix4().makeRotationY(Math.PI / 4);
    const engine = new SculptEngine({
      positions: new Float32Array(model.positions),
      indices: new Uint32Array(model.indices),
      worldMatrix: world,
    });
    engine.setTransforms([new Matrix4(), mirrorMatrix([0, 0, 0], [1, 0, 0])]);
    engine.rebuildCorrespondence();
    const centre = engine.vertexWorldPosition(0);
    const rep = engine.dab({
      center: [centre[0], centre[1] + 0.01, centre[2]],
      radius: 0.2,
      strength: 0.03,
      brush: 'inflate',
    });
    expect(rep.maxDisplacement).toBeGreaterThan(0);
    expect(rep.maxDisplacement).toBeLessThanOrEqual(0.03 * 1.05);
  });
});

describe('radial symmetry has real surface correspondence', () => {
  it('finds rotating partners and applies them', () => {
    const model = buildDenseBilateral();
    const tipo = buildSymmetricTransforms('radial', { axis: [0, 1, 0], order: 4, origin: [0, 0, 0] });
    expect(tipo.length).toBe(3);
    const engine = new SculptEngine({
      positions: new Float32Array(model.positions),
      indices: new Uint32Array(model.indices),
    });
    engine.setTransforms([new Matrix4(), ...tipo]);
    engine.rebuildCorrespondence();
    const rep = engine.dab({
      center: [-0.5, 0.5, -0.4],
      radius: 0.2,
      strength: 0.03,
      brush: 'inflate',
    });
    expect(rep.mirroredSamples).toBeGreaterThan(0);
    expect(rep.directVertices.length).toBeGreaterThan(0);
    expect(rep.targetVertices.length).toBeGreaterThan(0);
  });
});

describe('four-fold model has real rotational correspondence', () => {
  it('matches across all 90 degree rotations of a 4-fold surface', () => {
    const model = buildRadialBlossom();
    const transforms = buildSymmetricTransforms('radial', { axis: [0, 1, 0], order: 4, origin: [0, 0, 0] });
    expect(transforms.length).toBe(3);
    for (const t of transforms) {
      const corr = correspondenceFor(model, t);
      // every rotation, including 90/270, must find partners (guards against a
      // transposed normal transform that only happens to work for 180 degrees)
      expect(corr.validCount / corr.nTri).toBeGreaterThan(0.9);
    }
  });
});

describe('stroke only edits declared region', () => {
  it('leaves distant vertices untouched', () => {
    const model = buildDenseBilateral();
    const engine = new SculptEngine({
      positions: new Float32Array(model.positions),
      indices: new Uint32Array(model.indices),
    });
    engine.setTransforms([new Matrix4(), mirrorMatrix([0, 0, 0], [1, 0, 0])]);
    engine.rebuildCorrespondence();
    const rep = engine.dab({ center: [-0.45, 0.5, -0.2], radius: 0.15, strength: 0.03, brush: 'inflate' });
    const before = rep.positionsBefore;
    const centre = rep.center;
    let farMoved = 0;
    for (let v = 0; v < engine.positions.length / 3; v++) {
      const d = Math.hypot(
        engine.positions[v * 3] - before[v * 3],
        engine.positions[v * 3 + 1] - before[v * 3 + 1],
        engine.positions[v * 3 + 2] - before[v * 3 + 2]
      );
      if (d <= 1e-6) continue;
      const p = engine.vertexWorldPosition(v);
      const distToStroke = Math.hypot(p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]);
      // mirrored partner is at the reflected location, still within ~radius of the mirror centre
      const mirroredDist = Math.hypot(p[0] + centre[0], p[1] - centre[1], p[2] - centre[2]);
      if (distToStroke > 0.15 * 1.6 && mirroredDist > 0.15 * 1.6) farMoved++;
    }
    expect(farMoved).toBe(0);
  });

  it('does not copy the whole side as a shortcut', () => {
    const model = buildDenseBilateral();
    const engine = new SculptEngine({
      positions: new Float32Array(model.positions),
      indices: new Uint32Array(model.indices),
    });
    engine.setTransforms([new Matrix4(), mirrorMatrix([0, 0, 0], [1, 0, 0])]);
    engine.rebuildCorrespondence();
    const rep = engine.dab({ center: [-0.45, 0.5, -0.2], radius: 0.12, strength: 0.03, brush: 'inflate' });
    const before = rep.positionsBefore;
    let movedVerts = 0;
    for (let v = 0; v < engine.positions.length / 3; v++) {
      const d = Math.hypot(
        engine.positions[v * 3] - before[v * 3],
        engine.positions[v * 3 + 1] - before[v * 3 + 1],
        engine.positions[v * 3 + 2] - before[v * 3 + 2]
      );
      if (d > 1e-6) movedVerts++;
    }
    const total = engine.positions.length / 3;
    expect(movedVerts).toBeLessThan(0.25 * total);
  });
});
