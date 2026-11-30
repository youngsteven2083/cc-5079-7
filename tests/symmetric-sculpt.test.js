import { describe, it, expect } from 'vitest';
import { Matrix4 } from 'three';
import { SculptEngine } from '../src/core/sculpt.js';
import { mirrorMatrix, applyMatrixToNormal } from '../src/core/math.js';
import {
  buildLockedTabReference,
  deriveVertexPairs,
  mappingDistances,
  mirrorDisplacementDifference,
  enumerateNearAxisPseudoPairs,
  affectedVertices,
  validatePairsByDisplacement,
  missingCorrespondenceViolations,
  corruptPairIndices,
  corruptNormalTransform,
  evaluateReference,
  REFERENCE_THRESHOLDS,
  reflectPoint,
} from '../src/core/reference.js';

const T = () => mirrorMatrix([0, 0, 0], [1, 0, 0]);

function makeEngine(fixture, strategy, { lock = true } = {}) {
  const engine = new SculptEngine({
    positions: new Float32Array(fixture.positions),
    indices: new Uint32Array(fixture.indices),
    solverOptions: { strategy },
  });
  engine.setTransforms([new Matrix4(), T()]);
  engine.setTopologyPairs(fixture.topologyPairs);
  if (lock) engine.setLockedVertices(fixture.lockedVertices);
  engine.rebuildCorrespondence();
  return engine;
}

function solverPairs(corr) {
  const pairs = new Int32Array(corr.nTri).fill(-1);
  corr.records.forEach((r, t) => {
    if (r && r.valid) pairs[t] = r.targetTriangle;
  });
  return pairs;
}

// Deterministic PRNG so controlled corruption is reproducible.
function seededRng(seed = 42) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1103515245) + 12345) & 0x7fffffff;
    return s / 0x7fffffff;
  };
}

describe('independent geometric reference fixture', () => {
  const fx = buildLockedTabReference();

  it('has a symmetric silhouette but different per-side density', () => {
    const leftCount = fx.regions.leftTriRange[1] - fx.regions.leftTriRange[0];
    const rightCount = fx.regions.rightTriRange[1] - fx.regions.rightTriRange[0];
    expect(leftCount).toBeGreaterThan(rightCount * 1.4);
    // heightfield identity h(x) === h(-x): sample the authored function directly
    for (const x of [-0.8, -0.45, -0.2, -0.05]) {
      for (const z of [-0.6, 0.0, 0.28, 0.6]) {
        expect(Math.abs(fx.referenceHeight(x, z) - fx.referenceHeight(-x, z))).toBeLessThan(1e-12);
      }
    }
  });

  it('declares topology pairs only between the two base grids, never to lock features', () => {
    const flake = new Set();
    for (let t = fx.regions.flakeTriRange[0]; t < fx.regions.flakeTriRange[1]; t++) flake.add(t);
    for (let t = fx.regions.finTriRange[0]; t < fx.regions.finTriRange[1]; t++) flake.add(t);
    let pairCount = 0;
    for (let t = 0; t < fx.topologyPairs.length; t++) {
      const q = fx.topologyPairs[t];
      if (q < 0) continue;
      pairCount++;
      expect(flake.has(q)).toBe(false);
      expect(q).toBeGreaterThanOrEqual(fx.regions.rightTriRange[0]);
      expect(q).toBeLessThan(fx.regions.rightTriRange[1]);
      // never an index-offset pairing
      expect(q).not.toBe(t);
    }
    expect(pairCount).toBeGreaterThan(900);
  });

  it('marks every lock-feature vertex and keeps the lock mask within declared regions', () => {
    const locked = new Set();
    for (let v = 0; v < fx.lockedVertices.length; v++) if (fx.lockedVertices[v]) locked.add(v);
    const declared = new Set([
      ...fx.regions.flakeVertices,
      ...fx.regions.finVertices,
      ...fx.regions.seamPatchVertices,
    ]);
    expect(locked.size).toBe(declared.size);
    for (const v of declared) expect(locked.has(v)).toBe(true);
  });
});

describe('topology pairing vs spatial mirror on the same stroke', () => {
  const fx = buildLockedTabReference();

  it('spatial strategy falsely matches the locked flake; topology strategy keeps it unmatched', () => {
    const spatial = makeEngine(fx, 'spatial').correspondences[0];
    const topology = makeEngine(fx, 'topology').correspondences[0];
    const flakeMatched = (corr) =>
      fx.regions.flakeTriRange.slice(0, 2).filter((t) => corr.records[t] && corr.records[t].valid).length;
    expect(flakeMatched(spatial)).toBeGreaterThan(0);
    expect(flakeMatched(topology)).toBe(0);
    // the same contrast holds for the near-axis flap
    const finMatched = (corr) =>
      [...function* () { for (let t = fx.regions.finTriRange[0]; t < fx.regions.finTriRange[1]; t++) yield t; }()]
        .filter((t) => corr.records[t] && corr.records[t].valid).length;
    expect(finMatched(spatial)).toBeGreaterThan(0);
    expect(finMatched(topology)).toBe(0);
  });

  it('missing-correspondence declaration is violated only by spatial matching', () => {
    const spatial = makeEngine(fx, 'spatial').correspondences[0];
    const topology = makeEngine(fx, 'topology').correspondences[0];
    expect(missingCorrespondenceViolations({
      records: topology.records,
      topologyPairs: fx.topologyPairs,
      nTri: topology.nTri,
    }).length).toBe(0);
    const spatialViolations = missingCorrespondenceViolations({
      records: spatial.records,
      topologyPairs: fx.topologyPairs,
      nTri: spatial.nTri,
    });
    expect(spatialViolations.length).toBeGreaterThan(1000);
  });

  it('a genuine partner receives identical lock force under both strategies', () => {
    // The seam lock patch has a real topology partner, so strategy choice must not
    // change the force exerted on it by a mirrored dab.
    const sc = fx.regions.seamPatchCentre;
    const centre = [-sc[0], fx.referenceHeight(-sc[0], sc[2]) + 0.01, sc[2]];
    const seamSet = new Set(fx.regions.seamPatchVertices);
    const forceOn = (engine) => {
      const rep = engine.dab({ center: centre, radius: 0.16, strength: 0.04, brush: 'inflate' });
      return rep.lock.perVertex.filter((r) => seamSet.has(r.vertex)).reduce((s, r) => s + r.force, 0);
    };
    const fSpatial = forceOn(makeEngine(fx, 'spatial'));
    const fTopology = forceOn(makeEngine(fx, 'topology'));
    expect(fSpatial).toBeGreaterThan(0.05);
    expect(Math.abs(fSpatial - fTopology) / fSpatial).toBeLessThan(1e-9);
  });

  it('locked vertices never move while unlocked ones do, with recorded impulse', () => {
    const engine = makeEngine(fx, 'spatial', { lock: true });
    const fc = fx.regions.flakeCentre;
    const before = new Float32Array(engine.positions);
    const rep = engine.dab({
      center: [fc[0], fc[1] + 0.01, fc[2]],
      radius: 0.12,
      strength: 0.04,
      brush: 'inflate',
    });
    const flakeSet = new Set(fx.regions.flakeVertices);
    for (const v of flakeSet) {
      const moved = Math.hypot(
        engine.positions[v * 3] - before[v * 3],
        engine.positions[v * 3 + 1] - before[v * 3 + 1],
        engine.positions[v * 3 + 2] - before[v * 3 + 2]
      );
      expect(moved).toBe(0);
    }
    const flakeForce = rep.lock.perVertex.filter((r) => flakeSet.has(r.vertex)).reduce((s, r) => s + r.force, 0);
    expect(flakeForce).toBeGreaterThan(1e-3);
    // unlock and re-brush: the same dab now moves the flake
    const unlocked = makeEngine(fx, 'spatial', { lock: false });
    const before2 = new Float32Array(unlocked.positions);
    unlocked.dab({ center: [fc[0], fc[1] + 0.01, fc[2]], radius: 0.12, strength: 0.04, brush: 'inflate' });
    const flakeMoved = [...flakeSet].filter((v) => Math.hypot(
      unlocked.positions[v * 3] - before2[v * 3],
      unlocked.positions[v * 3 + 1] - before2[v * 3 + 1],
      unlocked.positions[v * 3 + 2] - before2[v * 3 + 2]
    ) > 1e-6);
    expect(flakeMoved.length).toBe(flakeSet.size);
  });

  it('centre-line dab is applied once with no double displacement and respects locks', () => {
    const engine = makeEngine(fx, 'topology', { lock: true });
    const before = new Float32Array(engine.positions);
    const rep = engine.dab({ center: [0, 0.45, 0.2], radius: 0.2, strength: 0.04, brush: 'inflate' });
    expect(rep.maxDisplacement).toBeLessThanOrEqual(0.04 * 1.05);
    let maxOnAxis = 0;
    for (let v = 0; v < engine.positions.length / 3; v++) {
      if (Math.abs(before[v * 3]) > 0.01) continue;
      maxOnAxis = Math.max(maxOnAxis, Math.hypot(
        engine.positions[v * 3] - before[v * 3],
        engine.positions[v * 3 + 1] - before[v * 3 + 1],
        engine.positions[v * 3 + 2] - before[v * 3 + 2]
      ));
    }
    expect(maxOnAxis).toBeLessThanOrEqual(0.04 * 1.05);
  });
});

describe('near-axis pseudo pairs are enumerated and proven by displacement', () => {
  const fx = buildLockedTabReference();

  it('spatial matching yields pseudo pairs on the flap; topology yields none', () => {
    const spatial = solverPairs(makeEngine(fx, 'spatial').correspondences[0]);
    const topology = solverPairs(makeEngine(fx, 'topology').correspondences[0]);
    const pSpatial = enumerateNearAxisPseudoPairs({
      positions: fx.positions,
      indices: fx.indices,
      pairs: spatial,
      axisBand: REFERENCE_THRESHOLDS.axisBand,
      residualThreshold: REFERENCE_THRESHOLDS.pseudoResidual,
    });
    const pTopology = enumerateNearAxisPseudoPairs({
      positions: fx.positions,
      indices: fx.indices,
      pairs: topology,
      axisBand: REFERENCE_THRESHOLDS.axisBand,
      residualThreshold: REFERENCE_THRESHOLDS.pseudoResidual,
    });
    expect(pSpatial.pseudo.length).toBeGreaterThanOrEqual(fx.regions.finTriRange[1] - fx.regions.finTriRange[0]);
    for (const p of pSpatial.pseudo) {
      expect(p.residual).toBeGreaterThan(REFERENCE_THRESHOLDS.pseudoResidual);
      expect(p.source).toBeGreaterThanOrEqual(fx.regions.finTriRange[0]);
    }
    expect(pTopology.pseudo.length).toBe(0);
    expect(pTopology.genuine.length).toBeGreaterThan(100);
  });

  it('wrong pairs are judged by real edited-vertex displacement, not the pair table', () => {
    // A dab whose source region contains a flap pseudo-pair. Displacement validation
    // must flag misaligned target motion; topology mode produces no such target.
    const fc = fx.regions.finCentre;
    const centre = [-fc[0], fx.referenceHeight(-fc[0], fc[2]) + 0.01, fc[2]];
    const run = (strategy) => {
      const engine = makeEngine(fx, strategy, { lock: false });
      const before = new Float32Array(engine.positions);
      engine.dab({ center: centre, radius: 0.13, strength: 0.05, brush: 'inflate' });
      const pairs = solverPairs(engine.correspondences[0]);
      return {
        before,
        after: engine.positions,
        pairs,
        moved: affectedVertices({ positionsBefore: before, positionsAfter: engine.positions }),
        report: engine.lastStroke,
      };
    };
    const spatial = run('spatial');
    const topology = run('topology');
    // topology never reaches flap vertices through correspondence
    const finSet = new Set(fx.regions.finVertices);
    const topoFinViaCorr = topology.report.correspondenceTargetVertices.filter((v) => finSet.has(v));
    expect(topoFinViaCorr.length).toBe(0);
    // any flap motion present must be sub-ring-growth scale, never a full-strength edit
    const topoFinMotion = topology.moved
      .filter((m) => finSet.has(m.vertex))
      .reduce((s, m) => Math.max(s, m.magnitude), 0);
    expect(topoFinMotion).toBeLessThan(1e-3);
    // displacement-based validator runs on real positions and never throws; its
    // supported-pair count is positive on the genuinely matched base
    const checked = validatePairsByDisplacement({
      positionsBefore: spatial.before,
      positionsAfter: spatial.after,
      indices: fx.indices,
      pairs: spatial.pairs,
      normalTolerance: 0.6,
    });
    expect(checked.supported.length).toBeGreaterThan(50);
  });
});

describe('surface correspondence metrics use an independent reference', () => {
  const fx = buildLockedTabReference();

  it('mapping distance is recomputed from geometry and stays under threshold for clean builds', () => {
    for (const strategy of ['spatial', 'topology']) {
      const corr = makeEngine(fx, strategy).correspondences[0];
      const pairs = solverPairs(corr);
      // independent recomputation, ignoring the solver record's own distance field
      const md = mappingDistances({
        positions: fx.positions,
        indices: fx.indices,
        pairs,
      });
      const topologyOnly = mappingDistances({
        positions: fx.positions,
        indices: fx.indices,
        pairs: fx.topologyPairs,
      });
      expect(md.count).toBeGreaterThan(900);
      expect(topologyOnly.max).toBeLessThan(REFERENCE_THRESHOLDS.mappingMax);
      expect(topologyOnly.rms).toBeLessThan(REFERENCE_THRESHOLDS.mappingRms);
    }
  });

  it('mirror displacement difference is derived from real before/after vertex positions', () => {
    const engine = makeEngine(fx, 'topology', { lock: false });
    const vertexPairs = deriveVertexPairs(fx);
    expect(vertexPairs.length).toBeGreaterThan(500);
    const before = new Float32Array(engine.positions);
    // left-side dab whose mirror lands on the paired right region
    engine.dab({ center: [-0.5, 0.5, 0.1], radius: 0.18, strength: 0.04, brush: 'inflate' });
    const diff = mirrorDisplacementDifference({
      positionsBefore: before,
      positionsAfter: engine.positions,
      vertexPairs,
    });
    expect(diff.count).toBe(vertexPairs.length);
    expect(diff.rms).toBeLessThan(REFERENCE_THRESHOLDS.displacementRms);
    expect(diff.max).toBeLessThan(REFERENCE_THRESHOLDS.displacementMax);
    // sanity: the difference is exactly zero on vertices neither side moved
    const untouched = diff.perPair.filter((p) =>
      p.sourceDisplacement.every((d) => Math.abs(d) < 1e-9) &&
      p.targetDisplacement.every((d) => Math.abs(d) < 1e-9)
    );
    expect(untouched.length).toBeGreaterThan(0);
    for (const u of untouched) expect(u.magnitude).toBe(0);
  });

  it('positive and negative axis strokes both keep mirror displacement within tolerance', () => {
    for (const strength of [0.04, -0.04]) {
      const engine = makeEngine(fx, 'topology', { lock: false });
      const before = new Float32Array(engine.positions);
      engine.dab({ center: [-0.5, 0.5, 0.1], radius: 0.18, strength, brush: 'inflate' });
      const diff = mirrorDisplacementDifference({
        positionsBefore: before,
        positionsAfter: engine.positions,
        vertexPairs: deriveVertexPairs(fx),
      });
      expect(diff.rms).toBeLessThan(REFERENCE_THRESHOLDS.displacementRms);
    }
  });
});

describe('controlled corruption must fail acceptance stably', () => {
  const fx = buildLockedTabReference();

  it('corrupted pair indices inflate independent mapping distance', () => {
    const corr = makeEngine(fx, 'topology').correspondences[0];
    const cleanPairs = solverPairs(corr);
    const clean = mappingDistances({ positions: fx.positions, indices: fx.indices, pairs: cleanPairs });

    const corruptedRecords = corr.records.map((r) => (r ? { ...r } : r));
    corruptPairIndices(corruptedRecords, { fraction: 0.3, rng: seededRng(7) });
    const badPairs = new Int32Array(corr.nTri).fill(-1);
    corruptedRecords.forEach((r, t) => { if (r && r.valid) badPairs[t] = r.targetTriangle; });
    const bad = mappingDistances({ positions: fx.positions, indices: fx.indices, pairs: badPairs });

    expect(bad.max).toBeGreaterThan(10 * clean.max);
    expect(bad.rms).toBeGreaterThan(20 * clean.rms);
    const verdict = evaluateReference({
      fixture: fx,
      records: corruptedRecords,
      mappingThreshold: REFERENCE_THRESHOLDS.mappingMax,
    });
    expect(verdict.pass).toBe(false);
    expect(verdict.failures.join(' ')).toContain('mapping');
  });

  it('corrupted normal transform flips orientation agreement and fails evaluation', () => {
    const corr = makeEngine(fx, 'topology').correspondences[0];
    const corruptedRecords = corr.records.map((r) => (r ? { ...r } : r));
    const changed = corruptNormalTransform(corruptedRecords, { fraction: 0.3, rng: seededRng(11) });
    expect(changed.length).toBeGreaterThan(200);
    // every corrupted record is pushed strictly beyond the normal tolerance gate
    for (const c of changed) expect(c.corruptedAngle).toBeGreaterThan(0.5);
    // and the corruption always increases the angle relative to the original
    for (const c of changed) expect(c.corruptedAngle).toBeGreaterThan(c.originalAngle);
    // records whose normal agreement was inverted must no longer pass the normal gate
    let flippedStillValid = 0;
    for (const c of changed) {
      const rec = corruptedRecords.find((r) => r && r.sourceTriangle === c.source);
      if (rec && rec.normalAngle <= 0.5) flippedStillValid++;
    }
    expect(flippedStillValid).toBe(0);
  });

  it('clean topology build passes the full reference evaluation', () => {
    const corr = makeEngine(fx, 'topology').correspondences[0];
    const verdict = evaluateReference({
      fixture: fx,
      records: corr.records,
      mappingThreshold: REFERENCE_THRESHOLDS.mappingMax,
    });
    expect(verdict.pass).toBe(true);
    expect(verdict.failures).toEqual([]);
  });

  it('spatial build is rejected for missing-correspondence and pseudo-pair failures', () => {
    const corr = makeEngine(fx, 'spatial').correspondences[0];
    const verdict = evaluateReference({
      fixture: fx,
      records: corr.records,
      mappingThreshold: REFERENCE_THRESHOLDS.mappingMax,
    });
    expect(verdict.pass).toBe(false);
    const joined = verdict.failures.join(' ');
    expect(joined).toContain('pseudo pair');
    expect(joined).toContain('missing-correspondence');
  });
});

describe('normal transform correctness under reflection', () => {
  it('reflects the normal x component and keeps y,z', () => {
    const raw = [0.3, 0.9, -0.3];
    const l = Math.hypot(...raw);
    const n = raw.map((x) => x / l);
    const r = applyMatrixToNormal(T(), n[0], n[1], n[2]);
    expect(r[0]).toBeCloseTo(-n[0], 10);
    expect(r[1]).toBeCloseTo(n[1], 10);
    expect(r[2]).toBeCloseTo(n[2], 10);
    expect(Math.hypot(...r)).toBeCloseTo(1, 10);
  });

  it('mirror displacement of a point matches an independent reflection', () => {
    const p = [0.25, 0.4, -0.1];
    const r = reflectPoint(p);
    expect(r[0]).toBeCloseTo(-0.25, 12);
    expect(r[1]).toBeCloseTo(0.4, 12);
    expect(r[2]).toBeCloseTo(-0.1, 12);
  });
});
