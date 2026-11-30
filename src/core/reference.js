// Independent geometric reference for symmetric-sculpt verification.
//
// The fixture built here is authored from scratch and does NOT reuse the production
// solver: topology pairs are derived from the two parametric grids, lock regions are
// declared explicitly, and every metric in this file is recomputed from raw geometry.
// Tests therefore judge the production pipeline against an independently derived
// reference instead of re-reading the solver's own correspondence table.

const clamp01 = (x) => Math.min(1, Math.max(0, x));

// Acceptance thresholds derived independently of the solver. They are loose enough to
// admit genuine projection error on a coarsely tessellated side but tight enough to
// reject the deliberately planted near-axis flap and any corrupted index/normal data.
export const REFERENCE_THRESHOLDS = Object.freeze({
  // Genuine cross-side pairs on this fixture project within the base strict tolerance.
  mappingMax: 0.032,
  mappingRms: 0.008,
  // Mirror displacement must agree within a small fraction of the brush strength (0.04).
  displacementRms: 0.004,
  displacementMax: 0.012,
  // Pseudo-pairs are flagged beyond this point-to-triangle residual.
  pseudoResidual: 0.02,
  axisBand: 0.2,
});

function smoothstep(e0, e1, x) {
  const t = clamp01((x - e0) / (e1 - e0));
  return t * t * (3 - 2 * t);
}

// Shared symmetric heightfield: hL(x, z) == hR(-x, z) by construction, so the base
// surface has an exactly symmetric silhouette on both sides.
function referenceHeight(x, z) {
  const ax = Math.abs(x);
  const dome = 0.42 * Math.pow(Math.max(0, 1 - (ax / 1.05) ** 2 - (z / 0.95) ** 2), 0.7);
  const ridge = 0.05 * Math.exp(-(ax * ax) / 0.02) * Math.exp(-((z + 0.15) ** 2) / 0.3);
  const ripple = 0.01 * Math.cos(2.8 * z) * Math.cos(3.1 * ax);
  // Local mirrored notches: identical smooth dimples at +/- 0.45. They are real
  // geometric gaps (not vertex deletions), present on both sides, so the silhouette
  // stays symmetric while correspondence near them must stay local.
  const notchMask =
    smoothstep(0.45 - 0.16, 0.45 - 0.08, ax) * (1 - smoothstep(0.45 + 0.08, 0.45 + 0.16, ax)) *
    smoothstep(0.28 - 0.14, 0.28 - 0.06, Math.abs(z - 0.28)) * (1 - smoothstep(0.28 + 0.06, 0.28 + 0.14, Math.abs(z - 0.28)));
  const notch = -0.09 * notchMask;
  return dome + ridge + ripple + notch;
}

function pushGrid({ xMin, xMax, zMin, zMax, nx, nz, height, positions, indices }) {
  const base = positions.length / 3;
  for (let j = 0; j <= nz; j++) {
    const z = zMin + ((zMax - zMin) * j) / nz;
    for (let i = 0; i <= nx; i++) {
      const x = xMin + ((xMax - xMin) * i) / nx;
      positions.push(x, height(x, z), z);
    }
  }
  const row = nx + 1;
  for (let j = 0; j < nz; j++) {
    for (let i = 0; i < nx; i++) {
      const a = base + j * row + i;
      const b = a + 1;
      const c = a + row;
      const d = c + 1;
      indices.push(a, c, b, b, c, d);
    }
  }
  return { base, triBase: indices.length / 3 - nx * nz, nx, nz, row, xMin, xMax, zMin, zMax };
}

function triangleCentroidAt(positions, indices, t) {
  const i0 = indices[t * 3] * 3;
  const i1 = indices[t * 3 + 1] * 3;
  const i2 = indices[t * 3 + 2] * 3;
  return [
    (positions[i0] + positions[i1] + positions[i2]) / 3,
    (positions[i0 + 1] + positions[i1 + 1] + positions[i2 + 1]) / 3,
    (positions[i0 + 2] + positions[i1 + 2] + positions[i2 + 2]) / 3,
  ];
}

// Locate the grid triangle (within one of the two base grids) containing the point on
// the XZ plane via brute-force barycentric containment. Independent of any BVH.
function containingTriangle(positions, indices, triRange, x, z) {
  const sign = (ax, az, bx, bz, cx, cz) => (ax - cx) * (bz - cz) - (bx - cx) * (az - cz);
  for (let t = triRange[0]; t < triRange[1]; t++) {
    const ia = indices[t * 3], ib = indices[t * 3 + 1], ic = indices[t * 3 + 2];
    const ax = positions[ia * 3], az = positions[ia * 3 + 2];
    const bx = positions[ib * 3], bz = positions[ib * 3 + 2];
    const cx = positions[ic * 3], cz = positions[ic * 3 + 2];
    const d1 = sign(x, z, ax, az, bx, bz);
    const d2 = sign(x, z, bx, bz, cx, cz);
    const d3 = sign(x, z, cx, cz, ax, az);
    const hasNeg = d1 < 0 || d2 < 0 || d3 < 0;
    const hasPos = d1 > 0 || d2 > 0 || d3 > 0;
    if (!(hasNeg && hasPos)) return t;
  }
  return -1;
}

// Thin locked flake: a small outward protrusion beyond the RIGHT base footprint. Its
// mirror footprint lies outside the left surface, so it can have no genuine partner.
// The overall base silhouette stays symmetric because the flake is an extra appendage.
// All of its vertices are locked; a direct dab on it records lock force without motion,
// and unlocking lets the same dab move it.
function pushLockedFlake(positions, indices, height) {
  const cx = 1.02;
  const cz = -0.18;
  const hx = 0.06;
  const hz = 0.07;
  const lift = 0.012;
  const yAt = (x, z) => height(Math.min(1, Math.max(0, x)), z);
  const corners = [
    [cx - hx, yAt(cx - hx, cz - hz) + lift, cz - hz],
    [cx + hx, yAt(cx + hx, cz - hz) + lift, cz - hz],
    [cx + hx, yAt(cx + hx, cz + hz) + lift, cz + hz],
    [cx - hx, yAt(cx - hx, cz + hz) + lift, cz + hz],
  ];
  const base = positions.length / 3;
  for (const c of corners) positions.push(c[0], c[1], c[2]);
  indices.push(base, base + 2, base + 1, base, base + 3, base + 2);
  return {
    vertices: [base, base + 1, base + 2, base + 3],
    triangles: [indices.length / 3 - 2, indices.length / 3 - 1],
    centre: [cx, corners.reduce((s, c) => s + c[1], 0) / 4, cz],
  };
}

// A folded near-axis flap lying just above the RIGHT base surface. Both sheets are
// near-horizontal (normals point up, like the base) but the flap sits a few centimetres
// above the base, so the mirrored query of a near-axis left triangle reaches it within
// the spatial search band while its true projection residual stays large: a
// geometrically close, topologically wrong near-axis pseudo-pair. The topology table
// has no entry for the flap, so the topology strategy leaves it unmatched.
function pushLockedFin(positions, indices, height) {
  const cx = 0.08;
  const cz = 0.42;
  const hx = 0.045;
  const hz = 0.05;
  const lift = 0.022;
  const crease = 0.01;
  const yAt = (x, z) => height(Math.min(1, Math.max(0, x)), z);
  const pts = [
    [cx - hx, yAt(cx - hx, cz - hz) + lift, cz - hz],
    [cx, yAt(cx, cz - hz) + lift + crease, cz - hz],
    [cx + hx, yAt(cx + hx, cz - hz) + lift, cz - hz],
    [cx - hx, yAt(cx - hx, cz + hz) + lift, cz + hz],
    [cx, yAt(cx, cz + hz) + lift + crease, cz + hz],
    [cx + hx, yAt(cx + hx, cz + hz) + lift, cz + hz],
  ];
  const base = positions.length / 3;
  for (const p of pts) positions.push(p[0], p[1], p[2]);
  const faces = [
    [0, 3, 4], [0, 4, 1],
    [1, 4, 5], [1, 5, 2],
  ];
  for (const [a, b, c] of faces) indices.push(base + a, base + b, base + c);
  const vertices = pts.map((_, k) => base + k);
  const triangles = faces.map((_, k) => indices.length / 3 - faces.length + k);
  return {
    vertices,
    triangles,
    centre: [cx, pts.reduce((s, p) => s + p[1], 0) / pts.length, cz],
  };
}

// A locked patch on the RIGHT base surface close to the centre seam. Unlike the outward
// flake it has a genuine topology partner, so a mirrored dab reaching it exerts a
// measurable lock force under both strategies, while a centre-line dab exercises the
// direct/lock interaction without any double displacement. Vertices are selected from
// actual coarse-grid triangles so the independently derived topology table reaches them.
function selectSeamLockPatch(positions, indices, { rightTriRange, targetCentre, radius = 0.12 }) {
  const inDisc = (x, z) => Math.hypot(x - targetCentre[0], z - targetCentre[2]) <= radius;
  const triSet = new Set();
  for (let t = rightTriRange[0]; t < rightTriRange[1]; t++) {
    const ids = [indices[t * 3], indices[t * 3 + 1], indices[t * 3 + 2]];
    // Coarse-grid triangles are wider than the selection radius, so containment is
    // tested at the vertices rather than the centroid.
    if (ids.some((v) => inDisc(positions[v * 3], positions[v * 3 + 2]))) triSet.add(t);
  }
  const vertices = new Set();
  for (const t of triSet) {
    vertices.add(indices[t * 3]);
    vertices.add(indices[t * 3 + 1]);
    vertices.add(indices[t * 3 + 2]);
  }
  return { vertices: [...vertices], triangles: [...triSet] };
}

// Build the verification fixture plus the independently derived topology pair table.
// Every left base triangle is paired with the right base triangle whose XZ domain
// contains the mirror of the left centroid. Density differs, so this is many-to-one
// and never an index-offset pairing. Flake triangles intentionally have no entry.
export function buildLockedTabReference() {
  const positions = [];
  const indices = [];

  const left = pushGrid({
    xMin: -1, xMax: 0, zMin: -0.75, zMax: 0.75, nx: 30, nz: 34,
    height: referenceHeight, positions, indices,
  });
  const leftTriRange = [left.triBase, left.triBase + left.nx * left.nz];

  const right = pushGrid({
    xMin: 0, xMax: 1, zMin: -0.75, zMax: 0.75, nx: 17, nz: 19,
    height: referenceHeight, positions, indices,
  });
  const rightTriRange = [right.triBase, right.triBase + right.nx * right.nz];

  const flake = pushLockedFlake(positions, indices, referenceHeight);
  const rightTriRangeFinal = [right.triBase, flake.triangles[0]];
  const fin = pushLockedFin(positions, indices, referenceHeight);
  const seamTarget = { x: 0.1765, z: 0.1974 };
  const seamPatchRaw = selectSeamLockPatch(positions, indices, {
    rightTriRange: rightTriRangeFinal,
    targetCentre: [seamTarget.x, 0, seamTarget.z],
    radius: 0.09,
  });
  const seamPatch = {
    centre: [
      seamTarget.x,
      seamPatchRaw.vertices.length
        ? seamPatchRaw.vertices.reduce((s, v) => s + positions[v * 3 + 1], 0) / seamPatchRaw.vertices.length
        : 0,
      seamTarget.z,
    ],
    radius: 0.13,
    vertices: seamPatchRaw.vertices,
    triangles: seamPatchRaw.triangles,
  };

  const topologyPairs = new Int32Array(indices.length / 3).fill(-1);
  for (let t = leftTriRange[0]; t < leftTriRange[1]; t++) {
    const c = triangleCentroidAt(positions, indices, t);
    const target = containingTriangle(positions, indices, rightTriRangeFinal, -c[0], c[2]);
    if (target >= 0) topologyPairs[t] = target;
  }

  const lockedVertices = new Uint8Array(positions.length / 3);
  for (const v of flake.vertices) lockedVertices[v] = 1;
  for (const v of seamPatch.vertices) lockedVertices[v] = 1;
  for (const v of fin.vertices) lockedVertices[v] = 1;

  return {
    name: 'locked-tab-reference',
    positions: new Float32Array(positions),
    indices: new Uint32Array(indices),
    meta: {
      description:
        '独立几何参照：左右外形完全对称但密度不同（30x34 vs 17x19），双侧同形局部缺口，右侧另有一片先前锁住的外伸薄凸片与一块靠中轴的锁住基面片。',
      unitScale: 1,
      expected: { symmetricSilhouette: true, differentDensity: true, localNotches: true, lockedTab: true },
    },
    referenceHeight,
    topologyPairs,
    lockedVertices,
    regions: {
      leftTriRange,
      rightTriRange: rightTriRangeFinal,
      flakeTriRange: [flake.triangles[0], flake.triangles[1] + 1],
      flakeCentre: flake.centre,
      flakeVertices: flake.vertices,
      finTriRange: [fin.triangles[0], fin.triangles[fin.triangles.length - 1] + 1],
      finCentre: fin.centre,
      finVertices: fin.vertices,
      seamPatchCentre: seamPatch.centre,
      seamPatchRadius: seamPatch.radius,
      seamPatchVertices: seamPatch.vertices,
      seamPatchTriangles: seamPatch.triangles,
    },
    symmetryPlane: { origin: [0, 0, 0], normal: [1, 0, 0] },
  };
}

export function reflectPoint(p, normal = [1, 0, 0], origin = [0, 0, 0]) {
  const d = (p[0] - origin[0]) * normal[0] + (p[1] - origin[1]) * normal[1] + (p[2] - origin[2]) * normal[2];
  return [
    p[0] - 2 * d * normal[0],
    p[1] - 2 * d * normal[1],
    p[2] - 2 * d * normal[2],
  ];
}

function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function cross(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function len(a) { return Math.hypot(a[0], a[1], a[2]); }
function norm(a) { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }

function triVertices(positions, indices, t) {
  return [indices[t * 3], indices[t * 3 + 1], indices[t * 3 + 2]].map((v) => [
    positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2],
  ]);
}

// Closest point on a triangle, reimplemented for the independent reference.
function closestPointOnTriangle(p, a, b, c) {
  const ab = sub(b, a);
  const ac = sub(c, a);
  const ap = sub(p, a);
  const d1 = dot(ab, ap);
  const d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) return a;
  const bp = sub(p, b);
  const d3 = dot(ab, bp);
  const d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) return b;
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const w = d1 / (d1 - d3);
    return [a[0] + w * ab[0], a[1] + w * ab[1], a[2] + w * ab[2]];
  }
  const cp = sub(p, c);
  const d5 = dot(ab, cp);
  const d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) return c;
  const vb = d5 * d2 - d1 * d6;
  const va = d3 * d6 - d5 * d4;
  if (va >= 0 && vb >= 0) {
    const denom = 1 / (va + vb + vc);
    const v = vb * denom;
    const w = vc * denom;
    const u = 1 - v - w;
    return [
      a[0] * u + b[0] * v + c[0] * w,
      a[1] * u + b[1] * v + c[1] * w,
      a[2] * u + b[2] * v + c[2] * w,
    ];
  }
  // Edge fallbacks
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const w = clamp01(d1 / (d1 - d3));
    return [a[0] + w * ab[0], a[1] + w * ab[1], a[2] + w * ab[2]];
  }
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const w = clamp01(d2 / (d2 - d6));
    return [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]];
  }
  const w = clamp01(d5 / (d5 - d3));
  return [b[0] + w * sub(c, b)[0], b[1] + w * sub(c, b)[1], b[2] + w * sub(c, b)[2]];
}

function triangleNormalOf(a, b, c) {
  return norm(cross(sub(b, a), sub(c, a)));
}

// Independent vertex-level mirror pairs derived from the two parametric grids: for each
// left-grid vertex, reflect it through the plane and bind the nearest RIGHT-grid vertex
// by XZ distance. This is computed from raw coordinates, not from the solver table, so
// mirror-displacement assertions rest on a separate derivation.
export function deriveVertexPairs(fixture) {
  const { positions, indices, regions } = fixture;
  const leftVerts = new Set();
  const rightVerts = new Set();
  const collect = (range, set) => {
    for (let t = range[0]; t < range[1]; t++) {
      set.add(indices[t * 3]);
      set.add(indices[t * 3 + 1]);
      set.add(indices[t * 3 + 2]);
    }
  };
  collect(regions.leftTriRange, leftVerts);
  collect(regions.rightTriRange, rightVerts);
  const right = [...rightVerts];
  const pairs = [];
  for (const sv of leftVerts) {
    const sx = positions[sv * 3];
    const sz = positions[sv * 3 + 2];
    let best = right[0];
    let bestD = Infinity;
    for (const rv of right) {
      const dx = -sx - positions[rv * 3];
      const dz = sz - positions[rv * 3 + 2];
      const d = dx * dx + dz * dz;
      if (d < bestD) { bestD = d; best = rv; }
    }
    pairs.push([sv, best]);
  }
  return pairs;
}

// --- Independently derived acceptance metrics --------------------------------

// Mapping distance: for every declared pair, mirror the source centroid through the
// plane and measure its true point-to-triangle residual against the target. This does
// not read the solver record's own `distance`; it recomputes the geometry.
export function mappingDistances({ positions, indices, pairs, normal = [1, 0, 0], origin = [0, 0, 0] }) {
  const perPair = [];
  const nTri = indices.length / 3;
  for (let t = 0; t < nTri; t++) {
    const q = pairs[t];
    if (q === undefined || q === null || q < 0) continue;
    const [a, b, c] = triVertices(positions, indices, t);
    const centroid = [
      (a[0] + b[0] + c[0]) / 3,
      (a[1] + b[1] + c[1]) / 3,
      (a[2] + b[2] + c[2]) / 3,
    ];
    const mirrored = reflectPoint(centroid, normal, origin);
    const [ta, tb, tc] = triVertices(positions, indices, q);
    const closest = closestPointOnTriangle(mirrored, ta, tb, tc);
    perPair.push({ source: t, target: q, distance: len(sub(closest, mirrored)) });
  }
  const distances = perPair.map((p) => p.distance).sort((x, y) => x - y);
  const mean = distances.length ? distances.reduce((s, d) => s + d, 0) / distances.length : 0;
  const rms = Math.sqrt(distances.reduce((s, d) => s + d * d, 0) / (distances.length || 1));
  const max = distances.length ? distances[distances.length - 1] : 0;
  const p95 = distances.length ? distances[Math.min(distances.length - 1, Math.floor(0.95 * distances.length))] : 0;
  return { perPair, mean, rms, max, p95, count: distances.length };
}

// Mirror displacement difference: the displacement actually applied to a source
// vertex, after mirroring, versus the displacement actually applied to its declared
// target vertex. Judged from real post-edit vertex positions, never from stroke logs.
export function mirrorDisplacementDifference({
  positionsBefore,
  positionsAfter,
  vertexPairs,
  normal = [1, 0, 0],
  origin = [0, 0, 0],
}) {
  const perPair = [];
  for (const [srcV, dstV] of vertexPairs) {
    const beforeS = [positionsBefore[srcV * 3], positionsBefore[srcV * 3 + 1], positionsBefore[srcV * 3 + 2]];
    const afterS = [positionsAfter[srcV * 3], positionsAfter[srcV * 3 + 1], positionsAfter[srcV * 3 + 2]];
    const beforeD = [positionsBefore[dstV * 3], positionsBefore[dstV * 3 + 1], positionsBefore[dstV * 3 + 2]];
    const afterD = [positionsAfter[dstV * 3], positionsAfter[dstV * 3 + 1], positionsAfter[dstV * 3 + 2]];
    const dispS = sub(afterS, beforeS);
    const dispD = sub(afterD, beforeD);
    const mirroredDispS = reflectVector(dispS, normal);
    const diff = sub(mirroredDispS, dispD);
    perPair.push({
      sourceVertex: srcV,
      targetVertex: dstV,
      sourceDisplacement: dispS,
      targetDisplacement: dispD,
      difference: diff,
      magnitude: len(diff),
    });
  }
  const mags = perPair.map((p) => p.magnitude).sort((a, b) => a - b);
  const rms = Math.sqrt(mags.reduce((s, d) => s + d * d, 0) / (mags.length || 1));
  const max = mags.length ? mags[mags.length - 1] : 0;
  return { perPair, rms, max, count: mags.length };
}

function reflectVector(v, normal) {
  const d = dot(v, normal);
  return [v[0] - 2 * d * normal[0], v[1] - 2 * d * normal[1], v[2] - 2 * d * normal[2]];
}

// Enumerate near-axis pair candidates and split them from genuine mirror partners.
// A pair is a pseudo-pair when either:
//   1. both centroids lie on the same side of the plane (the match never crosses it), or
//   2. it crosses the plane but the mirrored centroid is far from the target triangle
//      (residual beyond `residualThreshold`), i.e. a close-in-space, wrong-in-correspondence pair.
// Genuine pairs cross the plane AND project within the residual threshold.
export function enumerateNearAxisPseudoPairs({
  positions,
  indices,
  pairs,
  axisBand = 0.15,
  residualThreshold = 0.02,
  normal = [1, 0, 0],
  origin = [0, 0, 0],
}) {
  const pseudo = [];
  const genuine = [];
  for (let t = 0; t < pairs.length; t++) {
    const q = pairs[t];
    if (q === undefined || q === null || q < 0 || q === t) continue;
    const [a, b, c] = triVertices(positions, indices, t);
    const [x, y, z] = triVertices(positions, indices, q);
    const cs = [(a[0] + b[0] + c[0]) / 3, (a[1] + b[1] + c[1]) / 3, (a[2] + b[2] + c[2]) / 3];
    const ct = [(x[0] + y[0] + z[0]) / 3, (x[1] + y[1] + z[1]) / 3, (x[2] + y[2] + z[2]) / 3];
    const nearAxis = Math.abs(cs[0]) < axisBand || Math.abs(ct[0]) < axisBand;
    if (!nearAxis) continue;
    const mirrored = reflectPoint(cs, normal, origin);
    const closest = closestPointOnTriangle(mirrored, x, y, z);
    const residual = len(sub(closest, mirrored));
    const sameSide = Math.sign(cs[0]) === Math.sign(ct[0]) && Math.abs(cs[0]) > 1e-9;
    const record = {
      source: t,
      target: q,
      sourceCentroid: cs,
      targetCentroid: ct,
      separation: len(sub(ct, cs)),
      residual,
      sameSide,
    };
    if (sameSide || residual > residualThreshold) pseudo.push(record);
    else genuine.push(record);
  }
  return { pseudo, genuine };
}

// Classify the vertices that genuinely moved after an edit, with displacement vector
// and side label, so assertions can check direction and region rather than counts.
export function affectedVertices({ positionsBefore, positionsAfter, epsilon = 1e-7 }) {
  const moved = [];
  const nVerts = positionsBefore.length / 3;
  for (let v = 0; v < nVerts; v++) {
    const disp = [
      positionsAfter[v * 3] - positionsBefore[v * 3],
      positionsAfter[v * 3 + 1] - positionsBefore[v * 3 + 1],
      positionsAfter[v * 3 + 2] - positionsBefore[v * 3 + 2],
    ];
    const magnitude = len(disp);
    if (magnitude <= epsilon) continue;
    moved.push({
      vertex: v,
      displacement: disp,
      magnitude,
      direction: norm(disp),
      side: positionsAfter[v * 3] < -1e-6 ? 'left' : positionsAfter[v * 3] > 1e-6 ? 'right' : 'axis',
    });
  }
  return moved;
}

// A wrong pair is proven by displacement, not table inspection: after a dab whose
// direct footprint is entirely on the left, a genuinely matched right vertex must
// move along its own outward normal; a pseudo-paired vertex either stays put or moves
// with an inconsistent direction. Returns the offending pairs with hard numbers.
export function validatePairsByDisplacement({
  positionsBefore,
  positionsAfter,
  indices,
  pairs,
  normalTolerance = 0.6,
}) {
  const moved = new Map(
    affectedVertices({ positionsBefore, positionsAfter }).map((m) => [m.vertex, m])
  );
  const wrong = [];
  const supported = [];
  for (let t = 0; t < pairs.length; t++) {
    const q = pairs[t];
    if (q === undefined || q === null || q < 0) continue;
    const targetVerts = [indices[q * 3], indices[q * 3 + 1], indices[q * 3 + 2]];
    const [a, b, c] = triVertices(positionsAfter, indices, q);
    const faceNormal = triangleNormalOf(a, b, c);
    for (const v of targetVerts) {
      const m = moved.get(v);
      if (!m) continue;
      const alignment = dot(m.direction, faceNormal);
      const entry = { pair: [t, q], vertex: v, alignment, magnitude: m.magnitude };
      if (alignment < normalTolerance) wrong.push(entry);
      else supported.push(entry);
    }
  }
  return { wrong, supported };
}

// --- Controlled corruption ---------------------------------------------------
// These mutate a solver result in memory; acceptance built on real displacement must
// then fail stably. Production code is never altered.

export function corruptPairIndices(records, { fraction = 0.3, rng = Math.random } = {}) {
  const valid = records.filter((r) => r && r.valid);
  const targets = valid.map((r) => r.targetTriangle);
  const swaps = Math.max(1, Math.floor(valid.length * fraction));
  const changed = [];
  for (let i = 0; i < swaps; i++) {
    const rec = valid[Math.floor(rng() * valid.length)];
    const original = rec.targetTriangle;
    let candidate = targets[Math.floor(rng() * targets.length)];
    let guard = 0;
    while (candidate === original && guard++ < 8) candidate = targets[Math.floor(rng() * targets.length)];
    rec.targetTriangle = candidate;
    changed.push({ source: rec.sourceTriangle, original, corruptedTo: candidate });
  }
  return changed;
}

export function corruptNormalTransform(records, { fraction = 0.3, rng = Math.random, badAngle = 1.2 } = {}) {
  const valid = records.filter((r) => r && r.valid);
  const swaps = Math.max(1, Math.floor(valid.length * fraction));
  const changed = [];
  for (let i = 0; i < swaps; i++) {
    const rec = valid[Math.floor(rng() * valid.length)];
    const original = rec.normalAngle;
    // Force the normal-agreement gate to read a large, failing angle, modelling a
    // broken normal transform. Always strictly worse than the original measurement.
    rec.normalAngle = Math.max(badAngle, original + 0.7);
    rec.orientationFlip = !rec.orientationFlip;
    rec.corrupted = true;
    changed.push({ source: rec.sourceTriangle, originalAngle: original, corruptedAngle: rec.normalAngle });
  }
  return changed;
}

// Missing-correspondence declaration: faces the reference says have no partner must
// remain unmatched. This compares the solver mask against the independent topology
// table (flake + any left face whose mirror falls in a notch gap).
export function missingCorrespondenceViolations({ records, topologyPairs, nTri }) {
  const violations = [];
  for (let t = 0; t < nTri; t++) {
    const declaredMissing = topologyPairs[t] < 0;
    const solverMatched = !!(records[t] && records[t].valid);
    if (declaredMissing && solverMatched) {
      violations.push({ triangle: t, reason: 'reference declares no partner but solver matched' });
    }
  }
  return violations;
}

// One entry point used by both the test suite and the canvas verification panel.
export function evaluateReference({
  fixture,
  records,
  positionsBefore,
  positionsAfter,
  vertexPairs = [],
  normal = [1, 0, 0],
  origin = [0, 0, 0],
  mappingThreshold,
  displacementThreshold,
}) {
  const solverPairs = new Int32Array(fixture.indices.length / 3).fill(-1);
  for (let t = 0; t < records.length; t++) {
    if (records[t] && records[t].valid) solverPairs[t] = records[t].targetTriangle;
  }
  const mapping = mappingDistances({
    positions: fixture.positions,
    indices: fixture.indices,
    pairs: solverPairs,
    normal,
    origin,
  });
  const pseudo = enumerateNearAxisPseudoPairs({
    positions: fixture.positions,
    indices: fixture.indices,
    pairs: solverPairs,
    residualThreshold: REFERENCE_THRESHOLDS.pseudoResidual,
    axisBand: REFERENCE_THRESHOLDS.axisBand,
    normal,
    origin,
  });
  const missing = missingCorrespondenceViolations({
    records,
    topologyPairs: fixture.topologyPairs,
    nTri: fixture.indices.length / 3,
  });
  const result = {
    mapping,
    pseudoPairs: pseudo.pseudo,
    missingViolations: missing,
    thresholds: { mappingThreshold: null, displacementThreshold: null },
    pass: true,
    failures: [],
  };
  if (mappingThreshold !== undefined) {
    result.thresholds.mappingThreshold = mappingThreshold;
    if (mapping.max > mappingThreshold) {
      result.pass = false;
      result.failures.push(`mapping max ${mapping.max.toExponential(3)} > ${mappingThreshold}`);
    }
  }
  if (positionsBefore && positionsAfter && vertexPairs.length) {
    const disp = mirrorDisplacementDifference({
      positionsBefore,
      positionsAfter,
      vertexPairs,
      normal,
      origin,
    });
    result.displacement = disp;
    if (displacementThreshold !== undefined) {
      result.thresholds.displacementThreshold = displacementThreshold;
      if (disp.rms > displacementThreshold) {
        result.pass = false;
        result.failures.push(`displacement rms ${disp.rms.toExponential(3)} > ${displacementThreshold}`);
      }
    }
  }
  if (pseudo.pseudo.length) {
    result.pass = false;
    result.failures.push(`${pseudo.pseudo.length} same-side near-axis pseudo pair(s)`);
  }
  if (missing.length) {
    result.pass = false;
    result.failures.push(`${missing.length} missing-correspondence declaration violation(s)`);
  }
  return result;
}
