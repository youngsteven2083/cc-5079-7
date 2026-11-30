import { applyMatrixToPosition, applyMatrixToNormal, mirrorMatrix } from './math.js';

export function buildEdges(indices) {
  const nTri = indices.length / 3;
  const adjacency = Array.from({ length: nTri }, () => []);
  const edgeMap = new Map();
  const edgeKey = (a, b) => (a < b ? `${a}:${b}` : `${b}:${a}`);
  for (let t = 0; t < nTri; t++) {
    const ids = [indices[t * 3], indices[t * 3 + 1], indices[t * 3 + 2]];
    for (let k = 0; k < 3; k++) {
      const a = ids[k];
      const b = ids[(k + 1) % 3];
      const key = edgeKey(a, b);
      const prev = edgeMap.get(key);
      if (prev === undefined) {
        edgeMap.set(key, t);
      } else {
        adjacency[prev].push(t);
        adjacency[t].push(prev);
      }
    }
  }
  return adjacency;
}

export function faceAdjacencyBfs(startFaces, adjacency, maxHops) {
  const seen = new Uint8Array(adjacency.length);
  const out = [];
  let frontier = [];
  for (const f of startFaces) {
    if (f >= 0 && !seen[f]) {
      seen[f] = 1;
      frontier.push(f);
      out.push(f);
    }
  }
  for (let hop = 0; hop < maxHops; hop++) {
    const next = [];
    for (const f of frontier) {
      for (const g of adjacency[f]) {
        if (!seen[g]) {
          seen[g] = 1;
          next.push(g);
          out.push(g);
        }
      }
    }
    if (!next.length) break;
    frontier = next;
  }
  return out;
}

export function triangleCentroid(positions, indices, t) {
  const i0 = indices[t * 3] * 3;
  const i1 = indices[t * 3 + 1] * 3;
  const i2 = indices[t * 3 + 2] * 3;
  return [
    (positions[i0] + positions[i1] + positions[i2]) / 3,
    (positions[i0 + 1] + positions[i1 + 1] + positions[i2 + 1]) / 3,
    (positions[i0 + 2] + positions[i1 + 2] + positions[i2 + 2]) / 3,
  ];
}

export function triangleCentroids(positions, indices) {
  const nTri = indices.length / 3;
  const out = new Float64Array(nTri * 3);
  for (let t = 0; t < nTri; t++) {
    const i0 = indices[t * 3] * 3;
    const i1 = indices[t * 3 + 1] * 3;
    const i2 = indices[t * 3 + 2] * 3;
    out[t * 3] = (positions[i0] + positions[i1] + positions[i2]) / 3;
    out[t * 3 + 1] = (positions[i0 + 1] + positions[i1 + 1] + positions[i2 + 1]) / 3;
    out[t * 3 + 2] = (positions[i0 + 2] + positions[i1 + 2] + positions[i2 + 2]) / 3;
  }
  return out;
}

export function triangleNormals(positions, indices) {
  const nTri = indices.length / 3;
  const out = new Float64Array(nTri * 3);
  for (let t = 0; t < nTri; t++) {
    const i0 = indices[t * 3] * 3;
    const i1 = indices[t * 3 + 1] * 3;
    const i2 = indices[t * 3 + 2] * 3;
    const ax = positions[i1] - positions[i0];
    const ay = positions[i1 + 1] - positions[i0 + 1];
    const az = positions[i1 + 2] - positions[i0 + 2];
    const bx = positions[i2] - positions[i0];
    const by = positions[i2 + 1] - positions[i0 + 1];
    const bz = positions[i2 + 2] - positions[i0 + 2];
    let nx = ay * bz - az * by;
    let ny = az * bx - ax * bz;
    let nz = ax * by - ay * bx;
    const len = Math.hypot(nx, ny, nz) || 1;
    out[t * 3] = nx / len;
    out[t * 3 + 1] = ny / len;
    out[t * 3 + 2] = nz / len;
  }
  return out;
}

export function triangleAreas(positions, indices) {
  const nTri = indices.length / 3;
  const out = new Float64Array(nTri);
  for (let t = 0; t < nTri; t++) {
    const i0 = indices[t * 3] * 3;
    const i1 = indices[t * 3 + 1] * 3;
    const i2 = indices[t * 3 + 2] * 3;
    const ax = positions[i1] - positions[i0];
    const ay = positions[i1 + 1] - positions[i0 + 1];
    const az = positions[i1 + 2] - positions[i0 + 2];
    const bx = positions[i2] - positions[i0];
    const by = positions[i2 + 1] - positions[i0 + 1];
    const bz = positions[i2 + 2] - positions[i0 + 2];
    const cx = ay * bz - az * by;
    const cy = az * bx - ax * bz;
    const cz = ax * by - ay * bx;
    out[t] = 0.5 * Math.hypot(cx, cy, cz);
  }
  return out;
}

export function vertexTriangles(indices, vertexCount) {
  const out = Array.from({ length: vertexCount }, () => []);
  for (let t = 0; t < indices.length / 3; t++) {
    out[indices[t * 3]].push(t);
    out[indices[t * 3 + 1]].push(t);
    out[indices[t * 3 + 2]].push(t);
  }
  return out;
}

export function vertexNormals(positions, indices) {
  const acc = new Float64Array(positions.length);
  const nTri = indices.length / 3;
  for (let t = 0; t < nTri; t++) {
    const i0 = indices[t * 3] * 3;
    const i1 = indices[t * 3 + 1] * 3;
    const i2 = indices[t * 3 + 2] * 3;
    const ax = positions[i1] - positions[i0];
    const ay = positions[i1 + 1] - positions[i0 + 1];
    const az = positions[i1 + 2] - positions[i0 + 2];
    const bx = positions[i2] - positions[i0];
    const by = positions[i2 + 1] - positions[i0 + 1];
    const bz = positions[i2 + 2] - positions[i0 + 2];
    const nx = ay * bz - az * by;
    const ny = az * bx - ax * bz;
    const nz = ax * by - ay * bx;
    for (const base of [i0, i1, i2]) {
      acc[base] += nx;
      acc[base + 1] += ny;
      acc[base + 2] += nz;
    }
  }
  const out = new Float32Array(positions.length);
  for (let i = 0; i < acc.length; i += 3) {
    const len = Math.hypot(acc[i], acc[i + 1], acc[i + 2]) || 1;
    out[i] = acc[i] / len;
    out[i + 1] = acc[i + 1] / len;
    out[i + 2] = acc[i + 2] / len;
  }
  return out;
}

export function interpolateNormalAt(vertexNormalsArr, indices, triangle, bary, out = [0, 0, 0]) {
  const ia = indices[triangle * 3] * 3;
  const ib = indices[triangle * 3 + 1] * 3;
  const ic = indices[triangle * 3 + 2] * 3;
  const [t, u, v] = bary;
  for (let k = 0; k < 3; k++) {
    out[k] = vertexNormalsArr[ia + k] * t + vertexNormalsArr[ib + k] * u + vertexNormalsArr[ic + k] * v;
  }
  const len = Math.hypot(out[0], out[1], out[2]) || 1;
  out[0] /= len;
  out[1] /= len;
  out[2] /= len;
  return out;
}

export function computeBbox(positions) {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < positions.length; i += 3) {
    for (let k = 0; k < 3; k++) {
      const v = positions[i + k];
      if (v < min[k]) min[k] = v;
      if (v > max[k]) max[k] = v;
    }
  }
  return { min, max, size: [max[0] - min[0], max[1] - min[1], max[2] - min[2]] };
}

export function reflectPointsThroughPlane(flat, matrix, out) {
  const dst = out || new Float64Array(flat.length);
  for (let i = 0; i < flat.length; i += 3) {
    const p = applyMatrixToPosition(matrix, flat[i], flat[i + 1], flat[i + 2]);
    dst[i] = p[0];
    dst[i + 1] = p[1];
    dst[i + 2] = p[2];
  }
  return dst;
}

export function transformPoints(flat, matrix) {
  return reflectPointsThroughPlane(flat, matrix, null);
}

export function transformNormals(flat, matrix) {
  const dst = new Float64Array(flat.length);
  for (let i = 0; i < flat.length; i += 3) {
    const n = applyMatrixToNormal(matrix, flat[i], flat[i + 1], flat[i + 2]);
    dst[i] = n[0];
    dst[i + 1] = n[1];
    dst[i + 2] = n[2];
  }
  return dst;
}

export function planeForNormal(origin, normal) {
  const nLen = Math.hypot(...normal) || 1;
  const nrm = normal.map((v) => v / nLen);
  const m = mirrorMatrix(origin, nrm);
  return { matrix: m, origin: origin.map(Number), normal: nrm };
}
