import { Vector3 } from 'three';

const v0 = new Vector3();
const v1 = new Vector3();
const v2 = new Vector3();
const ab = new Vector3();
const ac = new Vector3();
const ap = new Vector3();
const bp = new Vector3();
const cp = new Vector3();
const tmp = new Vector3();

export function closestPointOnTriangle(p, a, b, c, out = {}) {
  ab.subVectors(b, a);
  ac.subVectors(c, a);
  ap.subVectors(p, a);
  const d1 = ab.dot(ap);
  const d2 = ac.dot(ap);
  if (d1 <= 0 && d2 <= 0) { out.t = 1; out.u = 0; out.v = 0; return out; }
  bp.subVectors(p, b);
  const d3 = ab.dot(bp);
  const d4 = ac.dot(bp);
  if (d3 >= 0 && d4 <= d3) { out.t = 0; out.u = 1; out.v = 0; return out; }
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const w = d1 / (d1 - d3);
    out.t = 1 - w; out.u = w; out.v = 0; return out;
  }
  cp.subVectors(p, c);
  const d5 = ab.dot(cp);
  const d6 = ac.dot(cp);
  if (d6 >= 0 && d5 <= d6) { out.t = 0; out.u = 0; out.v = 1; return out; }
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const w = d2 / (d2 - d6);
    out.t = 1 - w; out.u = 0; out.v = w; return out;
  }
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const w = (d4 - d3) / (d4 - d3 + (d5 - d6));
    out.t = 0; out.u = 1 - w; out.v = w; return out;
  }
  const denom = 1 / (va + vb + vc);
  const v = vb * denom;
  const w = vc * denom;
  out.t = 1 - v - w; out.u = v; out.v = w;
  return out;
}

export function triangleNormal(positions, ia, ib, ic) {
  v0.fromArray(positions, ia * 3);
  v1.fromArray(positions, ib * 3);
  v2.fromArray(positions, ic * 3);
  ab.subVectors(v1, v0);
  ac.subVectors(v2, v0);
  return tmp.crossVectors(ab, ac).normalize().clone();
}

function aabbDistance2(node, px, py, pz) {
  const dx = Math.max(node.min[0] - px, 0, px - node.max[0]);
  const dy = Math.max(node.min[1] - py, 0, py - node.max[1]);
  const dz = Math.max(node.min[2] - pz, 0, pz - node.max[2]);
  return dx * dx + dy * dy + dz * dz;
}

export class TriangleBVH {
  constructor(positions, indices, maxLeaf = 8, maxDepth = 40) {
    this.positions = positions;
    this.indices = indices;
    this.triCount = indices.length / 3;
    this.nodes = [];
    this.maxLeaf = maxLeaf;
    this.maxDepth = maxDepth;
    this._bc = {};
    if (this.triCount > 0) this._build();
  }

  _triangleBounds(t, out) {
    const { positions, indices } = this;
    const i0 = indices[t * 3] * 3;
    const i1 = indices[t * 3 + 1] * 3;
    const i2 = indices[t * 3 + 2] * 3;
    out.min[0] = Math.min(positions[i0], positions[i1], positions[i2]);
    out.min[1] = Math.min(positions[i0 + 1], positions[i1 + 1], positions[i2 + 1]);
    out.min[2] = Math.min(positions[i0 + 2], positions[i1 + 2], positions[i2 + 2]);
    out.max[0] = Math.max(positions[i0], positions[i1], positions[i2]);
    out.max[1] = Math.max(positions[i0 + 1], positions[i1 + 1], positions[i2 + 1]);
    out.max[2] = Math.max(positions[i0 + 2], positions[i1 + 2], positions[i2 + 2]);
  }

  _build() {
    const { positions, indices, triCount } = this;
    const triOrder = new Uint32Array(triCount);
    const centroids = new Float64Array(triCount * 3);
    const bounds = [];
    for (let t = 0; t < triCount; t++) {
      triOrder[t] = t;
      const b = { min: [0, 0, 0], max: [0, 0, 0] };
      this._triangleBounds(t, b);
      bounds.push(b);
      const i0 = indices[t * 3] * 3;
      const i1 = indices[t * 3 + 1] * 3;
      const i2 = indices[t * 3 + 2] * 3;
      centroids[t * 3] = (positions[i0] + positions[i1] + positions[i2]) / 3;
      centroids[t * 3 + 1] = (positions[i0 + 1] + positions[i1 + 1] + positions[i2 + 1]) / 3;
      centroids[t * 3 + 2] = (positions[i0 + 2] + positions[i1 + 2] + positions[i2 + 2]) / 3;
    }

    const buildNode = (start, count, depth) => {
      const node = {
        min: [Infinity, Infinity, Infinity],
        max: [-Infinity, -Infinity, -Infinity],
        start, count, left: -1, right: -1,
      };
      const nodeIndex = this.nodes.length;
      this.nodes.push(node);
      for (let t = start; t < start + count; t++) {
        const b = bounds[triOrder[t]];
        for (let k = 0; k < 3; k++) {
          if (b.min[k] < node.min[k]) node.min[k] = b.min[k];
          if (b.max[k] > node.max[k]) node.max[k] = b.max[k];
        }
      }
      if (count <= this.maxLeaf || depth >= this.maxDepth) return nodeIndex;
      const extent = [node.max[0] - node.min[0], node.max[1] - node.min[1], node.max[2] - node.min[2]];
      let axis = 0;
      if (extent[1] > extent[axis]) axis = 1;
      if (extent[2] > extent[axis]) axis = 2;
      const slice = Array.from(triOrder.subarray(start, start + count));
      slice.sort((ta, tb) => centroids[ta * 3 + axis] - centroids[tb * 3 + axis]);
      triOrder.set(slice, start);
      const mid = start + (count >> 1);
      node.left = buildNode(start, mid - start, depth + 1);
      node.right = buildNode(mid, start + count - mid, depth + 1);
      node.count = 0;
      return nodeIndex;
    };
    this.root = buildNode(0, triCount, 0);
    this._triOrder = triOrder;
  }

  // predicate(triangleIndex) narrows the search to acceptable candidates.
  closestPoint(px, py, pz, maxDist = Infinity, predicate = null) {
    if (!this.nodes.length) return null;
    const { positions, indices, nodes } = this;
    let bestD2 = maxDist === Infinity ? Infinity : maxDist * maxDist;
    let bestTri = -1;
    let bestPoint = null;
    let bestBary = null;
    const stack = [this.root];
    const p = tmp.set(px, py, pz);
    const bc = this._bc;
    while (stack.length) {
      const ni = stack.pop();
      const node = nodes[ni];
      if (node.count > 0) {
        for (let k = 0; k < node.count; k++) {
          const t = this._triOrder[node.start + k];
          if (predicate && !predicate(t)) continue;
          const ia = indices[t * 3];
          const ib = indices[t * 3 + 1];
          const ic = indices[t * 3 + 2];
          v0.fromArray(positions, ia * 3);
          v1.fromArray(positions, ib * 3);
          v2.fromArray(positions, ic * 3);
          closestPointOnTriangle(p, v0, v1, v2, bc);
          const qx = v0.x * bc.t + v1.x * bc.u + v2.x * bc.v;
          const qy = v0.y * bc.t + v1.y * bc.u + v2.y * bc.v;
          const qz = v0.z * bc.t + v1.z * bc.u + v2.z * bc.v;
          const dx = qx - px, dy = qy - py, dz = qz - pz;
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < bestD2) {
            bestD2 = d2;
            bestTri = t;
            bestPoint = [qx, qy, qz];
            bestBary = [bc.t, bc.u, bc.v];
          }
        }
      } else {
        const l = nodes[node.left];
        const r = nodes[node.right];
        const dl = aabbDistance2(l, px, py, pz);
        const dr = aabbDistance2(r, px, py, pz);
        if (dl < dr) {
          if (dr <= bestD2) stack.push(node.right);
          if (dl <= bestD2) stack.push(node.left);
        } else {
          if (dl <= bestD2) stack.push(node.left);
          if (dr <= bestD2) stack.push(node.right);
        }
      }
    }
    if (bestTri < 0) return null;
    return { dist: Math.sqrt(bestD2), triangle: bestTri, point: bestPoint, bary: bestBary };
  }
}
