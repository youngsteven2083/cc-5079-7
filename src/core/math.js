import { Matrix4, Quaternion, Vector3 } from 'three';

export const EPS = 1e-9;

export function clamp(x, lo, hi) {
  return Math.min(hi, Math.max(lo, x));
}

export function smoothstep(edge0, edge1, x) {
  const t = clamp((x - edge0) / (edge1 - edge0 || EPS), 0, 1);
  return t * t * (3 - 2 * t);
}

export function mirrorMatrix(origin, normal) {
  const n = new Vector3().fromArray(normal).normalize();
  const o = new Vector3().fromArray(origin);
  const d = n.dot(o);
  return new Matrix4().set(
    1 - 2 * n.x * n.x, -2 * n.x * n.y, -2 * n.x * n.z, 2 * d * n.x,
    -2 * n.y * n.x, 1 - 2 * n.y * n.y, -2 * n.y * n.z, 2 * d * n.y,
    -2 * n.z * n.x, -2 * n.z * n.y, 1 - 2 * n.z * n.z, 2 * d * n.z,
    0, 0, 0, 1
  );
}

export function rotationMatrix(origin, axis, angle) {
  const q = new Quaternion().setFromAxisAngle(new Vector3().fromArray(axis).normalize(), angle);
  const o = new Vector3().fromArray(origin);
  return new Matrix4()
    .makeTranslation(o.x, o.y, o.z)
    .multiply(new Matrix4().makeRotationFromQuaternion(q))
    .multiply(new Matrix4().makeTranslation(-o.x, -o.y, -o.z));
}

export function applyMatrixToPosition(m, x, y, z) {
  const e = m.elements;
  return [
    e[0] * x + e[4] * y + e[8] * z + e[12],
    e[1] * x + e[5] * y + e[9] * z + e[13],
    e[2] * x + e[6] * y + e[10] * z + e[14],
  ];
}

export function applyMatrixToVector(m, x, y, z) {
  const e = m.elements;
  return [
    e[0] * x + e[4] * y + e[8] * z,
    e[1] * x + e[5] * y + e[9] * z,
    e[2] * x + e[6] * y + e[10] * z,
  ];
}

export function applyMatrixToNormal(m, x, y, z) {
  const e = m.elements;
  // inverse-transpose of the upper 3x3; callers pass rigid transforms, where it equals the rotation.
  const a = e[0], b = e[4], c = e[8];
  const d = e[1], f = e[5], g = e[9];
  const h = e[2], i = e[6], j = e[10];
  const det = a * (f * j - g * i) - b * (d * j - g * h) + c * (d * i - f * h);
  if (Math.abs(det) < 1e-14) return [x, y, z];
  const inv = 1 / det;
  // inverse-transpose = cofactor matrix / det. Use each cofactor row (not column):
  // the column form computes the plain inverse, which is wrong for rotations.
  const c00 = (f * j - g * i), c01 = -(d * j - g * h), c02 = (d * i - f * h);
  const c10 = -(b * j - c * i), c11 = (a * j - c * h), c12 = -(a * i - b * h);
  const c20 = (b * g - c * f), c21 = -(a * g - c * d), c22 = (a * f - b * d);
  const nx = (c00 * x + c01 * y + c02 * z) * inv;
  const ny = (c10 * x + c11 * y + c12 * z) * inv;
  const nz = (c20 * x + c21 * y + c22 * z) * inv;
  const len = Math.hypot(nx, ny, nz) || 1;
  return [nx / len, ny / len, nz / len];
}

export function transformInverse(m) {
  return m.clone().invert();
}

export function dihedralTransforms(origin, axis, order) {
  const out = [];
  for (let k = 0; k < order; k++) {
    out.push(rotationMatrix(origin, axis, (2 * Math.PI * k) / order));
  }
  return out;
}

export function composeTransforms(a, b) {
  return new Matrix4().multiplyMatrices(a, b);
}

export function matrixRigidScale(m) {
  const e = m.elements;
  return Math.cbrt(Math.abs(
    e[0] * (e[5] * e[10] - e[9] * e[6]) -
    e[4] * (e[1] * e[10] - e[9] * e[2]) +
    e[8] * (e[1] * e[6] - e[5] * e[2])
  ));
}
