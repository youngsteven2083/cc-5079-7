import { mulberry32 } from './rng.js';
import { buildLockedTabReference } from './reference.js';

function hash2(ix, iz, seed) {
  let h = Math.imul(ix, 374761393) ^ Math.imul(iz, 668265263) ^ Math.imul(seed, 1442695041);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}

function valueNoise(x, z, seed) {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const sx = fx * fx * (3 - 2 * fx);
  const sz = fz * fz * (3 - 2 * fz);
  const v00 = hash2(ix, iz, seed);
  const v10 = hash2(ix + 1, iz, seed);
  const v01 = hash2(ix, iz + 1, seed);
  const v11 = hash2(ix + 1, iz + 1, seed);
  const a = v00 + (v10 - v00) * sx;
  const b = v01 + (v11 - v01) * sx;
  return (a + (b - a) * sz) * 2 - 1;
}

function fbm(x, z, seed, octaves = 4) {
  let amp = 0.5;
  let freq = 1;
  let sum = 0;
  for (let o = 0; o < octaves; o++) {
    sum += amp * valueNoise(x * freq, z * freq, seed + o * 17);
    amp *= 0.5;
    freq *= 2.07;
  }
  return sum;
}

function smoothBump(x, z, cx, cz, radius, height) {
  const d = Math.hypot(x - cx, z - cz) / radius;
  if (d >= 1) return 0;
  const t = 1 - d * d;
  return height * t * t * (3 - 2 * t);
}

function gridSide({ xMin, xMax, zMin, zMax, nx, nz, height, offset = 0 }, positions, indices) {
  const base = offset;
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
  return base + (nz + 1) * row;
}

function addBox(positions, indices, cx, cy, cz, sx, sy, sz) {
  const base = positions.length / 3;
  const corners = [
    [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
    [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
  ];
  for (const [a, b, c] of corners) {
    positions.push(cx + (a * sx) / 2, cy + (b * sy) / 2, cz + (c * sz) / 2);
  }
  const faces = [
    [0, 2, 1], [0, 3, 2],
    [4, 5, 6], [4, 6, 7],
    [0, 1, 5], [0, 5, 4],
    [3, 7, 6], [3, 6, 2],
    [1, 2, 6], [1, 6, 5],
    [0, 4, 7], [0, 7, 3],
  ];
  for (const [a, b, c] of faces) indices.push(base + a, base + b, base + c);
}

function finish(name, positions, indices, meta) {
  return {
    name,
    positions: new Float32Array(positions),
    indices: new Uint32Array(indices),
    meta,
  };
}

export function buildDenseBilateral() {
  const positions = [];
  const indices = [];

  const symHeight = (x, z) => {
    const r = (x / 1.12) ** 2 + (z / 0.86) ** 2;
    const dome = 0.46 * Math.pow(Math.max(0, 1 - r), 0.62);
    const hillL = smoothBump(x, z, -0.52, 0.16, 0.30, 0.17);
    const hillR = smoothBump(x, z, 0.52, 0.16, 0.30, 0.17);
    const ridge = 0.06 * Math.exp(-(x * x) / 0.012) * Math.exp(-((z + 0.18) ** 2) / 0.26);
    const ripple = 0.012 * Math.cos(2.6 * z) * Math.cos(3.4 * x);
    const shoulderL = smoothBump(x, z, -0.86, -0.38, 0.24, 0.07);
    const shoulderR = smoothBump(x, z, 0.86, -0.38, 0.24, 0.07);
    return dome + hillL + hillR + ridge + ripple + shoulderL + shoulderR;
  };
  const leftHeight = (x, z) => symHeight(x, z);
  const rightHeight = (x, z) => symHeight(x, z) + smoothBump(x, z, 0.34, -0.34, 0.11, 0.17);

  let cursor = gridSide(
    { xMin: -1.0, xMax: 0, zMin: -0.75, zMax: 0.75, nx: 30, nz: 34, height: leftHeight },
    positions,
    indices
  );
  cursor = gridSide(
    { xMin: 0, xMax: 1.0, zMin: -0.75, zMax: 0.75, nx: 19, nz: 22, height: rightHeight, offset: cursor },
    positions,
    indices
  );

  return finish('dense-bilateral', positions, indices, {
    description: '左右两侧不同网格密度（30x34 vs 19x22），无焊接接缝；全局镜像对称但右后侧有一个无伴侣隆起。',
    unitScale: 1,
    expected: { symmetric: true, hasUnpairedFeature: true, differentDensity: true },
    features: [
      { kind: 'unpaired', side: 'right', position: [0.34, rightHeight(0.34, -0.34), -0.34], radius: 0.11 },
    ],
  });
}

export function buildAsymmetricLocal() {
  const positions = [];
  const indices = [];

  const baseL = (x, z) => {
    const r = Math.hypot(x + 0.50, z + 0.08) / 0.85;
    const dome = 0.34 * Math.max(0, 1 - r * r) ** 0.7;
    const saddle = -0.10 * Math.exp(-((x + 0.28) ** 2) / 0.05 - ((z - 0.45) ** 2) / 0.06);
    const lumps = 0.10 * fbm(x * 2.4 + 3.7, z * 2.6 - 1.2, 101, 3);
    return dome + saddle + lumps;
  };
  const baseR = (x, z) => {
    const ridge = 0.09 * Math.exp(-((x - 0.55) ** 2) / 0.16) * Math.exp(-((z + 0.1) ** 2) / 0.5);
    const plateau = 0.06 * Math.exp(-((x - 0.3) ** 2) / 0.35 - ((z - 0.1) ** 2) / 0.4);
    const lumps = 0.055 * fbm(x * 2.9 + 9.3, z * 3.1 + 2.1, 303, 3);
    // strong broad asymmetry so the unpaired regions do not coincidentally agree
    const tilt = 0.14 * z - 0.05 * x + 0.06;
    return ridge + plateau + lumps + tilt;
  };

  // Mirror-paired gems: inside a small disc the local profile is authored in a shared
  // "left-frame" coordinate u = |x|, so both sides carry exactly the same shape.
  const gemCentreZ = 0.22;
  const gemProfile = (u, z) => {
    const d = Math.hypot(u - 0.62, z - gemCentreZ);
    const R = 0.34;
    const t = Math.max(0, 1 - d / R);
    return 0.12 * t * t * (3 - 2 * t);
  };
  const blend = (x, z) => {
    const d = Math.hypot(Math.abs(x) - 0.62, z - gemCentreZ);
    const t = Math.min(1, Math.max(0, (0.40 - d) / 0.26));
    return t * t * (3 - 2 * t);
  };
  const h = (base) => (x, z) => {
    const w = blend(x, z);
    return base(x, z) * (1 - w) + gemProfile(Math.abs(x), z) * w;
  };

  let cursor = gridSide(
    { xMin: -1.0, xMax: 0, zMin: -0.75, zMax: 0.75, nx: 26, nz: 28, height: h(baseL) },
    positions,
    indices
  );
  cursor = gridSide(
    { xMin: 0, xMax: 1.0, zMin: -0.75, zMax: 0.75, nx: 22, nz: 24, height: h(baseR), offset: cursor },
    positions,
    indices
  );

  return finish('asymmetric-local', positions, indices, {
    description: '整体非对称的左右两侧，仅在两处浮雕（x=±0.62, z=0.22）存在真实镜像对应；其余区域应显示缺伴点。',
    unitScale: 1,
    expected: { symmetric: false, localMirror: true, differentDensity: true },
    features: [
      { kind: 'mirrored-pair', side: 'both', position: [-0.62, gemProfile(0.62, gemCentreZ), gemCentreZ], radius: 0.20 },
      { kind: 'mirrored-pair', side: 'both', position: [0.62, gemProfile(0.62, gemCentreZ), gemCentreZ], radius: 0.20 },
    ],
  });
}

export function buildThinPlate() {
  const positions = [];
  const indices = [];
  const wave = (x, z) => 0.012 * Math.sin(2.3 * x) * Math.cos(1.7 * z) + 0.02 * smoothBump(x, z, 0.5, 0.2, 0.3, 1) + 0.02 * smoothBump(x, z, -0.5, 0.2, 0.3, 1);
  const half = 0.018;
  const nx = 34;
  const nz = 26;
  const xMin = -1.0, xMax = 1.0, zMin = -0.7, zMax = 0.7;
  const topBase = positions.length / 3;
  for (let j = 0; j <= nz; j++) {
    const z = zMin + ((zMax - zMin) * j) / nz;
    for (let i = 0; i <= nx; i++) {
      const x = xMin + ((xMax - xMin) * i) / nx;
      positions.push(x, wave(x, z) + half, z);
    }
  }
  const row = nx + 1;
  for (let j = 0; j < nz; j++) {
    for (let i = 0; i < nx; i++) {
      const a = topBase + j * row + i;
      const b = a + 1;
      const c = a + row;
      const d = c + 1;
      indices.push(a, b, c, b, d, c);
    }
  }
  const bottomBase = positions.length / 3;
  for (let j = 0; j <= nz; j++) {
    const z = zMin + ((zMax - zMin) * j) / nz;
    for (let i = 0; i <= nx; i++) {
      const x = xMin + ((xMax - xMin) * i) / nx;
      positions.push(x, wave(x, z) - half, z);
    }
  }
  for (let j = 0; j < nz; j++) {
    for (let i = 0; i < nx; i++) {
      const a = bottomBase + j * row + i;
      const b = a + 1;
      const c = a + row;
      const d = c + 1;
      indices.push(a, c, b, b, c, d);
    }
  }
  // rim walls
  const wall = (a, b, c, d) => indices.push(a, b, c, b, d, c);
  for (let i = 0; i < nx; i++) {
    const aT = topBase + i;
    const bT = aT + 1;
    const aB = bottomBase + i;
    const bB = aB + 1;
    wall(aT, aB, bT, bB);
    const cT = topBase + nz * row + i;
    const dT = cT + 1;
    const cB = bottomBase + nz * row + i;
    const dB = cB + 1;
    wall(cT, dT, cB, dB);
  }
  for (let j = 0; j < nz; j++) {
    const aT = topBase + j * row;
    const bT = aT + row;
    const aB = bottomBase + j * row;
    const bB = aB + row;
    wall(aT, bT, aB, bB);
    const cT = aT + nx;
    const dT = bT + nx;
    const cB = aB + nx;
    const dB = bB + nx;
    wall(cT, cB, dT, dB);
  }

  return finish('thin-plate', positions, indices, {
    description: '厚度 0.036 的薄壳，上下表面法线相反；对应必须留在同一面，不能穿厚匹配到背面。',
    unitScale: 1,
    expected: { thin: true, thickness: half * 2 },
    features: [],
  });
}

export function buildRadialBlossom() {
  const positions = [];
  const indices = [];
  const N = 44;
  const extent = 1.0;

  // Four-fold symmetric heightfield: the cos(4θ) lobes and the centred dome are
  // invariant under 90° rotation, so order-4 radial symmetry has true surface
  // correspondence. One off-axis bump in a single quadrant deliberately breaks the
  // symmetry to make unmatched (interior) regions observable under rotation too.
  const height = (x, z) => {
    const r = Math.hypot(x, z);
    const theta = Math.atan2(z, x);
    const dome = 0.34 * Math.max(0, 1 - (r / 1.08) ** 2) ** 0.8;
    const lobes = 0.10 * Math.cos(4 * theta) * Math.max(0, 1 - (r / 1.15) ** 2) ** 1.4;
    const ripple = 0.008 * Math.cos(6.5 * r);
    const bump = smoothBump(x, z, 0.5, 0.5, 0.16, 0.09);
    return dome + lobes + ripple + bump;
  };

  gridSide(
    { xMin: -extent, xMax: extent, zMin: -extent, zMax: extent, nx: N, nz: N, height },
    positions,
    indices
  );

  return finish('radial-blossom', positions, indices, {
    description: '四重旋转对称的方形浮雕（cos4θ 花瓣），另有单象限脊状隆起破坏对称；用于检验有限旋转对称的真实表面对应与缺伴点。',
    unitScale: 1,
    expected: { symmetric: true, radialOrder: 4, hasUnpairedFeature: true },
    features: [
      { kind: 'unpaired', side: 'one-quadrant', position: [0.5, height(0.5, 0.5), 0.5], radius: 0.16 },
    ],
  });
}

export { buildLockedTabReference };

export function buildAllModels() {
  return [buildDenseBilateral(), buildAsymmetricLocal(), buildThinPlate(), buildRadialBlossom(), buildLockedTabReference()];
}
