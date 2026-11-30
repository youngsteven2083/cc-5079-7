import { computeBbox } from '../core/geometry.js';

const PALETTE = {
  bg: '#0f1319',
  grid: 'rgba(94, 112, 138, 0.14)',
  axis: 'rgba(90, 155, 255, 0.35)',
  surface: '#2c4152',
  surfaceEdge: 'rgba(140, 180, 205, 0.16)',
  matched: '#59c7b4',
  unmatched: '#d8697a',
  touched: '#ffd166',
  partner: '#7be0c9',
  text: '#8d99ab',
  textStrong: '#e7ecf3',
};

export class CorrespondencePanel {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this._resize();
    this._ro = new ResizeObserver(() => { this._resize(); this.draw(); });
    this._ro.observe(canvas.parentElement);
    this.state = null;
  }

  _resize() {
    const parent = this.canvas.parentElement;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = parent.clientWidth;
    const h = parent.clientHeight;
    this.canvas.width = Math.max(1, Math.floor(w * dpr));
    this.canvas.height = Math.max(1, Math.floor(h * dpr));
    this.canvas.style.width = `${w}px`;
    this.canvas.style.height = `${h}px`;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.w = w;
    this.h = h;
  }

  setState(state) {
    this.state = state;
    this.draw();
  }

  draw() {
    const ctx = this.ctx;
    const { w, h } = this;
    if (!w || !h) return;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = PALETTE.bg;
    ctx.fillRect(0, 0, w, h);
    const st = this.state;
    if (!st) {
      ctx.fillStyle = PALETTE.text;
      ctx.font = '12px ui-monospace, monospace';
      ctx.fillText('等待对应数据…', 14, 24);
      return;
    }

    const pad = 18;
    const innerW = w - pad * 2;
    const innerH = h - pad * 2;
    const { engine, correspondence, strokeReport, showUnmatched } = st;
    const bbox = computeBbox(engine.positions);
    const cx = (bbox.min[0] + bbox.max[0]) / 2;
    const cz = (bbox.min[2] + bbox.max[2]) / 2;
    const sx = bbox.size[0] || 1;
    const sz = bbox.size[2] || 1;
    const scale = Math.min(innerW / sx, innerH / sz) * 0.9;
    const ox = pad + innerW / 2;
    const oy = pad + innerH / 2;
    const px = (x) => ox + (x - cx) * scale;
    const py = (z) => oy + (z - cz) * scale * 0.92;

    ctx.strokeStyle = PALETTE.grid;
    ctx.lineWidth = 1;
    for (let i = 0; i <= 6; i++) {
      const gx = pad + (innerW * i) / 6;
      ctx.beginPath(); ctx.moveTo(gx, pad); ctx.lineTo(gx, h - pad); ctx.stroke();
      const gy = pad + (innerH * i) / 6;
      ctx.beginPath(); ctx.moveTo(pad, gy); ctx.lineTo(w - pad, gy); ctx.stroke();
    }

    const indices = engine.indices;
    const nTri = indices.length / 3;
    const centro = engine.worldCentroids;
    const corr = correspondence;
    const matchedTri = corr ? corr.validMask : null;

    // correspondence lines first (behind surfaces)
    if (corr && corr.records) {
      ctx.lineWidth = 0.6;
      for (let t = 0; t < nTri; t += 2) {
        const rec = corr.records[t];
        if (!rec || !rec.valid) continue;
        const q = rec.targetTriangle;
        ctx.strokeStyle = 'rgba(89, 199, 180, 0.13)';
        ctx.beginPath();
        ctx.moveTo(px(centro[t * 3]), py(centro[t * 3 + 2]));
        ctx.lineTo(px(centro[q * 3]), py(centro[q * 3 + 2]));
        ctx.stroke();
      }
    }

    // surfaces: draw each triangle flat-shaded by correspondence state
    ctx.fillStyle = PALETTE.surface;
    ctx.strokeStyle = PALETTE.surfaceEdge;
    ctx.lineWidth = 0.4;
    const touched = new Set(strokeReport?.touchedVertices || []);
    const partners = new Set(strokeReport?.targetVertices || []);
    // Draw silhouette by projecting every triangle; colour encodes correspondence state.
    for (let t = 0; t < nTri; t++) {
      const a = indices[t * 3], b = indices[t * 3 + 1], c = indices[t * 3 + 2];
      const pA = engine.vertexWorldPosition(a);
      const pB = engine.vertexWorldPosition(b);
      const pC = engine.vertexWorldPosition(c);
      let color = PALETTE.surface;
      if (touched.has(a) || touched.has(b) || touched.has(c)) color = 'rgba(255, 209, 102, 0.34)';
      else if (partners.has(a) || partners.has(b) || partners.has(c)) color = 'rgba(123, 224, 201, 0.26)';
      else if (matchedTri && matchedTri[t]) color = 'rgba(89, 199, 180, 0.20)';
      else if (showUnmatched) color = 'rgba(216, 105, 122, 0.22)';
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.moveTo(px(pA[0]), py(pA[2]));
      ctx.lineTo(px(pB[0]), py(pB[2]));
      ctx.lineTo(px(pC[0]), py(pC[2]));
      ctx.closePath();
      ctx.fill();
    }

    // axis
    const planeX = st.planeOrigin ? st.planeOrigin[0] : 0;
    if (st.mode === 'mirror' && st.planeNormal) {
      ctx.strokeStyle = PALETTE.axis;
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      if (Math.abs(st.planeNormal[2]) > Math.abs(st.planeNormal[0])) {
        const y = py(planeX);
        ctx.moveTo(pad, y); ctx.lineTo(w - pad, y);
      } else {
        const x = px(planeX);
        ctx.moveTo(x, pad); ctx.lineTo(x, h - pad);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    } else if (st.mode === 'radial' && st.radialOrigin) {
      ctx.strokeStyle = PALETTE.axis;
      ctx.setLineDash([3, 4]);
      const cz0 = py(st.radialOrigin[2]);
      ctx.beginPath(); ctx.moveTo(pad, cz0); ctx.lineTo(w - pad, cz0); ctx.stroke();
      ctx.setLineDash([]);
    }

    // legend chips
    ctx.font = '10px ui-monospace, monospace';
    const legend = [
      [PALETTE.matched, '对应'],
      [PALETTE.unmatched, '缺伴'],
      [PALETTE.touched, '本笔'],
      [PALETTE.partner, '传播'],
    ];
    let lx = pad;
    for (const [c, label] of legend) {
      ctx.fillStyle = c;
      ctx.beginPath(); ctx.arc(lx + 4, h - 9, 3.5, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = PALETTE.text;
      ctx.fillText(label, lx + 12, h - 6);
      lx += 12 + ctx.measureText(label).width + 14;
    }

    if (!corr) {
      ctx.fillStyle = PALETTE.text;
      ctx.font = '11px ui-monospace, monospace';
      ctx.fillText('对称已关闭', w - 90, 20);
    }
  }
}
