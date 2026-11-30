#!/usr/bin/env node
// Auxiliary command-line companion to the graphical symmetry-sculpt canvas.
// It runs the same core engine (models -> correspondence -> sculpt dab) so the
// correspondence data can be inspected / exported without a browser. The primary
// entry point for symmetric sculpting is the web UI (see README.md).
import { writeFileSync } from 'node:fs';
import { Vector3 } from 'three';
import { Matrix4 } from 'three';
import { buildAllModels } from '../src/core/models.js';
import { SymmetrySolver, buildSymmetricTransforms } from '../src/core/correspondence.js';
import { SculptEngine } from '../src/core/sculpt.js';

const HELP = `对称塑形 · 命令行辅助工具

图形入口（主要方式）：
  npm install && npm run dev     # 打开终端提示的地址，在浏览器中雕刻
  （左键拖拽雕刻，右键/中键旋转，滚轮缩放；右侧面板显示两侧表面与对应关系）

本命令行只用于在不打开浏览器时检查 / 导出同一套表面对应数据。

用法:
  npm run symmetry -- [选项]

选项:
  --model <name>            测试模型: ${buildAllModels().map((m) => m.name).join(' | ')}（默认 dense-bilateral）
  --mode <none|mirror|radial>  对称模式（默认 mirror）
  --axis <x,y,z>            镜面法线或旋转轴（默认 1,0,0 / 0,1,0）
  --offset <n>              镜面对称面沿 X 的偏移（默认 0）
  --order <n>               旋转对称阶数（默认 4）
  --rot <deg>               物体自身绕 Y 旋转（默认 0）
  --scale <n>               物体自身缩放（默认 1）
  --tolerance <n>           距离容差（对角线比例，默认 0.02）
  --normal-tolerance <deg>  法线容差（默认 29）
  --dab <x,y,z>             在世界坐标落一笔，打印本次笔画明细
  --radius <n>              笔刷半径（默认 0.2）
  --strength <n>            笔刷强度，可为负（默认 0.03）
  --brush <inflate|grab|smooth>  笔刷类型（默认 inflate）
  --dedup <policy>          去重策略: split-half-to-each-side | strongest-weight-wins | direct-stroke-wins
  --export <file>           将模型几何 + 对应数据 + 笔画结果写入 JSON
  --list-models             列出可用模型
  -h, --help                显示本帮助

示例:
  npm run symmetry -- --model asymmetric-local --mode mirror --export corr.json
  npm run symmetry -- --model thin-plate --dab=-0.4,0.03,0.1 --radius 0.2
  npm run symmetry -- --model dense-bilateral --mode radial --axis 0,1,0 --order 4
`;

function parseArgs(argv) {
  const opts = {
    model: 'dense-bilateral',
    mode: 'mirror',
    axis: null,
    offset: 0,
    order: 4,
    rot: 0,
    scale: 1,
    tolerance: 0.02,
    normalTolerance: 29,
    dab: null,
    radius: 0.2,
    strength: 0.03,
    brush: 'inflate',
    dedup: 'split-half-to-each-side',
    export: null,
    listModels: false,
    help: false,
  };
  const vec = (s) => s.split(',').map(Number);
  for (let i = 0; i < argv.length; i++) {
    let arg = argv[i];
    let inline = null;
    const eq = arg.indexOf('=');
    if (eq > 2) { inline = arg.slice(eq + 1); arg = arg.slice(0, eq); }
    const next = () => (inline !== null ? inline : argv[++i]);
    switch (arg) {
      case '--model': opts.model = next(); break;
      case '--mode': opts.mode = next(); break;
      case '--axis': opts.axis = vec(next()); break;
      case '--offset': opts.offset = Number(next()); break;
      case '--order': opts.order = parseInt(next(), 10); break;
      case '--rot': opts.rot = Number(next()); break;
      case '--scale': opts.scale = Number(next()); break;
      case '--tolerance': opts.tolerance = Number(next()); break;
      case '--normal-tolerance': opts.normalTolerance = Number(next()); break;
      case '--dab': opts.dab = vec(next()); break;
      case '--radius': opts.radius = Number(next()); break;
      case '--strength': opts.strength = Number(next()); break;
      case '--brush': opts.brush = next(); break;
      case '--dedup': opts.dedup = next(); break;
      case '--export': opts.export = next(); break;
      case '--list-models': opts.listModels = true; break;
      case '-h':
      case '--help': opts.help = true; break;
      default:
        throw new Error(`未知参数: ${arg}（使用 --help 查看用法）`);
    }
  }
  return opts;
}

function worldMatrix(opts) {
  const m = new Matrix4();
  m.makeRotationY((opts.rot * Math.PI) / 180);
  m.scale(new Vector3(opts.scale, opts.scale, opts.scale));
  return m;
}

function formatSummary(corr) {
  const pct = (100 * corr.validCount) / corr.nTri;
  return [
    `  三角面          ${corr.nTri}`,
    `  有效对应        ${corr.validCount} (${pct.toFixed(1)}%)`,
    `  严格匹配        ${corr.strictCount}`,
    `  缺伴点          ${corr.unmatchedCount}`,
    `  模糊匹配        ${corr.ambiguousCount}`,
    `  对应孤岛        ${corr.islandCount} ${corr.islandSizes.map((s) => s.size).join(',')}`,
    `  距离容差        ${corr.maxDist.toFixed(4)}（对角线 ${corr.diag.toFixed(3)}）`,
  ].join('\n');
}

function main() {
  const opts = parseArgs(process.argv.slice(2));
  const models = buildAllModels();
  if (opts.help) {
    process.stdout.write(HELP);
    return;
  }
  if (opts.listModels) {
    for (const m of models) process.stdout.write(`${m.name.padEnd(18)} ${m.meta?.description ?? ''}\n`);
    return;
  }
  const model = models.find((m) => m.name === opts.model);
  if (!model) throw new Error(`未知模型: ${opts.model}（可用: ${models.map((m) => m.name).join(', ')}）`);

  const transformParams = opts.mode === 'mirror'
    ? { origin: [opts.offset, 0, 0], normal: opts.axis || [1, 0, 0] }
    : opts.mode === 'radial'
      ? { origin: [0, 0, 0], axis: opts.axis || [0, 1, 0], order: opts.order }
      : {};
  const transforms = opts.mode === 'none' ? [] : buildSymmetricTransforms(opts.mode, transformParams);

  const engine = new SculptEngine({
    positions: new Float32Array(model.positions),
    indices: new Uint32Array(model.indices),
    worldMatrix: worldMatrix(opts),
    solverOptions: {
      maxDistanceFactor: opts.tolerance,
      normalTolerance: (opts.normalTolerance * Math.PI) / 180,
    },
  });
  engine.setTransforms([new Matrix4(), ...transforms]);
  engine.rebuildCorrespondence();

  const out = [];
  out.push(`模型        ${model.name}`);
  out.push(`说明        ${model.meta?.description ?? ''}`);
  out.push(`顶点/三角   ${engine.positions.length / 3} / ${model.indices.length / 3}`);
  out.push(`对称模式    ${opts.mode}${opts.mode === 'mirror' ? ` 法线=${(opts.axis || [1, 0, 0]).join(',')} 偏移=${opts.offset}` : opts.mode === 'radial' ? ` 轴=${(opts.axis || [0, 1, 0]).join(',')} 阶=${opts.order}` : ''}`);
  out.push(`物体变换    旋转Y=${opts.rot}° 缩放=${opts.scale}`);
  if (!engine.correspondences.length) {
    out.push('  对称关闭：无对应数据');
  } else {
    for (const corr of engine.correspondences) {
      out.push(`\n[变换 #${corr.transformIndex}]`);
      out.push(formatSummary(corr));
    }
  }

  let dabReport = null;
  if (opts.dab) {
    dabReport = engine.dab({
      center: opts.dab,
      radius: opts.radius,
      strength: opts.strength,
      brush: opts.brush,
      dedupPolicy: opts.dedup,
    });
    out.push('\n[本次笔画]');
    out.push(`  落点            ${opts.dab.map((n) => n.toFixed(3)).join(', ')}  半径=${opts.radius} 强度=${opts.strength} 笔刷=${opts.brush}`);
    out.push(`  原始采样        ${dabReport.directSamples}`);
    out.push(`  对应传播        ${dabReport.mirroredSamples}`);
    out.push(`  去重丢弃        ${dabReport.droppedSamples}（策略 ${opts.dedup}）`);
    out.push(`  无法匹配        ${dabReport.unmatchedSamples}`);
    out.push(`  位移顶点        ${dabReport.touchedVertices.length}`);
    out.push(`  最大位移        ${dabReport.maxDisplacement.toFixed(5)}`);
  }

  process.stdout.write(`${out.join('\n')}\n`);

  if (opts.export) {
    const data = {
      generatedAt: new Date().toISOString(),
      source: 'scripts/symmetry-cli.js',
      model: model.name,
      options: opts,
      correspondence: engine.exportCorrespondence(),
      lastStroke: dabReport
        ? {
          center: dabReport.center,
          radius: dabReport.radius,
          strength: dabReport.strength,
          brush: dabReport.brush,
          directSamples: dabReport.directSamples,
          mirroredSamples: dabReport.mirroredSamples,
          droppedSamples: dabReport.droppedSamples,
          unmatchedSamples: dabReport.unmatchedSamples,
          touchedVertices: dabReport.touchedVertices.length,
          maxDisplacement: dabReport.maxDisplacement,
        }
        : null,
    };
    writeFileSync(opts.export, JSON.stringify(data, null, 2));
    process.stdout.write(`\n已导出 → ${opts.export}\n`);
  }
}

try {
  main();
} catch (err) {
  process.stderr.write(`错误: ${err.message}\n`);
  process.exit(1);
}
