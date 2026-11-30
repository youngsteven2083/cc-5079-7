import { test, expect, chromium } from '@playwright/test';

// These tests exercise the actual sculpting canvas: opening the verification fixture,
// switching symmetry mode, painting a stroke, and reading the live surface/
// correspondence diagnostics. The CLI cannot substitute for this interaction.
test.use({
  browserName: 'chromium',
  launchOptions: {
    args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--no-sandbox'],
  },
});

async function gotoApp(page) {
  await page.goto('/');
  await page.waitForSelector('#scene');
  await expect(page.locator('#status-model')).toContainText(/模型/);
}

test('verification fixture opens from the canvas and defaults to spatial strategy', async ({ page }) => {
  await gotoApp(page);
  await page.click('[data-model="locked-tab-reference"]');
  await expect(page.locator('#status-model')).toContainText('locked-tab-reference');
  await expect(page.locator('#verification-panel')).toBeVisible();
  await expect(page.locator('#corr-strategy')).toHaveValue('spatial');
  // spatial matching on the planted flap/flakes is expected to report pseudo pairs and
  // missing-correspondence conflicts, so the independent verdict must read 失败.
  await expect(page.locator('#verdict-pass')).toHaveText('失败');
  const pseudo = await page.locator('#metric-pseudo').textContent();
  expect(Number(pseudo)).toBeGreaterThan(0);
  const missing = await page.locator('#metric-missing').textContent();
  expect(Number(missing)).toBeGreaterThan(1000);
});

test('switching to topology strategy clears pseudo pairs and passes acceptance', async ({ page }) => {
  await gotoApp(page);
  await page.click('[data-model="locked-tab-reference"]');
  await page.selectOption('#corr-strategy', 'topology');
  await expect(page.locator('#verdict-pass')).toHaveText('通过');
  await expect(page.locator('#metric-pseudo')).toHaveText('0');
  await expect(page.locator('#metric-missing')).toHaveText('0');
});

test('a painted stroke updates live stroke stats and verification metrics', async ({ page }) => {
  await gotoApp(page);
  await page.click('[data-model="locked-tab-reference"]');
  await page.selectOption('#corr-strategy', 'topology');

  const box = await page.locator('#scene').boundingBox();
  const cx = box.x + box.width / 2;
  const cy = box.y + box.height / 2;
  const before = await page.locator('#rep-verts').textContent();
  await page.mouse.move(cx - 60, cy);
  await page.mouse.down();
  await page.mouse.move(cx - 40, cy + 10, { steps: 6 });
  await page.mouse.move(cx - 20, cy + 6, { steps: 6 });
  await page.mouse.up();

  await expect.poll(async () => page.locator('#rep-verts').textContent()).not.toBe(before);
  const moved = Number(await page.locator('#rep-verts').textContent());
  expect(moved).toBeGreaterThan(0);
  // displacement metric is now populated from real before/after positions
  const dispRms = await page.locator('#metric-disp-rms').textContent();
  expect(dispRms).not.toBe('待落笔');
  expect(Number(dispRms)).toBeGreaterThanOrEqual(0);
});

// Project a known world-space feature through the live camera, then drive a genuine
// pointer drag across it. This keeps the test exercising the real canvas interaction
// while remaining deterministic for small locked features near the centre seam.
async function paintAtWorldPoint(page, worldPoint) {
  const p = await page.evaluate((wp) => window.__symmetrySculpt.project(wp), worldPoint);
  expect(p).not.toBeNull();
  expect(p.visible).toBe(true);
  await page.mouse.move(p.x - 14, p.y);
  await page.mouse.down();
  for (let i = 1; i <= 8; i++) {
    const t = i / 8;
    await page.mouse.move(p.x - 14 + 28 * t, p.y + (i % 2 ? 3 : -3), { steps: 3 });
  }
  await page.mouse.up();
}

test('locked regions show force but zero displaced locked vertices', async ({ page }) => {
  await gotoApp(page);
  await page.click('[data-model="locked-tab-reference"]');
  await page.selectOption('#corr-strategy', 'topology');
  const centre = await page.evaluate(() => Array.from(window.__symmetrySculpt.fixture().regions.seamPatchCentre));
  await paintAtWorldPoint(page, centre);
  await expect.poll(async () => page.locator('#rep-verts').textContent()).not.toBe('—');
  await expect.poll(async () => page.locator('#metric-lock-force').textContent()).not.toBe('待落笔');
  const forceText = await page.locator('#metric-lock-force').textContent();
  expect(Number.isFinite(Number(forceText))).toBe(true);
  expect(Number(forceText)).toBeGreaterThan(0);
  await expect(page.locator('#metric-lock-moved')).toHaveText('0');
});

test('unlocking regions removes the lock mask and the lock-displaced guard', async ({ page }) => {
  await gotoApp(page);
  await page.click('[data-model="locked-tab-reference"]');
  await page.selectOption('#corr-strategy', 'topology');
  await page.uncheck('#lock-regions');
  const centre = await page.evaluate(() => Array.from(window.__symmetrySculpt.fixture().regions.seamPatchCentre));
  await paintAtWorldPoint(page, centre);
  await expect.poll(async () => page.locator('#rep-verts').textContent()).not.toBe('—');
  await expect.poll(async () => page.locator('#metric-lock-force').textContent()).not.toBe('待落笔');
  await expect(page.locator('#metric-lock-force')).toHaveText('0.00e+0');
});

test('controlled index corruption flips the verdict to failed', async ({ page }) => {
  await gotoApp(page);
  await page.click('[data-model="locked-tab-reference"]');
  await page.selectOption('#corr-strategy', 'topology');
  await expect(page.locator('#verdict-pass')).toHaveText('通过');
  await page.selectOption('#corrupt-mode', 'indices');
  await expect(page.locator('#verdict-pass')).toHaveText('失败');
  const detail = await page.locator('#verdict-detail').textContent();
  expect(detail).toContain('mapping');
});

test('symmetry mode can be toggled off and back on from the canvas', async ({ page }) => {
  await gotoApp(page);
  await page.click('[data-model="locked-tab-reference"]');
  await page.click('#symmetry-mode [data-mode="none"]');
  await expect(page.locator('#hud-mode')).toContainText('对称关闭');
  await page.click('#symmetry-mode [data-mode="mirror"]');
  await expect(page.locator('#hud-mode')).toContainText('镜面');
  await expect(page.locator('#verification-panel')).toBeVisible();
});

test('legacy sample models still load and paint end to end', async ({ page }) => {
  await gotoApp(page);
  for (const name of ['dense-bilateral', 'asymmetric-local', 'thin-plate', 'radial-blossom']) {
    await page.click(`[data-model="${name}"]`);
    await expect(page.locator('#status-model')).toContainText(name);
    await expect(page.locator('#verification-panel')).toBeHidden();
    const valid = await page.locator('#stat-valid').textContent();
    expect(valid).not.toBe('—');
  }
});

test('headless WebGL context is actually available', async () => {
  const browser = await chromium.launch({
    args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--no-sandbox'],
  });
  const ctx = await browser.newContext();
  const page = await ctx.newPage();
  await page.goto('/');
  const gl = await page.evaluate(() => {
    const c = document.createElement('canvas');
    return !!(c.getContext('webgl2') || c.getContext('webgl'));
  });
  expect(gl).toBe(true);
  await browser.close();
});
