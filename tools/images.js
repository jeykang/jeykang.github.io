// Remakes the pictures in static/ from the built site: the image shown when a
// link is shared, the iPhone icon and the fallback tab icon. Only needed after
// the drawing, the colours or the name change. Needs Node and Playwright:
//
//   npm install --no-save playwright && npx playwright install chromium
//   python build.py && node tools/images.js && python build.py

const { chromium } = require("playwright");
const fs = require("fs");
const path = require("path");
const { pathToFileURL } = require("url");

const dist = path.join(__dirname, "..", "dist");
const out = (name) => path.join(__dirname, "..", "static", name);

// An .ico file is a short table of contents followed by ordinary PNGs.
function ico(images) {
  const head = Buffer.alloc(6 + 16 * images.length);
  head.writeUInt16LE(1, 2);
  head.writeUInt16LE(images.length, 4);
  let offset = head.length;
  images.forEach(({ size, png }, i) => {
    const at = 6 + 16 * i;
    head.writeUInt8(size, at);
    head.writeUInt8(size, at + 1);
    head.writeUInt16LE(1, at + 4);
    head.writeUInt16LE(32, at + 6);
    head.writeUInt32LE(png.length, at + 8);
    head.writeUInt32LE(offset, at + 12);
    offset += png.length;
  });
  return Buffer.concat([head, ...images.map(({ png }) => png)]);
}

(async () => {
  const browser = await chromium.launch();

  const page = await browser.newPage({ viewport: { width: 1200, height: 630 }, reducedMotion: "reduce" });
  await page.goto(pathToFileURL(path.join(dist, "index.html")).href);
  await page.addStyleTag({ content: ".bar, .caption { display: none } .hero { height: 638px; margin-top: -8px }" });
  await page.evaluate(() => document.fonts.ready);
  await page.screenshot({ path: out("card.png") });
  const colour = (name) => page.evaluate((n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim(), name);
  const [ink, signal] = [await colour("--ink"), await colour("--signal")];

  const favicon = fs.readFileSync(path.join(dist, "favicon.svg"), "utf8");
  const icon = await browser.newPage();
  async function draw(svg, size, scale, background) {
    await icon.setViewportSize({ width: size, height: size });
    await icon.setContent(`<body style="margin:0;height:100vh;display:grid;place-items:center;background:${background}">
      <div style="width:${scale * 100}%">${svg}</div>`);
    return icon.screenshot({ omitBackground: true });
  }
  const tile = favicon.replace(signal, ink).replace('stroke-width="13"', 'stroke-width="11"');
  fs.writeFileSync(out("apple-touch-icon.png"), await draw(tile, 180, 0.8, signal));
  const sizes = [];
  for (const size of [16, 32, 48]) sizes.push({ size, png: await draw(favicon, size, 1, "none") });
  fs.writeFileSync(out("favicon.ico"), ico(sizes));

  await browser.close();
})();
