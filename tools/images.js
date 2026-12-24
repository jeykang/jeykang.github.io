// Regenerate the images in static/ from the built site (social preview, Apple
// touch icon, fallback favicon). Run only after changing the drawing, colours,
// name, tagline or lead sentence. Requires Node and Playwright:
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

  const favicon = fs.readFileSync(path.join(dist, "favicon.svg"), "utf8");
  async function icon(size) {
    await page.setViewportSize({ width: size, height: size });
    await page.setContent(`<body style="margin:0">${favicon}`);
    return page.screenshot();
  }
  fs.writeFileSync(out("apple-touch-icon.png"), await icon(180));
  const sizes = [];
  for (const size of [16, 32, 48]) sizes.push({ size, png: await icon(size) });
  fs.writeFileSync(out("favicon.ico"), ico(sizes));

  await browser.close();
})();
