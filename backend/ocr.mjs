import { readFile, rename, rm, symlink, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import english from '@tesseract.js-data/eng';
import french from '@tesseract.js-data/fra';
import sharp from 'sharp';
import { createWorker, OEM, PSM } from 'tesseract.js';

const args = process.argv.slice(2);
const indexing = args[0] === '--index';
const detail = args[0] === '--detail';
const pages = indexing ? JSON.parse(await readFile(args[1], 'utf8')) : { 1: detail ? args.slice(1) : args };
const temporaryDirectory = dirname(Object.values(pages)[0][0]);
const languages = [english, french];
const minWordConfidence = 72;

async function diagramImage(image) {
  const { data, info: { width, height, channels } } = await sharp(image, { limitInputPixels: 16_000_000 })
    .flatten({ background: '#fff' })
    .toColourspace('srgb')
    .raw()
    .toBuffer({ resolveWithObject: true });

  // Retain dark lettering while reducing the contrast of coloured diagram shapes.
  const lightness = Buffer.alloc(width * height);
  for (let pixel = 0; pixel < lightness.length; pixel += 1) {
    const offset = pixel * channels;
    lightness[pixel] = Math.max(data[offset], data[offset + 1], data[offset + 2]);
  }

  const scale = Math.max(1, Math.min(2, 2000 / Math.max(width, height)));
  return sharp(lightness, { raw: { width, height, channels: 1 } })
    .resize(Math.round(width * scale), Math.round(height * scale))
    .withMetadata({ density: 300 })
    .png()
    .toBuffer();
}

function readableText(blocks) {
  const lines = wordLines(blocks).map((line) => line.filter((word) => word.confidence >= minWordConfidence));
  return wordGroups(lines).map((words) => words.map(wordText).join(' ')).join('\n');
}

function wordLines(blocks) {
  return blocks.flatMap((block) => block.paragraphs.flatMap((paragraph) => paragraph.lines.map((line) => line.words)));
}

function wordText(word) {
  const last = word.symbols.at(-1);
  const previous = word.symbols.at(-2);
  if (/^\p{Lu}{2,}\p{Ll}$/u.test(word.text) && previous && last.bbox.x0 - previous.bbox.x1 > last.bbox.x1 - last.bbox.x0) {
    return `${word.text.slice(0, -1)} ${last.text}`;
  }
  return word.text;
}

function wordGroups(lines) {
  const groups = [];
  for (const words of lines) {
    let group = [];
    for (const word of words) {
      if (!/[\p{L}\p{N}]/u.test(word.text)) continue;
      const previous = group.at(-1);
      if (previous && word.bbox.x0 - previous.bbox.x1 > 2 * Math.min(
        word.bbox.y1 - word.bbox.y0, previous.bbox.y1 - previous.bbox.y0,
      )) {
        groups.push(group);
        group = [];
      }
      group.push(word);
    }
    if (group.length) groups.push(group);
  }
  return groups;
}

function bounds(words) {
  return {
    left: Math.min(...words.map((word) => word.bbox.x0)),
    top: Math.min(...words.map((word) => word.bbox.y0)),
    right: Math.max(...words.map((word) => word.bbox.x1)),
    bottom: Math.max(...words.map((word) => word.bbox.y1)),
  };
}

async function recoverLabel(worker, image, box, anchor, width, height) {
  const left = Math.max(0, box.left - 4);
  const right = Math.min(width, box.right + 4);
  const top = Math.max(0, anchor.top - 4);
  const bottom = Math.min(height, anchor.bottom + 4);
  const cropped = await sharp(image)
    .extract({ left, top, width: right - left, height: bottom - top })
    .resize({ height: 64 })
    .extend({ top: 12, bottom: 12, left: 12, right: 12, background: '#fff' })
    .png().toBuffer();
  const { data } = await worker.recognize(cropped, { tessedit_pageseg_mode: PSM.SINGLE_LINE }, { blocks: true });
  const text = readableText(data.blocks ?? []).trim();
  return text.includes('\n') ? '' : text;
}

async function diagramPanels(worker, image, blocks) {
  const { width, height } = await sharp(image).metadata();
  const lines = wordLines(blocks);
  const groups = wordGroups(lines).map((words) => ({ words, ...bounds(words) }));
  const headings = groups.filter(({ words, top, bottom }) => words.length >= 2
    && words.every((word) => word.confidence >= minWordConfidence)
    && top > 0.45 * height && top < 0.8 * height && bottom - top > 0.03 * height);

  let pair;
  let bestHeight = 0;
  // Side-by-side headings mark the lower edge of the two drawing panels.
  for (const left of headings) {
    for (const right of headings) {
      const pairHeight = Math.min(left.bottom - left.top, right.bottom - right.top);
      if (left.left < width * 0.25 && left.right < right.left && right.left > width * 0.42
          && Math.abs(left.top - right.top) < pairHeight / 2 && pairHeight > bestHeight) {
        pair = [left, right];
        bestHeight = pairHeight;
      }
    }
  }
  if (!pair) return [];

  const middle = Math.round(pair[1].left - width * 0.02);
  const top = Math.max(0, ...groups.filter((group) => group.left < middle && group.right > middle
    && group.bottom < height * 0.2).map((group) => group.bottom));
  const bottom = Math.min(...pair.map((heading) => heading.top));
  const panels = [];
  for (const [index, heading] of pair.entries()) {
    const left = index === 0 ? 0 : middle;
    const right = index === 0 ? middle : width;
    const candidates = wordGroups(lines.map((line) => line.filter(({ bbox }) => bbox.x0 >= left
      && bbox.x1 <= right && bbox.y0 >= top && bbox.y1 <= bottom)));
    const labels = [];
    for (const group of candidates) {
      const confident = group.filter((word) => word.confidence >= minWordConfidence);
      if (confident.length === 0 || group.length > 5) continue;
      const anchor = bounds(confident);
      if (anchor.bottom - anchor.top > 1.25 * bestHeight || !confident.some((word) => /\p{L}/u.test(word.text))) continue;
      const label = group.length === confident.length
        ? confident.map(wordText).join(' ')
        : await recoverLabel(worker, image, bounds(group), anchor, width, height);
      if (label) labels.push(label);
    }
    panels.push({ title: heading.words.map(wordText).join(' '), labels: [...new Set(labels)] });
  }
  return panels;
}

for (const language of languages) {
  const filename = `${language.code}.traineddata.gz`;
  await symlink(
    resolve(language.langPath, '../4.0.0_best_int', filename),
    join(temporaryDirectory, filename),
  );
}

const worker = await createWorker(languages.map(({ code }) => code), OEM.LSTM_ONLY, {
  langPath: temporaryDirectory,
  cacheMethod: 'none',
});

try {
  await worker.setParameters({ tessedit_pageseg_mode: detail ? PSM.SINGLE_BLOCK : PSM.SPARSE_TEXT });
  const recognized = new Map();
  for (const [page, images] of Object.entries(pages)) {
    const results = [];
    for (const image of new Set(images)) {
      if (!recognized.has(image)) {
        const input = detail ? await diagramImage(image) : image;
        const { data } = await worker.recognize(input, {}, { blocks: detail });
        recognized.set(image, detail ? {
          text: readableText(data.blocks ?? []),
          panels: await diagramPanels(worker, input, data.blocks ?? []),
        } : data.text.trim());
      }
      const text = recognized.get(image);
      if (text) results.push(text);
    }

    if (detail) {
      process.stdout.write(JSON.stringify({
        text: results.map((item) => item.text).filter(Boolean).join('\n\n'),
        panels: results.flatMap((item) => item.panels),
      }));
    } else if (indexing) {
      const output = args[2];
      const pending = join(output, `.${process.pid}-${page}.tmp`);
      try {
        await writeFile(pending, results.join('\n\n'), 'utf8');
        await rename(pending, join(output, `${page}.txt`));
      } finally {
        await rm(pending, { force: true });
      }
    } else {
      process.stdout.write(results.join('\n\n'));
    }
  }
} finally {
  await worker.terminate();
}
