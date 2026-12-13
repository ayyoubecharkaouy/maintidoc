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
  const lines = blocks.flatMap((block) => block.paragraphs.flatMap((paragraph) => paragraph.lines));
  return lines.map((line) => {
    const words = line.words.filter((word) => word.confidence >= minWordConfidence && /[\p{L}\p{N}]/u.test(word.text));
    return words.map((word, index) => {
      if (index === 0) return wordText(word);
      const gap = word.bbox.x0 - words[index - 1].bbox.x1;
      const height = word.bbox.y1 - word.bbox.y0;
      return `${gap > 2 * height ? '\n' : ' '}${wordText(word)}`;
    }).join('');
  }).filter(Boolean).join('\n');
}

function wordText(word) {
  const last = word.symbols.at(-1);
  const previous = word.symbols.at(-2);
  if (/^\p{Lu}{2,}\p{Ll}$/u.test(word.text) && previous && last.bbox.x0 - previous.bbox.x1 > last.bbox.x1 - last.bbox.x0) {
    return `${word.text.slice(0, -1)} ${last.text}`;
  }
  return word.text;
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
        recognized.set(image, detail ? readableText(data.blocks ?? []) : data.text.trim());
      }
      const text = recognized.get(image);
      if (text) results.push(text);
    }

    const text = results.join('\n\n');
    if (indexing) {
      const output = args[2];
      const pending = join(output, `.${process.pid}-${page}.tmp`);
      try {
        await writeFile(pending, text, 'utf8');
        await rename(pending, join(output, `${page}.txt`));
      } finally {
        await rm(pending, { force: true });
      }
    } else {
      process.stdout.write(text);
    }
  }
} finally {
  await worker.terminate();
}
