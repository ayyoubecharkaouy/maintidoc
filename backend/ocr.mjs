import { readFile, rename, rm, symlink, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import english from '@tesseract.js-data/eng';
import french from '@tesseract.js-data/fra';
import { createWorker, OEM, PSM } from 'tesseract.js';

const args = process.argv.slice(2);
const indexing = args[0] === '--index';
const pages = indexing ? JSON.parse(await readFile(args[1], 'utf8')) : { 1: args };
const temporaryDirectory = dirname(Object.values(pages)[0][0]);
const languages = [english, french];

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
  await worker.setParameters({ tessedit_pageseg_mode: PSM.SPARSE_TEXT });
  const recognized = new Map();
  for (const [page, images] of Object.entries(pages)) {
    const results = [];
    for (const image of new Set(images)) {
      if (!recognized.has(image)) {
        const { data } = await worker.recognize(image);
        recognized.set(image, data.text.trim());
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
