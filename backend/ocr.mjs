import { symlink } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import english from '@tesseract.js-data/eng';
import french from '@tesseract.js-data/fra';
import { createWorker, OEM, PSM } from 'tesseract.js';

const images = process.argv.slice(2);
const temporaryDirectory = dirname(images[0]);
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
  const results = [];
  for (const image of images) {
    const { data } = await worker.recognize(image);
    const text = data.text.trim();
    if (text) results.push(text);
  }
  process.stdout.write(results.join('\n\n'));
} finally {
  await worker.terminate();
}
