const fs = require('fs');
const path = require('path');

const srcDir = path.resolve(__dirname, '..', '..', 'docs');
const destDir = path.resolve(__dirname, '..', 'www');

const FILES_TO_COPY = [
  'index.html',
  'styles.css',
  'app.js',
  'stocks.js',
  'synced_data.js',
  'synced_data.json',
  'icon.svg',
  'manifest.json',
];

fs.rmSync(destDir, { recursive: true, force: true });
fs.mkdirSync(destDir, { recursive: true });

for (const file of FILES_TO_COPY) {
  const src = path.join(srcDir, file);
  const dest = path.join(destDir, file);
  if (fs.existsSync(src)) {
    fs.copyFileSync(src, dest);
    console.log(`Copied ${file}`);
  } else {
    console.warn(`Skipped missing file: ${file}`);
  }
}

console.log('Web assets prepared in mobile/www');
