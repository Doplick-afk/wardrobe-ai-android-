import { build } from 'esbuild';
await build({
  entryPoints: ['www/vision.js'],
  bundle: true,
  format: 'iife',
  platform: 'browser',
  target: ['es2020'],
  outfile: 'www/vision.bundle.js',
  sourcemap: false,
});
console.log('WARDROBE AI native bridge bundle created.');
