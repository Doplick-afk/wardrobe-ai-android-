import { readFileSync } from 'node:fs';
import { strict as assert } from 'node:assert';

const html = readFileSync(new URL('../www/index.html', import.meta.url), 'utf8');
const scripts = [...html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/gi)].map(m => m[1]);
assert(scripts.length > 0, 'No inline application script found');
for (const [index, source] of scripts.entries()) {
  try { new Function(source); }
  catch (error) { throw new Error('Inline script ' + (index + 1) + ' has a syntax error: ' + error.message); }
}
const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map(m => m[1]);
const duplicates = ids.filter((id, i) => ids.indexOf(id) !== i);
assert.equal(duplicates.length, 0, 'Duplicate element IDs: ' + [...new Set(duplicates)].join(', '));

const pageIds = new Set([...html.matchAll(/<section class="page(?: active)?" id="([^"]+)"/g)].map(m => m[1]));
const navTargets = [...html.matchAll(/data-page="([^"]+)"/g)].map(m => m[1]);
for (const target of navTargets) assert(pageIds.has(target), 'Navigation target has no page: ' + target);

for (const id of ['overview','wardrobe','stylist','tryon','planner','profile','itemForm','tryonPersonFile','tryonChoices','tryonResult']) {
  assert(ids.includes(id), 'Required UI element missing: ' + id);
}
assert(!html.includes('http://127.0.0.1:8000'), 'Found a broken localhost-only API dependency');
console.log('WARDROBE AI UI checks passed: ' + ids.length + ' unique IDs, ' + pageIds.size + ' pages, ' + scripts.length + ' script block(s).');

// Storage regression checks: wardrobe metadata stays small; binary photos live in IndexedDB.
assert(html.includes("indexedDB.open(TRYON_DB,2)"), 'IndexedDB schema v2 is required');
assert(html.includes("createObjectStore(GARMENT_STORE)"), 'Garment photo object store is missing');
assert(html.includes('await garmentPhotoPut(id,dataUrlToBlob(pendingImage))'), 'New garment photos must be stored as Blobs in IndexedDB');
assert(html.includes('migrateLegacyGarmentImages()'), 'Legacy data-URL photo migration must be retained');
assert(!html.includes('image:pendingImage'), 'Do not store photo data URLs in localStorage wardrobe metadata');
assert(html.includes('hydrateGarmentImages(box)'), 'Fitting room must load local garment photos');
console.log('WARDROBE AI storage checks passed: garment images use IndexedDB.');

assert(html.includes('<script src="vision.bundle.js"></script>'), 'Offline vision bridge bundle is not loaded');
assert(html.includes('window.WardrobeVision.analyzeImage'), 'Garment recognition UI is not connected to the native vision bridge');
assert(html.includes('estimateGarmentColor'), 'Local garment color estimation is missing');
console.log('WARDROBE AI native vision integration checks passed.');


assert(!html.includes('tryonApiUrl'), 'Remote try-on server settings must not be present');
assert(!html.includes('wardrobe_vton_url'), 'Remote try-on endpoint storage must not be present');
assert(!html.includes("fetch(cfg.url+'/v1/try-on'"), 'Remote try-on API call must not be present');
assert(html.includes('window.WardrobeTryOn.getStatus'), 'Offline VTON capability gate is not connected');
assert(html.includes('Не удалось выполнить примерку:'), 'Offline try-on error state must be explicit');
assert(html.includes('window.WardrobeTryOn.tryOn'), 'Offline VTON inference bridge is not called');
assert(html.includes('personMaskBase64'), 'Person garment-region mask is not prepared for VTON');
console.log('WARDROBE AI offline-only checks passed: no remote try-on API or server configuration.');
