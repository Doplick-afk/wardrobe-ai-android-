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
