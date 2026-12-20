import { readFileSync } from 'node:fs';
import { strict as assert } from 'node:assert';
const path='android/app/src/main/AndroidManifest.xml';
const manifest=readFileSync(path,'utf8');
assert(!manifest.includes('android.permission.INTERNET'),'Offline APK must not request INTERNET permission');
assert(manifest.includes('<manifest'),'Android manifest is missing');
console.log('Offline manifest check passed: INTERNET permission is absent.');
