import { readFileSync } from 'node:fs';
import { strict as assert } from 'node:assert';
const path='android/app/src/main/AndroidManifest.xml';
const manifest=readFileSync(path,'utf8');
// A manifest-merger removal directive mentions INTERNET but does not request it.
const withoutRemovalDirective=manifest.replace(/<uses-permission\\b(?=[^>]*android:name=["']android\\.permission\\.INTERNET["'])(?=[^>]*tools:node=["']remove["'])[^>]*\\/>/g,'');
assert(!/<uses-permission\\b(?=[^>]*android:name=["']android\\.permission\\.INTERNET["'])[^>]*\\/>/.test(withoutRemovalDirective),'Offline APK must not request INTERNET permission');
assert(manifest.includes('<manifest'),'Android manifest is missing');
console.log('Offline manifest check passed: INTERNET permission is absent; merger removal directive is allowed.');
