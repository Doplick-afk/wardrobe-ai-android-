import { readFileSync, writeFileSync, mkdirSync, existsSync, unlinkSync } from 'node:fs';
import { join } from 'node:path';

const root = process.cwd();
const app = join(root, 'android/app');
const javaDir = join(app, 'src/main/java/com/wardrobeai/app');
mkdirSync(javaDir, { recursive: true });
for (const name of ['WardrobeVisionPlugin.java', 'MainActivity.java']) {
  writeFileSync(join(javaDir, name), readFileSync(join(root, 'android-src', name), 'utf8'));
}
const kotlinMain = join(javaDir, 'MainActivity.kt');
if (existsSync(kotlinMain)) unlinkSync(kotlinMain);
const gradle = join(app, 'build.gradle');
let content = readFileSync(gradle, 'utf8');
if (!content.includes('com.google.mlkit:image-labeling')) {
  content = content.replace(/dependencies\s*\{/, match => match + "\n    implementation 'com.google.mlkit:image-labeling:17.0.9'");
}
if (!content.includes("implementation 'com.google.mlkit:image-labeling:17.0.9'")) {
  throw new Error('Could not add bundled ML Kit dependency to app/build.gradle');
}
writeFileSync(gradle, content);
console.log('Android offline vision plugin and bundled ML Kit dependency configured.');
