import { readFileSync, writeFileSync, mkdirSync, existsSync, unlinkSync } from 'node:fs';
import { join } from 'node:path';
const root=process.cwd(),app=join(root,'android/app'),javaDir=join(app,'src/main/java/com/wardrobeai/app');
mkdirSync(javaDir,{recursive:true});
for(const name of ['WardrobeVisionPlugin.java','WardrobeTryOnPlugin.java','MainActivity.java'])writeFileSync(join(javaDir,name),readFileSync(join(root,'android-src',name),'utf8'));
const kotlinMain=join(javaDir,'MainActivity.kt');if(existsSync(kotlinMain))unlinkSync(kotlinMain);
const gradle=join(app,'build.gradle');let content=readFileSync(gradle,'utf8');
const deps=["    implementation 'com.microsoft.onnxruntime:onnxruntime-android:1.22.0'"];
for(const dep of deps){const artifact=dep.match(/implementation '([^:]+:[^:]+)/)[1];if(!content.includes(artifact))content=content.replace(/dependencies\s*\{/,m=>m+"\n"+dep);}
writeFileSync(gradle,content);
const variables=join(root,'android/variables.gradle');
if(existsSync(variables)){
  let v=readFileSync(variables,'utf8');
  if(/minSdkVersion\s*=\s*\d+/.test(v)){
    v=v.replace(/minSdkVersion\s*=\s*\d+/, 'minSdkVersion = 24');
  } else {
    throw new Error('Could not locate minSdkVersion in android/variables.gradle');
  }
  writeFileSync(variables,v);
} else {
  throw new Error('Generated Android variables.gradle is missing');
}

const manifest=join(app,'src/main/AndroidManifest.xml');
if(!existsSync(manifest))throw new Error('Generated AndroidManifest.xml is missing');
let manifestText=readFileSync(manifest,'utf8');
manifestText=manifestText.replace(/\s*<uses-permission\b(?=[^>]*android:name=["']android\.permission\.INTERNET["'])[^>]*\/>/g,'');
if(/android\\.permission\\.INTERNET/.test(manifestText))throw new Error('INTERNET permission could not be removed from offline APK');
writeFileSync(manifest,manifestText);

mkdirSync(join(app,'src/main/assets'),{recursive:true});
console.log('Native fashion ONNX runtime and offline VTON capability gate configured; INTERNET permission removed.');
