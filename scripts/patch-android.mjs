import { readFileSync, writeFileSync, mkdirSync, existsSync, unlinkSync, copyFileSync } from 'node:fs';
import { join } from 'node:path';
const root=process.cwd(),app=join(root,'android/app'),javaDir=join(app,'src/main/java/com/wardrobeai/app');
mkdirSync(javaDir,{recursive:true});
for(const name of ['WardrobeVisionPlugin.java','WardrobeTryOnPlugin.java','MainActivity.java'])writeFileSync(join(javaDir,name),readFileSync(join(root,'android-src',name),'utf8'));
const kotlinMain=join(javaDir,'MainActivity.kt');if(existsSync(kotlinMain))unlinkSync(kotlinMain);
const gradle=join(app,'build.gradle');let content=readFileSync(gradle,'utf8');
const deps=["    implementation 'com.microsoft.onnxruntime:onnxruntime-android:1.22.0'","    implementation 'com.google.mlkit:face-detection:16.1.7'"];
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
// Capacitor library manifests can reintroduce INTERNET during manifest merging.
if(!manifestText.includes('xmlns:tools=')) manifestText=manifestText.replace('<manifest ', '<manifest xmlns:tools="http://schemas.android.com/tools" ');
if(!manifestText.includes('tools:node="remove"')) manifestText=manifestText.replace('<application', '<uses-permission android:name="android.permission.INTERNET" tools:node="remove" />\\n    <application');
writeFileSync(manifest,manifestText);

const sourceVton=join(root,'android-src/assets/vton');
const targetVton=join(app,'src/main/assets/vton');
mkdirSync(targetVton,{recursive:true});
const model=join(sourceVton,'wardrobe-tryon-v3.onnx');
if(existsSync(model)){
  copyFileSync(model,join(targetVton,'wardrobe-tryon-v3.onnx'));
  console.log('Packaged local VTON ONNX model.');
} else {
  throw new Error('Required VTON model is missing: ' + model);
}
const packagedModel = join(targetVton,'wardrobe-tryon-v3.onnx');
if (!existsSync(packagedModel) || readFileSync(packagedModel).length < 1000000) {
  throw new Error('Packaged VTON model is missing or unexpectedly small');
}
console.log('Native fashion ONNX runtime and offline capability gate configured; INTERNET permission removed.');
