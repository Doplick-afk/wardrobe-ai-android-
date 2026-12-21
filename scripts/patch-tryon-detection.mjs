import { readFileSync, writeFileSync } from 'node:fs';

const path = 'www/index.html';
let html = readFileSync(path, 'utf8');

const helperPattern = /function tryonClassMatches[\s\S]*?(?=async function runRealTryon)/;
if (!helperPattern.test(html)) throw new Error('Could not locate try-on detection helpers');

const helpers = [
"function tryonClassMatches(category,label){label=String(label||'').toLowerCase().replaceAll(' ','_').replaceAll('-','_');if(category==='Tops')return /short_sleeve_top|long_sleeve_top|vest|sling/.test(label);if(category==='Outerwear')return /short_sleeve_outwear|long_sleeve_outwear|outwear|outerwear|coat|jacket|blazer|parka|windbreaker/.test(label);if(category==='Bottoms')return /shorts|trousers|skirt/.test(label);if(category==='Dresses')return /short_sleeve_dress|long_sleeve_dress|vest_dress|sling_dress|dress/.test(label);return false}",
"function bestTryonDetection(labels,category){const valid=(labels||[]).filter(x=>{const q=Array.from(x.box||[]).map(Number);return q.length>=4&&q.every(Number.isFinite)&&q[2]>q[0]&&q[3]>q[1]&&Number(x.confidence)>=0.10});const exact=valid.filter(x=>tryonClassMatches(category,x.text));const pool=exact.length?exact:valid.filter(x=>/short_sleeve_top|long_sleeve_top|short_sleeve_outwear|long_sleeve_outwear|vest|sling|shorts|trousers|skirt|short_sleeve_dress|long_sleeve_dress|vest_dress|sling_dress/.test(String(x.text||'')));return pool.sort((a,b)=>{const area=d=>{const q=Array.from(d.box||[]).map(Number);return Math.max(0,q[2]-q[0])*Math.max(0,q[3]-q[1])};return area(b)*Number(b.confidence||0)-area(a)*Number(a.confidence||0)})[0]}",
"async function tryonDetectionMask(detection,imageDataUrl){if(detection?.maskPngBase64)return detection.maskPngBase64;if(!detection?.box)throw new Error('Модель не вернула маску или координаты области одежды.');const img=new Image();img.src=imageDataUrl;await new Promise((resolve,reject)=>{img.onload=resolve;img.onerror=()=>reject(new Error('Не удалось подготовить маску фото.'))});const canvas=document.createElement('canvas');canvas.width=img.naturalWidth;canvas.height=img.naturalHeight;const ctx=canvas.getContext('2d');const b=Array.from(detection.box).map(Number);ctx.fillStyle='#000';ctx.fillRect(0,0,canvas.width,canvas.height);ctx.fillStyle='#fff';const x=Math.max(0,b[0]),y=Math.max(0,b[1]),right=Math.min(canvas.width,b[2]),bottom=Math.min(canvas.height,b[3]);ctx.fillRect(x,y,Math.max(1,right-x),Math.max(1,bottom-y));return canvas.toDataURL('image/png').split(',')[1]}"
].join('\n');

html = html.replace(helperPattern, helpers + '\n');

const oldMask = 'const personMaskBase64=personDetection.maskPngBase64;';
const newMask = 'const personMaskBase64=await detectionMaskBase64(personDetection,personUrl);';
if (html.includes(oldMask)) html = html.replace(oldMask, newMask);
else if (!html.includes(newMask) && !html.includes('tryonDetectionMask(personDetection,personUrl)')) {
  throw new Error('Could not locate a supported person mask assignment; refusing to build with unknown try-on preprocessing');
}

const cropStart = html.indexOf('if(!item.cutoutKey){');
const cropEnd = cropStart >= 0
  ? html.indexOf("$('#tryonResult').textContent='Запускаю нейросеть на телефоне. Это может занять несколько минут…';", cropStart)
  : -1;
if (cropStart >= 0 && cropEnd < 0) throw new Error('Found garment auto-cropping start but could not locate its end');
if (cropStart >= 0 && cropEnd >= 0) {
  html = html.slice(0, cropStart) + html.slice(cropEnd);
}

writeFileSync(path, html);
console.log('Updated clothing detection; garment auto-cropping is disabled (or was already removed).');
