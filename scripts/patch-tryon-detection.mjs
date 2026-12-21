import { readFileSync, writeFileSync } from 'node:fs';

const path = 'www/index.html';
let html = readFileSync(path, 'utf8');

const helperPattern = /function tryonClassMatches[\s\S]*?(?=async function runRealTryon)/;
if (!helperPattern.test(html)) throw new Error('Could not locate try-on detection helpers');

const helpers = [
"function tryonClassMatches(category,label){label=String(label||'').toLowerCase().replaceAll(' ','_').replaceAll('-','_');if(category==='Tops')return /short_sleeve_top|long_sleeve_top|short_sleeve_outwear|long_sleeve_outwear|vest|sling/.test(label);if(category==='Outerwear')return /short_sleeve_outwear|long_sleeve_outwear|outwear|outerwear|coat|jacket|blazer|parka|windbreaker|short_sleeve_top|long_sleeve_top|vest|sling/.test(label);if(category==='Bottoms')return /shorts|trousers|skirt/.test(label);if(category==='Dresses')return /short_sleeve_dress|long_sleeve_dress|vest_dress|sling_dress|dress/.test(label);return false}",
"function bestTryonDetection(labels,category){const valid=(labels||[]).filter(x=>{const q=Array.from(x.box||[]).map(Number);return q.length>=4&&q.every(Number.isFinite)&&q[2]>q[0]&&q[3]>q[1]&&Number(x.confidence)>=0.05});const pool=valid.filter(x=>tryonClassMatches(category,x.text));return pool.sort((a,b)=>{const area=d=>{const q=Array.from(d.box||[]).map(Number);return Math.max(0,q[2]-q[0])*Math.max(0,q[3]-q[1])};return area(b)*Number(b.confidence||0)-area(a)*Number(a.confidence||0)})[0]}",
"async function tryonDetectionMask(detection){if(detection?.maskPngBase64)return detection.maskPngBase64;throw new Error('Сегментационная модель не построила маску одежды. Прямоугольная подмена отключена, чтобы не обрезать вещь и не накладывать цветные блоки.');}"
].join('\n');

html = html.replace(helperPattern, helpers + '\n');

const oldMask = 'const personMaskBase64=personDetection.maskPngBase64;';
const newMask = 'const personMaskBase64=await detectionMaskBase64(personDetection,personUrl);';
if (html.includes(oldMask)) html = html.replace(oldMask, newMask);
else if (!html.includes(newMask) && !html.includes('tryonDetectionMask(personDetection,personUrl)') && !html.includes('tryonDetectionMask(personDetection)')) {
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
