import { readFileSync, writeFileSync } from 'node:fs';

const path = 'www/index.html';
let html = readFileSync(path, 'utf8');

const helperPattern = /function tryonClassMatches[\s\S]*?(?=async function runRealTryon)/;
if (!helperPattern.test(html)) throw new Error('Could not locate try-on detection helpers');

const helpers = String.raw\`function tryonClassMatches(category,label){label=String(label||'').toLowerCase().replace(/[\\s-]+/g,'_');if(category==='Tops')return /short_sleeve_top|long_sleeve_top|vest|sling|shirt|blouse|sweater/.test(label);if(category==='Outerwear')return /outwear|outerwear|coat|jacket|blazer|parka|windbreaker/.test(label);if(category==='Bottoms')return /shorts|trousers|skirt|pants|jeans/.test(label);if(category==='Dresses')return /dress/.test(label);return false}
function bestTryonDetection(labels,category){const valid=(labels||[]).filter(x=>{const q=Array.from(x.box||[]).map(Number);return q.length>=4&&q.every(Number.isFinite)&&q[2]>q[0]&&q[3]>q[1]&&Number(x.confidence)>=0.10});const exact=valid.filter(x=>tryonClassMatches(category,x.text));const clothing=valid.filter(x=>/short_sleeve_top|long_sleeve_top|short_sleeve_outwear|long_sleeve_outwear|vest|sling|shorts|trousers|skirt|short_sleeve_dress|long_sleeve_dress|vest_dress|sling_dress/.test(String(x.text||'')));const pool=exact.length?exact:clothing;return pool.sort((a,b)=>{const area=d=>{const q=Array.from(d.box||[]).map(Number);return Math.max(0,q[2]-q[0])*Math.max(0,q[3]-q[1])};return area(b)*Number(b.confidence||0)-area(a)*Number(a.confidence||0)})[0]}
async function detectionMaskBase64(detection,imageUrl){if(detection?.maskPngBase64)return detection.maskPngBase64;const img=await new Promise((resolve,reject)=>{const v=new Image();v.onload=()=>resolve(v);v.onerror=reject;v.src=imageUrl});const box=Array.from(detection?.box||[]).map(Number);if(box.length<4)throw new Error('Модель не вернула координаты области одежды.');const canvas=document.createElement('canvas');canvas.width=img.naturalWidth;canvas.height=img.naturalHeight;const ctx=canvas.getContext('2d');ctx.fillStyle='#000';ctx.fillRect(0,0,canvas.width,canvas.height);ctx.fillStyle='#fff';const x=Math.max(0,box[0]),y=Math.max(0,box[1]),right=Math.min(canvas.width,box[2]),bottom=Math.min(canvas.height,box[3]);ctx.fillRect(x,y,Math.max(1,right-x),Math.max(1,bottom-y));return canvas.toDataURL('image/png').split(',')[1]}\`;

html = html.replace(helperPattern, helpers + '\\n');

const oldMask = 'const personMaskBase64=personDetection.maskPngBase64;';
if (!html.includes(oldMask)) throw new Error('Could not locate person mask assignment');
html = html.replace(oldMask, 'const personMaskBase64=await detectionMaskBase64(personDetection,personUrl);');

const oldGarmentSegmentation = /if\\(!item\\.cutoutKey\\)\\{\\$\\('#tryonResult'\\)\\.textContent='Выделяю контур выбранной вещи…';const labels=\\(await window\\.WardrobeVision\\.analyzeImage\\(\\{imageBase64:garmentUrl\\.split\\(', '\\)\\[1\\]\\|\\|''\\}\\)\\)\\.labels\\|\\|\\[\\];const det=bestTryonDetection\\(labels,item\\.category\\);if\\(det\\)\\{const cutout=await makeSegmentationCutout\\(garmentUrl,det\\);if\\(cutout\\)garmentUrl=await blobToDataUrl\\(cutout\\)\\}\\}/;
if (!oldGarmentSegmentation.test(html)) throw new Error('Could not locate garment segmentation/cropping block');
html = html.replace(oldGarmentSegmentation, '');

writeFileSync(path, html);
console.log('Updated tolerant person detection, added box-mask fallback, and disabled garment auto-cropping for VTON input.');
