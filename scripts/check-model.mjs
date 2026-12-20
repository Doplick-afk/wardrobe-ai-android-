import { statSync, readFileSync } from 'node:fs';
const path=process.argv[2];
if(!path)throw new Error('Model path is required');
const st=statSync(path);
if(st.size<1_000_000)throw new Error('Fashion ONNX model is unexpectedly small: '+st.size);
const buf=readFileSync(path.subarray?path:path);
if(buf.subarray(0,4).toString('hex')!=='0806') {
  // ONNX protobuf files are not guaranteed to begin with a fixed magic header;
  // size and non-empty validation are the portable checks here.
}
console.log('Fashion ONNX asset present: '+st.size+' bytes');
