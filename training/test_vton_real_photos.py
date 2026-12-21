#!/usr/bin/env python3
"""Run the shipped VTON ONNX model on real VITON-HD catalog test photographs.

VITON-HD is distributed for non-commercial research only (CC BY-NC 4.0).
This benchmark uses the official test_pairs.txt, precomputed agnostic person
images and masks, and isolated garments from the original dataset archive.
"""
from __future__ import annotations
import argparse, io, json, zipfile
from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

def read_image(zf, names, suffix, mode):
    candidates=[n for n in names if n.endswith(suffix)]
    if not candidates:
        raise RuntimeError(f"Missing archive member ending with {suffix}")
    return Image.open(io.BytesIO(zf.read(candidates[0]))).convert(mode)

def tensor_image(im,size):
    im=im.resize((size,size),Image.Resampling.BICUBIC)
    a=np.asarray(im,dtype=np.float32)/127.5-1.0
    return a.transpose(2,0,1)[None]

def tensor_mask(im,size):
    im=im.resize((size,size),Image.Resampling.NEAREST)
    a=np.asarray(im,dtype=np.uint8)
    a=(a>=128).astype(np.float32)
    return a[None,None]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",required=True)
    p.add_argument("--archive",required=True)
    p.add_argument("--out",default="real-photo-vton-results")
    p.add_argument("--samples",type=int,default=8)
    a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    sess=ort.InferenceSession(a.model,providers=["CPUExecutionProvider"])
    ins=sess.get_inputs()
    if len(ins)!=3: raise RuntimeError(f"Expected 3 ONNX inputs, got {[x.name for x in ins]}")
    sh=ins[0].shape; size=int(sh[-1]) if isinstance(sh[-1],int) else 256
    names=[x.name for x in ins]
    with zipfile.ZipFile(a.archive) as zf:
        all_names=zf.namelist()
        pairs_file=next((n for n in all_names if n.endswith("test_pairs.txt")),None)
        if not pairs_file: raise RuntimeError("Official VITON-HD test_pairs.txt not found in archive")
        prefix=pairs_file[:-len("test_pairs.txt")]
        pairs=[line.strip().split()[:2] for line in zf.read(pairs_file).decode("utf-8").splitlines() if len(line.strip().split())>=2]
        results=[]
        for person_name,cloth_name in pairs:
            def get(rel,mode):
                path=prefix+"test/"+rel+"/"+(person_name if rel!="cloth" else cloth_name)
                if path not in all_names:
                    # tolerate archives with an extra root directory
                    found=next((n for n in all_names if n.endswith("/"+path) or n.endswith("/test/"+rel+"/"+(person_name if rel!="cloth" else cloth_name))),None)
                    if not found: raise RuntimeError("Missing VITON-HD archive file: "+path)
                    path=found
                return Image.open(io.BytesIO(zf.read(path))).convert(mode)
            person=get("agnostic-v3.2","RGB").resize((size,size),Image.Resampling.BICUBIC)
            garment=get("cloth","RGB").resize((size,size),Image.Resampling.BICUBIC)
            mask_img=get("agnostic-mask","L").resize((size,size),Image.Resampling.NEAREST)
            target=get("image","RGB").resize((size,size),Image.Resampling.BICUBIC)
            mask=tensor_mask(mask_img,size)
            coverage=float(mask.mean())
            if not .02<=coverage<=.85: continue
            pred=sess.run(None,{names[0]:tensor_image(person,size),names[1]:tensor_image(garment,size),names[2]:mask})[0]
            pred=np.asarray(pred,dtype=np.float32)
            if pred.ndim!=4 or pred.shape[0]!=1 or pred.shape[1]!=3: raise RuntimeError(f"Unexpected output shape {pred.shape}")
            if not np.isfinite(pred).all(): raise RuntimeError("Non-finite ONNX output")
            pred_img=Image.fromarray(np.uint8(np.clip((pred[0].transpose(1,2,0)+1)*127.5,0,255)))
            idx=len(results)
            labels=("Agnostic person","Garment","Prediction","Original photo")
            tile=Image.new("RGB",(size*4,size+30),"white");d=ImageDraw.Draw(tile)
            for i,(im,label) in enumerate(zip((person,garment,pred_img,target),labels)):
                tile.paste(im,(i*size,30));d.text((i*size+5,8),label,fill="black")
            tile.save(out/f"case_{idx:02d}.jpg",quality=92)
            pred_img.save(out/f"prediction_{idx:02d}.png")
            m=mask[0,0]>.5
            pp=np.asarray(pred_img,dtype=np.float32)/255
            tt=np.asarray(target,dtype=np.float32)/255
            mae=float(np.abs(pp[m]-tt[m]).mean()) if m.any() else 1.0
            results.append({"pair":[person_name,cloth_name],"mask_coverage":coverage,"garment_region_mae_vs_original":mae})
            if len(results)>=a.samples: break
    if len(results)<3: raise RuntimeError(f"Only {len(results)} valid VITON-HD test pairs processed")
    report={"dataset":"Official VITON-HD test split","license":"CC BY-NC 4.0; non-commercial research only","model":a.model,"input_size":size,"samples":len(results),"results":results,"mean_garment_region_mae":float(np.mean([x["garment_region_mae_vs_original"] for x in results]))}
    (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
