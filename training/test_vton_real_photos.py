#!/usr/bin/env python3
"""Run the shipped VTON ONNX model on real VITON-HD catalog photographs.

The official VITON-HD dataset is provided for non-commercial research only
(CC BY-NC 4.0). This smoke benchmark selects real test people, agnostic images,
masks and separate catalog garments from the official archive and saves visual
evidence panels. Garments are intentionally unpaired; no false ground-truth
quality score is reported for those new combinations.
"""
from __future__ import annotations
import argparse, io, json, zipfile
from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageOps

def member_for(names, rel, filename=None):
    token="test/"+rel+"/"
    hits=[n for n in names if token in n and not n.endswith("/")]
    if filename is not None:
        hits=[n for n in hits if n.rsplit("/",1)[-1]==filename]
    return sorted(hits)[0] if hits else None

def load_member(zf, name, mode):
    if not name: raise RuntimeError("Missing required directory/file in official VITON-HD archive")
    return Image.open(io.BytesIO(zf.read(name))).convert(mode)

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
    p.add_argument("--model",required=True);p.add_argument("--archive",required=True)
    p.add_argument("--out",default="real-photo-vton-results");p.add_argument("--samples",type=int,default=8)
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    sess=ort.InferenceSession(a.model,providers=["CPUExecutionProvider"])
    ins=sess.get_inputs()
    if len(ins)!=3: raise RuntimeError(f"Expected 3 ONNX inputs, got {[x.name for x in ins]}")
    sh=ins[0].shape;size=int(sh[-1]) if isinstance(sh[-1],int) else 256
    names=[x.name for x in ins]
    with zipfile.ZipFile(a.archive) as zf:
        all_names=zf.namelist()
        people=sorted(n for n in all_names if "test/image/" in n and not n.endswith("/"))
        clothes=sorted(n for n in all_names if "test/cloth/" in n and not n.endswith("/"))
        if not people or not clothes: raise RuntimeError("Could not find test/image and test/cloth in official VITON-HD archive")
        valid=[]
        for person_path in people:
            filename=person_path.rsplit("/",1)[-1]
            ag=member_for(all_names,"agnostic-v3.2",filename)
            mask=member_for(all_names,"agnostic-mask",filename)
            if ag and mask: valid.append((person_path,ag,mask))
            if len(valid)>=a.samples: break
        if len(valid)<3: raise RuntimeError(f"Only {len(valid)} usable person/mask pairs found in archive")
        results=[]
        for idx,(person_path,ag_path,mask_path) in enumerate(valid):
            garment_path=clothes[(idx*37)%len(clothes)]
            person=ImageOps.fit(load_member(zf,ag_path,"RGB"),(size,size),method=Image.Resampling.BICUBIC)
            garment=ImageOps.fit(load_member(zf,garment_path,"RGB"),(size,size),method=Image.Resampling.BICUBIC)
            mask_img=ImageOps.fit(load_member(zf,mask_path,"L"),(size,size),method=Image.Resampling.NEAREST)
            original=ImageOps.fit(load_member(zf,person_path,"RGB"),(size,size),method=Image.Resampling.BICUBIC)
            mask=tensor_mask(mask_img,size);coverage=float(mask.mean())
            if not .02<=coverage<=.85: raise RuntimeError(f"Suspicious garment-mask coverage {coverage:.3f} for {person_path}")
            pred=sess.run(None,{names[0]:tensor_image(person,size),names[1]:tensor_image(garment,size),names[2]:mask})[0]
            pred=np.asarray(pred,dtype=np.float32)
            if pred.ndim!=4 or pred.shape[0]!=1 or pred.shape[1]!=3: raise RuntimeError(f"Unexpected output shape {pred.shape}")
            if not np.isfinite(pred).all(): raise RuntimeError("Non-finite ONNX output")
            pred_img=Image.fromarray(np.uint8(np.clip((pred[0].transpose(1,2,0)+1)*127.5,0,255)))
            tile=Image.new("RGB",(size*4,size+30),"white");d=ImageDraw.Draw(tile)
            for i,(im,label) in enumerate(zip((person,garment,pred_img,original),("Agnostic person","New garment","Prediction","Original photo"))):
                tile.paste(im,(i*size,30));d.text((i*size+5,8),label,fill="black")
            tile.save(out/f"case_{idx:02d}.jpg",quality=92);pred_img.save(out/f"prediction_{idx:02d}.png")
            results.append({"person":person_path.rsplit("/",1)[-1],"garment":garment_path.rsplit("/",1)[-1],"mask_coverage":coverage,"output_min":float(pred.min()),"output_max":float(pred.max())})
    report={"dataset":"Official VITON-HD test split (real fashion-catalog photographs)","license":"CC BY-NC 4.0; non-commercial research only","model":a.model,"input_size":size,"samples":len(results),"results":results}
    (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2));print("Visual evidence saved to",out)
if __name__=="__main__":main()
