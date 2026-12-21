#!/usr/bin/env python3
"""Run the shipped VTON ONNX model on real VITON-HD test photographs.

The benchmark is non-commercial only: NXN-Labs/VITON-HD-edit is CC BY-NC-SA 4.0.
It writes side-by-side evidence panels (agnostic person, garment, prediction,
ground truth) and numeric reconstruction metrics. This is an inference test,
not a claim that the model is production quality.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from datasets import load_dataset
from PIL import Image, ImageFilter, ImageOps, ImageDraw

def as_pil(value, mode):
    if isinstance(value, Image.Image):
        return value.convert(mode)
    return Image.open(value).convert(mode)

def tensor_image(im, size):
    im = ImageOps.fit(im.convert("RGB"), (size, size), method=Image.Resampling.BICUBIC)
    arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
    return np.transpose(arr, (2, 0, 1))[None, ...]

def tensor_mask(im, size, invert=False):
    im = ImageOps.fit(im.convert("L"), (size, size), method=Image.Resampling.NEAREST)
    arr = np.asarray(im, dtype=np.uint8)
    # VITON-HD agnostic-mask marks the removed garment region as white.
    if invert:
        arr = 255 - arr
    arr = (arr >= 128).astype(np.float32)
    return arr[None, None, ...]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="real-photo-vton-results")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--invert-mask", action="store_true")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("NXN-Labs/VITON-HD-edit", split="test")
    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    inputs = sess.get_inputs()
    if len(inputs) != 3:
        raise RuntimeError(f"Expected 3 model inputs, got {[x.name for x in inputs]}")
    shape = inputs[0].shape
    size = int(shape[-1]) if isinstance(shape[-1], int) else 256
    names = [x.name for x in inputs]
    print("ONNX inputs:", [(x.name, x.shape, x.type) for x in inputs], "size", size)
    rows=[]; panels=[]
    limit=min(len(ds), max(args.samples*5, args.samples))
    selected=0
    for idx in range(limit):
        row=ds[idx]
        # Original VITON-HD real catalog photograph, isolated garment and parsing mask.
        if not all(k in row for k in ("image", "cloth", "agnostic-mask")):
            raise RuntimeError(f"Dataset row missing required fields; available={list(row)}")
        target=as_pil(row["image"], "RGB")
        garment=as_pil(row["cloth"], "RGB")
        mask_img=as_pil(row["agnostic-mask"], "L")
        mask=tensor_mask(mask_img,size,args.invert_mask)
        coverage=float(mask.mean())
        if not 0.04 <= coverage <= 0.82:
            continue
        target_sq=ImageOps.fit(target,(size,size),method=Image.Resampling.BICUBIC)
        mask_pil=Image.fromarray((mask[0,0]*255).astype(np.uint8))
        blurred=target_sq.filter(ImageFilter.GaussianBlur(19))
        person=Image.composite(blurred,target_sq,mask_pil)
        p=tensor_image(person,size)
        g=tensor_image(garment,size)
        pred=sess.run(None,{names[0]:p,names[1]:g,names[2]:mask})[0]
        pred=np.asarray(pred,dtype=np.float32)
        if pred.ndim != 4 or pred.shape[0] != 1 or pred.shape[1] != 3:
            raise RuntimeError(f"Unexpected output shape: {pred.shape}")
        if not np.isfinite(pred).all():
            raise RuntimeError(f"Non-finite model output on sample {idx}")
        pred_img=Image.fromarray(np.uint8(np.clip((pred[0].transpose(1,2,0)+1)*127.5,0,255)))
        pred_img.save(out/f"prediction_{selected:02d}.png")
        target_sq.save(out/f"target_{selected:02d}.png")
        person.save(out/f"agnostic_person_{selected:02d}.png")
        garment.thumbnail((size,size))
        # One evidence strip: person input | garment | model output | expected original.
        tile=Image.new("RGB",(size*4,size+30),"white")
        labels=("Agnostic person","Garment","Prediction","Ground truth")
        imgs=(person,ImageOps.fit(garment,(size,size)),pred_img,target_sq)
        draw=ImageDraw.Draw(tile)
        for j,(im,label) in enumerate(zip(imgs,labels)):
            tile.paste(im,(j*size,30)); draw.text((j*size+6,8),label,fill="black")
        tile.save(out/f"case_{selected:02d}.jpg",quality=92)
        # Compare inside the removed-garment region; preserve outside-mask exactly.
        a=np.asarray(pred_img,dtype=np.float32)/255
        b=np.asarray(target_sq,dtype=np.float32)/255
        m=mask[0,0] > .5
        mae=float(np.abs(a[m]-b[m]).mean()) if m.any() else 1.0
        outside=~m
        outside_mae=float(np.abs(a[outside]-b[outside]).mean()) if outside.any() else 0.0
        rows.append({"sample":idx,"mask_coverage":coverage,"garment_region_mae":mae,"outside_region_mae":outside_mae})
        selected+=1
        if selected>=args.samples: break
    if selected < min(args.samples,3):
        raise RuntimeError(f"Only {selected} usable real-photo samples found; inspect mask polarity/fields.")
    report={"dataset":"NXN-Labs/VITON-HD-edit (underlying VITON-HD real catalog photos)","license":"CC BY-NC-SA 4.0; non-commercial only","model":args.model,"input_size":size,"samples":selected,"metrics":rows,"mean_garment_region_mae":float(np.mean([x["garment_region_mae"] for x in rows])),"mean_outside_region_mae":float(np.mean([x["outside_region_mae"] for x in rows]))}
    (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
    print("Evidence panels:",out/"case_*.jpg")

if __name__=="__main__":
    main()
