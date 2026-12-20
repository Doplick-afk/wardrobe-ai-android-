#!/usr/bin/env python3
"""Prepare Glance VTON Synthetic Pairs (CC BY 4.0) for WARDROBE training.

Downloads the public paired dataset through Hugging Face Datasets and creates
person/garment/target triplets. The person input is made clothing-agnostic by
blurring the garment region selected from agnostic-mask. The mask polarity is
configurable because mask encodings should be visually audited before a full run.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
from PIL import Image,ImageFilter,ImageOps
from datasets import load_dataset

CONFIGS=("mens-upperwear","womens-upperwear","mens-lowerwear","womens-lowerwear")

def mask_to_luma(mask:Image.Image, invert:bool)->Image.Image:
    m=mask.convert("L")
    if invert:m=ImageOps.invert(m)
    # Normalize arbitrary grayscale encodings to a binary selection.
    return m.point(lambda p:255 if p>=128 else 0)

def make_agnostic(target:Image.Image,mask:Image.Image,blur_radius:float)->Image.Image:
    target=target.convert("RGB")
    if mask.size!=target.size:mask=mask.resize(target.size,Image.Resampling.NEAREST)
    soft=mask.filter(ImageFilter.GaussianBlur(max(1.0,blur_radius/2)))
    blurred=target.filter(ImageFilter.GaussianBlur(blur_radius))
    return Image.composite(blurred,target,soft)

def save_image(value,path):
    im=value.convert("RGB") if isinstance(value,Image.Image) else Image.open(value).convert("RGB")
    im.save(path,quality=95)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",default="training/data/glance-vton")
    p.add_argument("--configs",nargs="+",default=list(CONFIGS),choices=CONFIGS)
    p.add_argument("--split",choices=("train","test","all"),default="all")
    p.add_argument("--limit",type=int,default=0,help="Legacy: same limit for each split/config")
    p.add_argument("--train-limit",type=int,default=0,help="Maximum train rows per config; 0 means all")
    p.add_argument("--val-limit",type=int,default=0,help="Maximum validation rows per config; 0 means all")
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--size",type=int,default=512)
    p.add_argument("--blur-radius",type=float,default=19)
    p.add_argument("--invert-mask",action="store_true",help="Invert mask selection if preview shows the opposite polarity")
    p.add_argument("--revision",default="main")
    a=p.parse_args();root=Path(a.out);manifest=root/"manifest.jsonl";root.mkdir(parents=True,exist_ok=True)
    count=0
    with manifest.open("w",encoding="utf-8") as mf:
      for config in a.configs:
        splits=("train","test") if a.split=="all" else (a.split,)
        for split in splits:
          ds=load_dataset("glanceai/VTON-Synthetic-Pairs",config,split=split,revision=a.revision)
          limit=(a.train_limit if split=="train" else a.val_limit) or a.limit
          if limit:ds=ds.shuffle(seed=a.seed).select(range(min(limit,len(ds))))
          for i,row in enumerate(ds):
            cloth=row["cloth"].convert("RGB");target=row["image"].convert("RGB")
            mask=mask_to_luma(row["agnostic-mask"],a.invert_mask)
            coverage=sum(mask.resize((64,64)).getdata())/(255*64*64)
            if coverage<.04 or coverage>.82:
              raise RuntimeError(f"Suspicious mask coverage {coverage:.3f} at {config}/{split}/{i}; inspect mask polarity before continuing.")
            if cloth.size!=(a.size,a.size):cloth=ImageOps.fit(cloth,(a.size,a.size))
            if target.size!=(a.size,a.size):target=ImageOps.fit(target,(a.size,a.size))
            if mask.size!=(a.size,a.size):mask=mask.resize((a.size,a.size),Image.Resampling.NEAREST)
            person=make_agnostic(target,mask,a.blur_radius)
            stem=f"{config}_{split}_{i:06d}"
            paths={}
            for key,im in (("person",person),("garment",cloth),("target",target)):
              rel=Path(key)/(stem+".jpg");dest=root/rel;dest.parent.mkdir(parents=True,exist_ok=True);im.save(dest,quality=94);paths[key]=rel.as_posix()
            mrel=Path("mask")/(stem+".png");mdest=root/mrel;mdest.parent.mkdir(parents=True,exist_ok=True);mask.save(mdest);paths["mask"]=mrel.as_posix()
            mf.write(json.dumps({**paths,"split":"train" if split=="train" else "val","source":"Glance VTON Synthetic Dataset (2026)","config":config},ensure_ascii=False)+"\n")
            count+=1
          print(f"Prepared {config}/{split}: {len(ds)}",flush=True)
    print(f"Prepared {count} triplets in {root}; manifest={manifest}")
    print("Attribution required: Glance VTON Synthetic Dataset (2026), https://huggingface.co/datasets/glanceai/VTON-Synthetic-Pairs")

if __name__=="__main__":main()
