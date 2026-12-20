#!/usr/bin/env python3
"""Fine-tune a fashion segmentation checkpoint on the prepared Fashionpedia subset."""
import argparse
from pathlib import Path
from ultralytics import YOLO

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True);p.add_argument("--base-checkpoint",default=None)
    p.add_argument("--epochs",type=int,default=30);p.add_argument("--imgsz",type=int,default=416)
    p.add_argument("--batch",type=int,default=16);p.add_argument("--device",default="0")
    p.add_argument("--project",default="runs/wardrobe-vision")
    a=p.parse_args()
    checkpoint=a.base_checkpoint
    if not checkpoint:
        from huggingface_hub import hf_hub_download
        checkpoint=hf_hub_download("HasanKabir23/Yolov26s-DeepFashion2","best.pt")
    model=YOLO(checkpoint)
    model.train(data=a.data,epochs=a.epochs,imgsz=a.imgsz,batch=a.batch,device=a.device,
                project=a.project,name="fashionpedia-finetune",optimizer="AdamW",
                lr0=0.0001,patience=8,close_mosaic=5,workers=4,seed=42,
                save=True,plots=True,exist_ok=True)
    best=Path(a.project)/"fashionpedia-finetune"/"weights"/"best.pt"
    if not best.exists(): raise SystemExit("Training ended without best.pt")
    print("Candidate checkpoint:",best)
if __name__=="__main__": main()
