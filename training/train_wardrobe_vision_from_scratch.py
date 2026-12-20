#!/usr/bin/env python3
"""Train WARDROBE VISION segmentation weights from random initialization."""
import argparse
from pathlib import Path
from ultralytics import YOLO


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True)
    p.add_argument("--epochs",type=int,default=150)
    p.add_argument("--imgsz",type=int,default=512)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--device",default="0")
    p.add_argument("--project",default="runs/wardrobe-vision")
    p.add_argument("--model-config",default="yolo26s-seg.yaml")
    a=p.parse_args()
    # YAML architecture only: pretrained=False ensures all learned weights originate
    # from WARDROBE AI's own licensed training run, not a third-party checkpoint.
    model=YOLO(a.model_config)
    model.train(data=a.data,epochs=a.epochs,imgsz=a.imgsz,batch=a.batch,device=a.device,
                project=a.project,name="wardrobe-vision-from-scratch",optimizer="AdamW",
                pretrained=False,lr0=0.001,patience=20,close_mosaic=10,workers=4,
                seed=42,save=True,plots=True,exist_ok=True)
    best=Path(a.project)/"wardrobe-vision-from-scratch"/"weights"/"best.pt"
    if not best.is_file(): raise SystemExit("No best.pt checkpoint produced")
    print("WARDROBE VISION candidate:",best)


if __name__=="__main__": main()
