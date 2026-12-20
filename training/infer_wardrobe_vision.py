#!/usr/bin/env python3
"""Run WARDROBE VISION and report garment regions with dominant colors."""
import argparse
from PIL import Image
import torch
from torchvision.transforms import functional as TF
from wardrobe_vision_model import WardrobeVision

CLASSES=["background","short_sleeve_top","long_sleeve_top","short_sleeve_outwear","long_sleeve_outwear","vest","sling","shorts","trousers","skirt","short_sleeve_dress","long_sleeve_dress","vest_dress","sling_dress"]
def main():
 p=argparse.ArgumentParser();p.add_argument("--checkpoint",required=True);p.add_argument("--image",required=True);p.add_argument("--output",default="wardrobe-mask.png");p.add_argument("--device",default="cuda");a=p.parse_args()
 ck=torch.load(a.checkpoint,map_location="cpu",weights_only=False);dev=torch.device(a.device if a.device!="cuda" or torch.cuda.is_available() else "cpu")
 size=ck["config"]["size"];im=Image.open(a.image).convert("RGB");w,h=im.size
 x=TF.resize(im,[size,size]);x=TF.normalize(TF.to_tensor(x),(0.5,)*3,(0.5,)*3).unsqueeze(0).to(dev)
 net=WardrobeVision().to(dev);net.load_state_dict(ck["model"]);net.eval()
 with torch.no_grad():mask=net(x).argmax(1)[0].byte().cpu().numpy()
 import numpy as np
 from PIL import Image
 colors=[(0,0,0),(230,70,70),(70,130,230),(70,190,130),(200,140,60),(160,80,190),(60,170,180),(230,180,60),(130,100,70),(220,90,150),(100,180,90),(90,110,210),(200,120,100),(140,190,220)]
 rgb=np.zeros((size,size,3),dtype=np.uint8)
 for i,c in enumerate(colors):rgb[mask==i]=c
 overlay=Image.fromarray(rgb).resize((w,h),Image.Resampling.NEAREST)
 overlay.save(a.output)
 for i,name in enumerate(CLASSES[1:],1):
  pct=float((mask==i).mean()*100)
  if pct>0.1:print(f"{name}: {pct:.1f}%")
 print(a.output)
if __name__=="__main__":main()
