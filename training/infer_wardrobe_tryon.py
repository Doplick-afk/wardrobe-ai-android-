#!/usr/bin/env python3
"""Run the locally trained WARDROBE TRY-ON diffusion checkpoint."""
import argparse
from pathlib import Path
from PIL import Image
import torch
from torchvision.transforms import Compose, Resize, ToTensor, Normalize, ToPILImage
from wardrobe_tryon_model import WardrobeTryOn, cosine_alpha_bar


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True);p.add_argument("--person",required=True)
    p.add_argument("--garment",required=True);p.add_argument("--output",default="tryon-result.png")
    p.add_argument("--steps",type=int,default=50);p.add_argument("--device",default="cuda")
    a=p.parse_args(); ck=torch.load(a.checkpoint,map_location="cpu",weights_only=False)
    device=torch.device(a.device if a.device!="cuda" or torch.cuda.is_available() else "cpu")
    size=ck["config"]["size"]; model=WardrobeTryOn().to(device);model.load_state_dict(ck["model"]);model.eval()
    tf=Compose([Resize((size,size)),ToTensor(),Normalize((0.5,)*3,(0.5,)*3)])
    person=tf(Image.open(a.person).convert("RGB")).unsqueeze(0).to(device)
    garment=tf(Image.open(a.garment).convert("RGB")).unsqueeze(0).to(device)
    n=a.steps; abar=cosine_alpha_bar(n,device); x=torch.randn_like(person)
    with torch.no_grad():
        for i in reversed(range(1,n+1)):
            t=torch.full((1,),i/n,device=device)
            eps=model(x,person,garment,t)
            alpha=abar[i]; prev=abar[i-1]
            x0=(x-(1-alpha).sqrt()*eps)/alpha.sqrt()
            if i>1:
                x=prev.sqrt()*x0+(1-prev).sqrt()*eps
            else: x=x0
    image=ToPILImage()((x[0].clamp(-1,1)+1)/2)
    image.save(a.output);print(Path(a.output).resolve())


if __name__=="__main__":main()
