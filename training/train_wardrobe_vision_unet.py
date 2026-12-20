#!/usr/bin/env python3
"""Train original WARDROBE VISION U-Net from scratch on prepared YOLO polygon labels."""
import argparse,random
from pathlib import Path
from PIL import Image,ImageDraw
import torch
from torch.utils.data import Dataset,DataLoader
from torchvision.transforms import functional as TF
from wardrobe_vision_model import WardrobeVision


class PolygonDataset(Dataset):
    def __init__(self,root,split,size):
        self.root=Path(root);self.size=size
        self.images=sorted((self.root/"images"/split).glob("*"))
    def __len__(self):return len(self.images)
    def __getitem__(self,i):
        path=self.images[i]; label=self.root/"labels"/path.parent.name/(path.stem+".txt")
        im=Image.open(path).convert("RGB").resize((self.size,self.size))
        mask=Image.new("L",(self.size,self.size),0);draw=ImageDraw.Draw(mask)
        if label.exists():
            for line in label.read_text().splitlines():
                v=line.split()
                if len(v)<7:continue
                cls=int(v[0])+1;coords=list(map(float,v[1:]))
                pts=[(coords[j]*self.size,coords[j+1]*self.size) for j in range(0,len(coords)-1,2)]
                if len(pts)>=3:
                    # Single semantic class mask; later polygons overwrite earlier ones.
                    draw.polygon(pts,fill=cls)
        x=TF.to_tensor(im);x=TF.normalize(x,(0.5,)*3,(0.5,)*3)
        return x,torch.from_numpy(__import__("numpy").array(mask,dtype="int64"))


def main():
    p=argparse.ArgumentParser();p.add_argument("--data",required=True);p.add_argument("--out",default="runs/wardrobe-vision-unet")
    p.add_argument("--epochs",type=int,default=100);p.add_argument("--size",type=int,default=256)
    p.add_argument("--batch",type=int,default=8);p.add_argument("--device",default="cuda")
    a=p.parse_args();dev=torch.device(a.device if a.device!="cuda" or torch.cuda.is_available() else "cpu")
    tr=PolygonDataset(a.data,"train",a.size);va=PolygonDataset(a.data,"val",a.size)
    if len(tr)<100 or len(va)<10:raise SystemExit("Need at least 100 training and 10 validation images.")
    tl=DataLoader(tr,batch_size=a.batch,shuffle=True,num_workers=4);vl=DataLoader(va,batch_size=a.batch)
    net=WardrobeVision().to(dev);opt=torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=1e-4)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);best=1e9
    for epoch in range(1,a.epochs+1):
        net.train();loss_sum=0
        for x,y in tl:
            x,y=x.to(dev),y.to(dev);opt.zero_grad(set_to_none=True)
            logits=net(x);loss=torch.nn.functional.cross_entropy(logits,y)
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.0);opt.step();loss_sum+=loss.item()
        net.eval();vsum=0
        with torch.no_grad():
            for x,y in vl:
                x,y=x.to(dev),y.to(dev);vsum+=torch.nn.functional.cross_entropy(net(x),y).item()
        trloss=loss_sum/max(1,len(tl));vloss=vsum/max(1,len(vl))
        print(f"epoch {epoch}/{a.epochs} train_ce={trloss:.5f} val_ce={vloss:.5f}",flush=True)
        state={"model":net.state_dict(),"epoch":epoch,"train_loss":trloss,"val_loss":vloss,
               "config":{"size":a.size,"classes":14,"architecture":"WardrobeVision-U-Net-v1","initialized_from":"random"}}
        torch.save(state,out/"last.pt")
        if vloss<best:best=vloss;torch.save(state,out/"best.pt")
    print("Best WARDROBE VISION checkpoint:",out/"best.pt")
if __name__=="__main__":main()
