#!/usr/bin/env python3
"""Train WARDROBE TRY-ON from scratch on licensed, paired triplets.

Manifest JSONL, one object per line:
{"person":"images/person/001.jpg","garment":"images/garment/001.jpg","target":"images/target/001.jpg","split":"train"}
Validation rows use split="val". Paths are relative to --data-root.
The target must show the SAME person wearing the garment. Do not mix unpaired photos.
"""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import Compose, Resize, ToTensor, Normalize, RandomHorizontalFlip
from wardrobe_tryon_model import WardrobeTryOn, cosine_alpha_bar


class Triplets(Dataset):
    def __init__(self, root, manifest, split, size, augment=False):
        self.root=Path(root); self.rows=[]
        for line in Path(manifest).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row=json.loads(line)
                if row.get("split") == split: self.rows.append(row)
        self.size=size; self.augment=augment
        self.to_tensor=Compose([Resize((size,size)),ToTensor(),Normalize((0.5,)*3,(0.5,)*3)])
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        row=self.rows[i]
        imgs=[Image.open(self.root/row[k]).convert("RGB") for k in ("person","garment","target")]
        if self.augment and random.random()<0.5: imgs=[ImageOps.mirror(x) for x in imgs]
        return tuple(self.to_tensor(x) for x in imgs)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",required=True);p.add_argument("--manifest",required=True)
    p.add_argument("--out",default="runs/wardrobe-tryon");p.add_argument("--epochs",type=int,default=100)
    p.add_argument("--batch",type=int,default=8);p.add_argument("--size",type=int,default=256)
    p.add_argument("--lr",type=float,default=2e-4);p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--workers",type=int,default=4);p.add_argument("--device",default="cuda")
    a=p.parse_args(); device=torch.device(a.device if a.device!="cuda" or torch.cuda.is_available() else "cpu")
    train=Triplets(a.data_root,a.manifest,"train",a.size,True)
    val=Triplets(a.data_root,a.manifest,"val",a.size,False)
    if len(train)<100 or len(val)<10: raise SystemExit("Need at least 100 train and 10 validation paired triplets; no training was started.")
    loader=DataLoader(train,batch_size=a.batch,shuffle=True,num_workers=a.workers,pin_memory=device.type=="cuda")
    vloader=DataLoader(val,batch_size=a.batch,shuffle=False,num_workers=a.workers)
    model=WardrobeTryOn().to(device)  # random initialization: no imported try-on checkpoint
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
    scaler=torch.amp.GradScaler("cuda",enabled=device.type=="cuda")
    abar=cosine_alpha_bar(a.steps,device)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    best=float("inf")
    for epoch in range(1,a.epochs+1):
        model.train(); total=0.0
        for person,garment,target in loader:
            person,garment,target=[x.to(device,non_blocking=True) for x in (person,garment,target)]
            t=torch.randint(1,a.steps+1,(target.size(0),),device=device)
            noise=torch.randn_like(target)
            at=abar[t].view(-1,1,1,1)
            noisy=at.sqrt()*target+(1-at).sqrt()*noise
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=device.type=="cuda"):
                pred=model(noisy,person,garment,t.float()/a.steps)
                loss=torch.nn.functional.mse_loss(pred,noise)
            scaler.scale(loss).backward();scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            scaler.step(opt);scaler.update();total+=loss.item()
        model.eval(); vtotal=0.0
        with torch.no_grad():
            for person,garment,target in vloader:
                person,garment,target=[x.to(device) for x in (person,garment,target)]
                t=torch.randint(1,a.steps+1,(target.size(0),),device=device)
                noise=torch.randn_like(target);at=abar[t].view(-1,1,1,1)
                pred=model(at.sqrt()*target+(1-at).sqrt()*noise,person,garment,t.float()/a.steps)
                vtotal+=torch.nn.functional.mse_loss(pred,noise).item()
        train_loss=total/max(len(loader),1); val_loss=vtotal/max(len(vloader),1)
        print(f"epoch {epoch}/{a.epochs} train_noise_mse={train_loss:.6f} val_noise_mse={val_loss:.6f}",flush=True)
        state={"model":model.state_dict(),"epoch":epoch,"train_loss":train_loss,"val_loss":val_loss,
               "config":{"size":a.size,"steps":a.steps,"architecture":"WardrobeTryOn-v1","initialized_from":"random"}}
        torch.save(state,out/"last.pt")
        if val_loss<best:
            best=val_loss;torch.save(state,out/"best.pt")
    print(f"Training complete. Best checkpoint: {out/'best.pt'}")


if __name__=="__main__": main()
