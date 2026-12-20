#!/usr/bin/env python3
"""Train original VTON v2 on paired licensed person/garment/target triplets."""
import argparse,json,random
from pathlib import Path
from PIL import Image,ImageOps
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from torchvision.transforms import Compose,Resize,ToTensor,Normalize
from wardrobe_tryon_model_v2 import WardrobeTryOnV2,parameter_count
class Pairs(Dataset):
 def __init__(self,root,manifest,split,size,aug=False):
  self.root=Path(root);self.rows=[json.loads(x) for x in Path(manifest).read_text().splitlines() if x.strip()]
  self.rows=[r for r in self.rows if r.get("split")==split];self.aug=aug
  self.tf=Compose([Resize((size,size)),ToTensor(),Normalize((.5,)*3,(.5,)*3)])
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):
  r=self.rows[i];ims=[Image.open(self.root/r[k]).convert("RGB") for k in ("person","garment","target")]
  if self.aug and random.random()<.5:ims=[ImageOps.mirror(x) for x in ims]
  return tuple(self.tf(x) for x in ims)
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--data-root",required=True);p.add_argument("--manifest",required=True);p.add_argument("--out",default="runs/wardrobe-vton-v2")
 p.add_argument("--epochs",type=int,default=120);p.add_argument("--batch",type=int,default=4);p.add_argument("--size",type=int,default=256)
 p.add_argument("--lr",type=float,default=1e-4);p.add_argument("--workers",type=int,default=2);p.add_argument("--device",default="cuda");p.add_argument("--base",type=int,default=48)
 a=p.parse_args();dev=torch.device(a.device if a.device!="cuda" or torch.cuda.is_available() else "cpu")
 tr=Pairs(a.data_root,a.manifest,"train",a.size,True);va=Pairs(a.data_root,a.manifest,"val",a.size)
 if len(tr)<1000 or len(va)<100:raise SystemExit(f"Need >=1000 train and >=100 validation paired triplets; found {len(tr)} and {len(va)}.")
 dl=DataLoader(tr,batch_size=a.batch,shuffle=True,num_workers=a.workers,pin_memory=dev.type=="cuda")
 vl=DataLoader(va,batch_size=a.batch,shuffle=False,num_workers=a.workers)
 m=WardrobeTryOnV2(a.base).to(dev);print("parameters",parameter_count(m),"device",dev,flush=True)
 opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=1e-4);scaler=torch.amp.GradScaler("cuda",enabled=dev.type=="cuda")
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);best=float("inf")
 for ep in range(1,a.epochs+1):
  m.train();total=0.
  for person,garment,target in dl:
   person,garment,target=[x.to(dev,non_blocking=True) for x in (person,garment,target)];opt.zero_grad(set_to_none=True)
   with torch.autocast(device_type=dev.type,enabled=dev.type=="cuda"):
    pred=m(person,garment);dx=lambda x:x[:,:,:,1:]-x[:,:,:,:-1];dy=lambda x:x[:,:,1:,:]-x[:,:,:-1,:]
    loss=F.l1_loss(pred,target)+.15*(F.l1_loss(dx(pred),dx(target))+F.l1_loss(dy(pred),dy(target)))
   scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
   scaler.step(opt);scaler.update();total+=loss.item()
  m.eval();v=0.
  with torch.no_grad():
   for person,garment,target in vl:
    person,garment,target=[x.to(dev) for x in (person,garment,target)];v+=F.l1_loss(m(person,garment),target).item()
  tl=total/max(1,len(dl));vloss=v/max(1,len(vl));print(f"epoch {ep}/{a.epochs} train={tl:.5f} val={vloss:.5f}",flush=True)
  state={"model":m.state_dict(),"epoch":ep,"train_l1":tl,"val_l1":vloss,"config":{"size":a.size,"base":a.base,"architecture":"WardrobeTryOnV2","initialized_from":"random"}}
  torch.save(state,out/"last.pt")
  if vloss<best:best=vloss;torch.save(state,out/"best.pt")
 print("best validation L1",best)
if __name__=="__main__":main()
