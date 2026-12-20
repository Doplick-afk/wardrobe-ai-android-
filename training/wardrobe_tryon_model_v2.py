#!/usr/bin/env python3
"""WARDROBE AI VTON v2: geometric garment warping + occlusion-aware synthesis.
Original train-from-scratch architecture; requires paired licensed training data.
"""
import torch
from torch import nn
import torch.nn.functional as F

def norm(c): return nn.GroupNorm(min(8,c),c)
class ConvBlock(nn.Module):
    def __init__(self,a,b):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(a,b,3,padding=1),norm(b),nn.SiLU(),nn.Conv2d(b,b,3,padding=1),norm(b),nn.SiLU())
        self.skip=nn.Conv2d(a,b,1) if a!=b else nn.Identity()
    def forward(self,x): return self.net(x)+self.skip(x)
class Encoder(nn.Module):
    def __init__(self,inch,base):
        super().__init__();self.blocks=nn.ModuleList([ConvBlock(inch,base),ConvBlock(base,base*2),ConvBlock(base*2,base*4),ConvBlock(base*4,base*6)])
    def forward(self,x):
        out=[]
        for i,b in enumerate(self.blocks):
            if i: x=F.avg_pool2d(x,2)
            x=b(x);out.append(x)
        return out
class GarmentWarp(nn.Module):
    def __init__(self,base=48):
        super().__init__();self.person=Encoder(3,base);self.garment=Encoder(3,base)
        self.match=nn.Sequential(ConvBlock(base*12,base*6),ConvBlock(base*6,base*4))
        self.flow=nn.Sequential(nn.Conv2d(base*4,base*2,3,padding=1),nn.SiLU(),nn.Conv2d(base*2,3,3,padding=1))
    def forward(self,person,garment):
        p=self.person(person)[-1];g=self.garment(garment)[-1]
        z=self.match(torch.cat([p,g],1));z=F.interpolate(z,size=person.shape[-2:],mode="bilinear",align_corners=False)
        pred=self.flow(z);flow=torch.tanh(pred[:,:2])*.5;visibility=torch.sigmoid(pred[:,2:3])
        b,_,h,w=person.shape
        yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=person.device,dtype=person.dtype),torch.linspace(-1,1,w,device=person.device,dtype=person.dtype),indexing="ij")
        grid=torch.stack([xx,yy],-1).unsqueeze(0).expand(b,-1,-1,-1)
        warped=F.grid_sample(garment,grid+flow.permute(0,2,3,1),mode="bilinear",padding_mode="border",align_corners=True)
        return warped,visibility,flow
class SynthesisNet(nn.Module):
    def __init__(self,base=48):
        super().__init__()
        self.e0=ConvBlock(7,base);self.e1=ConvBlock(base,base*2);self.e2=ConvBlock(base*2,base*4)
        self.mid=ConvBlock(base*4,base*6);self.d2=ConvBlock(base*10,base*4)
        self.d1=ConvBlock(base*6,base*2);self.d0=ConvBlock(base*3,base);self.out=nn.Conv2d(base,4,3,padding=1)
    def forward(self,person,warped,visibility):
        a=self.e0(torch.cat([person,warped,visibility],1));b=self.e1(F.avg_pool2d(a,2));c=self.e2(F.avg_pool2d(b,2))
        z=self.mid(F.avg_pool2d(c,2))
        z=self.d2(torch.cat([F.interpolate(z,size=c.shape[-2:],mode="bilinear",align_corners=False),c],1))
        z=self.d1(torch.cat([F.interpolate(z,size=b.shape[-2:],mode="bilinear",align_corners=False),b],1))
        z=self.d0(torch.cat([F.interpolate(z,size=a.shape[-2:],mode="bilinear",align_corners=False),a],1))
        raw=self.out(z);rgb=torch.tanh(raw[:,:3]);gate=torch.sigmoid(raw[:,3:4])*visibility
        return gate*rgb+(1-gate)*person,gate
class WardrobeTryOnV2(nn.Module):
    """End-to-end VTON: dense garment geometry followed by occlusion-aware synthesis."""
    def __init__(self,base=48):
        super().__init__();self.warp=GarmentWarp(base);self.synthesis=SynthesisNet(base)
    def forward(self,person,garment,return_aux=False):
        warped,visibility,flow=self.warp(person,garment);image,mask=self.synthesis(person,warped,visibility)
        if return_aux:return {"image":image,"warped_garment":warped,"visibility":visibility,"flow":flow,"synthesis_mask":mask}
        return image
def parameter_count(model): return sum(p.numel() for p in model.parameters() if p.requires_grad)
