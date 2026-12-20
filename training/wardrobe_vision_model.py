#!/usr/bin/env python3
"""Original WARDROBE VISION semantic-segmentation network."""
import torch
from torch import nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv2d(cin,cout,3,padding=1,bias=False),nn.BatchNorm2d(cout),nn.SiLU(inplace=True),
            nn.Conv2d(cout,cout,3,padding=1,bias=False),nn.BatchNorm2d(cout),nn.SiLU(inplace=True))
    def forward(self,x): return self.net(x)


class WardrobeVision(nn.Module):
    """U-Net trained from random initialization; output is background + 13 garment classes."""
    def __init__(self, classes=14, width=48):
        super().__init__()
        self.e1=ConvBlock(3,width);self.e2=ConvBlock(width,width*2)
        self.e3=ConvBlock(width*2,width*4);self.e4=ConvBlock(width*4,width*8)
        self.pool=nn.MaxPool2d(2)
        self.mid=ConvBlock(width*8,width*12)
        self.u4=nn.ConvTranspose2d(width*12,width*8,2,2);self.d4=ConvBlock(width*16,width*8)
        self.u3=nn.ConvTranspose2d(width*8,width*4,2,2);self.d3=ConvBlock(width*8,width*4)
        self.u2=nn.ConvTranspose2d(width*4,width*2,2,2);self.d2=ConvBlock(width*4,width*2)
        self.u1=nn.ConvTranspose2d(width*2,width,2,2);self.d1=ConvBlock(width*2,width)
        self.head=nn.Conv2d(width,classes,1)
    def forward(self,x):
        a=self.e1(x);b=self.e2(self.pool(a));c=self.e3(self.pool(b));d=self.e4(self.pool(c))
        h=self.mid(self.pool(d))
        h=self.d4(torch.cat([self.u4(h),d],1));h=self.d3(torch.cat([self.u3(h),c],1))
        h=self.d2(torch.cat([self.u2(h),b],1));h=self.d1(torch.cat([self.u1(h),a],1))
        return self.head(h)
