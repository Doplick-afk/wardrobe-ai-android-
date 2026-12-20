import argparse,torch
from PIL import Image
from torchvision.transforms import Compose,Resize,ToTensor,Normalize,ToPILImage
from wardrobe_tryon_model_v2 import WardrobeTryOnV2
def main():
 p=argparse.ArgumentParser();p.add_argument("--checkpoint",required=True);p.add_argument("--person",required=True);p.add_argument("--garment",required=True);p.add_argument("--output",default="wardrobe-tryon.png");p.add_argument("--device",default="cuda");a=p.parse_args()
 ck=torch.load(a.checkpoint,map_location="cpu",weights_only=False);dev=torch.device(a.device if a.device!="cuda" or torch.cuda.is_available() else "cpu")
 cfg=ck["config"];m=WardrobeTryOnV2(cfg.get("base",48)).to(dev);m.load_state_dict(ck["model"]);m.eval()
 tf=Compose([Resize((cfg["size"],cfg["size"])),ToTensor(),Normalize((.5,)*3,(.5,)*3)])
 person=tf(Image.open(a.person).convert("RGB")).unsqueeze(0).to(dev);garment=tf(Image.open(a.garment).convert("RGB")).unsqueeze(0).to(dev)
 with torch.inference_mode():result=m(person,garment)[0].cpu()
 ToPILImage()((result.clamp(-1,1)+1)/2).save(a.output);print(a.output)
if __name__=="__main__":main()
