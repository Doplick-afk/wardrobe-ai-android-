import torch
from wardrobe_tryon_model_v2 import WardrobeTryOnV2,parameter_count
def main():
 torch.manual_seed(7);m=WardrobeTryOnV2(base=16).eval()
 p=torch.randn(2,3,128,96);g=torch.randn(2,3,128,96)
 with torch.no_grad():o=m(p,g,True)
 assert o["image"].shape==p.shape and o["warped_garment"].shape==p.shape
 assert o["visibility"].shape==(2,1,128,96) and o["flow"].shape==(2,2,128,96)
 assert torch.isfinite(o["image"]).all()
 assert o["visibility"].min()>=0 and o["visibility"].max()<=1
 print("VTON v2 OK; parameters:",parameter_count(m))
if __name__=="__main__":main()
