#!/usr/bin/env python3
"""Convert Fashionpedia COCO polygons to a license-filtered YOLO segmentation dataset."""
import argparse, json, zipfile, shutil
from pathlib import Path
from collections import Counter

MAP = {
 "shirt":0, "blouse":0, "t-shirt":0, "tee":0, "top":0,
 "sweater":1, "cardigan":1, "hoodie":1, "sweatshirt":1,
 "coat":3, "jacket":3, "blazer":3, "outerwear":3,
 "vest":4, "tank":5, "sleeveless":5,
 "short":6, "trouser":7, "pant":7, "jean":7,
 "skirt":8, "dress":9, "jumpsuit":9
}
NAMES=["tops_short","tops_long","outerwear_short","outerwear_long","vest","sleeveless_top","shorts","trousers","skirts","dresses"]

def class_for(name):
    n=name.lower()
    if "short sleeve" in n or "t-shirt" in n or "tee" in n: return 0
    if "long sleeve" in n or "shirt" in n or "blouse" in n: return 1
    if any(x in n for x in ["coat","jacket","blazer","outerwear"]): return 3
    if "vest" in n: return 4
    if any(x in n for x in ["tank","sleeveless"]): return 5
    if "short" in n: return 6
    if any(x in n for x in ["trouser","pants","jeans"]): return 7
    if "skirt" in n: return 8
    if any(x in n for x in ["dress","jumpsuit"]): return 9
    if any(x in n for x in ["sweater","cardigan","hoodie","sweatshirt"]): return 1
    return None

def is_cc_by40(license_obj):
    name=str(license_obj.get("name","")).lower()
    url=str(license_obj.get("url","")).lower()
    return ("creativecommons.org/licenses/by/4.0" in url or "creative commons attribution 4.0" in name or name.strip()=="cc by 4.0")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--images-zip",required=True); ap.add_argument("--annotations",required=True); ap.add_argument("--output",default="training/data")
    args=ap.parse_args(); out=Path(args.output); (out/"images/train").mkdir(parents=True,exist_ok=True); (out/"labels/train").mkdir(parents=True,exist_ok=True)
    data=json.loads(Path(args.annotations).read_text()); licenses={x["id"]:x for x in data.get("licenses",[])}
    allowed={i for i,l in licenses.items() if is_cc_by40(l)}
    image_map={x["id"]:x for x in data["images"] if x.get("license") in allowed}
    license_counts=Counter(str(licenses.get(x.get("license"),{}).get("name","unknown")) for x in data["images"])
    anns={}
    for ann in data["annotations"]:
        if ann["image_id"] in image_map and ann.get("segmentation") and isinstance(ann["segmentation"],list):
            anns.setdefault(ann["image_id"],[]).append(ann)
    with zipfile.ZipFile(args.images_zip) as z:
        members={Path(n).name:n for n in z.namelist() if n.lower().endswith((".jpg",".jpeg",".png"))}
        kept=0; classes=Counter()
        for image_id,img in image_map.items():
            filename=Path(img["file_name"]).name
            member=members.get(filename)
            if not member: continue
            labels=[]
            w,h=img["width"],img["height"]
            for ann in anns.get(image_id,[]):
                cats={c["id"]:c["name"] for c in data["categories"]}
                cls=class_for(cats.get(ann["category_id"],""))
                if cls is None: continue
                polys=ann["segmentation"]
                for poly in polys:
                    if len(poly)<6 or len(poly)%2: continue
                    coords=[]
                    for i in range(0,len(poly),2): coords.extend([max(0,min(1,float(poly[i])/w)),max(0,min(1,float(poly[i+1])/h))])
                    labels.append(str(cls)+" "+" ".join(f"{v:.6f}" for v in coords)); classes[cls]+=1
            if not labels: continue
            target=out/"images/train"/filename
            with z.open(member) as src, target.open("wb") as dst: shutil.copyfileobj(src,dst)
            (out/"labels/train"/(Path(filename).stem+".txt")).write_text("\n".join(labels)+"\n")
            kept+=1
    (out/"data.yaml").write_text("path: "+str(out.resolve())+"\ntrain: images/train\nval: images/val\nnames:\n"+ "".join(f"  {i}: {n}\n" for i,n in enumerate(NAMES)))
    (out/"license_report.json").write_text(json.dumps({"allowed_licenses":[licenses[i] for i in sorted(allowed)],"image_license_counts":license_counts,"images_used":kept,"instances_by_class":classes},indent=2,default=dict))
    print("Prepared",kept,"images. Review license_report.json before training.")
if __name__=="__main__": main()
