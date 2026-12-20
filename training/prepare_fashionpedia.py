#!/usr/bin/env python3
"""Convert Fashionpedia COCO polygons to a deterministic, license-filtered YOLO segmentation dataset."""
import argparse, json, zipfile, shutil, hashlib
from pathlib import Path
from collections import Counter

NAMES=["short_sleeve_top","long_sleeve_top","short_sleeve_outwear","long_sleeve_outwear","vest","sling","shorts","trousers","skirt","short_sleeve_dress","long_sleeve_dress","vest_dress","sling_dress"]

def is_cc_by40(item):
    name=str(item.get("name","")).lower(); url=str(item.get("url","")).lower()
    return ("creativecommons.org/licenses/by/4.0" in url or "creative commons attribution 4.0" in name or name.strip()=="cc by 4.0")

def class_for(category, attributes):
    n=category.lower(); a=" ".join(attributes).lower()
    short=("short sleeve" in a or "short-sleeved" in a)
    long=("long sleeve" in a or "long-sleeved" in a)
    sleeveless=("sleeveless" in a or "no sleeve" in a)
    if "dress" in n:
        if "vest" in n:return 11
        if "sling" in n or sleeveless:return 12
        return 9 if short or not long else 10
    if "vest" in n:return 4
    if "sling" in n or "camisole" in n or sleeveless:return 5
    if any(x in n for x in ["coat","jacket","blazer","outerwear"]):
        return 2 if short else 3
    if any(x in n for x in ["shorts","short pant"]):return 6
    if any(x in n for x in ["trouser","pants","jeans","legging"]):return 7
    if "skirt" in n:return 8
    if any(x in n for x in ["shirt","blouse","t-shirt","tee","top","sweater","cardigan","hoodie","sweatshirt"]):
        return 0 if short or not long else 1
    return None

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--images-zip",required=True);ap.add_argument("--annotations",required=True);ap.add_argument("--output",default="training/data")
    args=ap.parse_args();out=Path(args.output)
    for split in ("train","val"):
        (out/"images"/split).mkdir(parents=True,exist_ok=True);(out/"labels"/split).mkdir(parents=True,exist_ok=True)
    data=json.loads(Path(args.annotations).read_text())
    licenses={x["id"]:x for x in data.get("licenses",[])}
    allowed={i for i,l in licenses.items() if is_cc_by40(l)}
    images={x["id"]:x for x in data["images"] if x.get("license") in allowed}
    categories={x["id"]:x["name"] for x in data["categories"]}
    attributes={x["id"]:x["name"] for x in data.get("attributes",[])}
    grouped={}
    for ann in data["annotations"]:
        if ann["image_id"] not in images or not isinstance(ann.get("segmentation"),list):continue
        names=[attributes.get(i,"") for i in ann.get("attribute_ids",[])]
        cls=class_for(categories.get(ann["category_id"],""),names)
        if cls is None:continue
        grouped.setdefault(ann["image_id"],[]).append((cls,ann["segmentation"]))
    counts=Counter();license_counts=Counter();kept=0;cats=Counter()
    with zipfile.ZipFile(args.images_zip) as z:
        members={Path(n).name:n for n in z.namelist() if n.lower().endswith((".jpg",".jpeg",".png"))}
        for image_id,img in images.items():
            filename=Path(img["file_name"]).name;member=members.get(filename)
            if not member or image_id not in grouped:continue
            w,h=img["width"],img["height"];lines=[]
            for cls,polygons in grouped[image_id]:
                for poly in polygons:
                    if len(poly)<6 or len(poly)%2:continue
                    coords=[]
                    for i in range(0,len(poly),2):coords.extend([max(0,min(1,float(poly[i])/w)),max(0,min(1,float(poly[i+1])/h))])
                    lines.append(str(cls)+" "+" ".join(f"{v:.6f}" for v in coords));cats[cls]+=1
            if not lines:continue
            split="val" if int(hashlib.sha1(filename.encode()).hexdigest()[:8],16)%10==0 else "train"
            with z.open(member) as src,(out/"images"/split/filename).open("wb") as dst:shutil.copyfileobj(src,dst)
            (out/"labels"/split/(Path(filename).stem+".txt")).write_text("\n".join(lines)+"\n")
            counts[split]+=1;license_counts[str(licenses[img["license"]].get("name",""))]+=1;kept+=1
    yaml="path: "+str(out.resolve())+"\ntrain: images/train\nval: images/val\nnames:\n"+"".join(f"  {i}: {n}\n" for i,n in enumerate(NAMES))
    (out/"data.yaml").write_text(yaml)
    (out/"license_report.json").write_text(json.dumps({"allowed_licenses":[licenses[i] for i in sorted(allowed)],"image_license_counts":license_counts,"images_used":kept,"split_counts":counts,"instances_by_class":cats},indent=2,default=dict))
    print("Prepared",kept,"images:",dict(counts),". Review license_report.json before training.")
if __name__=="__main__":main()
