#!/usr/bin/env python3
"""Real-photo inference benchmark using the official VITON-HD test split.

Uses actual person photographs, isolated catalog garments and semantic parsing
labels from VITON-HD. The upper-clothing parsing labels define the replacement
region; the person image is blurred in that region, matching this project's
Glance VTON training preprocessing. VITON-HD is for non-commercial research.
"""
from __future__ import annotations
import argparse, io, json, zipfile
from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFilter, ImageOps

def find_member(names, folder, filename):
    target=filename.lower()
    candidates=[]
    for n in names:
        parts=n.replace("\\\\","/").lower().split("/")
        if len(parts)>=3 and parts[-2]==folder.lower() and parts[-1]==target:
            candidates.append(n)
    if candidates: return sorted(candidates)[0]
    if folder=="image-parse":
        stem=Path(filename).stem.lower()
        # VITON-HD stores agnostic parse maps under image-parse-agnostic-v3.2.
        for n in names:
            normalized=n.replace("\\\\","/").lower()
            base=Path(normalized).stem
            parent=Path(normalized).parent.name
            if parent.startswith("image-parse") and base in (stem,stem+"_parse"):
                candidates.append(n)
            elif "parse" in base and (base.startswith(stem) or base.endswith(stem)):
                candidates.append(n)
    return sorted(candidates)[0] if candidates else None

def read(zf,name,mode):
    if not name: raise RuntimeError("Missing VITON-HD file: "+str(name))
    return Image.open(io.BytesIO(zf.read(name))).convert(mode)

def fit(im,size,method=Image.Resampling.BICUBIC):
    return ImageOps.fit(im,(size,size),method=method)

def image_tensor(im,size):
    a=np.asarray(fit(im.convert("RGB"),size),dtype=np.float32)/127.5-1.0
    return a.transpose(2,0,1)[None]

def estimate_upper_body_mask(parse: np.ndarray) -> np.ndarray:
    """Recover the erased upper-garment area from VITON-HD agnostic parsing.

    The agnostic parsing intentionally removes upper-clothing labels. Its
    background label (0) therefore marks the erased torso as well as the
    exterior background. Restrict it to the person torso band bounded by
    head/face above and lower-body labels below, and exclude arm labels.
    """
    if parse.ndim != 2:
        return np.zeros(parse.shape[:2], dtype=np.float32)
    h, w = parse.shape
    yy, xx = np.indices((h, w))
    head_y = np.where(np.isin(parse, [2, 13]))[0]
    lower_y = np.where(np.isin(parse, [9, 10, 12]))[0]
    if head_y.size == 0:
        return np.zeros((h, w), dtype=np.float32)
    top = min(h - 1, int(head_y.max() + 0.025 * h))
    bottom = int(lower_y.min()) if lower_y.size else int(0.82 * h)
    bottom = min(h - 1, max(top + int(0.12 * h), bottom))
    # Central torso corridor; retain only pixels marked as removed/background
    # by the agnostic parser, never arms, face, hair, pants or skirt.
    left, right = int(0.22 * w), int(0.78 * w)
    torso = (yy >= top) & (yy <= bottom) & (xx >= left) & (xx <= right)
    erased = parse == 0
    protected = np.isin(parse, [2, 9, 10, 12, 13, 14, 15, 16, 17, 18, 19])
    mask = torso & erased & ~protected
    # Remove tiny isolated holes/noise; preserve the semantic contour.
    from PIL import ImageFilter
    m = Image.fromarray((mask.astype(np.uint8) * 255), "L")
    m = m.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
    return (np.asarray(m, dtype=np.uint8) >= 128).astype(np.float32)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",required=True);p.add_argument("--archive",required=True)
    p.add_argument("--out",default="real-photo-vton-results");p.add_argument("--samples",type=int,default=8)
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    sess=ort.InferenceSession(a.model,providers=["CPUExecutionProvider"])
    ins=sess.get_inputs()
    if len(ins)!=3: raise RuntimeError(f"Expected 3 model inputs, got {[x.name for x in ins]}")
    shape=ins[0].shape;size=int(shape[-1]) if isinstance(shape[-1],int) else 256
    names=[x.name for x in ins]
    with zipfile.ZipFile(a.archive) as zf:
        all_names=zf.namelist()
        pair_file=next((n for n in all_names if n.endswith("test_pairs.txt")),None)
        if not pair_file: raise RuntimeError("Official test_pairs.txt missing. Archive roots: "+str(sorted(set(n.split('/')[0] for n in all_names))[:20]))
        pairs=[line.strip().split()[:2] for line in zf.read(pair_file).decode("utf-8").splitlines() if len(line.strip().split())>=2]
        print("Archive roots:",sorted(set(n.split("/")[0] for n in all_names))[:30])
        print("Pair examples:",pairs[:5])
        for folder in ("image","cloth","image-parse"):
            found=[n for n in all_names if f"/{folder}/" in n.replace("\\\\","/")]
            print("Folder",folder,"count",len(found),"examples",found[:3])
        if "parse" in folder:
            print("Parsing-like archive entries:",[n for n in all_names if "parse" in n.lower()][:60])
        results=[]
        debug_count=0
        missing={"person":0,"cloth":0,"parse":0,"mask":0}
        for person_file,cloth_file in pairs:
            stem=person_file.rsplit(".",1)[0]+".png"
            image_path=find_member(all_names,"image",person_file)
            cloth_path=find_member(all_names,"cloth",cloth_file)
            parse_path=find_member(all_names,"image-parse",stem)
            if not image_path: missing["person"]+=1
            if not cloth_path: missing["cloth"]+=1
            if not parse_path: missing["parse"]+=1
            if not all((image_path,cloth_path,parse_path)): continue
            original=fit(read(zf,image_path,"RGB"),size)
            garment=fit(read(zf,cloth_path,"RGB"),size)
            # Preserve palette indices: converting P-mode segmentation PNG
            # to L turns palette colors into luminance and destroys class IDs.
            with Image.open(io.BytesIO(zf.read(parse_path))) as parse_image:
                source_mode=parse_image.mode
                if parse_image.mode=="P":
                    parse_index=ImageOps.fit(parse_image,(size,size),Image.Resampling.NEAREST)
                    parse=np.asarray(parse_index,dtype=np.uint8)
                elif parse_image.mode in ("L","I","I;16"):
                    parse=np.asarray(fit(parse_image, size, Image.Resampling.NEAREST),dtype=np.uint8)
                else:
                    parse_rgb=np.asarray(fit(parse_image.convert("RGB"),size,Image.Resampling.NEAREST),dtype=np.uint8)
                    parse=parse_rgb
                if debug_count<3:
                    if parse.ndim==2:
                        values,counts=np.unique(parse,return_counts=True)
                        histogram=sorted(zip(values.tolist(),counts.tolist()),key=lambda x:-x[1])[:24]
                    else:
                        values,counts=np.unique(parse.reshape(-1,3),axis=0,return_counts=True)
                        histogram=sorted([(v.tolist(),int(n)) for v,n in zip(values,counts)],key=lambda x:-x[1])[:24]
                    print("PARSE_DIAGNOSTIC",parse_path,"mode",source_mode,"shape",parse.shape,"labels",histogram)
                    parse_image.convert("RGB").save(out/f"parse_debug_{debug_count}.png")
                    original.save(out/f"original_debug_{debug_count}.jpg",quality=90)
                    garment.save(out/f"garment_debug_{debug_count}.jpg",quality=90)
                    debug_count+=1
            # The VITON-HD archive contains AGNOSTIC parsing, where upper
            # clothing has already been erased (label 0), not original
            # garment classes 5/6/7. Recover only the enclosed torso area.
            mask_arr=estimate_upper_body_mask(parse)
            coverage=float(mask_arr.mean())
            print("MASK_DIAGNOSTIC",person_file,"coverage",round(coverage,4))
            if not .02<=coverage<=.65:
                missing["mask"]+=1
                continue
            mask_img=Image.fromarray(np.uint8(mask_arr*255),"L")
            if len(results)<3:
                mask_img.save(out/f"mask_debug_{len(results)}.png")
            blurred=original.filter(ImageFilter.GaussianBlur(19))
            person=Image.composite(blurred,original,mask_img)
            mask=mask_arr[None,None]
            pred=sess.run(None,{names[0]:image_tensor(person,size),names[1]:image_tensor(garment,size),names[2]:mask})[0]
            pred=np.asarray(pred,dtype=np.float32)
            if pred.ndim!=4 or pred.shape[0]!=1 or pred.shape[1]!=3: raise RuntimeError(f"Unexpected output shape {pred.shape}")
            if not np.isfinite(pred).all(): raise RuntimeError("Non-finite ONNX output")
            pred_img=Image.fromarray(np.uint8(np.clip((pred[0].transpose(1,2,0)+1)*127.5,0,255)))
            tile=Image.new("RGB",(size*4,size+30),"white");d=ImageDraw.Draw(tile)
            for i,(im,label) in enumerate(zip((person,garment,pred_img,original),("Agnostic person","Garment","Prediction","Original photo"))):
                tile.paste(im,(i*size,30));d.text((i*size+5,8),label,fill="black")
            tile.save(out/f"case_{len(results):02d}.jpg",quality=92)
            pred_img.save(out/f"prediction_{len(results):02d}.png")
            results.append({"person":person_file,"garment":cloth_file,"mask_coverage":coverage,"output_min":float(pred.min()),"output_max":float(pred.max())})
            if len(results)>=a.samples: break
    if len(results)<3:
        raise RuntimeError(f"Only {len(results)} valid real-photo pairs processed. Rejections: {missing}. Inspect archive diagnostics above.")
    report={"dataset":"Official VITON-HD test split; real fashion-catalog photographs","license":"CC BY-NC 4.0; non-commercial research only","model":a.model,"input_size":size,"samples":len(results),"results":results}
    (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2));print("Visual evidence saved to",out)
if __name__=="__main__":main()
