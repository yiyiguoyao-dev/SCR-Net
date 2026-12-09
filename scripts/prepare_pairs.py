#!/usr/bin/env python3
"""Prepare paired private images using an EXPLICIT split manifest.

Does not infer or recreate the original paper split. No images are distributed.
"""
import argparse,csv,shutil
from pathlib import Path
from PIL import Image

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--manifest',required=True,help='CSV: pair_id,split,static_path,dynamic_path')
 p.add_argument('--output',required=True)
 p.add_argument('--size',type=int,default=256)
 a=p.parse_args();out=Path(a.output); counts={x:0 for x in ('train','val','test')}; seen=set()
 with open(a.manifest,newline='',encoding='utf8') as f:
  reader=csv.DictReader(f); required={'pair_id','split','static_path','dynamic_path'}
  if not required.issubset(reader.fieldnames or []):raise ValueError('Manifest requires '+str(required))
  for row in reader:
   split=row['split'].strip().lower(); split={'validation':'val'}.get(split,split)
   if split not in counts:raise ValueError('Unknown split '+split)
   pair_id=row['pair_id'].strip()
   if not pair_id or pair_id in seen:raise ValueError('Duplicate/empty pair ID across splits')
   seen.add(pair_id);counts[split]+=1
   for modality in ('static','dynamic'):
    path=Path(row[modality+'_path']).expanduser()
    if not path.is_file():raise FileNotFoundError(path)
    target=out/split/modality/(pair_id+'.png');target.parent.mkdir(parents=True,exist_ok=True)
    with Image.open(path) as im:im.convert('RGB').resize((a.size,a.size),Image.Resampling.LANCZOS).save(target)
 print('Prepared paired image counts:',counts)
 if counts != {'train':312,'val':39,'test':39}:print('NOTE: Counts differ from the manuscript; this is not the original EILIR-D split.')
 print('PRIVATE DATA: Do not commit the output directory to a public repository.')
if __name__=='__main__':main()
