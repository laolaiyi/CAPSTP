"""Validate and merge the complete four-dataset CAPSTP RGB matrix."""
import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean

COUNTS=dict(Set5=5,Set14=14,B100=100,Urban100=100)
NAMES=['liif','lte','aliif','lmf']
SCALES=[2,3,4,6,8,12,18,24,30]
p=argparse.ArgumentParser()
p.add_argument('--root',required=True)
args=p.parse_args()
root=Path(args.root)
parts=[root/('%s_gpu%d'%(d,g)) for d in COUNTS for g in range(2)]
if not all((part/'COMPLETE').exists() for part in parts):
    print('Other worker still running; last worker will merge.')
    raise SystemExit(0)
rows=[]
for dataset,count in COUNTS.items():
    cases=set()
    protocols=[json.loads((root/('%s_gpu%d'%(dataset,g))/'protocol.json').read_text()) for g in range(2)]
    for key in ['config','methods','targets','script_sha256','capstp_sha256','input_hashes','sr_psnr','lr_psnr']:
        if protocols[0][key]!=protocols[1][key]:
            raise ValueError('Shard protocol mismatch '+key)
    for key in ['chunk','seed','sources','scales','config','methods']:
        if protocols[0]['args'][key]!=protocols[1]['args'][key]:
            raise ValueError('Shard argument mismatch '+key)
    if protocols[0]['args']['scales']!=SCALES or protocols[0]['methods']!=['capstp']:
        raise ValueError('Unexpected scientific settings')
    for gpu in range(2):
        for path in sorted((root/('%s_gpu%d'%(dataset,gpu))).glob('case_*.json')):
            case=json.loads(path.read_text())
            key=(case['image'],case['source'])
            if key in cases:
                raise ValueError('Duplicate case')
            cases.add(key)
            expected={('capstp',t,z) for t in NAMES for z in SCALES}
            if len(case['metrics'])!=36 or {(r['method'],r['target'],r['scale']) for r in case['metrics']}!=expected:
                raise ValueError('Incomplete case metrics')
            rows.extend(dict(dataset=dataset,image=case['image'],source=case['source'],**r) for r in case['metrics'])
    if cases!={(i,s) for i in range(count) for s in NAMES}:
        raise ValueError('Missing dataset cases '+dataset)
out=root/'combined'
out.mkdir(parents=True,exist_ok=True)

def write(name,data):
    tmp=out/(name+'.%d.tmp'%os.getpid())
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    tmp.replace(out/name)

write('per_image_metrics.csv',rows)
groups={}
for row in rows:
    groups.setdefault(tuple(row[k] for k in ['dataset','source','target','method','scale']),[]).append(row)
summary=[]
for key,group in sorted(groups.items()):
    summary.append(dict(zip(['dataset','source','target','method','scale'],key),n=len(group),
                        **{k:mean(r[k] for r in group) for k in ['lr_psnr_rgb','sr_psnr_rgb','attack_seconds']}))
write('summary.csv',summary)
for dataset in COUNTS:
    table=[]
    for source in NAMES:
        for target in NAMES:
            values={r['scale']:r for r in summary if r['dataset']==dataset and r['source']==source and r['target']==target}
            table.append(dict(source=source,target=target,method='CAPSTP',lr_psnr_rgb=values[2]['lr_psnr_rgb'],
                              **{'x%d'%z:values[z]['sr_psnr_rgb'] for z in SCALES}))
    write('paper_table_%s_rgb.csv'%dataset,table)
(out/'COMPLETE').write_text('876 attacks; 31536 RGB metric rows; all four datasets complete.\n')
print('Merged complete CAPSTP RGB matrix.')
