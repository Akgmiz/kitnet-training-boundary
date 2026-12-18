# static.py: the static-threshold column of the Kitsune operating-point table.
# The threshold is the 99th percentile of the model's scores on 100,000 benign rows,
# then held unchanged across the scored block.
#
# Needs numpy and audit3.py beside it. Usage:
#   python3 static.py arp_mitm os_scan ssdp_flood syn_dos
#   KIT_DIR=/path/to/captures python3 static.py arp_mitm


#
# This file carries code from KitNET/KitNET.py and KitNET/corClust.py
# (Copyright (c) 2017 Yisroel Mirsky, MIT) and from KitNET/dA.py
# (Copyright (c) 2017 Yusuke Sugomori, MIT). Both notices are kept above.

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit3 as audit2
import json, gzip, csv, numpy as np
D=os.environ.get('KIT_DIR','/content/kit'); TRAIN=100000; WARM=2; BRUN=100000; PRE=300000; POST=150000
ORDER=['arp_mitm','os_scan','ssdp_flood','ssl_renegotiation','syn_dos','video_injection']
def labels(path):
    y=[]
    with gzip.open(path,'rt') as f:
        r=csv.reader(f); next(r,None)
        for row in r:
            if len(row)>=2:
                try: y.append(int(float(row[1])))
                except ValueError: pass
    return np.asarray(y,dtype=np.int8)
def score_two(ds,b0,b1,s0,s1):
    K=None; ben=[]; blk=[]
    with gzip.open(ds,'rt') as f:
        for i,line in enumerate(f):
            if i>=max(b1,s1): break
            keep = (i<TRAIN+WARM) or (b0<=i<b1) or (s0<=i<s1)
            if not keep: continue
            row=next(csv.reader([line]))
            try: v=[float(x) for x in row if x!='']
            except ValueError: continue
            x=np.asarray(v,dtype=np.float32)
            if K is None: K=audit2.KitNET(x.shape[0],10,5000,TRAIN-5000)
            s=float(K.process(x))
            if b0<=i<b1: ben.append(s)
            elif s0<=i<s1: blk.append(s)
    return np.asarray(ben,dtype=float), np.asarray(blk,dtype=float)
def auc(s,y):
    order=np.argsort(s); rk=np.empty(len(s)); rk[order]=np.arange(1,len(s)+1)
    n1=int((y==1).sum()); n0=int((y==0).sum())
    if n1==0 or n0==0: return None
    return float((rk[y==1].sum()-n1*(n1+1)/2)/(n1*n0))
for key in (sys.argv[1:] or ORDER):
    fs=audit2.find_files(D,key)
    y=labels(fs['labels']); mal=np.flatnonzero(y==1); onset=int(mal[0])-1
    b0,b1=TRAIN+WARM, TRAIN+WARM+BRUN
    s0=max(0,onset-PRE); s1=min(len(y),onset+POST)
    ben,blk=score_two(fs['dataset'],b0,b1,s0,s1)
    T=float(np.percentile(ben,99))
    idx=np.arange(s0,s0+len(blk)); yy=y[idx]
    bm=yy==0; am=yy==1
    hit=am&(blk>T)
    q=[float(np.percentile(blk[max(0,int(len(blk)*p)-1)],50)) for p in (0.05,0.5,0.95)]
    res=dict(capture=key,n_ben=len(ben),n_blk=len(blk),threshold=T,
        ben_p50=float(np.median(ben)),ben_p99=T,
        fp=float((blk[bm]>T).mean()),detection=float(hit.sum()/am.sum()) if am.sum() else None,
        first_detection=int(idx[hit][0]) if hit.any() else None,
        auc_block=auc(blk,yy),block_p50=q)
    print(json.dumps(res),flush=True)
print('STATIC COMPLETE')
