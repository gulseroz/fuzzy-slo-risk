#!/usr/bin/env python3
"""Risk gap between normal and faulty requests by band width, from calibration requests.
Usage: theory_risk_gap.py [data-dir]"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
H=Path(__file__).resolve().parent; DATA=sys.argv[1] if len(sys.argv)>1 else str(H/"data"/"trainticket")
R=[]
m=pd.read_csv(H/'results_incident'/'monitoring.csv',dtype={'trace':str}); m=m[(m.budget==.01)&(m.scenario=='q50')&(m.method=='FUZZY')].groupby('trace').param.mean()
gr=np.arange(.05,.501,.05)
for p in sorted(glob.glob(DATA+'/[0-9]*.csv')):
    d=pd.read_csv(p,usecols=['Latency','anomaly']);x=d.Latency.to_numpy(float);y=d.anomaly.to_numpy()>0;n=int(.6*len(x));x,y=x[:n],y[:n];t=np.percentile(x[~y],99)
    f=lambda v,w:1-np.where(v<=t,np.clip((t-v)/(w*t),0,1),0)
    gap=[f(x[y],w).mean()-f(x[~y],w).mean() for w in gr]; snr=[g/f(x[~y],w).std() for g,w in zip(gap,gr)]
    R.append([p[-7:-4],gr[np.argmax(gap)],gr[np.argmax(snr)],(x[y]>t).mean()-(x[~y]>t).mean(),gap[1],gap[4],max(gap)]+[f(x[~y],w).std() for w in (.1,.25)])
R=pd.DataFrame(R,columns=['trace','gapw','snrw','gapVR','gap.1','gap.25','gapmax','sd.1','sd.25']).set_index('trace'); R['learned']=m
print(len(R),R.describe().loc[['mean','25%','50%','75%']].round(3).to_string()); print('share of traces whose gap-/snr-maximizing width is within .05 of the learned one:',((R.gapw-R.learned).abs()<=.051).mean(),((R.snrw-R.learned).abs()<=.051).mean())
