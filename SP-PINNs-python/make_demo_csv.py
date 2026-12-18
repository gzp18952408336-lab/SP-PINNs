"""Synthetic channel data for execution tests; not an exact RANS solution."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def generate(path,n=1000,seed=7):
    rng=np.random.default_rng(seed)
    xyz=rng.random((n,3));xyz[:,0]*=2.0
    y,z=xyz[:,1],xyz[:,2]
    vel=0.4*16*y*(1-y)*z*(1-z)
    p=101325.0-0.04*xyz[:,0]
    sdf=np.minimum.reduce([y,1-y,z,1-z])
    tags=np.full(n,'interior',dtype=object)
    # Include wall nodes for boundary-loss execution tests.
    for k in range(min(n//10,100)):
        j=k%4
        if j==0:xyz[k,1]=0
        elif j==1:xyz[k,1]=1
        elif j==2:xyz[k,2]=0
        else:xyz[k,2]=1
        tags[k]='wall';vel[k]=0;sdf[k]=0
    df=pd.DataFrame({'x':xyz[:,0],'y':xyz[:,1],'z':xyz[:,2],
                     'u':vel,'v':np.zeros(n),'w':np.zeros(n),'p':p,
                     'sdf':sdf,'boundary_type':tags})
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(path,index=False)
    return path

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='demo_channel.csv');ap.add_argument('--n',type=int,default=1400)
    args=ap.parse_args();print(generate(args.output,args.n))
