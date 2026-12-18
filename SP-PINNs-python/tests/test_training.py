import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import yaml
import numpy as np
import torch
from make_demo_csv import generate
from data_pipeline import read_data,split_observations,derive_scales,nondimensionalize,compute_sdf
from blocks import build_blocks
from train import residual_and_loss
from model import SPNetwork

def test_demo_pipeline_residual_gradients(tmp_path):
    csv=generate(tmp_path/'demo.csv',n=1200)
    cfg=yaml.safe_load((Path(__file__).resolve().parents[1]/'config_demo.yaml').read_text())
    cfg['data']['path']=str(csv)
    cfg['data']['column_map']={}
    cfg['data']['max_rows']=1500
    cfg['geometry']['max_quadrature_points']=250
    cfg['spectral']['min_retained_modes']=8
    cfg['spectral']['fourier_order']=1
    cfg['spectral']['cheb_order']=2
    raw=read_data(cfg)
    obs,held=split_observations(raw,cfg)
    scales=derive_scales(raw,obs,cfg)
    xnd,beta,labels=nondimensionalize(raw,scales)
    low=np.array(scales['xyz_min'])/scales['L'];hi=np.array(scales['xyz_max'])/scales['L']
    x=2*(xnd-low)/(hi-low)-1
    sdf,method=compute_sdf(raw,cfg)
    blocks=build_blocks(raw,xnd,x,beta,sdf,scales,cfg,torch.device('cpu'),torch.float32)
    net=SPNetwork(3,0,16,2)
    losses=[]
    for b in blocks:
        p,r,d=residual_and_loss(b,net,cfg,scales['Re'])
        assert torch.isfinite(p+r)
        losses.append(p+r)
    sum(losses).backward()
    assert net.net[0].weight.grad is not None
    assert torch.isfinite(net.net[0].weight.grad).all()
    assert len(obs)/len(raw['df'])==np.round(len(obs)/len(raw['df']),3) or len(obs)>0
