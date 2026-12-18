import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import numpy as np
from spectral import LocalSpectral
from model import SPNetwork

def test_chebyshev_polynomial_derivative():
    # Field f=x**2+0.7*y**3 on dense regular grid
    a=torch.linspace(-1,1,25,dtype=torch.float64)
    x,y=torch.meshgrid(a,a,indexing='ij')
    pts=torch.stack([x.flatten(),y.flatten()],1)
    sp=LocalSpectral(pts,'chebyshev',3,ridge=1e-12,min_modes=8,oversampling=2)
    f=pts[:,0:1]**2+0.7*pts[:,1:2]**3
    g=sp.gradient(f)
    ref=torch.stack([2*pts[:,0],2.1*pts[:,1]**2],1)
    assert torch.max(torch.abs(g[:,0,:]-ref))<1e-8

def test_fourier_derivative():
    a=torch.linspace(-1,1,31,dtype=torch.float64)
    x,y=torch.meshgrid(a,a,indexing='ij')
    pts=torch.stack([x.flatten(),y.flatten()],1)
    sp=LocalSpectral(pts,'fourier',1,ridge=1e-12,min_modes=8,oversampling=2)
    f=(torch.sin(torch.pi*pts[:,0])*torch.cos(torch.pi*pts[:,1]))[:,None]
    g=sp.gradient(f)
    ref=torch.stack([
        torch.pi*torch.cos(torch.pi*pts[:,0])*torch.cos(torch.pi*pts[:,1]),
        -torch.pi*torch.sin(torch.pi*pts[:,0])*torch.sin(torch.pi*pts[:,1])],dim=1)
    assert torch.max(torch.abs(g[:,0,:]-ref))<1e-8

def test_spatial_no_autodiff_but_trainable_parameters():
    torch.manual_seed(2)
    a=torch.linspace(-1,1,14)
    x,y=torch.meshgrid(a,a,indexing='ij')
    pts=torch.stack([x.flatten(),y.flatten()],1)
    assert pts.requires_grad is False
    sp=LocalSpectral(pts,'chebyshev',2,min_modes=8,oversampling=2)
    net=SPNetwork(dim=2,nparams=0,width=12,depth=2)
    y=net(pts,torch.empty((len(pts),0)))
    grad=sp.gradient(y)
    loss=grad.square().mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    assert any(torch.abs(p.grad).sum()>0 for p in net.parameters() if p.grad is not None)
    assert pts.grad is None


def test_variable_viscosity_pseudospectral_divergence():
    xx=torch.linspace(-1,1,24,dtype=torch.float64)
    x,y=torch.meshgrid(xx,xx,indexing='ij')
    pts=torch.stack([x.flatten(),y.flatten()],1)
    sp=LocalSpectral(pts,'chebyshev',3,ridge=1e-12,min_modes=8,oversampling=2)
    f=(pts[:,0]**2+pts[:,1]**2)[:,None]
    a=1+pts[:,0]
    actual=sp.viscous_flux_divergence(a,sp.gradient(f))[:,0]
    target=4+6*pts[:,0]
    assert torch.max(torch.abs(actual-target))<1e-7
