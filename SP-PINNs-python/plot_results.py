"""Plot training losses and predicted fields against CSV references."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plots(outdir):
    outdir=Path(outdir)
    h=pd.read_csv(outdir/'training_history.csv')
    fig,ax=plt.subplots(figsize=(7,4.2))
    for name in ['data_loss','phy_loss','reg_loss']:
        ax.plot(h.epoch,h[name].clip(lower=1e-15),label=name)
    if h['bc_loss'].notna().any():ax.plot(h.epoch,h.bc_loss.clip(lower=1e-15),label='boundary_loss')
    ax.set_yscale('log');ax.set_xlabel('Epoch');ax.set_ylabel('Loss (per term)')
    ax.legend();ax.grid(alpha=0.2);fig.tight_layout()
    fig.savefig(outdir/'loss_curves.png',dpi=160);plt.close(fig)
    p=pd.read_csv(outdir/'predictions_sampled.csv')
    cols=[c for c in p if c.startswith('CFD_')]
    for name in cols:
        counterpart=name.replace('CFD_','pred_')
        if counterpart not in p:continue
        fig,ax=plt.subplots(figsize=(4.8,4.8))
        ax.scatter(p[name],p[counterpart],s=6,alpha=0.4)
        a=min(p[name].min(),p[counterpart].min())
        b=max(p[name].max(),p[counterpart].max())
        ax.plot([a,b],[a,b],linestyle='--')
        ax.set_xlabel(name);ax.set_ylabel(counterpart);ax.grid(alpha=0.2)
        fig.tight_layout();fig.savefig(outdir/(name+'_parity.png'),dpi=140);plt.close(fig)
    print('Saved diagnostic plots in',outdir)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',default='runs/sp_pinns')
    plots(p.parse_args().run)
