"""Predict fields from coordinates and parameters using saved physical scales.

Absolute pressure requires a matching case reference or an explicit offset."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from data_pipeline import token, ALIASES, csv_read_options, read_parameter_table
from model import SPNetwork


def main():
    pa=argparse.ArgumentParser()
    pa.add_argument('--checkpoint',default='runs/sp_pinns/model.pt')
    pa.add_argument('--csv',required=True,help='CSV with x,y,z and parameter columns')
    pa.add_argument('--output',default='predictions_new.csv')
    pa.add_argument('--pressure-offset',type=float,default=None,
                    help='Known pressure gauge/zero-point (Pa), required for unseen cases absolute pressure')
    pa.add_argument('--parameter-row',type=int,default=None,help='Explicit one-based parameter-table row')
    pa.add_argument('--parameter-table',default=None)
    pa.add_argument('--device',default='cpu')
    pa.add_argument('--batch-size',type=int,default=4096)
    args=pa.parse_args()
    try:ckpt=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    except Exception as exc:
        raise RuntimeError('Unable to load checkpoint; use a checkpoint from this project only') from exc
    cfg=ckpt['config'];sc=ckpt['scales'];dim=cfg['data']['dimension']
    model=SPNetwork(dim,ckpt['input_beta_dim'],width=cfg['network']['width'],
                    depth=cfg['network']['depth'],activation=cfg['network'].get('activation','tanh'),eddy_scale=cfg['physics']['eddy_viscosity_scale'],
                    learn_eddy=cfg['physics']['learn_eddy_viscosity'],
                    concentration=cfg['data']['concentration'])
    saved_dtype=next(v.dtype for v in ckpt['model'].values() if v.is_floating_point())
    model.to(dtype=saved_dtype)
    model.load_state_dict(ckpt['model']);model.to(args.device).eval()
    columns=list(pd.read_csv(args.csv,nrows=0,**csv_read_options(args.csv)).columns)
    nmap={token(k):k for k in columns}
    usermap=cfg['data']['column_map']
    resolved={}
    for name in ['x','y','z'][:dim]:
        if name in usermap and usermap[name] in columns:
            resolved[name]=usermap[name]
        else:
            resolved[name]=next((nmap[token(x)] for x in ALIASES[name] if token(x) in nmap),None)
        if resolved[name] is None:raise ValueError(f'Missing spatial coordinate {name}, available columns: {columns}')
    params=ckpt.get('resolved_parameter_columns',cfg['data']['parameter_columns'])
    explicit_parameters=None
    if args.parameter_row is not None:
        if not params:
            raise ValueError('This checkpoint has no parameter inputs. Omit --parameter-row.')
        table_path=args.parameter_table or cfg['data'].get('parameter_table')
        if not table_path:raise ValueError('Provide --parameter-table with --parameter-row')
        table=read_parameter_table(table_path)
        if not 1<=args.parameter_row<=len(table):raise ValueError('Parameter row is out of range')
        explicit_parameters=table.iloc[args.parameter_row-1]
    for k in params:
        if k not in columns and explicit_parameters is None:raise ValueError(f'Missing parameter input {k!r}')
    case_col=ckpt.get('resolved_case_column') or cfg['data']['case_column']
    if case_col is None:
        case_col=next((nmap[token(k)] for k in
                       ['case_id','caseid','geometry_id','simulation_id'] if token(k) in nmap),None)
    case_names=list(ckpt.get('case_names',[]))
    known = set(ckpt.get('observed_cases', range(len(case_names))))
    case_map={str(name):sc['pressure_offsets'][i] for i,name in enumerate(case_names)
              if i in known or cfg['physics'].get('pressure_ref') is not None}
    outputs=[]
    dtype=next(model.parameters()).dtype
    lo=np.asarray(sc['xyz_min']);hi=np.asarray(sc['xyz_max'])
    for frame in pd.read_csv(args.csv,chunksize=args.batch_size,**csv_read_options(args.csv)):
        if explicit_parameters is not None:
            for parameter in params:
                if parameter not in frame:frame[parameter]=float(explicit_parameters[parameter])
                elif not np.allclose(frame[parameter].to_numpy(float),float(explicit_parameters[parameter]),rtol=1e-10,atol=1e-12):
                    raise ValueError(f'CSV and explicit parameter row disagree for {parameter}')
        xyz=frame[[resolved[k] for k in ['x','y','z'][:dim]]].to_numpy(float)
        inp=2*(xyz-lo)/np.maximum(hi-lo,1e-12*sc['L'])-1
        beta=frame[params].to_numpy(float) if params else np.empty((len(frame),0))
        if len(params):beta=(beta-sc['beta_mean'])/sc['beta_std']
        with torch.no_grad():
            pred=model(torch.as_tensor(inp,device=args.device,dtype=dtype),
                       torch.as_tensor(beta,device=args.device,dtype=dtype)).cpu().numpy()
        d=dim
        for k,name in enumerate(['u','v','w'][:d]):frame[f'pred_{name}_m_per_s']=pred[:,k]*sc['U']
        frame['pred_pressure_relative_Pa']=pred[:,d]*sc['pressure_scale']
        known_offset=None
        if args.pressure_offset is not None:
            known_offset=np.full(len(frame),args.pressure_offset)
        elif case_col and case_col in frame and case_map:
            mapped=frame[case_col].astype(str).map(case_map)
            if mapped.notna().any():known_offset=mapped.to_numpy(float)
        if known_offset is not None:
            frame['pred_p_Pa']=frame['pred_pressure_relative_Pa']+known_offset
        frame['pred_nut_m2_per_s']=pred[:,d+1]*sc['U']*sc['L']
        if cfg['data']['concentration']:
            frame['pred_c']=pred[:,d+2]*sc['c_scale']+sc['c_offset']
        outputs.append(frame)
    combined=pd.concat(outputs,ignore_index=True)
    combined.to_csv(args.output,index=False)
    print('Wrote',Path(args.output).resolve())
    if 'pred_p_Pa' not in combined:
        print('Absolute pressure omitted: no known matching pressure reference; '
              'use --pressure-offset only when physically justified.')
    elif combined['pred_p_Pa'].isna().any():
        print('Absolute pressure is missing for rows without a matching case reference.')

if __name__=='__main__':main()
