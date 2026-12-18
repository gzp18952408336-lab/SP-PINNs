# SP-PINNs

*Locally adaptive spectral operator PINNs for sparse reconstruction of convection-dominated flows*

SP-PINNs employs a shared MLP to represent steady-state velocity, pressure, and eddy viscosity fields, with optional concentration transport. Spatial derivatives are evaluated through local Chebyshev/Fourier spectral projections, while network parameters are optimized through backpropagation. Details of the discretization are provided in the [method implementation documentation](METHOD_IMPLEMENTATION_ZH.md).

## Quick Start

Run the following commands from the repository root. The synthetic channel dataset `demo_channel.csv` can be used directly to verify training, prediction, and checkpoint recovery.

```bash
python -m pip install -r requirements.txt
python train.py --config config_demo.yaml --ntk
python predict.py --checkpoint runs/demo/model.pt --csv demo_channel.csv --output predicted.csv
python plot_results.py --run runs/demo
python train.py --resume runs/demo/model.pt --epochs 40
python -m pytest -q
```

The `--epochs` argument specifies the final epoch count. Checkpoints preserve the network parameters, optimizer states, spectral matrices, retained modes, modal exponential moving averages (EMA), supervised observation indices, and random states.

During checkpoint recovery, the data fingerprint, parameter associations, and training configuration are verified.

## SWRO Solution Fields and Operating Conditions

Set `data.path` in `config.yaml` to the actual COMSOL solution field path. Relative paths are resolved with respect to the directory containing the configuration file. Complete CFD solution fields must be supplied separately.

```bash
python train.py --config config.yaml --inspect
python train.py --config config.yaml
python predict.py --checkpoint runs/sp_pinns/model.pt --csv query_points.csv --parameter-table parameters.csv --parameter-row 1 --output predicted.csv
```

The user-supplied `query_points.csv` must contain at least the spatial coordinate columns `x,y,z` in meters. The example above uses the first row of the operating conditions table. Predictions under other operating conditions require the corresponding row index or all eight parameter columns.

Single-condition training fits only the specified operating condition. Cross-condition evaluation requires multi-condition training and independently held-out test conditions.

- `parameters.csv` retains all 959 rows and the first eight input columns of the original operating conditions table without headers. The column order is `D1A,D2A,D1B,D2B,alpha,U0,Dtot,Ltot`. Lengths are expressed in meters, the half-crossing angle in degrees, and the mean inlet velocity in m/s.

- `case_rows.csv` records the correspondence between solution field filenames and operating condition rows using one-based indexing. The default setting `parameter_row: mapped` retrieves operating conditions from this table. For example, `Results_1.csv` corresponds to row 1, while `Results_85.csv` corresponds to row 81. Missing mappings raise an error without generating substitute operating conditions.

- For alternative filenames, specify the corresponding row using `--parameter-row N`. For combined datasets containing multiple operating conditions, specify `case_column`, set `parameter_row` to `null`, and provide `parameter_case_rows`. Operating parameters must remain constant within each individual case.

- The default setting `max_rows: null` samples approximately 8.3% of all valid fluid points for supervision. Setting a positive integer limit first randomly reduces the available point set. The actual sampling ratio is recorded in `run_manifest.json`.

- Training fields include spatial coordinates, velocity components, and pressure, with optional concentration. Both COMSOL-formatted and standard CSV files are supported. Nonstandard column names can be specified in `data.column_map`.

## Geometry and Boundary Conditions

The signed distance function (SDF) is positive on the fluid side. For SWRO datasets containing only pointwise solution fields, the default approximation uses distances to the two membrane surfaces along the z-direction together with Cartesian block partitioning. Periodic boundaries along the y-direction are excluded from the solid walls.

This approximation does not represent spacer surfaces. In the absence of boundary labels, boundary locations are not inferred from zero-velocity points.

```bash
python train.py --config config.yaml --strict-physics
```

The `--strict-physics` option verifies the availability of the actual SDF, material properties, volume quadrature weights, inlet and outlet boundaries, solid walls, and paired periodic boundaries. It also enables tangential block partitioning.

Periodic boundaries are labeled `periodic_a` and `periodic_b`, with the corresponding pairing index column specified in `data.pair_column`.

When concentration transport is enabled, the molecular diffusivity and scalar boundary values must also be supplied.

## Outputs

The default output directory is `runs/sp_pinns`, while demonstration results are saved to `runs/demo`.

The primary output files include:

| File | Description |
|---|---|
| `model.pt` | Model checkpoint |
| `training_history.csv` | Training history |
| `metrics.json` | Evaluation metrics |
| `run_manifest.json` | Run configuration and execution records |
| `spectral_blocks.json` | Local spectral block information |
| `sampling_indices.npz` | Sampling indices |
| `predictions_sampled.csv` | Predicted fields at sampled points |

Predicted physical quantities are converted back to SI units. Absolute pressure is recovered only when the pressure reference for the operating condition is available or when `--pressure-offset` is explicitly specified.

Evaluating mass conservation errors requires complete boundary surface areas and outward normal vectors. The unweighted nodal residual RMS and the relative PDE error reported in the paper follow different evaluation definitions.
