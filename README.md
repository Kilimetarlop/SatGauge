# SatGauge

Code for the manuscript *Satellite Soil Moisture and Precipitation for Hydrological Forecasting in Gauge-Scarce Basins*.

The study measures how much forecast skill is lost as real-time gauges disappear, and whether satellite soil moisture and precipitation recover it. A multisource forecast is refitted on eight grids in China with gauge networks thinned from all cells to one in 4, 16, or 64, or none, with and without satellite inputs.

| Step | Purpose | Code | Commands |
|---|---|---|---|
| A | Calibrate the satellite day boundary | `scripts/audit_modalities.py`, `r15/build_day_windows.py` | `r15/v68_0_dl.txt`, `r15/v68c_eb1.txt` |
| B | Thin the gauge network | `r15/make_sparse_obs.py` | `r15/v68d2_g1cpu.txt`, `r15/v68g_g1.txt`, `r15/v68e_eb3.txt` |
| C | Refit with and without satellites | `scripts/build_sat_grid.py`, `scripts/build_gefs_cell_expert.py` | `r15/v68a_r15.txt`, `r15/v68g_g1.txt` |
| D | Judge changes against retraining noise | `r15/null_pairs.py`, `r15/summarize_gauge_density.py` | `r15/v68a_r15.txt` |

Satellite products are prepared by `scripts/download_satellite.py` and `convert_olr.py`, the subseasonal test is `scripts/build_sat_subseasonal.py`, and streamflow is `scripts/build_flow_stations.py` and `flow_lstm.py`. Figures and tables are in `paper/tgrs_b/`; `paper/tgrs/figs_src/` holds the shared plotting style and basin preparation. `r15/mask_djk.npy` is the Danjiangkou cell mask.

## Run the host forecast on one grid

```bash
pip install -r requirements.txt
CACHE=data/regions/<grid>
GEFS=<path-to-gefs-reforecast>

python -I scripts/build_climatology.py --cache_dir $CACHE --train_ratio 0.7 --persist_means 30,90,180,400 --out clim_norm_ms.npz
python -I scripts/build_teleconnection_prior.py --cache_dir $CACHE --clim_file clim_norm_ms.npz --ctx national,era5 --short_leads 1,2,3,5,7 --out clim_norm_tele3.npz
python -I scripts/zero_prior_leads.py --cache_dir $CACHE --clim_file clim_norm_tele3.npz --var 0 --from_lead 15 --out clim_norm_tele3_p14.npz
python scripts/build_era5_cnn_prior.py --cache_dir $CACHE --clim_file clim_norm_tele3.npz --width 64 --dropout 0.3 --days 1 --seeds 0,1,2,3,4,5,6,7,8,9 --out era5cnn_tele3.npz
python -I scripts/build_gefs_expert.py --cache_dir $CACHE --fit_ratio 0.7 --gefs_dir $GEFS --era5_table era5cnn_tele3.npz --out gefs_mos_full.npz
python -I scripts/build_gefs_cell_expert.py --cache_dir $CACHE --fit_ratio 0.7 --gefs_dir $GEFS --era5_table era5cnn_tele3.npz --mos gefs_mos_full.npz --static terrain --no_ctx 1 --mos_zero 1 --seeds 0,1,2 --out simple_terrain.npz
python -I scripts/score_dense_val.py --cache_dir $CACHE --era5_table era5cnn_tele3.npz --tables simple_terrain.npz --ref simple_terrain.npz --out dense_val.json
```

Each grid cache needs `X_dyn.dat`, `mask.npy`, the context fields, and `terrain_stats.npy`. They come from `scripts/build_region_cache.py`, `build_national_context.py`, `build_era5_context.py`, `crop_era5_boxes.py`, and `build_terrain_features.py`. GEFS fields come from `make_gefs_dates.py` and `download_gefs_r2.py`.

Files named `r15/v68*.txt` hold the commands as run, one job per line in the form `<job> [@options] <command>`. In them, `code/` is this repository on the training server, and absolute paths refer to that server.

## Not included

Data, trained weights, and result files are not in this repository, so the figure and table scripts need those results to run. The inputs are CN05.1, ERA5 (WeatherBench 2), GEFS Reforecast v2, Copernicus GLO-90, ESA CCI soil moisture, PERSIANN-CDR, interpolated OLR, HydroSHEDS and HydroBASINS, and daily streamflow records.
