# v68a (R15): smoke test, corrected Danjiangkou grid (djk, 144 cells) pipeline for paper B, and EB2 null pairs
# (12 single-seed decoders 6..17 on the 8 paper-B grids). Validation only; no test start is scored.
import os

ROOT = "/root/autodl-tmp/TimeDART"
PY = "/root/miniconda3/bin/python"
G = "/root/autodl-tmp/gefs_r2"
REG = f"{ROOT}/data/regions"
RES = f"{ROOT}/results/r15"
LOG = f"{ROOT}/logs/r15"
E5 = "era5cnn_tele3.npz"
DEC = f"--fit_ratio 0.7 --gefs_dir {G} --era5_table {E5} --mos gefs_mos_full.npz --static terrain --no_ctx 1 --mos_zero 1"
REGIONS = ["hanjiang", "huaihe", "huaiup", "xijiang", "loess", "minjiang", "songhua"]
SEEDS = list(range(6, 18))
lines = ["# v68a R15: smoke -> djk pipeline (paper B) + EB2 null pairs (seeds 6..17, 8 grids); validation only"]


def q(name, cmd, done, mem=None, gpu=None, after=()):
    s = name
    if mem:
        s += f" @mem={mem}"
    if gpu:
        s += f" @gpu={gpu}"
    if after:
        s += " @after=" + ",".join(after)
    s += f" @done={done} cd code && {cmd}"
    lines.append(s)


# smoke: one short single-seed decoder + the null-pair scorer on it
H = f"{REG}/huaihe"
q("R15_smoke", f"mkdir -p {H}/r15 {RES} {LOG} && {PY} -I scripts/build_gefs_cell_expert.py --cache_dir {H} {DEC} --seeds 6 "
  f"--epochs 2 --folds 2 --out r15/smoke.npz && {PY} -I r15/null_pairs.py --cache_dir {H} --era5_table {E5} "
  f"--pattern r15/smoke.npz --seeds 6,6 --arm_sizes 1 --theta 1:0.0026 --boot 200 --out {RES}/smoke_null.json",
  f"{RES}/smoke_null.json", mem=4)

# corrected Danjiangkou grid: cache, pipeline as the v63 regions, satellite variants, audits
R = f"{REG}/djk"
q("D_prep", f"mkdir -p {RES} {LOG} && {PY} -I r15/make_djk_cache.py --src {REG}/hanjiang --mask r15/mask_djk.npy --out {R}",
  f"{R}/mask.npy", gpu="cpu")
q("D_clim", f"{PY} -I scripts/build_climatology.py --cache_dir {R} --train_ratio 0.7 --persist_means 30,90,180,400 --out clim_norm_ms.npz",
  f"{R}/clim_norm_ms.npz", gpu="cpu", after=("D_prep",))
q("D_tele", f"{PY} -I scripts/build_teleconnection_prior.py --cache_dir {R} --clim_file clim_norm_ms.npz --ctx national,era5 "
  f"--short_leads 1,2,3,5,7 --out clim_norm_tele3.npz", f"{R}/clim_norm_tele3.npz", gpu="cpu", after=("D_clim",))
q("D_p14", f"{PY} -I scripts/zero_prior_leads.py --cache_dir {R} --clim_file clim_norm_tele3.npz --var 0 --from_lead 15 "
  f"--out clim_norm_tele3_p14.npz", f"{R}/clim_norm_tele3_p14.npz", gpu="cpu", after=("D_tele",))
q("D_aud", f"{PY} -I scripts/audit_modalities.py --cache_dir {R} --gefs_dir {G} --out {RES}/A_djk.npz > {LOG}/D_aud.log 2>&1",
  f"{RES}/A_djk.npz", gpu="cpu", after=("D_prep",))
q("D_e5", f"{PY} scripts/build_era5_cnn_prior.py --cache_dir {R} --clim_file clim_norm_tele3.npz --width 64 --dropout 0.3 --days 1 "
  f"--seeds 0,1,2,3,4,5,6,7,8,9 --out {E5}", f"{R}/{E5}", mem=4, after=("D_tele",))
q("D_mos", f"{PY} -I scripts/build_gefs_expert.py --cache_dir {R} --fit_ratio 0.7 --gefs_dir {G} --era5_table {E5} --out gefs_mos_full.npz",
  f"{R}/gefs_mos_full.npz", gpu="cpu", after=("D_p14", "D_e5"))
q("D_gonly", f"{PY} -I scripts/build_gefs_expert.py --cache_dir {R} --fit_ratio 0.7 --gefs_dir {G} --era5_table {E5} --features gefs "
  f"--out gefs_only_mos_full.npz && {PY} -I scripts/rebase_table.py --cache_dir {R} --kind anom --table gefs_only_mos_full.npz "
  f"--src_era5 {E5} --ref_era5 {E5} --out gonly_rb.npz", f"{R}/gonly_rb.npz", gpu="cpu", after=("D_p14", "D_e5"))
dj = {"simple": ("--seeds 0,1,2", "simple_terrain.npz"), "rep": ("--seeds 3,4,5", "simple_terrain_rep.npz"),
      "sat0": ("--sat_files sat_sm.npy,sat_pr.npy --sat_lag 0 --seeds 0,1,2", "simple_terrain_sat.npz"),
      "sat1": ("--sat_files sat_sm.npy,sat_pr.npy --sat_lag 1 --seeds 0,1,2", "simple_terrain_sat1.npz"),
      "satsm1": ("--sat_files sat_sm.npy --sat_lag 1 --seeds 0,1,2", "simple_terrain_satsm1.npz"),
      "satpr1": ("--sat_files sat_pr.npy --sat_lag 1 --seeds 0,1,2", "simple_terrain_satpr1.npz")}
for k, (arg, out) in dj.items():
    q(f"D_{k}", f"{PY} -I scripts/build_gefs_cell_expert.py --cache_dir {R} {DEC} {arg} --out {out}", f"{R}/{out}", mem=4, after=("D_mos",))
tabs = ",".join(o for _, o in dj.values()) + ",none,gefs_mos_full.npz,gonly_rb.npz"
q("D_dense", f"{PY} -I scripts/score_dense_val.py --cache_dir {R} --era5_table {E5} --tables {tabs} --ref simple_terrain.npz "
  f"--out {RES}/DENSE_djk.json > {LOG}/D_dense.log 2>&1", f"{RES}/DENSE_djk.json", gpu="cpu",
  after=tuple(f"D_{k}" for k in dj) + ("D_gonly",))
q("D_ens6", f"{PY} -I scripts/avg_gefs_tables.py --cache_dir {R} --tables simple_terrain.npz,simple_terrain_rep.npz --out simple_terrain_ens6.npz "
  f"&& {PY} -I scripts/score_dense_val.py --cache_dir {R} --era5_table {E5} --tables simple_terrain_ens6.npz,simple_terrain.npz,"
  f"simple_terrain_rep.npz --ref simple_terrain_ens6.npz --out {RES}/DENSE_ens6_djk.json > {LOG}/D_ens6.log 2>&1",
  f"{RES}/DENSE_ens6_djk.json", gpu="cpu", after=("D_simple", "D_rep"))
q("D_subs", f"{PY} -I scripts/build_sat_subseasonal.py --cache_dir {R} --olr /root/autodl-tmp/sat/olr_trop.npz --out {RES}/SUBS_djk.json "
  f"> {LOG}/D_subs.log 2>&1", f"{RES}/SUBS_djk.json", gpu="cpu", after=("D_p14",))
q("D_dec", f"{PY} -I scripts/interp_decompose.py --cache_dir {R} --era5_table {E5} --table simple_terrain.npz --sat sat_sm.npy,sat_pr.npy "
  f"--out {RES}/D_djk.npz > {LOG}/D_dec.log 2>&1", f"{RES}/D_djk.npz", gpu="cpu", after=("D_simple",))


# EB2: single-seed decoders 6..17 and the null-pair scorer; djk first in file order so it runs as soon as its MOS exists
def eb2(g, after):
    Rg = f"{REG}/{g}"
    names = []
    for s in SEEDS:
        nm = f"B2_{g}_s{s:02d}"
        q(nm, f"mkdir -p {Rg}/r15 && {PY} -I scripts/build_gefs_cell_expert.py --cache_dir {Rg} {DEC} --seeds {s} --out r15/seed{s:02d}.npz",
          f"{Rg}/r15/seed{s:02d}.npz", mem=4, after=after)
        names.append(nm)
    q(f"B2_{g}_score", f"{PY} -I r15/null_pairs.py --cache_dir {Rg} --era5_table {E5} --out {RES}/EB2_{g}.json > {LOG}/B2_{g}_score.log 2>&1",
      f"{RES}/EB2_{g}.json", gpu="cpu", after=tuple(names))


eb2("djk", ("D_mos", "R15_smoke"))
for g in REGIONS:
    eb2(g, ("R15_smoke",))

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "v68a_r15.txt")
open(out, "w", newline="\n").write("\n".join(lines) + "\n")
print(out, len(lines) - 1, "jobs")
