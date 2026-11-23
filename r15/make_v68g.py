# v68g (R15, paper B): gauge-density gradient. The observations available at forecast time come from a sparse gauge
# network (one cell in s x s, inverse-distance filled; s = 2 and 4) while the targets stay on the full CN05.1 field;
# the whole LSRF pipeline is refitted on these inputs, with and without satellites. Together with the full network (G0)
# and the gauge outage of v68e (G2) this gives skill and satellite value against gauge density. Validation only.
import os

ROOT = "/root/autodl-tmp/TimeDART"
PY = "/root/miniconda3/bin/python"
G = "/root/autodl-tmp/gefs_r2"
REG = f"{ROOT}/data/regions"
RES = f"{ROOT}/results/r15"
LOG = f"{ROOT}/logs/r15"
GRIDS = ["djk", "hanjiang", "huaihe", "huaiup", "xijiang", "loess", "minjiang", "songhua"]
STEPS = [4, 8, 2]
DECA = f"--fit_ratio 0.7 --gefs_dir {G} --mos gefs_mos_full.npz --static terrain --no_ctx 1 --mos_zero 1"
lines = ["# v68g R15 gauge density: sparse-gauge inputs (s = 4, 2), full pipeline refit, with and without satellites"]
names = set()


def q(name, cmd, done, mem=None, gpu=None, after=()):
    assert name not in names, name
    names.add(name)
    s = name
    if mem:
        s += f" @mem={mem}"
    if gpu:
        s += f" @gpu={gpu}"
    if after:
        s += " @after=" + ",".join(after)
    s += f" @done={done} cd code && mkdir -p {RES} {LOG} && {cmd}"
    lines.append(s)


for st in STEPS:
    for g in GRIDS:
        R = f"{REG}/{g}"
        p = f"G1s{st}_{g}_"
        obs = f"r15/X_obs_s{st}.dat"
        inp = f"--input_dyn {obs}"
        q(p + "obs", f"mkdir -p {R}/r15 && {PY} -I r15/make_sparse_obs.py --cache_dir {R} --step {st} --out {obs}", f"{R}/{obs}.json", gpu="cpu")
        q(p + "clim", f"{PY} -I scripts/build_climatology.py --cache_dir {R} --train_ratio 0.7 --persist_means 30,90,180,400 {inp} "
          f"--out r15/clim_ms_s{st}.npz", f"{R}/r15/clim_ms_s{st}.npz", gpu="cpu", after=(p + "obs",))
        q(p + "tele", f"{PY} -I scripts/build_teleconnection_prior.py --cache_dir {R} --clim_file r15/clim_ms_s{st}.npz --ctx national,era5 "
          f"--short_leads 1,2,3,5,7 {inp} --out r15/clim_tele3_s{st}.npz", f"{R}/r15/clim_tele3_s{st}.npz", gpu="cpu", after=(p + "clim",))
        q(p + "p14", f"{PY} -I scripts/zero_prior_leads.py --cache_dir {R} --clim_file r15/clim_tele3_s{st}.npz --var 0 --from_lead 15 "
          f"--out r15/clim_p14_s{st}.npz", f"{R}/r15/clim_p14_s{st}.npz", gpu="cpu", after=(p + "tele",))
        q(p + "re", f"{PY} scripts/build_era5_cnn_prior.py --cache_dir {R} --clim_file r15/clim_tele3_s{st}.npz {inp} --width 64 --dropout 0.3 "
          f"--days 1 --seeds 0,1,2,3,4,5,6,7,8,9 --out r15/era5cnn_s{st}.npz", f"{R}/r15/era5cnn_s{st}.npz", mem=4, after=(p + "tele",))
        dec = (f"{PY} -I scripts/build_gefs_cell_expert.py --cache_dir {R} {DECA} --clim_file r15/clim_p14_s{st}.npz "
               f"--era5_table r15/era5cnn_s{st}.npz {inp}")
        var = {"nosat": "--seeds 0,1,2", "rep": "--seeds 3,4,5", "sat": "--sat_files sat_sm.npy,sat_pr.npy --sat_lag 1 --seeds 0,1,2"}
        for k, arg in var.items():
            q(p + k, f"{dec} {arg} --out r15/g1s{st}_{k}.npz", f"{R}/r15/g1s{st}_{k}.npz", mem=4, after=(p + "re", p + "p14"))
        tabs = ",".join(f"r15/g1s{st}_{k}.npz" for k in var) + ",none"
        clean = (f"rm -f {R}/r15/era5cnn_s{st}.npz {R}/r15/era5cnn_s{st}.npz.models.pt {R}/r15/g1s{st}_*.npz {R}/{obs} "
                 f"{R}/r15/clim_ms_s{st}.npz {R}/r15/clim_tele3_s{st}.npz {R}/r15/clim_p14_s{st}.npz")   # disk: intermediates go once scored
        q(p + "score", f"{PY} -I scripts/score_dense_val.py --cache_dir {R} --clim_file r15/clim_p14_s{st}.npz --era5_table r15/era5cnn_s{st}.npz "
          f"{inp} --tables {tabs} --ref r15/g1s{st}_nosat.npz --out {RES}/G1s{st}_{g}.json > {LOG}/G1s{st}_{g}.log 2>&1 && {clean}",
          f"{RES}/G1s{st}_{g}.json", gpu="cpu", after=tuple(p + k for k in var))

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "v68g_g1.txt")
open(out, "w", newline="\n").write("\n".join(lines) + "\n")
print(out, len(lines) - 1, "jobs")
