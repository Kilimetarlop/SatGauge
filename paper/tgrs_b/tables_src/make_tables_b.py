"""Paper B tables (three rules for results; framed grids only where cells merge), generated from the result files.
Run: python make_tables_b.py  -> paper/tgrs_b/tables/*.tex"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(HERE, "..", "tables")
R15 = os.path.join(ROOT, "exp_record", "r15")
SAT = os.path.join(ROOT, "exp_record", "sat")
G = ["djk", "hanjiang", "huaihe", "huaiup", "xijiang", "loess", "minjiang", "songhua"]
GN = {"djk": "Danjiangkou basin", "hanjiang": "Hanjiang", "huaihe": "Huaihe", "huaiup": "Upper Huaihe", "xijiang": "Xijiang",
      "loess": "Loess Plateau", "minjiang": "Minjiang", "songhua": "Songhua"}
LEV = [("G0", "Full"), ("G1s2", "1/4"), ("G1s4", "1/16"), ("G1s8", "1/64"), ("G2", "None")]


def write(name, body):
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, name + ".tex"), "w", encoding="utf-8").write(body)
    print("wrote", name)


def num(x, fmt="+.1f"):
    """A value with a typographic minus (text font); a value that rounds to zero prints without a sign."""
    s = format(x, fmt)
    if float(s) == 0:
        s = format(abs(x), fmt.lstrip("+"))
    return r"\textminus{}" + s[1:] if s.startswith("-") else s


def t_data():
    rows = [("Gauge grid", "CN05.1", "stations", r"0.25\textdegree", "day ending 12 UTC", "1961--2015", "target and recent data"),
            ("Reanalysis", "ERA5", "assimilation", r"1.5\textdegree", "00 UTC", "1961--2015", "host forecast"),
            ("Forecast model", "GEFS reforecast", "ensemble mean", r"1\textdegree", "00 UTC runs", "1985--2015", "host forecast"),
            ("Terrain", "GLO-90", "radar interferometry", r"3$''$", "static", "--", "host forecast"),
            ("Soil moisture", "ESA CCI SM v09.2", "microwave", r"0.25\textdegree", "UTC day", "1983--2015", "satellite input"),
            ("Satellite rain", "PERSIANN-CDR", "infrared", r"0.25\textdegree", "UTC day", "1983--2015", "satellite input"),
            ("Convection", "interpolated OLR", "infrared radiometer", r"2.5\textdegree", "UTC day", "1974--2015", "subseasonal input")]
    b = [r"\begin{table*}[!t]", r"\centering", r"\caption{Modalities and Grids}", r"\label{tab:data}", r"\footnotesize",
         r"\setlength{\tabcolsep}{5pt}", r"\begin{tabular}{lllllll}", r"\toprule",
         r"Modality & Product & Sensing & Grid & Time base & Years & Role \\", r"\midrule"]
    b += [" & ".join(r) + r" \\" for r in rows]
    b += [r"\midrule", r"Grid & North edge & West edge & Cells & Elevation (m) & Climate & Gauges \\", r"\midrule"]
    grids = [("Danjiangkou basin", r"34.25\textdegree N", r"106.00\textdegree E", "144", "985", "subtropical monsoon", "Baihe"),
             ("Hanjiang", r"34.25\textdegree N", r"106.00\textdegree E", "288", "969", "subtropical monsoon", "--"),
             ("Huaihe", r"34.75\textdegree N", r"113.00\textdegree E", "288", "70", "temperate--subtropical", "--"),
             ("Upper Huaihe", r"33.75\textdegree N", r"111.75\textdegree E", "288", "147", "temperate--subtropical", "three Huai gauges"),
             ("Xijiang", r"25.25\textdegree N", r"106.00\textdegree E", "279", "397", "south subtropical", "--"),
             ("Loess Plateau", r"37.75\textdegree N", r"106.00\textdegree E", "288", "1258", "semi-arid", "--"),
             ("Minjiang", r"31.25\textdegree N", r"102.50\textdegree E", "288", "873", "plateau edge", "--"),
             ("Songhua", r"47.75\textdegree N", r"124.00\textdegree E", "288", "233", "cold temperate", "--")]
    b += [" & ".join(r) + r" \\" for r in grids]
    b += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    write("tab_data", "\n".join(b))


def t_networks():
    info = {}
    for g in G:
        for s in (2, 4, 8):
            f = os.path.join(R15, "obsinfo", g, "r15", f"X_obs_s{s}.dat.json")
            info[(g, s)] = json.load(open(f))
    b = [r"\begin{table}[!t]", r"\centering", r"\caption{Gauge Networks}", r"\label{tab:networks}", r"\footnotesize",
         r"\setlength{\tabcolsep}{6pt}", r"\begin{tabular}{lrrr}", r"\toprule",
         r"Network & Inputs & Area per input & Mean distance to \\",
         r" & per grid & ($10^3$ km$^2$) & nearest input (km) \\", r"\midrule"]
    cell = [info[(g, 2)]["km2_per_gauge"] * info[(g, 2)]["gauges"] / info[(g, 2)]["cells"] for g in G]
    ncell = [info[(g, 2)]["cells"] for g in G]
    b.append(f"Full & {min(ncell)}--{max(ncell)} & {min(cell) / 1e3:.2f}--{max(cell) / 1e3:.2f} & 0" + r" \\")
    for s, lab in ((2, "1/4"), (4, "1/16"), (8, "1/64")):
        n = [info[(g, s)]["gauges"] for g in G]
        a = [info[(g, s)]["km2_per_gauge"] for g in G]
        d = [info[(g, s)]["mean_distance_to_nearest_gauge_km"] for g in G]
        b.append(f"{lab} & {min(n)}--{max(n)} & {min(a) / 1e3:.1f}--{max(a) / 1e3:.1f} & {min(d):.0f}--{max(d):.0f}" + r" \\")
    b.append(r"None & 0 & -- & -- \\")
    b += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    write("tab_networks", "\n".join(b))


def t_density():
    S = json.load(open(os.path.join(R15, "gauge_density_summary.json")))
    b = [r"\begin{table}[!t]", r"\centering", r"\caption{Gauge Density and Satellite Change}",
         r"\label{tab:density}", r"\footnotesize", r"\setlength{\tabcolsep}{1.6pt}",
         r"\begin{tabular}{l*{9}{r}}", r"\toprule",
         r"\multirow{3}{*}{Grid} & \multicolumn{9}{c}{Days 1--15} \\", r"\cmidrule(l){2-10}",
         r" & \multicolumn{4}{c}{Error increase (\%)} & "
         r"\multicolumn{5}{c}{Satellite change ($\times10^{-3}$)} \\",
         r"\cmidrule(lr){2-5}\cmidrule(l){6-10}",
         r" & 1/4 & 1/16 & 1/64 & None & Full & 1/4 & 1/16 & 1/64 & None \\", r"\midrule"]
    for g in G:
        m0 = S[g]["G0"]["mse"]["d1-15"]
        inc = [100 * (S[g][lv]["mse"]["d1-15"] / m0 - 1) for lv, _ in LEV[1:]]
        sat = [1e3 * S[g][lv]["sat"]["d1-15"]["diff"] for lv, _ in LEV]
        b.append(GN[g] + " & " + " & ".join(num(v, ".1f") for v in inc) + " & " + " & ".join(num(v) for v in sat) + r" \\")
    b += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    write("tab_density", "\n".join(b))


def t_variants():
    b = [r"\begin{table}[!t]", r"\centering", r"\caption{Satellite Inputs With All Gauges}", r"\label{tab:variants}",
         r"\footnotesize", r"\setlength{\tabcolsep}{2.6pt}", r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r"\multirow{3}{*}{Grid} & \multicolumn{6}{c}{Change of the MSE ($\times10^{-3}$)} \\", r"\cmidrule(l){2-7}",
         r" & \multicolumn{2}{c}{Day 1} & \multicolumn{3}{c}{Days 1--15, lag 1} & Days 1--15 \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(l){7-7}",
         r" & Lag 0 & Lag 1 & Both & Moisture & Rain & New seeds \\", r"\midrule"]
    for g in G:
        if g == "djk":
            d = json.load(open(os.path.join(R15, "DENSE_djk.json")))["bootstrap_vs_ref"]
            s0, s1, rp = d["simple_terrain_sat.npz"], d, d["simple_terrain_rep.npz"]["d1-15"]["diff"]
            v = [s0["d1"]["diff"], d["simple_terrain_sat1.npz"]["d1"]["diff"], d["simple_terrain_sat1.npz"]["d1-15"]["diff"],
                 d["simple_terrain_satsm1.npz"]["d1-15"]["diff"], d["simple_terrain_satpr1.npz"]["d1-15"]["diff"], rp]
        else:
            s0 = json.load(open(os.path.join(SAT, f"DENSE_sat_{g}.json")))["bootstrap_vs_ref"]
            s1 = json.load(open(os.path.join(SAT, f"DENSE_sat1_{g}.json")))["bootstrap_vs_ref"]
            rp = -json.load(open(os.path.join(SAT, f"DENSE_rep_{g}.json")))["bootstrap_vs_ref"]["simple_terrain.npz"]["d1-15"]["diff"]
            v = [s0["simple_terrain_sat.npz"]["d1"]["diff"], s1["simple_terrain_sat1.npz"]["d1"]["diff"],
                 s1["simple_terrain_sat1.npz"]["d1-15"]["diff"], s1["simple_terrain_satsm1.npz"]["d1-15"]["diff"],
                 s1["simple_terrain_satpr1.npz"]["d1-15"]["diff"], rp]
        b.append(GN[g] + " & " + " & ".join(num(1e3 * x) for x in v) + r" \\")
    b += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    write("tab_variants", "\n".join(b))


def t_fpr():
    """Tests on the null pairs. Bold marks the proposed threshold rule and the lowest false-positive rate of each lead
    group, every value of a tie included (author review 2026-11-21: "图表里，我们的方法，指标内的最优值加粗引导表示")."""
    data = {g: json.load(open(os.path.join(R15, f"EB2_{g}.json")))["sizes"]["3"]["pairs"] for g in G}
    n = sum(len(v) for v in data.values())
    grp = [("d1", "1"), ("d2-3", "2--3"), ("d4-7", "4--7"), ("d8-15", "8--15"), ("d1-15", "1--15")]
    rate = {key: [100 * sum(p[gk][key] for v in data.values() for p in v) / n for gk, _ in grp]
            for key in ("boot_sig", "hboot_sig")}
    rate["theta_sig"] = [None] * 4 + [100 * sum(p["d1-15"]["theta_sig"] for v in data.values() for p in v) / n]
    best = [min(r[c] for r in rate.values() if r[c] is not None) for c in range(len(grp))]

    def cell(v, c):
        if v is None:
            return "--"
        return r"\textbf{" + f"{v:.0f}" + "}" if abs(v - best[c]) < 1e-9 else f"{v:.0f}"

    b = [r"\begin{table}[!t]", r"\centering", r"\caption{Tests on Retraining Pairs}", r"\label{tab:fpr}", r"\footnotesize",
         r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"\multirow{2}{*}{Quantity} & \multicolumn{5}{c}{Lead days} \\", r"\cmidrule(l){2-6}",
         " & " + " & ".join(lab for _, lab in grp) + r" \\", r"\midrule",
         r"\multicolumn{6}{l}{False-positive rate (\%) $\downarrow$} \\"]
    for key, lab in (("boot_sig", "Start bootstrap"), ("hboot_sig", "Two-level bootstrap"),
                     ("theta_sig", r"\textbf{Threshold rule}")):
        b.append(lab + " & " + " & ".join(cell(v, c) for c, v in enumerate(rate[key])) + r" \\")
    b += [r"\midrule", r"\multicolumn{6}{l}{Standard deviation ($\times10^{-3}$)} \\"]
    sdn = [1e3 * np.sqrt(np.mean([p[gk]["diff"] ** 2 for v in data.values() for p in v])) for gk, _ in grp]
    sdb = [1e3 * np.mean([p[gk]["boot_sd"] for v in data.values() for p in v]) for gk, _ in grp]
    b.append(r"Pair differences & " + " & ".join(f"{x:.2f}" for x in sdn) + r" \\")
    b.append(r"Start bootstrap & " + " & ".join(f"{x:.2f}" for x in sdb) + r" \\")
    b += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    write("tab_fpr", "\n".join(b))


def t_long():
    """subseasonal satellite terms against the control term, and satellite inputs to the streamflow network"""
    rows = []
    for g in G:
        f = os.path.join(R15, "SUBS_djk.json") if g == "djk" else os.path.join(SAT, f"SUBS_{g}.json")
        rows.append(json.load(open(f))["groups"])
    b = [r"\begin{table}[!t]", r"\centering", r"\caption{Longer Leads and Streamflow}", r"\label{tab:long}", r"\footnotesize",
         r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{llrrr}", r"\toprule",
         r"\multicolumn{5}{l}{Satellite terms against the control, median over grids ($\times10^{-4}$)} \\", r"\midrule",
         r"Days & Variable & Moisture & OLR & Both \\", r"\midrule"]
    for gk, glab in (("d16-30", "16--30"), ("d31-64", "31--64")):
        for v, vl in (("precip", "precipitation"), ("temp", "temperature")):
            med = [np.median([1e4 * r[gk]["var"][v]["vs_ctrl"][k]["diff"] for r in rows]) for k in ("sm", "olr", "both")]
            b.append(f"{glab} & {vl} & " + " & ".join(num(x) for x in med) + r" \\")
    b += [r"\midrule", r"\multicolumn{5}{l}{Streamflow NSE change, validation period} \\", r"\midrule",
          r"Gauge & Run & Day 1 & Days 2--3 & Days 4--7 \\", r"\midrule"]
    for st, nm in (("baihe", "Baihe"), ("wangjiaba", "Wangjiaba"), ("bantai", "Bantai"), ("lutaizi", "Lutaizi")):
        base = json.load(open(os.path.join(SAT, f"FLOW_{st}_base.json")))["results"]["gefs"]
        rep = json.load(open(os.path.join(SAT, f"FLOW_{st}_baserep.json")))["results"]["gefs"]
        sat = json.load(open(os.path.join(SAT, f"FLOW_{st}_full1.json")))["results"]["gefs"]
        for i, (run, lab) in enumerate(((sat, "satellites"), (rep, "new seeds"))):
            b.append((nm if i == 0 else "") + f" & {lab} & " + " & ".join(num(run[gk]['nse'] - base[gk]['nse'], "+.3f")
                                                                      for gk in ("d1", "d2-3", "d4-7")) + r" \\")
    b += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    write("tab_long", "\n".join(b))


if __name__ == "__main__":
    t_data()
    t_networks()
    t_density()
    t_variants()
    t_fpr()
    t_long()
