"""Table I (LaTeX) from the benchmark folders of the three datasets.

    python scripts/table1.py results/ring results/phantom results/carotid --out table1.tex

Requires booktabs, multirow, graphicx and xcolor.
"""

import argparse
import csv
import os

from sparse_us.results import METHODS

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("folders", nargs="+", help="benchmark folders, one per dataset")
ap.add_argument("--names", nargs="+", default=["Simulated", "Experimental", "In vivo"])
ap.add_argument("--out", default="table1.tex")
a = ap.parse_args()
if len(a.names) != len(a.folders):
    ap.error("give one name per folder")

tables = []
for folder in a.folders:
    with open(os.path.join(folder, "benchmark.csv")) as f:
        tables.append({(round(100 * float(r["sampling_ratio"])), r["method"]): r for r in csv.DictReader(f)})
percents = sorted({p for t in tables for p, _ in t if p < 100})

# (column, number of decimals, whether larger is better)
COLUMNS = (("SSIM", 3, True), ("PSNR_IQ_dB", 2, True), ("phase_error_rad", 3, False),
           ("total_s_per_volume", 2, False), ("speedup", 2, True))


def cells(table, percent, method):
    """The five cells of one method; the best completion method is bold."""
    row = table.get((percent, method))
    if row is None:
        return ["--"] * len(COLUMNS)
    completed = [table[percent, name] for _, name in METHODS[1:] if (percent, name) in table]
    out = []
    for column, digits, larger in COLUMNS:
        text = f"{float(row[column]):.{digits}f}"
        values = [f"{float(r[column]):.{digits}f}" for r in completed]
        if method != METHODS[0][1] and float(text) == (max if larger else min)(map(float, values)):
            text = rf"\textbf{{{text}}}"
        if column == "speedup":
            colour = "green!50!black" if float(row[column]) > 1 else "red"
            text = rf"\textcolor{{{colour}}}{{{text}$\times$}}"
        out.append(text)
    return out


n = len(tables)
lines = [r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{cl" + "ccccc" * n + "}", r"\toprule",
         " & " + "".join(rf"& \multicolumn{{5}}{{c}}{{\textbf{{{name}}}}} " for name in a.names) + r"\\",
         "".join(rf"\cmidrule(lr){{{3 + 5 * i}-{7 + 5 * i}}}" for i in range(n)),
         r"$\rho$ & \textbf{Method}"
         + r" & SSIM & PSNR$_\mathrm{IQ}$ (dB) & $\varphi$ (rad) & $T$ (s) & Speedup" * n + r" \\", r"\midrule",
         r"100\% & Full DAS" + "".join(
             rf" & 1.000 & -- & -- & {float(t[100, 'Full DAS']['total_s_per_volume']):.2f} & 1.00$\times$"
             for t in tables) + r" \\"]
for percent in percents:
    lines.append(r"\midrule")
    for i, (_, method) in enumerate(METHODS):
        first = rf"\multirow{{{len(METHODS)}}}{{*}}{{{percent}\%}}" if i == 0 else ""
        lines.append(" & ".join([first, method] + [c for t in tables for c in cells(t, percent, method)]) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}}"]

with open(a.out, "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"saved {a.out}")
