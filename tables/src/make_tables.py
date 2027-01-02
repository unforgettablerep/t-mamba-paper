"""Writes every table (tables/*.tex), every number of the text (tables/numbers.tex) and the sources of the figures that show data
(figures/src/*.tex except idea.tex and architecture.tex) from results/ and baselines.py.      python3 tables/src/make_tables.py

Standard library only.  A run that is missing appears as a grey dash; the script lists what is missing.  results/ holds the records from a GPU, results/cpu/ those
that exist only from a CPU.  The names and the format are those of results/gpu/ of the code.  A run in results/ takes the place of the same run in results/cpu/, and what
the paper says about CPUs follows from the records that are left.
"""
import collections
import itertools
import json
import math
import os
import re
import statistics

from baselines import BASELINES, NAMES
from common import CPU, FULL, METHOD, PEND, ROOT, V, WORDS, from_cpu, horizons, index, listed, load, mean, merged, missing, num, pct, ranked, read, rounded, say, signed, table, write

# ------------------------------------------------------------------------------------------------ placement and exchange
place = index([run for run in merged("placement") if not run["window_normalization"]], "place", "data")
placed = index(merged("placement"), "place", "window_normalization", "data")
synth = index([run for run in merged("synthetic", "relations") if run["data"] != "NOAA"], "model", "data")
air = index([run for run in merged("noaa", "relations", "benchmark") if run["data"] == "NOAA"], "model", "pred_len")
SEEDS, AIR_SEEDS = range(5), range(3)
start = {d: mean(place[("none", d)], seeds=SEEDS) for d in ("fixed", "drift")}
best = {d: mean(synth[("best possible", d)], seeds=SEEDS) for d in ("fixed", "drift")}


def gain(value, d):
    return None if None in (value, start[d], best[d]) else 100 * (start[d] - value) / (start[d] - best[d])


HOST = [("no lag information", "none"), ("identity embedding", "identity"), ("input, window part", "input, window only"),
        ("input, both parts", "input"), ("scan, both parts", "inside the scan"), ("output, both parts", "output"),
        ("input, \\emph{true} delays", "input, true delays")]
OURS = [("no relations", "no relations"), ("exchange only", "exchange only"), ("no selected delays", "no selected delays"), ("full model", FULL)]
LIFT = [("LIFT, inside the window", "LightMTS, window"), ("LIFT, older history$^{\\dagger}$", "LightMTS"),
        ("vector autoregression", "vector autoregression")]
values, lines = {}, []
for label, key in HOST:
    v = {d: mean(place[(key, d)], seeds=SEEDS) for d in ("fixed", "drift")}
    v["air"] = None if "true" in key else mean(place[(key, "NOAA")], seeds=AIR_SEEDS)
    values["host", key] = v
for kind, group in (("ours", OURS), ("lift", LIFT)):
    for label, key in group:
        v = {d: mean(synth[(key, d)], seeds=SEEDS) for d in ("fixed", "drift")}
        v["air"] = mean(air[(key, 48)], seeds=(0,) if "vector" in key else AIR_SEEDS)
        values[kind, key] = v


def trained_on_cpu(**where):
    """-> the sentence about the rows that do not come from a GPU; the regression has no training"""
    if all(where.values()):
        return "Trained on a CPU, except the full model on air pressure."
    return "Trained on a CPU: " + ", ".join(name for name, cpu in where.items() if cpu) + "." if any(where.values()) else ""


def placement_row(label, v, no_air=False, bold=()):
    cells = []
    for d in ("fixed", "drift"):
        g = gain(v[d], d)
        cells += [num(v[d]), pct(g)]
    cells.append("" if no_air else num(v["air"]))
    cells = [f"\\best{{{c}}}" if k in bold and c != PEND else c for k, c in enumerate(cells)]
    return f"{label} & " + " & ".join(cells) + r" \\"


def lowest(kind, key, skip=()):
    c = {k: v[key] for (which, k), v in values.items() if (kind is None or which == kind) and v[key] is not None and k not in skip}
    return min(c, key=c.get) if c else None


winner = {d: lowest(None, d) for d in ("fixed", "drift", "air")}


def marks(key):
    return [k for k, d in ((0, "fixed"), (1, "fixed"), (2, "drift"), (3, "drift"), (4, "air")) if winner[d] == key]


lines.append(r"\multicolumn{6}{@{}l}{\emph{S-Mamba, lag-aligned leaders at:}} \\")
for label, key in HOST:
    lines.append(placement_row("\\quad " + label, values["host", key], "true" in key, marks(key)))
lines.append(r"\midrule")
lines += [placement_row(label, values["lift", key], bold=marks(key)) for label, key in LIFT]
lines.append(r"\midrule" + "\n" + r"\multicolumn{6}{@{}l}{\emph{" + METHOD + r", states exchanged at the origin:}} \\")
lines += [placement_row("\\quad " + label, values["ours", key], bold=marks(key)) for label, key in OURS]
lines.append(r"\midrule" + f"\nbest possible forecast & {num(best['fixed'])} & 100 & {num(best['drift'])} & 100 & " + r"\\")
write("tables/placement.tex", table(
    "tab:placement", "Lead--lag information at different places. MSE of the followers at a horizon of 48 steps and share of the "
    "attainable gain that is recovered, in \\%; all rows are measured from the host without lag information. Synthetic "
    "series: mean of five seeds; air pressure: 48 hours, mean of three seeds. $^{\\dagger}$~Delays are estimated with "
    "observations from before the window. Best in bold. " + trained_on_cpu(host=from_cpu(place.values()), **{
        "synthetic series": from_cpu(synth[key, d] for _, key in LIFT[:2] + OURS for d in ("fixed", "drift")), "air pressure": from_cpu(air[key, 48] for _, key in LIFT[:2] + OURS[:3])}),
    "@{}lccccc@{}",
    r" & \multicolumn{2}{c}{fixed delays} & \multicolumn{2}{c}{drifting delays} & air" + "\n" + r"\\ & MSE & gain & MSE & gain & pressure \\",
    "\n".join(lines), size="small", sep=2.6))

for short, kind, key in (("pos.id", "host", "identity"), ("pos.lb", "host", "input, window only"), ("pos.in", "host", "inside the scan"),
                         ("pos.pre", "host", "input"), ("pos.post", "host", "output"), ("pos.true", "host", "input, true delays"),
                         ("syn.none", "ours", "no relations"), ("syn.shared", "ours", "exchange only"), ("syn.pair", "ours", "no selected delays"),
                         ("syn.sel", "ours", FULL), ("syn.lift", "lift", "LightMTS"), ("syn.liftw", "lift", "LightMTS, window"),
                         ("syn.var", "lift", "vector autoregression")):
    for d in ("fixed", "drift"):
        say(f"{short}.{d}", gain(values[kind, key][d], d))
inside = [gain(values["host", "input, window only"][d], d) for d in ("fixed", "drift")]
say("pos.lb.max", None if None in inside else max(inside))
right = read("liftleaders")                                              # first leader and its delay (3 steps) are right
for short, key in (("older", "LightMTS"), ("window", "LightMTS, window")):
    v = sorted(100 * right[f"{key}|{d}"] for d in ("fixed", "drift"))
    say(f"lift.right.{short}", f"{v[0]:.0f}" if round(v[0]) == round(v[1]) else f"{v[0]:.0f} to {v[1]:.0f}")
known = mean(synth[("best possible, delays of the horizon known", "drift")], seeds=SEEDS)
say("syn.optimum", best["drift"], 3)
say("syn.known", known, 3)
say("syn.over", None if None in (known, best["drift"], start["drift"]) else 100 * (1 - (start["drift"] - best["drift"]) / (start["drift"] - known)), 1)
for d in ("fixed", "drift"):
    key = lowest("host", d, ("input, true delays",))
    say(f"syn.smamba.{d}", gain(values["host", key][d], d) if key else None)
base = values["host", "none"]["air"]
change = {k: None if None in (base, values["host", k]["air"]) else 100 * (1 - values["host", k]["air"] / base) for _, k in HOST}
four = [change[k] for k in ("input, window only", "inside the scan", "input", "output")]
say("pos.noaa.min", None if None in four else min(four), 1)
say("pos.noaa.max", None if None in four else max(four), 1)
say("pos.noaa.id", change["identity"], 1)
ours_air = values["ours", FULL]["air"]
say("pos.noaa.ours", None if None in (base, ours_air) else 100 * (1 - ours_air / base))

# ------------------------------------------------------------------------------------------------ does the window find the delay?
track = read("synthetic_delays")                                         # {seed: origins, true and selected delays}
if track:
    plot = [r"\begin{groupplot}[group style={group size=2 by 1, horizontal sep=9pt, y descriptions at=edge left}, width=2.9cm, height=2.9cm, scale only axis,",
            r"  xmin=0, xmax=49, ymin=0, ymax=49, xtick={0,20,40}, ytick={0,20,40}, xticklabel style={text=soft}, yticklabel style={text=soft},",
            r"  axis x line*=bottom, axis y line*=left, axis line style={hair}, tick style={draw=none}, grid=major, grid style={hair, line width=0.3pt},",
            r"  title style={text=ink, yshift=-4pt}, clip mode=individual]"]
    for title, key in (("prior from the training part", "fixed"), ("selected in the window", "selected")):
        pairs = [(a, b) for run in track.values() for one in run["followers"]
                 for a, b in zip(one["true"], one[key] if key == "selected" else [one[key]] * len(one["true"]))]
        errors = [abs(a - b) for a, b in pairs]
        say(f"track.{key}", statistics.median(errors))
        say(f"track.within.{key}", 100 * sum(e <= 3 for e in errors) / len(errors))
        label = "ylabel={delay in the model}, y label style={text=ink, yshift=-4pt}, " if key == "fixed" else ""
        plot.append(f"\\nextgroupplot[{label}xlabel={{true delay (steps)}}, x label style={{text=ink, yshift=3pt}}, title={{{title}}}]")
        plot.append(r"\addplot[ink, line width=0.5pt] coordinates {(0,0) (48,48)};")
        plot.append(r"\addplot[orange, only marks, mark=*, mark size=0.7pt, mark options={line width=0pt}, opacity=0.35] coordinates {"
                    + " ".join(f"({x},{y})" for x, y in pairs[::5]) + "};")
    plot.append(r"\end{groupplot}")
    with open(os.path.join(ROOT, "figures", "src", "tracking.tex"), "w") as f:
        f.write("% written by tables/src/make_tables.py, do not edit\n\\documentclass[border=1pt]{standalone}\n\\input{preamble}\n\\usepgfplotslibrary{groupplots}\n"
                "\\begin{document}\n\\scriptsize\n\\begin{tikzpicture}\n" + "\n".join(plot) + "\n\\end{tikzpicture}\n\\end{document}\n")

# ------------------------------------------------------------------------------------------------ air pressure
ROWS = [("OLinear", "OLinear"), ("\\quad raw windows", "OLinear-raw"), ("LIFT$^{\\dagger}$", "LightMTS"),
        ("vector autoregression", "vector autoregression"), (METHOD, FULL), ("\\quad no selected delays", "no selected delays"),
        ("\\quad exchange only", "exchange only"), ("\\quad no relations", "no relations")]
cell = {(k, h, m): mean(air[(k, h)], m, (0,) if "vector" in k else AIR_SEEDS) for _, k in ROWS for h in (24, 48, 96) for m in ("mse", "mae")}
TRAINED = [(label, k) for label, k in ROWS if k not in (FULL, "vector autoregression")]
slow_rows = [from_cpu(air[k, h] for h in (24, 48, 96)) for _, k in TRAINED]
body = []
for label, k in ROWS:
    cells = [ranked(cell[k, h, m], [cell[o, h, m] for _, o in ROWS], second=False) for h in (24, 48, 96) for m in ("mse", "mae")]
    body.append(f"{label} & " + " & ".join(cells) + r" \\" + (r"\midrule" if k == "vector autoregression" else ""))
write("tables/noaa.tex", table(
    "tab:noaa", "Sea-level pressure at ten airports, look-back 96 hours, mean of three seeds. Below the line: \\model{} and the same "
    "model without some of its relations between the variables." + ("" if not any(slow_rows) else " All rows but that of \\model{} were trained on a CPU." if all(slow_rows) else
                                                                   " Trained on a CPU: " + ", ".join(label.replace("\\quad ", "") for (label, k), cpu in zip(TRAINED, slow_rows) if cpu) + "."),
    "@{}lcccccc@{}", r" & \multicolumn{2}{c}{24 hours} & \multicolumn{2}{c}{48 hours} & \multicolumn{2}{c}{96 hours} \\" + "\n"
    r" & MSE & MAE & MSE & MAE & MSE & MAE \\", "\n".join(body), size="small", sep=2.6))
var = []
for h in (24, 48, 96):
    p, n, o, s, w, v = (cell[k, h, "mse"] for k in (FULL, "no relations", "OLinear", "exchange only", "OLinear-raw", "vector autoregression"))
    say(f"noaa.olraw.{h}", None if None in (p, w) else 100 * (1 - p / w))
    var.append(None if None in (p, v) else 100 * (p / v - 1))
    say(f"noaa.gain.{h}", None if None in (p, n) else 100 * (1 - p / n))
    say(f"noaa.ol.{h}", None if None in (p, o) else 100 * (1 - p / o))
    say(f"noaa.shared.{h}", None if None in (s, n) else 100 * (1 - s / n))
side = lambda v: "equal" if round(v) == 0 else f"{abs(v):.0f}\\% " + ("higher" if v > 0 else "lower")
one_side = None not in var and all(round(v) < 0 for v in var)
say("noaa.var", None if None in var else ("{:.0f}\\%, {:.0f}\\% and {:.0f}\\% lower".format(*(-v for v in var)) if one_side else "{}, {} and {}".format(*map(side, var))))
for key, variant in (("noaa.params", FULL), ("noaa.varparams", "vector autoregression")):
    say(key, f"{round(air[variant, 48][0]['params'], -3):,}".replace(",", "\\,") if air[variant, 48] else None)

study = read("air_pressure")                                             # shares, errors by station and hour, one example
nice = {"NorthPlatte": "North Platte", "DesMoines": "Des Moines"}
FAR = 24
if study:
    names, share = study["names"], study["share"]                        # share [horizon][follower][source]

    def top(station, h):
        k = names.index(station)
        row = [(v, j) for j, v in enumerate(share[h - 1][k]) if j != k]
        return nice.get(names[max(row)[1]], names[max(row)[1]])

    boston = names.index("Boston")
    say("lead.far", str(FAR))
    say("lead.boston.1", 100 * share[0][boston][boston])
    say("lead.boston.far", 100 * share[FAR - 1][boston][boston])
    say("lead.boston.top", top("Boston", FAR))
    say("lead.cleveland.near", top("Cleveland", 12))
    say("lead.cleveland.far", top("Cleveland", FAR))

    STOPS = [(0.0, (240, 246, 254)), (0.12, (204, 227, 253)), (0.35, (37, 125, 224)), (0.9, (14, 61, 126))]

    def colour(v):
        for (a, p), (b, q) in zip(STOPS, STOPS[1:]):
            if v <= b:
                u = (v - a) / (b - a)
                return ",".join(f"{round(x + u * (y - x))}" for x, y in zip(p, q))
        return ",".join(map(str, STOPS[-1][1]))

    W, H, GAP = 0.0625, 0.27, 0.5                                        # cm per hour, cm per station, cm between panels
    draw = []
    for p, station in enumerate(("Boston", "Cleveland")):
        x0, n = p * (48 * W + GAP), names.index(station)
        for h in range(48):
            for j in range(len(names)):
                draw.append(f"\\definecolor{{c}}{{RGB}}{{{colour(share[h][n][j])}}}\\fill[c] ({x0 + h * W:.3f},{-j * H:.3f}) "
                            f"rectangle ++({W + 0.012 * (h < 47):.3f},{-H + 0.02:.3f});")
        draw.append(f"\\node[anchor=south, text=ink, inner sep=3pt] at ({x0 + 24 * W:.3f},0) {{forecast for {station}}};")
        for h in (1, 12, 24, 36, 48):
            draw.append(f"\\node[anchor=north, text=soft, inner sep=2pt] at ({x0 + (h - 0.5) * W:.3f},{-10 * H:.3f}) {{{h}}};")
        draw.append(f"\\node[anchor=north, text=soft, inner sep=0pt] at ({x0 + 24 * W:.3f},{-10 * H - 0.42:.3f}) {{hours ahead}};")
    for j, name in enumerate(names):
        draw.append(f"\\node[anchor=east, text=ink, inner sep=3pt, text height=1.45ex, text depth=0.25ex] at (0,{-(j + 0.5) * H:.3f}) {{{nice.get(name, name)}}};")
    right_end = 2 * 48 * W + GAP
    for k in range(90):                                                  # colour scale
        draw.append(f"\\definecolor{{c}}{{RGB}}{{{colour(k / 100)}}}\\fill[c] ({right_end - 4.0 + k * 0.03:.3f},{-10 * H - 1.02:.3f}) rectangle ++(0.036,-0.16);")
    for k in (0, 30, 60, 90):
        draw.append(f"\\node[anchor=north, text=soft, inner sep=2pt] at ({right_end - 4.0 + k * 0.03:.3f},{-10 * H - 1.18:.3f}) {{{k}\\,\\%}};")
    draw.append(f"\\node[anchor=east, text=soft, inner sep=3pt] at ({right_end - 4.05:.3f},{-10 * H - 1.1:.3f}) {{share of the forecast}};")
    with open(os.path.join(ROOT, "figures", "src", "leadshare.tex"), "w") as f:
        f.write("% written by tables/src/make_tables.py, do not edit\n\\documentclass[border=1pt]{standalone}\n\\input{preamble}\n"
                "\\begin{document}\n\\scriptsize\n\\begin{tikzpicture}\n" + "\n".join(draw) + "\n\\end{tikzpicture}\n\\end{document}\n")

    # where and when the relations help: gain by station, error by hours ahead, one example
    example, FULLY, NONE = study["example"], study["mse"]["full"], study["mse"]["none"]                # [station][hour]
    each = [100 * (1 - sum(a) / sum(b)) for a, b in zip(FULLY, NONE)]
    hourly = {k: [statistics.mean(station[h] for station in v) for h in range(48)] for k, v in study["mse"].items()}
    by_hour = [100 * (1 - a / b) for a, b in zip(hourly["full"], hourly["none"])]
    say("air.west", each[0])
    say("air.east", each[-1])
    say("air.peak", max(by_hour))
    say("air.peak.hour", str(by_hour.index(max(by_hour)) + 1))
    for k in ("full", "none"):
        say("air.example." + k, example["mse"][k], 2)
    say("air.wins.boston", 100 * study["wins"][boston])                  # share of the test windows in which the relations help, first seed
    say("air.falls", 100 * study["falls"])                               # MSE at Boston, windows with the 5 % largest falls there

    def curve(points, style):
        return f"\\addplot[{style}] coordinates {{" + " ".join(f"({x},{y:.4g})" if abs(y) < 100 else f"({x},{y:.1f})" for x, y in points) + "};"

    AXIS = ("scale only axis, height=3.5cm, axis x line*=bottom, axis y line*=left, axis line style={hair}, tick style={draw=none}, "
            "xticklabel style={text=soft}, yticklabel style={text=soft}, title style={text=ink, yshift=-3pt}, x label style={text=soft, yshift=3pt}, "
            "legend style={draw=none, fill=white, text=ink, inner sep=1pt, row sep=-2pt}, legend cell align=left, no markers")
    WITH, WITHOUT = "orange, line width=1pt", "blue, line width=1pt, dash pattern=on 3pt off 1.6pt"
    bars = [f"\\fill[orange] (axis cs:0,{j - 0.33:.2f}) rectangle (axis cs:{max(v, 0):.2f},{j + 0.33:.2f});\n"
            f"\\node[anchor=west, text=ink, inner sep=2pt] at (axis cs:{max(v, 0):.2f},{j}) {{{v:.0f}}};" for j, v in enumerate(each)]
    seen, limit = example["observed"], 10 * math.ceil(max(each) / 10 + 0.3)
    panels = [
        f"\\begin{{axis}}[{AXIS}, width=3.7cm, xmin=0, xmax={limit}, ymin=-0.6, ymax=9.6, y dir=reverse, xtick={{0,10,...,{limit - 10}}}, xmajorgrids, grid style={{hair, line width=0.3pt}}, "
        "ytick={0,...,9}, yticklabels={" + ",".join(nice.get(n, n) for n in names) + "}, yticklabel style={text=ink}, "
        "title={reduction of the MSE by station}, xlabel={\\%}]", *bars, "\\end{axis}",
        f"\\begin{{axis}}[{AXIS}, at={{(5.25cm,0)}}, width=3.8cm, xmin=1, xmax=48, ymin=0, xtick={{1,12,24,36,48}}, ymajorgrids, grid style={{hair, line width=0.3pt}}, "
        "title={MSE, mean of the stations}, xlabel={hours ahead}, legend pos=south east]",
        curve(enumerate(hourly["none"], 1), WITHOUT), curve(enumerate(hourly["full"], 1), WITH), "\\legend{no relations, full model}", "\\end{axis}",
        f"\\begin{{axis}}[{AXIS}, at={{(10.3cm,0)}}, width=5.1cm, xmin=-36, xmax=48, xtick={{-24,-12,0,12,24,36,48}}, ymajorgrids, grid style={{hair, line width=0.3pt}}, "
        "title={example: Boston, 15 November 2018 (hPa)}, xlabel={hours after the forecast origin}, legend pos=south west, legend image post style={xscale=0.7}, "
        "y tick label style={/pgf/number format/1000 sep={}}]",
        curve(((h, seen["Buffalo"][h + 95]) for h in range(-36, 1)), "soft, line width=0.6pt"), curve(((h, seen["Boston"][h + 95]) for h in range(-36, 49)), "ink, line width=1pt"),
        curve(((h, v) for h, v in enumerate(example["forecast"]["none"], 1)), WITHOUT), curve(((h, v) for h, v in enumerate(example["forecast"]["full"], 1)), WITH),
        "\\draw[ink, line width=0.5pt] ({axis cs:0,0}|-{rel axis cs:0,0}) -- ({axis cs:0,0}|-{rel axis cs:0,1});",
        "\\legend{Buffalo, Boston, no relations, full model}", "\\end{axis}"]
    with open(os.path.join(ROOT, "figures", "src", "pressure.tex"), "w") as f:
        f.write("% written by tables/src/make_tables.py, do not edit\n\\documentclass[border=1pt]{standalone}\n\\input{preamble}\n"
                "\\begin{document}\n\\scriptsize\n\\begin{tikzpicture}\n" + "\n".join(panels) + "\n\\end{tikzpicture}\n\\end{document}\n")

# what the state of a leader must contain: regressions in closed form
state = {(r["variant"], r["pred_len"]): r for r in read("leaderstates") or []}
STATES = [("own window only", "own window only"), ("all 96 values", "all 96 values of the others"), ("the seven means of the model", "7 means"),
          ("\\quad with 16 responses shared by all pairs", "7 means, 16 responses"),
          ("\\quad relative to the mean of the window", "7 means relative to the window mean"),
          ("last value only", "last value only"), ("the six older means only", "6 older means only")]
if state:
    body = [f"{label} & {state[k, 48]['per_leader']} & " + " & ".join(ranked(state[k, h]["mse"], [state[o, h]["mse"] for _, o in STATES], second=False)
                                                                    for h in (24, 48, 96)) + r" \\" for label, k in STATES]
    write("tables/leaderstates.tex", table(
        "tab:leaderstates", "MSE on air pressure of regressions in closed form: the own window of a station and different numbers from every other station.",
        "@{}lcccc@{}", r"from every other station & numbers & 24 hours & 48 hours & 96 hours \\", "\n".join(body)))
    every, seven, centred, shared = ({h: state[k, h]["mse"] for h in (24, 48, 96)} for k in (
        "all 96 values of the others", "7 means", "7 means relative to the window mean", "7 means, 16 responses"))
    for h in (24, 48, 96):
        v = 100 * (seven[h] / every[h] - 1)
        say(f"ls.seven.{h}", f"{abs(v):.1f}\\% " + ("lower" if v < 0 else "higher"))
    v = [100 * (centred[h] / seven[h] - 1) for h in (24, 48, 96)]
    say("ls.level", f"{min(v):.0f} to {max(v):.0f}")
    say("ls.shared", max(1, math.ceil(10 * max(abs(100 * (shared[h] / seven[h] - 1)) for h in (24, 48, 96)))) / 10, 1)                 # rounded up

# the host with and without the normalization of every window
SETS_NORM = (("fixed", SEEDS), ("drift", SEEDS), ("NOAA", AIR_SEEDS))
both_ways = {(k, w, d): mean(placed[(k, w, d)], seeds=seeds) for _, k in HOST for w in (True, False) for d, seeds in SETS_NORM}
body = [label + " & " + " & ".join("" if d == "NOAA" and "true" in k else num(both_ways[k, w, d]) for d, _ in SETS_NORM for w in (True, False)) + r" \\" for label, k in HOST]
write("tables/normalization.tex", table(
    "tab:normalization", "The host of \\cref{tab:placement} with its usual normalization of every window (norm.) and without it (raw). MSE, mean of five "
    "seeds (synthetic series) and of three seeds (air pressure, 48 hours).",
    "@{}lcccccc@{}", r"lag-aligned leaders at & \multicolumn{2}{c}{fixed delays} & \multicolumn{2}{c}{drifting delays} & \multicolumn{2}{c}{air pressure} \\" + "\n"
    r" & norm. & raw & norm. & raw & norm. & raw \\", "\n".join(body)))
changes = {d: [100 * (both_ways[k, False, d] / both_ways[k, True, d] - 1) for _, k in HOST if None not in (both_ways[k, False, d], both_ways[k, True, d])] for d, _ in SETS_NORM}
say("norm.lower", None if not all(changes.values()) else str(sum(v < 0 for c in changes.values() for v in c)))
say("norm.count", None if not all(changes.values()) else str(sum(map(len, changes.values()))))
for d, _ in SETS_NORM:
    say(f"norm.{d.lower()}", statistics.mean(-v for v in changes[d]) if changes[d] else None)
normalized = {k: both_ways[k, True, "NOAA"] for _, k in HOST if "true" not in k}
say("norm.noaa.max", None if None in normalized.values() else 100 * (1 - min(v for k, v in normalized.items() if k not in ("none", "identity")) / normalized["none"]))

# ------------------------------------------------------------------------------------------------ public benchmarks
runs = index([r for r in load("benchmark") if r["model"] == FULL and r["data"] in NAMES], "data", "pred_len")


def average(data, metric):
    v = [mean(runs[(data, h)], metric) for h in horizons(data)]
    if None in v:
        missing.append(f"{data} {[h for h, x in zip(horizons(data), v) if x is None]}")
        return None
    return statistics.mean(v)


own = {(d, m): average(d, m) for d in NAMES for m in ("mse", "mae")}
quoted = {(b[0], d, m): b[5][d][k] for b in BASELINES for d in b[5] for k, m in enumerate(("mse", "mae"))}
kinds = [(kind, len(list(group))) for kind, group in itertools.groupby(b[4] for b in BASELINES)]                     # neighbours of one kind share a heading
HEADINGS = {"linear": "linear", "Mamba": "based on Mamba", "other": "other"}
head = " & & & " + " & ".join(f"\\multicolumn{{{2 * n}}}{{c}}{{\\emph{{{HEADINGS[kind]}}}}}" for kind, n in kinds) + r" \\" + "\n"
at = 4
for _, n in kinds:
    head += f"\\cmidrule(lr){{{at}-{at + 2 * n - 1}}}"
    at += 2 * n
head += "\n & " + " & ".join([f"\\multicolumn{{2}}{{c}}{{{METHOD}}}"] + [f"\\multicolumn{{2}}{{c}}{{{b[0]}}}" for b in BASELINES]) + r" \\" + "\n"
head += " & " + " & ".join([r"\multicolumn{2}{c}{(ours)}"] + [f"\\multicolumn{{2}}{{c}}{{\\citeyearpar{{{b[1]}}}}}" for b in BASELINES]) + r" \\" + "\n"
head += "".join(f"\\cmidrule(lr){{{2 * k + 2}-{2 * k + 3}}}" for k in range(len(BASELINES) + 1)) + "\n"
head += " & " + " & ".join(["MSE & MAE"] * (len(BASELINES) + 1)) + r" \\"
body = []
for d in NAMES:
    cells = []
    for name in [None, *(b[0] for b in BASELINES)]:
        for m in ("mse", "mae"):
            value = own[d, m] if name is None else quoted.get((name, d, m))
            pool = [own[d, m], *(quoted.get((b[0], d, m)) for b in BASELINES)]
            cells.append("--" if value is None and name else ranked(value, pool))
    body.append(f"{d} & " + " & ".join(cells) + r" \\")
done = [d for d in NAMES if own[d, "mse"] is not None]


def compare(name, m):
    """-> number of sets where ours is lower (at three decimals), sets compared, geometric mean of the ratios"""
    both = [d for d in done if (name, d, m) in quoted]
    if not both:
        return 0, 0, None
    lower = sum(rounded(own[d, m]) < quoted[name, d, m] for d in both)
    return lower, len(both), math.exp(statistics.mean(math.log(own[d, m] / quoted[name, d, m]) for d in both))


ratios = [num(compare(b[0], m)[2] and 1 / compare(b[0], m)[2]) for b in BASELINES for m in ("mse", "mae")]
body[-1] += r"\midrule"
body.append("ratio & 1 & 1 & " + " & ".join(ratios) + r" \\")
write("tables/main.tex", table(
    "tab:main", "Test errors with a look-back of 96 steps, averaged over the four horizons (best \\textbf{bold}, second \\underline{underlined}). "
    "\\model{}: one configuration, " + ("three seeds" if all(len(group) > 2 for group in runs.values()) else "up to three seeds") + "; the others are quoted from the "
    "papers (TimeMixer++ from \\citet{yue2025olinear}, CMamba on Exchange and Solar from \\citet{an2026dema}), a dash: not reported. Last row: error divided by that of \\model{}, geometric mean over the sets that both report.",
    "@{}l" + "cc" * (len(BASELINES) + 1) + "@{}", head, "\n".join(body), wide=True, size="footnotesize", sep=2.2))


def signed_rank(values):
    """Wilcoxon's signed-rank test that the values scatter around zero -> two-sided p, exact, every sign pattern counted (ties share their rank)"""
    sizes = sorted(abs(v) for v in values)
    rank = [(sizes.index(abs(v)) + 1 + len(sizes) - sizes[::-1].index(abs(v))) / 2 for v in values]
    counts = collections.Counter({0: 1})
    for r in rank:
        new = collections.Counter()
        for total, n in counts.items():
            new[total] += n
            new[total + r] += n
        counts = new
    seen, middle = sum(r for r, v in zip(rank, values) if v > 0), sum(rank) / 2
    return sum(n for total, n in counts.items() if abs(total - middle) >= abs(seen - middle) - 1e-9) / 2 ** len(values)


def percent(a, b=1):
    v = 100 * (a / b - 1)
    return f"$-$%.1f\\%%" % -v if v < 0 else f"$+$%.1f\\%%" % v


say("main.count", WORDS[len(NAMES)])
SHORT = (("ol", "OLinear"), ("vl", "vLinear"), ("dm", "DeMa"), ("cm", "CMamba"), ("tp", "TimePro"), ("sm", "S-Mamba"), ("tf", "TimeFilter"))
for short, name in SHORT:
    a, b = compare(name, "mse"), compare(name, "mae")
    say(f"main.{short}.count", WORDS[a[1]])
    say(f"main.{short}.mse.better", WORDS[a[0]])
    say(f"main.{short}.mae.better", WORDS[b[0]])
    for m, v in (("mse", a[2]), ("mae", b[2])):
        say(f"main.{short}.{m}.ratio", v, 3)
        say(f"main.{short}.{m}.change", v and percent(v))
        say(f"main.{short}.{m}.words", v and f"{abs(100 * (v - 1)):.1f}\\% " + ("higher" if v > 1 else "lower"))
        say(f"main.{short}.{m}.size", v and abs(100 * (v - 1)), 1)
for short, name in SHORT[:4] + SHORT[5:6]:
    for m in ("mse", "mae"):
        say(f"main.{short}.{m}.p", signed_rank([math.log(own[d, m] / quoted[name, d, m]) for d in done if quoted.get((name, d, m))]), 2)
say("main.wins", V["main.ol.mse.change"] if PEND in V["main.ol.mse.change"] else f"MSE {V['main.ol.mse.change']}, MAE {V['main.ol.mae.change']} on average")
order = sorted(done, key=lambda d: own[d, "mse"] / quoted["OLinear", d, "mse"])       # from the largest gain to the largest loss
for short, d in (("best", order[:1]), ("worst", order[-1:])):
    say("main." + short, f"{percent(own[d[0], 'mse'], quoted['OLinear', d[0], 'mse'])} on {d[0]}" if len(done) == len(NAMES) else None)
versus_dema = sorted((d for d in done if ("DeMa", d, "mse") in quoted), key=lambda d: own[d, "mse"] / quoted["DeMa", d, "mse"])
for short, d in (("best", versus_dema[0]), ("worst", versus_dema[-1])):
    say("main.dm." + short, f"{percent(own[d, 'mse'], quoted['DeMa', d, 'mse'])} on {d}")
size = {d: runs[(d, horizons(d)[0])][0]["params"] for d in NAMES if 0 in runs[(d, horizons(d)[0])]}
say("size.ett", f"{max(size[d] for d in size if d.startswith('ETT')) / 1000:.0f}\\,000" if any(d.startswith("ETT") for d in size) else None)
say("size.max", f"{max(size.values()) / 1e6:.1f} million" if size else None)

agreement = read("agreement")                                            # the same runs on CPUs (agreement.py)
if agreement:
    say("agree.runs", agreement["runs"])
    for m in ("mse", "mae"):
        say(f"agree.{m}.mean", agreement[m]["mean"], 2)
        say(f"agree.{m}.size", agreement[m]["mean_size"], 2)
        say(f"agree.{m}.most", agreement[m]["largest"], 1)

# ------------------------------------------------------------------------------------------------ what the rule finds
first = {(d, h): group[0] for (d, h), group in runs.items() if 0 in group}             # the first seed
body = []
for d in (*NAMES, "NOAA"):
    r = air[FULL, 24].get(0) if d == "NOAA" else first.get((d, horizons(d)[0]))
    name = "air pressure" if d == "NOAA" else d
    if r is None:
        body.append(f"{name} & " + " & ".join([PEND] * 7) + r" \\")
        missing.append(f"identification {d}")
        continue
    f = r["found"]
    weight = statistics.mean(x["belief"] for x in (air[FULL, 24] if d == "NOAA" else runs[d, horizons(d)[0]]).values())
    body.append(f"{name} & {r['n_vars']} & {100 * f['calendar']:.0f} & {f['returns']} & {f['own']} & {f['led']} & {f['delayed']} & {100 * weight:.0f}" + r" \\")
write("tables/found.tex", table(
    "tab:found", "What the rule of \\cref{sec:rule} finds in the training part, shortest horizon, first stream. Calendar: share of the variance that the persistent calendar "
    "explains, in \\%. Number of variables whose level returns, and that are driven by their own states, by leaders, and by leaders with a selected delay. Belief: mean of $b_n$ in \\cref{eq:belief}, in \\%.",
    "@{}lccccccc@{}", r" & variables & calendar & level & own & leaders & delays & belief \\", "\n".join(body), size="small", sep=3.2))


def ratio(a, b):
    """geometric mean of the ratios in %, two dictionaries with the same keys"""
    return 100 * (math.exp(statistics.mean(math.log(a[k] / b[k]) for k in b)) - 1)


# how much the errors vary between the seeds: standard deviation in % of the mean, root mean square over the tasks
several = [group for group in runs.values() if len(group) > 2]
for m in ("mse", "mae"):
    v = [[r[m] for r in group.values()] for group in several]
    say(f"seed.{m}", 100 * math.sqrt(statistics.mean((statistics.stdev(x) / statistics.mean(x)) ** 2 for x in v)) if v else None, 1)
say("seed.sets", WORDS[sum(all(len(runs[(d, h)]) > 2 for h in horizons(d)) for d in NAMES)])
whole = len(first) == sum(len(horizons(d)) for d in NAMES)
if not whole:
    missing.append("benchmark, some runs")
# the streams alone and the closed form against the model, errors averaged over the seeds
for m in ("mse", "mae"):
    taken = {k: mean(group, m) for k, group in runs.items() if group}
    alone = {part: {k: statistics.mean(r[part][m] for r in group.values()) for k, group in runs.items() if group} for part in ("carried", "reset", "start")}
    for part, v in alone.items():
        say(f"stream.{part}.{m}", percent(1 + ratio(v, taken) / 100) if whole else None)
        say(f"stream.{part}.{m}.plain", abs(ratio(v, taken)) if whole else None, 1)
        for d in NAMES:                                                  # averages over the horizons
            four = [(v.get((d, h)), taken.get((d, h))) for h in horizons(d)]
            say(f"stream.{part}.{m}.{d}", None if any(None in x for x in four) else 100 * (sum(x[0] for x in four) / sum(x[1] for x in four) - 1), 1)
    each = [d for d in NAMES if all((d, h) in taken for h in horizons(d))]
    total_of = lambda v, d: sum(v[d, h] for h in horizons(d))
    both = sum(total_of(taken, d) < min(total_of(alone[k], d) for k in ("carried", "reset")) for d in each) if whole else None
    say(f"stream.both.{m}", WORDS[both] if whole else None)
    say(f"stream.both.{m}.sets", (f"all {WORDS[both]} sets" if both == len(NAMES) else f"{WORDS[both]} of the {WORDS[len(NAMES)]} sets") if whole else None)
belief = {d: statistics.mean(statistics.mean(r["belief"] for r in runs[d, h].values()) for h in horizons(d)) if all(runs[d, h] for h in horizons(d)) else None for d in NAMES}
for d in NAMES:
    say(f"belief.{d}", None if belief[d] is None else 100 * belief[d])
ranking = [] if None in belief.values() else sorted(NAMES, key=lambda d: -belief[d])
for key, some in (("top", ranking[:3]), ("bottom", ranking[:-4:-1])):       # the three sets that rely most (least) on the carried state
    say(f"belief.{key}", listed([f"{d} ({100 * belief[d]:.0f}\\%)" for d in some]) if some else None)

# ------------------------------------------------------------------------------------------------ ablation
own_runs = [r for r in load("benchmark") if r["model"] == FULL and r["data"] in NAMES]
abl = index([*load("ablation"), *own_runs, *(dict(r, model=f"{part} only", **r[part]) for r in own_runs for part in ("carried", "reset"))], "model", "data", "pred_len")
SETS = (("ETTm1", 96), ("Weather", 96), ("Solar", 96), ("PEMS08", 12))
CHANGED = ("carried only", "reset only", "both carried", "no clock", "no exchange", "no leaders", "no relations", "no selection", "static scan", "no rotation", "no mirror")
got = {(k, d, m): mean(abl[(k, d, h)], m, (0,)) for k in (FULL, *CHANGED) for d, h in SETS for m in ("mse", "mae")}
missing += [f"ablation {k} {d}" for k in CHANGED for d, _ in SETS if got[k, d, "mse"] is None]


def worse(k, d, m="mse"):
    a, b = got[k, d, m], got[FULL, d, m]
    return None if None in (a, b) else 100 * (a / b - 1)


def overall(k, m):
    """geometric mean over the sets of the change in %"""
    v = [worse(k, d, m) for d, _ in SETS]
    return None if None in v else 100 * (math.exp(statistics.mean(math.log(1 + x / 100) for x in v)) - 1)


def span(k, m="mse", digits=0):
    v = [worse(k, d, m) for d, _ in SETS]
    return None if None in v else f"{min(v):.{digits}f}\\% to {max(v):.{digits}f}\\%".replace("-", "$-$")


for short, k in (("carried", "carried only"), ("reset", "reset only"), ("both", "both carried"), ("mirror", "no mirror"), ("clock", "no clock"), ("exchange", "no exchange"), ("leaders", "no leaders"), ("relations", "no relations"), ("select", "no selection"),
                 ("static", "static scan"), ("norot", "no rotation")):
    for m in ("mse", "mae"):
        say(f"abl.{short}.{m}", overall(k, m), 1)                        # geometric mean, smallest and largest change, every set
        say(f"abl.{short}.{m}.span", span(k, m))
        change_ = overall(k, m)
        say(f"abl.{short}.{m}.words", None if change_ is None else f"{abs(change_):.1f}\\% " + ("higher" if change_ > 0 else "lower"))
        for d, _ in SETS:
            say(f"abl.{short}.{m}.{d}", worse(k, d, m), 1)
for m in ("mse", "mae"):
    inner = [worse(k, d, m) for k in ("static scan", "no rotation") for d, _ in SETS]
    say(f"abl.inner.{m}", None if None in inner else max(map(abs, inner)), 1)

PARTS = (("carried", "carried only"), ("reset", "reset only"), ("relations", "no relations"), ("selection", "no selection"))
LONGEST = [(d, horizons(d)[-1]) for d, _ in SETS]


def change(k, d, h, m):
    a, b = mean(abl[(k, d, h)], m, (0,)), mean(abl[(FULL, d, h)], m, (0,))
    return None if None in (a, b) else 100 * (a / b - 1)


def together(k, tasks, m):
    v = [change(k, d, h, m) for d, h in tasks]
    return None if not v or None in v else 100 * (math.exp(statistics.mean(math.log(1 + x / 100) for x in v)) - 1)


PARTED = [d for d in NAMES if all(change(k, d, horizons(d)[0], "mse") is not None for _, k in PARTS)]       # the sets on which every part was left out: only they enter the means
missing += [f"ablation {k} {d}:{horizons(d)[0]}" for d in NAMES for _, k in PARTS if change(k, d, horizons(d)[0], "mse") is None]


body = []
for tasks, title in (([(d, horizons(d)[0]) for d in PARTED], "short"), (LONGEST, "long")):
    for d, h in [(d, horizons(d)[0]) for d in NAMES] if title == "short" else tasks:
        body.append(f"{d} & {h} & " + " & ".join(signed(change(k, d, h, m)) for _, k in PARTS for m in ("mse", "mae")) + r" \\")
    body.append("mean & & " + " & ".join(signed(together(k, tasks, m)) for _, k in PARTS for m in ("mse", "mae")) + r" \\" + (r"\midrule" if title == "short" else ""))
    if title == "long" and together(PARTS[0][1], tasks, "mse") is None:  # not run yet
        body = body[:-len(tasks) - 1]
        body[-1] = body[-1].replace(r"\midrule", "")
    for short, k in PARTS:
        for m in ("mse", "mae"):
            say(f"parts.{short}.{title}.{m}", together(k, tasks, m), 1)
            for d, h in tasks:
                say(f"parts.{short}.{title}.{m}.{d}", change(k, d, h, m), 1)
short = {d: change("no selection", d, horizons(d)[0], "mae") for d in PARTED}
say("parts.sets", WORDS[len(PARTED)])
say("parts.selection.up", WORDS[sum(v > 0.5 for v in short.values())])
rest = [d for d, v in short.items() if v is not None and v <= 0.5]                                 # where the MAE does not rise by more than 0.5 %
say("parts.selection.rest", ", ".join(rest[:-1]) + " and " + rest[-1])
write("tables/parts.tex", table(
    "tab:parts", "Change of the test errors in \\% when only one stream is used or one of the other main parts is removed: shortest horizon on all sets, and longest horizon on four of them. Geometric mean in the last row of each block"
    + ("" if len(PARTED) == len(NAMES) else ", without " + " and ".join(d for d in NAMES if d not in PARTED) + ", where the last two variants were not run") + ". One seed.",
    "@{}lr cc cc cc cc@{}", "".join(f" & \\multicolumn{{2}}{{c}}{{{t}}}" for t in ("carried only", "reset only", "no relations", "no selection")).replace(" & ", " & & ", 1) + r" \\" + "\n"
    r"data & $H$ & MSE & MAE & MSE & MAE & MSE & MAE & MSE & MAE \\", "\n".join(body), wide=True, size="small", sep=4.5))

# two carried streams instead of two kinds of streams, mirrored windows: all sets on which this was tried
def versus(k, tasks, value):
    """geometric mean of the ratios in %: variant k against the full model"""
    v = [(value(k, *t), value(FULL, *t)) for t in tasks]
    return None if not v or any(None in x for x in v) else 100 * (math.exp(statistics.mean(math.log(a / b) for a, b in v)) - 1)


CHEAP = [(d, 96) for d in ("ETTm2", "ETTh1", "ETTh2", "Exchange")]


def saves(records, m, count):
    """by how many % the error of the mean of two streams is lower than that of the first stream, geometric mean over the runs"""
    return None if len(records) < count else 100 * (1 - math.exp(statistics.mean(math.log(r[m] / r["carried"][m]) for r in records)))


for m in ("mse", "mae"):
    error = lambda k, d, h, m=m: mean(abl[(k, d, h)], m, (0,))
    say(f"both.all.{m}", versus("both carried", [*SETS, *CHEAP], error), 1)
    say(f"both.gain.{m}", saves([r for d, h in [*SETS, *CHEAP] for r in abl[("both carried", d, h)].values()], m, len(SETS) + len(CHEAP)), 1)
    say(f"kinds.gain.{m}", saves([runs[d, h][0] for d, h in [*SETS, *CHEAP] if 0 in runs[d, h]], m, len(SETS) + len(CHEAP)), 1)
    for d, _ in CHEAP:
        four = [(d, h) for h in horizons(d)]
        say(f"mirror.{d}.{m}", versus("no mirror", four, error), 1)
        say(f"mirror.{d}.val.{m}", versus("no mirror", four, lambda k, d, h, m=m: mean({q: r["val"] for q, r in abl[(k, d, h)].items()}, m, (0,))), 1)
# half of the windows mirrored on every set instead of a fixed number: change of the validation errors at the shortest horizon
MIRRORED = [(d, horizons(d)[0]) for d in ("ECL", "Traffic", "Solar", "PEMS04", "PEMS08", "Weather", "ETTm1", "ETTm2")]
for m in ("mse", "mae"):
    half = {d: versus("half mirrored", [(d, h)], lambda k, d, h, m=m: mean({q: r["val"] for q, r in abl[(k, d, h)].items()}, m, (0,))) for d, h in MIRRORED}
    for d in half:
        say(f"half.{d}.val.{m}", half[d], 1)
    say(f"half.rest.val.{m}", None if None in half.values() else max(abs(half[d]) for d in ("Weather", "ETTm1", "ETTm2")), 1)
TRAINING = dict(ETTh1=(8640, 7), ETTh2=(8640, 7), Exchange=(5311, 8), ECL=(18412, 321), Traffic=(12280, 862), Solar=(36792, 137), PEMS04=(10195, 307), PEMS08=(10713, 170))
apart = {d: steps * n / (96 + horizons(d)[0]) for d, (steps, n) in TRAINING.items()}      # windows that do not overlap, all variables together
say("windows.small", max(apart[d] for d in ("ETTh1", "ETTh2", "Exchange")))
say("windows.large", f"{min(apart[d] for d in ('ECL', 'Traffic', 'Solar', 'PEMS04', 'PEMS08')) // 1000:.0f}\\,000")
rolling = index(merged("rolling"), "model", "data", "pred_len", "fold")
for d in ("Exchange", "ETTh1", "ETTh2", "ETTm1", "ETTm2"):
    folds = sorted({key[1:] for key in rolling if key[1] == d and key[0] == FULL and ("no mirror", *key[1:]) in rolling})
    say(f"roll.{d}.count", WORDS[len(folds)] if folds else None)
    for m in ("mse", "mae"):
        later = lambda k, *t, m=m: mean(rolling[(k, *t)], m, (0,))
        say(f"roll.{d}.{m}", versus("no mirror", folds, later), 1)
        say(f"roll.{d}.{m}.better", WORDS[sum(later("no mirror", *t) > later(FULL, *t) for t in folds)] if folds else None)

season = read("season")                                                  # amplitude of the daily cycle relative to the training part, see the appendix
for d in ("Weather", "Solar"):
    for k in ("validation", "test"):
        say(f"season.{k}.{d}", season and 100 * season[d][k])
say("season.variables", season and WORDS[season["Weather"]["variables"]])
ups = [change("no selection", d, h, "mae") for d, h in LONGEST]
say("parts.selection.long.span", None if None in ups else f"{min(ups):.1f} to {max(ups):.1f}")
sensors = read("pems08_sensors")                                         # test errors of every sensor of PEMS08 at 12 steps
if sensors:
    one = max(range(170), key=lambda i: sensors[FULL]["mse"][i])
    others = lambda k, m: sum(sensors[k][m]) - sensors[k][m][one]
    say("one.share", 100 * sensors[FULL]["mse"][one] / sum(sensors[FULL]["mse"]))
    for m in ("mse", "mae"):
        say(f"one.others.{m}", 100 * (1 - others(FULL, m) / others("no relations", m)), 1)   # what the relations gain on the others

# ------------------------------------------------------------------------------------------------ OLinear in our loop
control = index(load("control"), "variant", "data")
official = index(load("baselines"), "model", "data", "pred_len")         # the official settings and schedule, on the GPU
for d in ("ETTm1", "Weather"):
    for m, short in (("mse", ""), ("mae", "mae.")):                      # against the mean over the seeds
        a, b = mean(runs[(d, 96)], m), mean(control[("OLinear", d)], m)
        more = None if None in (a, b) else 100 * (b / a - 1)
        say(f"ctl.more.{short}{d}", None if more is None else "equal" if abs(more) < 0.5 else f"{abs(more):.0f}\\% " + ("higher" if more > 0 else "lower"))
    say(f"ctl.ol.{d}", "/".join(num(mean(control[('OLinear', d)], m)) for m in ("mse", "mae")))
    say(f"ctl.official.{d}", "/".join(num(mean(official["OLinear", d, 96], m)) for m in ("mse", "mae")))

# ------------------------------------------------------------------------------------------------ memory of a delay
memory = read("memory")
delays = memory["delays"]
body = [f"{label}, {k} numbers & " + " & ".join(f"{v:.2f}" for v in memory[kind][str(k)]) + r" \\"
        for kind, label in (("decay", "decay only"), ("rotation", "decay and rotation")) for k in (8, 16, 32)]
write("tables/memory.tex", table(
    "tab:memory", "Share of the impulse response of a delay that a state of a given size can represent (1: exact).", "@{}l" + "c" * len(delays) + "@{}",
    "delay in steps & " + " & ".join(map(str, delays)) + r" \\", "\n".join(body), size="small"))
for kind in ("decay", "rotation"):
    for d in (16, 48):
        say(f"mem.{'rot' if kind == 'rotation' else 'decay'}.{d}", 100 * memory[kind]["16"][delays.index(d)])

# ------------------------------------------------------------------------------------------------ all horizons
for d in ("PEMS04", "PEMS08"):                                           # TimeFilter averages over 12, 24 and 48 steps only
    three = [mean(runs[(d, h)], m) for m in ("mse", "mae") for h in (12, 24, 48)]
    say(f"three.{d}", None if None in three else f"{num(sum(three[:3]) / 3)} and {num(sum(three[3:]) / 3)}")
body = []
for d in NAMES:
    for h in horizons(d):
        group, row = runs[(d, h)], []
        for m in ("mse", "mae"):
            v = [r[m] for r in group.values()]
            row.append(PEND if not v else num(statistics.mean(v)) + (f" $\\pm$ {statistics.stdev(v):.4f}" if len(v) > 1 else ""))
        for part in ("carried", "reset", "start"):
            row += [num(statistics.mean(r[part][m] for r in group.values()) if group else None) for m in ("mse", "mae")]
        row += [f"{100 * statistics.mean(r['belief'] for r in group.values()):.0f}" if group else PEND, f"{len(group)}", f"{group[0]['params'] / 1000:.0f}k"] if 0 in group else [PEND] * 3
        body.append((d if h == horizons(d)[0] else "") + f" & {h} & " + " & ".join(row) + r" \\")
    if d != NAMES[-1]:
        body[-1] += r"\addlinespace[2pt]"
write("tables/full.tex", table(
    "tab:full", "All horizons, look-back of 96 steps, one configuration. Mean over the seeds, with the standard deviation where there are several. Carried, reset: each stream of \\model{} alone. "
    "Closed form: before the training. Belief: mean weight of the carried stream, in \\%.", "@{}lr cc cc cc cc crr@{}",
    r" & & \multicolumn{2}{c}{\model{}} & \multicolumn{2}{c}{carried} & \multicolumn{2}{c}{reset} & \multicolumn{2}{c}{closed form} & & & \\" + "\n"
    r"data & $H$ & MSE & MAE & MSE & MAE & MSE & MAE & MSE & MAE & belief & seeds & parameters \\", "\n".join(body), wide=True, size="footnotesize", sep=3.6))

# ------------------------------------------------------------------------------------------------ cost, all horizons of the ablation, robustness, sensitivity, cases
import studies                                                           # noqa: E402

# ------------------------------------------------------------------------------------------------ what was computed on CPUs
series_cpu, host_cpu = from_cpu(synth[key, d] for _, key in LIFT[:2] + OURS for d in ("fixed", "drift")), from_cpu(place.values())
air_cpu = [name for name, keys in ((r"the variants of \model{}", ("no selected delays", "exchange only", "no relations")), ("OLinear", ("OLinear", "OLinear-raw")), ("LIFT", ("LightMTS", "LightMTS, window")),
                                   ("the vector autoregression", ("vector autoregression",))) if from_cpu(air[key, h] for key in keys for h in (24, 48, 96))]
analyses = [label for name, label in (("air_pressure", "app:air"), ("synthetic_delays", "app:tracking")) if name in CPU]
say("hardware.cpu", listed([phrase for phrase, there in (
    (listed([name for name, cpu in (("the synthetic series", series_cpu), (r"the host with its variants (\cref{tab:placement})", host_cpu)) if cpu]), series_cpu or host_cpu),
    (listed(air_cpu) + r" on air pressure (\cref{tab:noaa})", air_cpu), (r"the analyses in \cref{" + ",".join(analyses) + "}", analyses),
    (r"the errors of single sensors of PEMS08 in \cref{sec:ablation}", "pems08_sensors" in CPU), (r"the rolling origins of \cref{app:parts}", from_cpu(rolling.values())),
    (r"the controls of \cref{app:control}", True)) if there]))
elsewhere = ["the synthetic series"] * (series_cpu or host_cpu) + ["the variants and competitors on air pressure"] * bool(air_cpu)
say("hardware.main", (r"The benchmarks and \cref{sec:ablation,sec:studies} were computed on one " + V["eff.gpu"] + " GPU, " + listed(elsewhere) + r" on CPUs (\cref{app:hardware})." if elsewhere else
                      "All experiments of this section were computed on one " + V["eff.gpu"] + r" GPU (\cref{app:hardware})."))

minus = lambda v: v if not re.fullmatch(r"-[0-9.]+", v) else v[1:] if float(v) == 0 else "$-$" + v[1:]            # a minus sign, not a hyphen; no negative zero
write("tables/numbers.tex", "\n".join(f"\\expandafter\\def\\csname val@{k}\\endcsname{{{minus(v)}}}" for k, v in V.items()))
for k, v in V.items():
    print(f"{k:24s} {v}")
print("\nmissing:", *(sorted(set(missing)) or ["nothing"]), sep="\n  ")

# ------------------------------------------------------------------------------------------------ do the words fit the numbers?
g = {(k, d): gain(values[kind, k][d], d) for kind, k in values for d in ("fixed", "drift")}
best_host = {d: lowest("host", d, ("input, true delays",)) for d in ("fixed", "drift")}
both = ("fixed", "drift")
true, window, inside, before, after = "input, true delays", "input, window only", "inside the scan", "input", "output"
count = {d: r["found"] for d, r in [*((d, first[d, horizons(d)[0]]) for d in NAMES if (d, horizons(d)[0]) in first), *((("NOAA", air[FULL, 24][0]),) if 0 in air[FULL, 24] else ())]}
total = {d: r["n_vars"] for d, r in [*((d, first[d, horizons(d)[0]]) for d in NAMES if (d, horizons(d)[0]) in first), *((("NOAA", air[FULL, 24][0]),) if 0 in air[FULL, 24] else ())]}
part = lambda d, k: count[d][k] / total[d]
CLAIMS = [
    ("aligning inside the window recovers little, across the origin most of what the host can reach",
     lambda: all(g[window, d] < 20 and g[before, d] > 3 * g[window, d] for d in both)),
    ("before or after the scan makes little difference", lambda: all(abs(g[before, d] - g[after, d]) < 7 for d in both)),
    ("inside the scan is less effective", lambda: all(g[inside, d] < min(g[before, d], g[after, d]) for d in both)),
    ("the model recovers clearly more than the best place in the host", lambda: all(g[FULL, d] > g[best_host[d], d] + 15 for d in both)),
    ("air pressure: even the best place in the host helps much less than the exchange", lambda: float(V["pos.noaa.max"]) < 0.4 * float(V["pos.noaa.ours"])),
    ("the host is better without window normalization in most cases", lambda: sum(v < 0 for c in changes.values() for v in c) >= 0.8 * sum(map(len, changes.values()))),
    ("with window normalization the horizon part counts as well", lambda: all(both_ways["input", True, d] < 0.9 * both_ways["input, window only", True, d] for d in both)),
    ("the exceptions are the rows whose alignment ends with the window",
     lambda: {k for _, k in HOST for d, _ in SETS_NORM if None not in (both_ways[k, True, d], both_ways[k, False, d]) and both_ways[k, False, d] > both_ways[k, True, d]} == {"input, window only"}),
    ("the model beats the host with the true delays", lambda: all(g[FULL, d] > g[true, d] for d in both)),
    ("without selected delays it recovers most of the gain when they are fixed and clearly less when they drift",
     lambda: g["no selected delays", "fixed"] > g[FULL, "fixed"] - 15 and g["no selected delays", "drift"] < g[FULL, "drift"] - 15),
    ("inside the window LIFT is no better than the host without lag information", lambda: all(g["LightMTS, window", d] < 1 for d in both)),
    ("the model is better than LIFT with older history", lambda: all(g[FULL, d] > g["LightMTS", d] for d in both)),
    ("a vector autoregression is the strongest baseline on air pressure",
     lambda: all(cell["vector autoregression", h, "mse"] < min(cell[k, h, "mse"] for k in ("OLinear", "OLinear-raw", "LightMTS")) for h in (24, 48, 96))),
    ("air pressure: more than half of the gap in the MSE to OLinear is its window normalization",
     lambda: all(cell["OLinear", h, "mse"] - cell["OLinear-raw", h, "mse"] > 0.5 * (cell["OLinear", h, "mse"] - cell[FULL, h, "mse"]) for h in (24, 48, 96))),
    ("air pressure: LIFT stays behind OLinear", lambda: all(cell["LightMTS", h, "mse"] > cell["OLinear", h, "mse"] for h in (24, 48, 96))),
    ("abstract: first value of each range is the smaller one", lambda: g[FULL, "drift"] <= g[FULL, "fixed"] and g[best_host["drift"], "drift"] <= g[best_host["fixed"], "fixed"]),
    ("air pressure: selected delays add little to the transfer functions",
     lambda: all(cell[FULL, h, "mse"] > 0.98 * cell["no selected delays", h, "mse"] for h in (24, 48, 96))),
    ("the calendar explains most of the variance of ECL, Traffic, Solar and PEMS and nothing of the exchange rates",
     lambda: all(count[d]["calendar"] > 0.5 for d in ("ECL", "Traffic", "Solar", "PEMS03", "PEMS04", "PEMS07", "PEMS08")) and count["Exchange"]["calendar"] < 0.005),
    ("the level returns at all solar plants and airports, nearly all PEMS sensors, half of Weather and Traffic, no hourly ETT series",
     lambda: part("Solar", "returns") == part("NOAA", "returns") == 1 and min(part(d, "returns") for d in ("PEMS03", "PEMS04", "PEMS07", "PEMS08")) > 0.95
     and all(0.4 < part(d, "returns") < 0.6 for d in ("Weather", "Traffic")) and count["ETTh1"]["returns"] == count["ETTh2"]["returns"] == 0),
    ("leaders for most variables of Weather, Solar, PEMS, ECL and Traffic, for none of ETTh1, ETTh2, ETTm2 and Exchange",
     lambda: all(part(d, "led") > 0.5 for d in ("Weather", "Solar", "PEMS03", "PEMS04", "PEMS07", "PEMS08", "ECL", "Traffic")) and not any(count[d]["led"] for d in ("ETTh1", "ETTh2", "ETTm2", "Exchange"))),
    ("Denver is the only station without a leader at 24 and 48 hours", lambda: study["alone"]["24"] == study["alone"]["48"] == ["Denver"]),
    ("the mean of both streams is better than either of them on most sets", lambda: WORDS.index(V["stream.both.mse"]) > len(NAMES) / 2),
    ("two kinds of streams gain more than two runs of one kind", lambda: float(V["kinds.gain.mse"]) > float(V["both.gain.mse"])),
    ("the calendar is essential for electricity and road traffic", lambda: all(float(V[f"parts.reset.short.mae.{d}"]) > 3 for d in ("ECL", "Traffic", "PEMS04"))),
    ("the relations pay where something travels", lambda: min(float(V["abl.relations.mse.Solar"]), float(V["parts.relations.short.mse.PEMS04"])) > 2),
    ("relations: on PEMS04 and Weather the MSE rises by more than 2 %, on PEMS08 it falls, on the sets that are not named it changes by less than 2 %",
     lambda: all(change("no relations", d, horizons(d)[0], "mse") > 2 for d in ("Solar", "PEMS04", "Weather")) and change("no relations", "PEMS08", 12, "mse") < 0
     and all(abs(change("no relations", d, horizons(d)[0], "mse")) < 2 for d in PARTED if d not in ("Solar", "PEMS04", "Weather", "PEMS08"))),
    ("the selection lowers the MAE on most sets", lambda: WORDS.index(V["parts.selection.up"]) > len(PARTED) / 2),
    ("the kind of the scan hardly matters", lambda: float(V["abl.inner.mae"]) < 1),
    ("the clock of the free response does not help on the four sets", lambda: float(V["abl.clock.mae"]) < 0.1),
    ("on Solar the exchange contributes most, on Weather the leaders", lambda: float(V["abl.exchange.mse.Solar"]) > float(V["abl.leaders.mse.Solar"]) and float(V["abl.leaders.mse.Weather"]) > float(V["abl.exchange.mse.Weather"])),
    ("rolling origins: mirrored windows help on Exchange, ETTh1 and ETTh2", lambda: all(float(V[f"roll.{d}.{m}"]) > 0 for d in ("Exchange", "ETTh1", "ETTh2") for m in ("mse", "mae"))),
    ("the order of the gains over OLinear is " + ", ".join(order), lambda: True),
    *studies.CLAIMS,
]
print("\nclaims of the text:")
for text, check in CLAIMS:
    try:
        verdict = "ok   " if check() else "WRONG"
    except (TypeError, KeyError, ZeroDivisionError, ValueError):
        verdict = "open "
    print(" ", verdict, text)
