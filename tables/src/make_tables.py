"""Writes every table (tables/*.tex), every number of the text (tables/numbers.tex) and the sources of Figures 3 to 5
(figures/src/tracking.tex, leadshare.tex, pressure.tex) from results/ and baselines.py.      python3 tables/src/make_tables.py

Standard library only.  A run that is missing appears as a grey dash; the script lists what is missing.
"""
import collections
import json
import math
import os
import statistics

from baselines import BASELINES, NAMES

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
METHOD, PEND = r"\model{}", r"\pend"
missing = []


def load(name):
    with open(os.path.join(ROOT, "results", name + ".jsonl")) as f:
        return [json.loads(line) for line in f]


def horizons(data):
    return (12, 24, 48, 96) if data.startswith("PEMS") else (96, 192, 336, 720)


def index(items, *keys):
    """-> {(value of every key): {seed: run}}"""
    table = collections.defaultdict(dict)
    for run in items:
        table[tuple(run[k] for k in keys)][run.get("seed", 0)] = run
    return table


def mean(runs, metric="mse", seeds=None):
    """mean over the seeds, None if there is no run (or not every seed of `seeds`)"""
    if not runs or (seeds is not None and any(s not in runs for s in seeds)):
        return None
    return statistics.mean(run[metric] for s, run in runs.items() if seeds is None or s in seeds)


def num(value, digits=3):
    return PEND if value is None else f"{value:.{digits}f}"


def pct(value, digits=0):
    return PEND if value is None else f"{value:.{digits}f}".replace("-", "$-$")


def write(path, text):
    with open(os.path.join(ROOT, path), "w") as f:
        f.write("% written by tables/src/make_tables.py, do not edit\n" + text.strip() + "\n")


def table(label, caption, columns, head, body, wide=False, size="small", sep=None, note=""):
    star = "*" if wide else ""
    gap = "" if sep is None else f"\\setlength{{\\tabcolsep}}{{{sep}pt}}\n"
    return (f"\\begin{{table{star}}}[t]\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\begin{{center}}\n\\begin{{{size}}}\n{gap}"
            f"\\begin{{tabular}}{{{columns}}}\n\\toprule\n{head}\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
            f"\\end{{{size}}}\n\\end{{center}}\n{note}\\end{{table{star}}}")


V = {}                                                                   # the numbers of the text


def say(key, value, digits=0):
    if value is None:
        missing.append("number " + key)
    V[key] = PEND if value is None else value if isinstance(value, str) else f"{value:.{digits}f}"


# ------------------------------------------------------------------------------------------------ placement and exchange
place = index([run for run in load("placement") if not run["window_normalization"]], "variant", "data")
placed = index(load("placement"), "variant", "window_normalization", "data")
synth = index(load("synthetic"), "variant", "data")
air = index(load("pressure"), "variant", "pred_len")
SEEDS, AIR_SEEDS = range(5), range(3)
start = {d: mean(place[("none", d)], seeds=SEEDS) for d in ("fixed", "drift")}
best = {d: mean(synth[("best possible", d)], seeds=SEEDS) for d in ("fixed", "drift")}


def gain(value, d):
    return None if None in (value, start[d], best[d]) else 100 * (start[d] - value) / (start[d] - best[d])


HOST = [("no lag information", "none"), ("identity embedding", "identity"), ("input, window part", "input, window only"),
        ("input, both parts", "input"), ("scan, both parts", "inside the scan"), ("output, both parts", "output"),
        ("input, \\emph{true} delays", "input, true delays")]
OURS = [("no exchange", "no exchange", "no exchange"), ("shared exchange", "shared exchange", "shared"),
        ("pairwise functions", "pairwise transfer functions", "pairwise"),
        ("learned, fixed delays", "learned delays, not selected", None),
        ("selected delays", "selected delays", "selected delays"),
        ("pairwise + selected", "pairwise + selected delays", "pairwise + selected delays")]
OLDER = [("selected, carried$^{\\dagger}$", "selected delays, carried", "selected delays, carried")]
LIFT = [("LIFT, inside the window", "LightMTS, window"), ("LIFT, older history$^{\\dagger}$", "LightMTS"),
        ("vector autoregression", "vector autoregression")]
values, lines = {}, []
for label, key in HOST:
    v = {d: mean(place[(key, d)], seeds=SEEDS) for d in ("fixed", "drift")}
    v["air"] = None if "true" in key else mean(place[(key, "noaa")], seeds=AIR_SEEDS)
    values["host", key] = v
for kind, group in (("ours", OURS), ("carried", OLDER), ("lift", [(a, b, b) for a, b in LIFT])):
    for label, key, pressure in group:
        v = {d: mean(synth[(key, d)], seeds=SEEDS) for d in ("fixed", "drift")}
        v["air"] = mean(air[(pressure, 48)], seeds=(0,) if "vector" in key else AIR_SEEDS) if pressure else None
        values[kind, key] = v


def placement_row(label, v, no_air=False, bold=()):
    cells = []
    for d in ("fixed", "drift"):
        g = gain(v[d], d)
        cells += [num(v[d]), pct(g)]
    cells.append("" if no_air else num(v["air"]))
    cells = [f"\\best{{{c}}}" if k in bold and c != PEND else c for k, c in enumerate(cells)]
    return f"{label} & " + " & ".join(cells) + r" \\"


def lowest(kind, key, skip=()):
    c = {k: v[key] for (which, k), v in values.items() if which == kind and v[key] is not None and k not in skip}
    return min(c, key=c.get) if c else None


lines.append(r"\multicolumn{6}{@{}l}{\emph{S-Mamba, lag-aligned leaders at:}} \\")
for label, key in HOST:
    lines.append(placement_row("\\quad " + label, values["host", key], "true" in key))
lines.append(r"\midrule")
lines += [placement_row(label, values["lift", key]) for label, key in LIFT]
lines.append(r"\midrule" + "\n" + r"\multicolumn{6}{@{}l}{\emph{" + METHOD + r", states exchanged at the origin:}} \\")
for label, key, pressure in OURS:
    bold = [k for k, d in ((0, "fixed"), (1, "fixed"), (2, "drift"), (3, "drift"), (4, "air")) if lowest("ours", d) == key]
    lines.append(placement_row("\\quad " + label, values["ours", key], pressure is None, bold))
lines += [placement_row("\\quad " + label, values["carried", key]) for label, key, _ in OLDER]
lines.append(r"\midrule" + f"\nbest possible forecast & {num(best['fixed'])} & 100 & {num(best['drift'])} & 100 & " + r"\\")
write("tables/placement.tex", table(
    "tab:placement", "Lead--lag information at different places. MSE of the followers at a horizon of 48 steps and share of the "
    "attainable gain that is recovered, in \\%; all rows are measured from the host without lag information. Synthetic "
    "series: mean of five seeds; air pressure: 48 hours, mean of three seeds. $^{\\dagger}$~Delays are estimated with "
    "observations from before the window; best of the other rows of \\model{} in bold.",
    "@{}lccccc@{}",
    r" & \multicolumn{2}{c}{fixed delays} & \multicolumn{2}{c}{drifting delays} & air" + "\n" + r"\\ & MSE & gain & MSE & gain & pressure \\",
    "\n".join(lines), size="small", sep=2.6))

for short, kind, key in (("pos.id", "host", "identity"), ("pos.lb", "host", "input, window only"), ("pos.in", "host", "inside the scan"),
                         ("pos.pre", "host", "input"), ("pos.post", "host", "output"), ("pos.true", "host", "input, true delays"),
                         ("syn.shared", "ours", "shared exchange"), ("syn.pair", "ours", "pairwise transfer functions"),
                         ("syn.static", "ours", "learned delays, not selected"), ("syn.sel", "ours", "selected delays"),
                         ("syn.best", "ours", "pairwise + selected delays"), ("syn.lift", "lift", "LightMTS"),
                         ("syn.liftw", "lift", "LightMTS, window"), ("syn.var", "lift", "vector autoregression"),
                         ("syn.carry", "carried", "selected delays, carried")):
    for d in ("fixed", "drift"):
        say(f"{short}.{d}", gain(values[kind, key][d], d))
inside = [gain(values["host", "input, window only"][d], d) for d in ("fixed", "drift")]
say("pos.lb.max", None if None in inside else max(inside))
with open(os.path.join(ROOT, "results", "liftleaders.json")) as f:        # first leader and its delay (3 steps) are right
    right = json.load(f)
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
pair = values["ours", "pairwise transfer functions"]["air"]
say("pos.noaa.ours", None if None in (base, pair) else 100 * (1 - pair / base))

# ------------------------------------------------------------------------------------------------ does the window find the delay?
with open(os.path.join(ROOT, "results", "delaytrack.json")) as f:
    track = json.load(f)                                                 # {variant: {seed: origins and delays}}
PANELS = [("learned, fixed", "selected delays", "fixed"), ("selected, reset", "selected delays", "selected"),
          ("selected, carried", "selected delays, carried", "selected")]
plot = [r"\begin{groupplot}[group style={group size=3 by 1, horizontal sep=7pt, y descriptions at=edge left}, width=2.27cm, height=2.27cm, scale only axis,",
        r"  xmin=0, xmax=49, ymin=0, ymax=49, xtick={0,20,40}, ytick={0,20,40}, xticklabel style={text=soft}, yticklabel style={text=soft},",
        r"  axis x line*=bottom, axis y line*=left, axis line style={hair}, tick style={draw=none}, grid=major, grid style={hair, line width=0.3pt},",
        r"  title style={text=ink, yshift=-4pt}, clip mode=individual]"]
for short, (title, variant, key) in zip(("fixed", "selected", "carried"), PANELS):
    pairs = [(a, b) for run in track[variant].values() for one in run["followers"]
             for a, b in zip(one["true"], one[key] if key == "selected" else [one[key]] * len(one["true"]))]
    errors = [abs(a - b) for a, b in pairs]
    say(f"track.{short}", statistics.median(errors))
    say(f"track.within.{short}", 100 * sum(e <= 3 for e in errors) / len(errors))
    label = "ylabel={delay in the model}, y label style={text=ink, yshift=-4pt}, " if short == "fixed" else ""
    label += "xlabel={true delay (steps)}, x label style={text=ink, yshift=3pt}, " if short == "selected" else ""
    plot.append(f"\\nextgroupplot[{label}title={{{title}}}]")
    plot.append(r"\addplot[ink, line width=0.5pt] coordinates {(0,0) (48,48)};")
    plot.append(r"\addplot[orange, only marks, mark=*, mark size=0.7pt, mark options={line width=0pt}, opacity=0.35] coordinates {"
                + " ".join(f"({x},{y})" for x, y in pairs[::5]) + "};")
plot.append(r"\end{groupplot}")
with open(os.path.join(ROOT, "figures", "src", "tracking.tex"), "w") as f:
    f.write("% written by tables/src/make_tables.py, do not edit\n\\documentclass[border=1pt]{standalone}\n\\input{preamble}\n\\usepgfplotslibrary{groupplots}\n"
            "\\begin{document}\n\\scriptsize\n\\begin{tikzpicture}\n" + "\n".join(plot) + "\n\\end{tikzpicture}\n\\end{document}\n")

# ------------------------------------------------------------------------------------------------ air pressure
ROWS = [("OLinear", "OLinear"), ("\\quad raw windows", "OLinear, no window normalization"), ("LIFT$^{\\dagger}$", "LightMTS"),
        ("vector autoregression", "vector autoregression"), ("no exchange", "no exchange"), ("shared", "shared"), ("pairwise", "pairwise"),
        ("selected delays", "selected delays"), ("pairwise + selected", "pairwise + selected delays"),
        ("Mamba-3 trunk only", "trunk, no exchange"), ("trunk + pairwise", "trunk, pairwise")]
cell = {(k, h, m): mean(air[(k, h)], m, (0,) if "vector" in k else AIR_SEEDS) for _, k in ROWS for h in (24, 48, 96) for m in ("mse", "mae")}


def ranked(value, others, digits=3, second=True):
    """bold: best of the column, underlined: second"""
    if value is None:
        return PEND
    order = sorted({round(o, digits) for o in others if o is not None})
    text = f"{value:.{digits}f}"
    return f"\\best{{{text}}}" if round(value, digits) == order[0] else (
        f"\\second{{{text}}}" if second and len(order) > 1 and round(value, digits) == order[1] else text)


body = []
for label, k in ROWS:
    cells = [ranked(cell[k, h, m], [cell[o, h, m] for _, o in ROWS], second=False) for h in (24, 48, 96) for m in ("mse", "mae")]
    body.append(f"{label} & " + " & ".join(cells) + r" \\" + (r"\midrule" if k == "vector autoregression" else ""))
write("tables/noaa.tex", table(
    "tab:noaa", "Sea-level pressure at ten airports, look-back 96 hours, mean of three seeds. Below the line: \\model{} with different "
    "forms of exchange or with a Mamba-3 trunk that mixes tokens.",
    "@{}lcccccc@{}", r" & \multicolumn{2}{c}{24 hours} & \multicolumn{2}{c}{48 hours} & \multicolumn{2}{c}{96 hours} \\" + "\n"
    r" & MSE & MAE & MSE & MAE & MSE & MAE \\", "\n".join(body), size="small", sep=2.6))
for h in (24, 48, 96):
    p, n, o, s, w, v = (cell[k, h, "mse"] for k in ("pairwise", "no exchange", "OLinear", "shared", "OLinear, no window normalization", "vector autoregression"))
    say(f"noaa.olraw.{h}", None if None in (p, w) else 100 * (1 - p / w))
    say(f"noaa.var.{h}", None if None in (p, v) else f"{abs(100 * (p / v - 1)):.0f}\\% " + ("higher" if p > v else "lower"))
    say(f"noaa.gain.{h}", None if None in (p, n) else 100 * (1 - p / n))
    say(f"noaa.ol.{h}", None if None in (p, o) else 100 * (1 - p / o))
    say(f"noaa.shared.{h}", None if None in (s, n) else 100 * (1 - s / n))
for key, variant in (("noaa.params", "pairwise"), ("noaa.varparams", "vector autoregression")):
    say(key, f"{round(air[variant, 48][0]['params'], -3):,}".replace(",", "\\,") if air[variant, 48] else None)

with open(os.path.join(ROOT, "results", "leadshare.json")) as f:
    lead = json.load(f)
names = lead["names"]                                                    # the file holds, for every [horizon][follower]
share = [[[v / sum(row) for v in row] for row in block] for block in lead["share"]]     # [leader], the standard deviation
nice = {"NorthPlatte": "North Platte", "DesMoines": "Des Moines"}
FAR = 36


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
say("lead.cleveland.far", top("Cleveland", 48))

STOPS = [(0.0, (240, 246, 254)), (0.12, (204, 227, 253)), (0.35, (37, 125, 224)), (0.9, (14, 61, 126))]


def colour(v):
    for (a, p), (b, q) in zip(STOPS, STOPS[1:]):
        if v <= b:
            u = (v - a) / (b - a)
            return ",".join(f"{round(x + u * (y - x))}" for x, y in zip(p, q))
    return ",".join(map(str, STOPS[-1][1]))


W, H, GAP = 0.0625, 0.27, 0.5                                             # cm per hour, cm per station, cm between panels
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
right = 2 * 48 * W + GAP
for k in range(90):                                                      # colour scale
    draw.append(f"\\definecolor{{c}}{{RGB}}{{{colour(k / 100)}}}\\fill[c] ({right - 4.0 + k * 0.03:.3f},{-10 * H - 1.02:.3f}) rectangle ++(0.036,-0.16);")
for k in (0, 30, 60, 90):
    draw.append(f"\\node[anchor=north, text=soft, inner sep=2pt] at ({right - 4.0 + k * 0.03:.3f},{-10 * H - 1.18:.3f}) {{{k}\\,\\%}};")
draw.append(f"\\node[anchor=east, text=soft, inner sep=3pt] at ({right - 4.05:.3f},{-10 * H - 1.1:.3f}) {{share of the forecast}};")
with open(os.path.join(ROOT, "figures", "src", "leadshare.tex"), "w") as f:
    f.write("% written by tables/src/make_tables.py, do not edit\n\\documentclass[border=1pt]{standalone}\n\\input{preamble}\n"
            "\\begin{document}\n\\scriptsize\n\\begin{tikzpicture}\n" + "\n".join(draw) + "\n\\end{tikzpicture}\n\\end{document}\n")

# what the state of a leader must contain: regressions in closed form
with open(os.path.join(ROOT, "results", "leaderstates.json")) as f:
    states = {(r["variant"], r["pred_len"]): r for r in json.load(f)}
STATES = [("own window only", "own window only"), ("all 96 values", "all 96 values of the others"),
          ("last value and four changes", "last value and 4 changes"),
          ("\\quad with four responses shared by all pairs", "last value and 4 changes, 4 responses"),
          ("\\quad last value relative to the window mean", "last value minus window mean and 4 changes"),
          ("last value only", "last value only"), ("four changes only", "4 changes only")]
body = [f"{label} & {states[k, 48]['per_leader']} & " + " & ".join(ranked(states[k, h]["mse"], [states[o, h]["mse"] for _, o in STATES], second=False)
                                                                 for h in (24, 48, 96)) + r" \\" for label, k in STATES]
write("tables/leaderstates.tex", table(
    "tab:leaderstates", "MSE on air pressure of regressions in closed form: the own window of a station and different numbers from every other station.",
    "@{}lcccc@{}", r"from every other station & numbers & 24 hours & 48 hours & 96 hours \\", "\n".join(body)))
full, five, centred, four_shapes = (  # MSE by horizon
    {h: states[k, h]["mse"] for h in (24, 48, 96)} for k in ("all 96 values of the others", "last value and 4 changes",
                                                            "last value minus window mean and 4 changes", "last value and 4 changes, 4 responses"))
for h in (24, 48, 96):
    v = 100 * (five[h] / full[h] - 1)
    say(f"ls.five.{h}", f"{abs(v):.1f}\\% " + ("lower" if v < 0 else "higher"))
v = [100 * (centred[h] / five[h] - 1) for h in (24, 48, 96)]
say("ls.level", f"{min(v):.0f} to {max(v):.0f}")
say("ls.four", max(100 * (four_shapes[h] / five[h] - 1) for h in (24, 48, 96)), 1)

# the host with and without the normalization of every window
SETS_NORM = (("fixed", SEEDS), ("drift", SEEDS), ("noaa", AIR_SEEDS))
both_ways = {(k, w, d): mean(placed[(k, w, d)], seeds=seeds) for _, k in HOST for w in (True, False) for d, seeds in SETS_NORM}
body = [label + " & " + " & ".join("" if d == "noaa" and "true" in k else num(both_ways[k, w, d]) for d, _ in SETS_NORM for w in (True, False)) + r" \\" for label, k in HOST]
write("tables/normalization.tex", table(
    "tab:normalization", "The host of \\cref{tab:placement} with its usual normalization of every window (norm.) and without it (raw). MSE, mean of five "
    "seeds (synthetic series) and of three seeds (air pressure, 48 hours).",
    "@{}lcccccc@{}", r"lag-aligned leaders at & \multicolumn{2}{c}{fixed delays} & \multicolumn{2}{c}{drifting delays} & \multicolumn{2}{c}{air pressure} \\" + "\n"
    r" & norm. & raw & norm. & raw & norm. & raw \\", "\n".join(body)))
changes = {d: [100 * (both_ways[k, False, d] / both_ways[k, True, d] - 1) for _, k in HOST if None not in (both_ways[k, False, d], both_ways[k, True, d])] for d, _ in SETS_NORM}
say("norm.lower", None if not all(changes.values()) else str(sum(v < 0 for c in changes.values() for v in c)))
say("norm.count", None if not all(changes.values()) else str(sum(map(len, changes.values()))))
for d, _ in SETS_NORM:
    say(f"norm.{d}", statistics.mean(-v for v in changes[d]) if changes[d] else None)
normalized = {k: both_ways[k, True, "noaa"] for _, k in HOST if "true" not in k}
say("norm.noaa.max", None if None in normalized.values() else 100 * (1 - min(v for k, v in normalized.items() if k not in ("none", "identity")) / normalized["none"]))

# where and when the exchange helps: gain by station, error by hours ahead, one example
with open(os.path.join(ROOT, "results", "airgain.json")) as f:
    air_gain = json.load(f)
with open(os.path.join(ROOT, "results", "airexample.json")) as f:
    example = json.load(f)
each = [100 * (1 - sum(a) / sum(b)) for a, b in zip(air_gain["mse"]["pairwise"], air_gain["mse"]["none"])]
hourly = {k: [statistics.mean(station[h] for station in v) for h in range(48)] for k, v in air_gain["mse"].items()}
by_hour = [100 * (1 - a / b) for a, b in zip(hourly["pairwise"], hourly["none"])]
say("air.west", each[0])
say("air.east", each[-1])
say("air.peak", max(by_hour))
say("air.peak.hour", str(by_hour.index(max(by_hour)) + 1))
for k in ("pairwise", "none"):
    say("air.example." + k, example["mse"][k], 1)


def curve(points, style):
    return f"\\addplot[{style}] coordinates {{" + " ".join(f"({x},{y:.4g})" if abs(y) < 100 else f"({x},{y:.1f})" for x, y in points) + "};"


AXIS = ("scale only axis, height=3.5cm, axis x line*=bottom, axis y line*=left, axis line style={hair}, tick style={draw=none}, "
        "xticklabel style={text=soft}, yticklabel style={text=soft}, title style={text=ink, yshift=-3pt}, x label style={text=soft, yshift=3pt}, "
        "legend style={draw=none, fill=none, text=ink, inner sep=1pt, row sep=-2pt}, legend cell align=left, no markers")
WITH, WITHOUT = "orange, line width=1pt", "blue, line width=1pt, dash pattern=on 3pt off 1.6pt"
bars = [f"\\fill[orange] (axis cs:0,{j - 0.33:.2f}) rectangle (axis cs:{v:.2f},{j + 0.33:.2f});\n"
        f"\\node[anchor=west, text=ink, inner sep=2pt] at (axis cs:{v:.2f},{j}) {{{v:.0f}}};" for j, v in enumerate(each)]
seen = example["observed"]
panels = [
    f"\\begin{{axis}}[{AXIS}, width=3.7cm, xmin=0, xmax=41, ymin=-0.6, ymax=9.6, y dir=reverse, xtick={{0,10,20,30,40}}, xmajorgrids, grid style={{hair, line width=0.3pt}}, "
    "ytick={0,...,9}, yticklabels={" + ",".join(nice.get(n, n) for n in air_gain["names"]) + "}, yticklabel style={text=ink}, "
    "title={reduction of the MSE by station}, xlabel={\\%}]", *bars, "\\end{axis}",
    f"\\begin{{axis}}[{AXIS}, at={{(5.25cm,0)}}, width=3.8cm, xmin=1, xmax=48, ymin=0, xtick={{1,12,24,36,48}}, ymajorgrids, grid style={{hair, line width=0.3pt}}, "
    "title={MSE, mean of the stations}, xlabel={hours ahead}, legend pos=south east]",
    curve(enumerate(hourly["none"], 1), WITHOUT), curve(enumerate(hourly["pairwise"], 1), WITH), "\\legend{no exchange, pairwise exchange}", "\\end{axis}",
    f"\\begin{{axis}}[{AXIS}, at={{(10.3cm,0)}}, width=5.1cm, xmin=-36, xmax=48, xtick={{-24,-12,0,12,24,36,48}}, ymajorgrids, grid style={{hair, line width=0.3pt}}, "
    "title={example: Boston, 15 November 2018 (hPa)}, xlabel={hours after the forecast origin}, legend pos=south west, legend image post style={xscale=0.7}, "
    "y tick label style={/pgf/number format/1000 sep={}}]",
    curve(((h, seen["Buffalo"][h + 95]) for h in range(-36, 1)), "soft, line width=0.6pt"), curve(((h, seen["Boston"][h + 95]) for h in range(-36, 49)), "ink, line width=1pt"),
    curve(((h, v) for h, v in enumerate(example["forecast"]["none"], 1)), WITHOUT), curve(((h, v) for h, v in enumerate(example["forecast"]["pairwise"], 1)), WITH),
    "\\draw[ink, line width=0.5pt] ({axis cs:0,0}|-{rel axis cs:0,0}) -- ({axis cs:0,0}|-{rel axis cs:0,1});",
    "\\legend{Buffalo, Boston, no exchange, exchange}", "\\end{axis}"]
with open(os.path.join(ROOT, "figures", "src", "pressure.tex"), "w") as f:
    f.write("% written by tables/src/make_tables.py, do not edit\n\\documentclass[border=1pt]{standalone}\n\\input{preamble}\n"
            "\\begin{document}\n\\scriptsize\n\\begin{tikzpicture}\n" + "\n".join(panels) + "\n\\end{tikzpicture}\n\\end{document}\n")

# ------------------------------------------------------------------------------------------------ public benchmarks
reset, stateful = index(load("reset"), "data", "pred_len"), index(load("stateful"), "data", "pred_len")
LABEL = {"ECL": "ECL", "PEMS04": "PEMS04", "PEMS08": "PEMS08"}


def average(runs, data, metric):
    v = [mean(runs[(data, h)], metric, (0,)) for h in horizons(data)]
    if None in v:
        missing.append(f"{data} {[h for h, x in zip(horizons(data), v) if x is None]}")
        return None
    return statistics.mean(v)


own = {(d, m): average(reset, d, m) for d in NAMES for m in ("mse", "mae")}
quoted = {(b[0], d, m): b[5][d][k] for b in BASELINES for d in b[5] for k, m in enumerate(("mse", "mae"))}
head = " & " + " & ".join([f"\\multicolumn{{2}}{{c}}{{{METHOD}}}"] + [f"\\multicolumn{{2}}{{c}}{{{b[0]}}}" for b in BASELINES]) + r" \\" + "\n"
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
    body.append(f"{LABEL.get(d, d)} & " + " & ".join(cells) + r" \\")
done = [d for d in NAMES if own[d, "mse"] is not None]


def compare(name, m):
    """-> number of sets where ours is lower (at three decimals), sets compared, geometric mean of the ratios"""
    both = [d for d in done if (name, d, m) in quoted]
    lower = sum(round(own[d, m], 3) < quoted[name, d, m] for d in both)
    return lower, len(both), math.exp(statistics.mean(math.log(own[d, m] / quoted[name, d, m]) for d in both))


ratios = [f"{1 / compare(b[0], m)[2]:.3f}" for b in BASELINES for m in ("mse", "mae")]
body[-1] += r"\midrule"
body.append("ratio & 1 & 1 & " + " & ".join(ratios) + r" \\")
write("tables/main.tex", table(
    "tab:main", "Test errors with a look-back of 96 steps, averaged over the four horizons (best \\textbf{bold}, second \\underline{underlined}). "
    "The results of the other models are quoted from their papers and from \\citet{yue2025olinear}; a dash means not reported for these horizons. Last row: "
    "error divided by that of \\model{}, geometric mean over the sets that both report.",
    "@{}l" + "cc" * (len(BASELINES) + 1) + "@{}", head, "\n".join(body), wide=True, size="footnotesize", sep=2.9))

WORDS = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
say("main.count", WORDS[len(NAMES)])
mse, mae = compare("OLinear", "mse"), compare("OLinear", "mae")
say("main.mse.better", WORDS[mse[0]])
say("main.mae.better", WORDS[mae[0]])
say("main.mse.ratio", mse[2], 3)
say("main.mae.ratio", mae[2], 3)


def percent(a, b):
    v = 100 * (a / b - 1)
    return f"$-$%.1f\\%%" % -v if v < 0 else f"$+$%.1f\\%%" % v


say("main.wins", f"MSE {percent(mse[2], 1)}, MAE {percent(mae[2], 1)} on average")
both = [own[d, "mse"] for d in ("PEMS04", "PEMS08")]
say("main.pems", None if None in both else " and ".join(percent(own[d, "mse"], quoted["OLinear", d, "mse"]) for d in ("PEMS04", "PEMS08")))
sm = compare("S-Mamba", "mse")
say("main.smamba.better", WORDS[sm[0]])
say("main.smamba.count", WORDS[sm[1]])
say("main.smamba.gain", 100 * (1 - sm[2]))
tf = [compare("TimeFilter", m) for m in ("mse", "mae")]
say("main.tf.count", WORDS[tf[0][1]])
say("main.tf.mse", 100 * (tf[0][2] - 1), 1)
say("main.tf.mae", 100 * (1 - tf[1][2]), 1)
size = {d: reset[(d, horizons(d)[0])][0]["params"] for d in NAMES if 0 in reset[(d, horizons(d)[0])]}
say("size.ett", f"{max(size[d] for d in NAMES if d.startswith('ETT')) / 1000:.0f}\\,000")
say("size.max", f"{max(size.values()) / 1e6:.1f} million")
seconds = [r["seconds"] for (d, h), runs in reset.items() for s, r in runs.items() if s == 0]
say("cost.min", min(seconds))
say("cost.max", max(seconds) / 60)

# ------------------------------------------------------------------------------------------------ never reset
body, gains, gains_mae = [], {}, {}
for d in NAMES:
    if d == "Exchange":                                                  # no calendar pattern, no carried state
        continue
    hs = [h for h in horizons(d) if 0 in reset[(d, h)] and 0 in stateful[(d, h)]]
    a = {m: [statistics.mean(t[(d, h)][0][m] for h in hs) if hs else None for t in (reset, stateful)] for m in ("mse", "mae")}
    label = LABEL.get(d, d) + ("" if len(hs) == 4 else f"$^{{\\dagger}}$" if hs else "")
    if len(hs) < 4:
        missing.append(f"stateful {d} {[h for h in horizons(d) if h not in hs]}")
    cells = []
    for m in ("mse", "mae"):
        old, new = a[m]
        cells += [num(old), num(new), PEND if old is None else f"$-${100 * (1 - new / old):.1f}" if new <= old else f"$+${100 * (new / old - 1):.1f}"]
        if old is not None:
            (gains if m == "mse" else gains_mae)[d] = 100 * (1 - new / old)
    body.append(f"{label} & " + " & ".join(cells) + r" \\")
short = any(r"\dagger" in b for b in body)
write("tables/stateful.tex", table(
    "tab:stateful", "The state is reset in every window (reset, as in \\cref{tab:main}) or follows the series and is never reset (carried). "
    "Mean over the four horizons" + ("; $^{\\dagger}$ shortest horizon only." if short else "."),
    "@{}lcccccc@{}", r" & \multicolumn{3}{c}{MSE} & \multicolumn{3}{c}{MAE} \\ \cmidrule(lr){2-4}\cmidrule(l){5-7}" + "\n"
    r" & reset & carried & \% & reset & carried & \% \\", "\n".join(body), size="small", sep=3))
falls = {d: v for d, v in gains.items() if v > 0}
say("state.gain.min", min(falls.values()) if falls else None)
say("state.gain.max", max(falls.values()) if falls else None)
say("state.gain.mean", 100 * (1 - math.exp(statistics.mean(math.log(1 - v / 100) for v in gains.values()))) if gains else None)
say("state.count", WORDS[len(gains)])
say("state.falls", f"all {WORDS[len(gains)]} sets" if len(falls) == len(gains) else f"{WORDS[len(falls)]} of {WORDS[len(gains)]} sets")
say("state.rise", "".join(f" On {d} it rises by {-gains[d]:.1f}\\%, while the MAE {'falls' if gains_mae[d] > 0 else 'rises'} by {abs(gains_mae[d]):.1f}\\%."
                           for d in gains if d not in falls))

# ------------------------------------------------------------------------------------------------ ablation
abl = index(load("ablation"), "variant", "data")
SETS = ("ETTm1", "Weather", "PEMS08")
ROWS = [("full model", "full"), ("no calendar state", "no calendar state"), ("no state exchange", "no state exchange"),
        ("no selected responses", "no response selection"), ("no correction", "no additive correction"),
        ("neither of the two", "no selected response, no correction"), None,
        ("no rotating modes", "free-form responses"), ("no window summary", "no window summary in the future tokens"),
        ("MLP for Mamba-3", "MLP instead of Mamba-3"), ("scan not selective", "Mamba-3 not selective"),
        ("scan without rotation", "Mamba-3 without rotation")]
got = {(k, d, m): mean(abl[(k, d)], m) for _, k in filter(None, ROWS) for d in SETS for m in ("mse", "mae")}
body = []
for row in ROWS:
    if row is None:
        body[-1] += r"\midrule"
        continue
    label, k = row
    cells = ["--" if k == "free-form responses" and d == "PEMS08" else num(got[k, d, m]) for d in SETS for m in ("mse", "mae")]
    body.append(f"{label} & " + " & ".join(cells) + r" \\" + (r"\midrule" if k == "full" else ""))
write("tables/ablation.tex", table(
    "tab:ablation", "Ablation: one part removed at a time (reset protocol, ETTm1 and Weather with 96 steps, PEMS08 with 12). Upper part: the "
    "state-space structure; lower part: how the input matrix is parametrized and selected.",
    "@{}lcccccc@{}", " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{d}}}" for d in SETS) + r" \\" + "\n" + r" & MSE & MAE & MSE & MAE & MSE & MAE \\",
    "\n".join(body), size="small", sep=2.6))


def worse(k, d, m="mse"):
    return 100 * (got[k, d, m] / got["full", d, m] - 1)


def span(k, sets=SETS):
    v = sorted(worse(k, d) for d in sets)
    return f"{v[0]:.0f} to {v[-1]:.0f}\\%"


say("abl.linear", span("no selected response, no correction") + " in MSE")
say("abl.calendar", span("no calendar state"))
say("abl.select", span("no response selection"))
say("abl.exchange.weather", f"{worse('no state exchange', 'Weather'):.0f}\\%")
say("abl.scan.max", f"{max(abs(worse('MLP instead of Mamba-3', d)) for d in SETS):.1f}")
say("abl.inner.max", f"{max(abs(worse(k, d)) for k in ('Mamba-3 not selective', 'Mamba-3 without rotation') for d in SETS):.1f}")
for d in ("Traffic", "ECL"):
    say(f"abl.reset.{d}.without", mean(abl[("no selective reset", d)]), 3)
    say(f"abl.reset.{d}.with", mean(abl[("full", d)]), 3)

# ------------------------------------------------------------------------------------------------ controls and history
control = index(load("control"), "variant", "data")
for key, name, d in (("w288", "window 288", "ETTm1"), ("w672", "window 672", "ETTm1"), ("w720", "window 720", "Weather")):
    say("ctl." + key, mean(control[(name, d)]), 3)
body = []
for label, name, source in (("OLinear", "OLinear", control), ("OLinear + carried state", "OLinear+carried, own basis", control),
                            (None, None, None), (METHOD + ", reset", None, reset), (METHOD + ", carried", None, stateful), (None, None, None),
                            ("\\quad reset, window 288", "window 288", control), ("\\quad reset, window 672", "window 672", control),
                            ("\\quad reset, window 720", "window 720", control)):
    if label is None:
        body[-1] += r"\midrule"
        continue
    cells = []
    for d in ("ETTm1", "Weather"):
        runs = source[(name, d)] if name else {0: source[(d, 96)][0]} if 0 in source[(d, 96)] else {}
        runs = {s: r for s, r in runs.items() if s == 0}
        tried = not (name and name.startswith("window")) or runs
        cells += [num(mean(runs, m)) if tried else "" for m in ("mse", "mae")]
        cells.append(f"{runs[0]['seconds']}" if runs else "")
    body.append(f"{label} & " + " & ".join(cells) + r" \\")
write("tables/control.tex", table(
    "tab:control", "Controls at a horizon of 96 steps: test errors and training time in seconds on one core.", "@{}lcccccc@{}",
    r" & \multicolumn{3}{c}{ETTm1} & \multicolumn{3}{c}{Weather} \\" + "\n" + r" & MSE & MAE & time & MSE & MAE & time \\", "\n".join(body), size="small", sep=3))
for d in ("ETTm1", "Weather"):
    say(f"ctl.raw.{d}", None if not control[("OLinear+carried", d)] else
        "/".join(f"{mean(control[('OLinear+carried', d)], m):.3f}" for m in ("mse", "mae")))
    say(f"ctl.reset.{d}", 100 * (1 - reset[(d, 96)][0]["mse"] / control[("OLinear", d)][0]["mse"]) if 0 in control[("OLinear", d)] else None)


def both_sets(new, old):
    """what the never-reset state does to the MSE on ETTm1 and Weather, in words"""
    x = [100 * (new(d)[0]["mse"] / old(d)[0]["mse"] - 1) if 0 in new(d) and 0 in old(d) else None for d in ("ETTm1", "Weather")]
    if None in x:
        return None
    verb = ["raises" if v > 0 else "lowers" for v in x]
    a, b = (f"{abs(v):.0f}\\%" for v in x)
    return f"{verb[0]} the MSE by {a} on ETTm1 and " + (f"by {b} on Weather" if verb[0] == verb[1] else f"{verb[1]} it by {b} on Weather")


say("ctl.ol", both_sets(lambda d: control[("OLinear+carried, own basis", d)], lambda d: control[("OLinear", d)]))
say("ctl.own", both_sets(lambda d: stateful[(d, 96)], lambda d: reset[(d, 96)]))
history = index(load("history"), "variant", "data")
v = [mean(history[(k, "ETTm1")]) for k in ("history 14", "history 28")]
say("abl.history", None if None in v else f"{100 * (min(v) / stateful[('ETTm1', 96)][0]['mse'] - 1):.0f}\\%")

# ------------------------------------------------------------------------------------------------ selected delays on the benchmarks
effect, validation = {}, {}
for r in load("lag"):
    base = (stateful if r["stateful"] else reset)[(r["data"], r["pred_len"])]
    if r["seed"] in base:
        key = r["data"], "carried" if r["stateful"] else "reset"
        effect[key], validation[key] = (100 * (r[m] / base[r["seed"]][m] - 1) for m in ("mse", "val_mae"))
small = [abs(v) for (d, _), v in effect.items() if d in ("ETTh1", "ETTm1", "Weather")]
say("lag.small", max(small) if len(small) == 6 else None, 1)
large = {d: effect.get((d, "reset")) for d in ("Solar", "PEMS08")}
say("lag.large", None if None in large.values() else "With the eight strongest leaders of every follower, the MSE "
    + " and ".join(f"{'rises' if large[d] > 0 else 'falls'} by {abs(large[d]):.1f}\\% on {d} ({h} steps)" for d, h in (("Solar", 96), ("PEMS08", 12)))
    + (", both times against the sign of the validation error" if all(large[d] * validation[d, "reset"] < 0 for d in large) else "") + ".")

# ------------------------------------------------------------------------------------------------ memory of a delay
with open(os.path.join(ROOT, "results", "memory.json")) as f:
    memory = json.load(f)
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
    three = [mean(reset[(d, h)], m, (0,)) for m in ("mse", "mae") for h in (12, 24, 48)]
    say(f"three.{d}", None if None in three else f"{sum(three[:3]) / 3:.3f} and {sum(three[3:]) / 3:.3f}")
body = []
for d in NAMES:
    for h in horizons(d):
        row = []
        for t in (reset, stateful):
            runs = t[(d, h)]
            for m in ("mse", "mae"):
                row.append(num(runs[0][m]) if 0 in runs else ("" if t is stateful else PEND))
        runs = reset[(d, h)]
        for m in ("mse", "mae"):
            row.append(f"{mean(runs, m, range(3)):.4f} $\\pm$ {statistics.stdev(runs[s][m] for s in range(3)):.4f}" if all(s in runs for s in range(3)) else "")
        row += [f"{runs[0]['params'] / 1000:.0f}k", f"{runs[0]['seconds'] / 60:.1f}"] if 0 in runs else [PEND, PEND]
        body.append((f"{LABEL.get(d, d)}" if h == horizons(d)[0] else "") + f" & {h} & " + " & ".join(row) + r" \\")
    if d != NAMES[-1]:
        body[-1] += r"\addlinespace[2pt]"
write("tables/full.tex", table(
    "tab:full", "All horizons. Reset: look-back of 96 steps. Carried: the seasonal state is never reset. Mean and standard deviation of three "
    "seeds for the reset protocol where they were run. Time: minutes on one core.", "@{}lr cc cc cc rr@{}",
    r" & & \multicolumn{2}{c}{reset} & \multicolumn{2}{c}{carried} & \multicolumn{2}{c}{reset, three seeds} & & \\" + "\n"
    r"data & $H$ & MSE & MAE & MSE & MAE & MSE & MAE & parameters & time \\", "\n".join(body), wide=True, size="footnotesize"))

write("tables/numbers.tex", "\n".join(f"\\expandafter\\def\\csname val@{k}\\endcsname{{{v}}}" for k, v in V.items()))
for k, v in V.items():
    print(f"{k:24s} {v}")
print("\nmissing:", *(sorted(set(missing)) or ["nothing"]), sep="\n  ")

# ------------------------------------------------------------------------------------------------ do the words fit the numbers?
g = {(k, d): gain(values[kind, k][d], d) for kind, k in values for d in ("fixed", "drift") if kind == "host" or k != "no exchange"}
best_host = {d: lowest("host", d, ("input, true delays",)) for d in ("fixed", "drift")}
both = ("fixed", "drift")
ours_best, true, window, inside, before, after = ("selected delays", "input, true delays", "input, window only", "inside the scan",
                                                  "input", "output")
order = sorted(done, key=lambda d: own[d, "mse"] / quoted["OLinear", d, "mse"])
CLAIMS = [
    ("the MSE is higher and the MAE lower than that of TimeFilter", lambda: tf[0][2] > 1 > tf[1][2]),
    ("aligning inside the window recovers little, across the origin most of what the host can reach",
     lambda: all(g[window, d] < 20 and g[before, d] > 3 * g[window, d] for d in both)),
    ("before or after the scan makes little difference", lambda: all(abs(g[before, d] - g[after, d]) < 7 for d in both)),
    ("inside the scan is less effective", lambda: all(g[inside, d] < min(g[before, d], g[after, d]) for d in both)),
    ("selected delays recover clearly more than the best place in the host", lambda: all(g[ours_best, d] > g[best_host[d], d] + 15 for d in both)),
    ("air pressure: even the best place in the host helps much less than the exchange", lambda: float(V["pos.noaa.max"]) < 0.4 * float(V["pos.noaa.ours"])),
    ("the host is better without window normalization in most cases", lambda: sum(v < 0 for c in changes.values() for v in c) >= 0.8 * sum(map(len, changes.values()))),
    ("with window normalization the horizon part counts as well", lambda: all(both_ways["input", True, d] < 0.9 * both_ways["input, window only", True, d] for d in both)),
    ("the exceptions are the rows whose alignment ends with the window",
     lambda: {k for _, k in HOST for d, _ in SETS_NORM if None not in (both_ways[k, True, d], both_ways[k, False, d]) and both_ways[k, False, d] > both_ways[k, True, d]} == {"input, window only"}),
    ("selected delays beat the host with the true delays", lambda: all(g[ours_best, d] > g[true, d] for d in both)),
    ("selected delays are at least as good as in combination with the pairwise functions",
     lambda: all(g[ours_best, d] > g["pairwise + selected delays", d] - 1 for d in both)),
    ("a carried evidence helps a little when delays drift, and does not matter when they are fixed",
     lambda: 0 < g["selected delays, carried", "drift"] - g[ours_best, "drift"] < 7 and abs(g["selected delays, carried", "fixed"] - g[ours_best, "fixed"]) < 1),
    ("inside the window LIFT is no better than the host without lag information", lambda: all(g["LightMTS, window", d] < 1 for d in both)),
    ("a vector autoregression is the strongest baseline on air pressure, and within 3 % of the exchange",
     lambda: all(cell["vector autoregression", h, "mse"] < min(cell[k, h, "mse"] for k in ("OLinear", "OLinear, no window normalization", "LightMTS"))
                 and abs(cell["pairwise", h, "mse"] / cell["vector autoregression", h, "mse"] - 1) < 0.03 for h in (24, 48, 96))),
    ("selected delays are better than LIFT with older history, also with a reset", lambda: all(g[ours_best, d] > g["LightMTS", d] for d in both)),
    ("air pressure: more than half of the difference to OLinear is its window normalization",
     lambda: all(1 - cell["pairwise", h, "mse"] / cell["OLinear, no window normalization", h, "mse"] < 0.5 * (1 - cell["pairwise", h, "mse"] / cell["OLinear", h, "mse"]) for h in (24, 48, 96))),
    ("air pressure: LIFT stays behind OLinear", lambda: all(cell["LightMTS", h, "mse"] > cell["OLinear", h, "mse"] for h in (24, 48, 96))),
    ("abstract: first value of each range is the smaller one", lambda: g[ours_best, "drift"] <= g[ours_best, "fixed"] and g[best_host["drift"], "drift"] <= g[best_host["fixed"], "fixed"]),
    ("selection pays only when delays drift", lambda: abs(g["learned delays, not selected", "fixed"] - g["selected delays", "fixed"]) < 4
     and g["selected delays", "drift"] - g["learned delays, not selected", "drift"] > 15),
    ("air pressure: selected delays add nothing to the pairwise functions",
     lambda: all(cell["pairwise + selected delays", h, "mse"] > 0.99 * cell["pairwise", h, "mse"] for h in (24, 48, 96))),
    ("air pressure: the trunk helps, but less than the shared exchange",
     lambda: all(cell["shared", h, "mse"] < cell["trunk, no exchange", h, "mse"] < cell["no exchange", h, "mse"] for h in (24, 48, 96))),
    ("largest gains: PEMS, Weather, Exchange", lambda: {"PEMS04", "PEMS08", "Weather", "Exchange"} == set(order[:4])),
    ("largest losses: ETTh1, ETTh2, Solar", lambda: {"ETTh1", "ETTh2", "Solar"} == set(order[-3:])),
    ("no other model is better in both measures", lambda: all(min(compare(b[0], "mse")[2], compare(b[0], "mae")[2]) < 1 for b in BASELINES)),
    ("a longer window is no substitute", lambda: all(mean(control[(k, d)]) > stateful[(d, 96)][0]["mse"] for k, d in
                                                   (("window 288", "ETTm1"), ("window 672", "ETTm1"), ("window 720", "Weather")))),
]
print("\nclaims of the text:")
for text, check in CLAIMS:
    try:
        verdict = "ok   " if check() else "WRONG"
    except (TypeError, KeyError, ZeroDivisionError):
        verdict = "open "
    print(" ", verdict, text)
