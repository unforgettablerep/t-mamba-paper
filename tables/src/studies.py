"""Efficiency, ablation over all horizons, robustness, sensitivity and case studies: tables, numbers of the text and figure sources.
Imported by make_tables.py."""
import collections
import itertools
import math
import os
import statistics

from baselines import BASELINES
from common import (CPU, FULL, METHOD, OURS, PEND, ROOT, WORDS, V, from_cpu, horizons, index, listed, load, mean, merged, missing, num, on_gpu, ranked, read, say, shown, signed, table,
                    write)

MODELS = {FULL: None, "OLinear": "yue2025olinear", "S-Mamba": "wang2025smamba", "CMamba": "zeng2024cmamba", "iTransformer": "liu2024itransformer", "TimeMixer": "wang2024timemixer",
          "PatchTST": "nie2023patchtst"}
RIVALS = [k for k in MODELS if k != FULL]                                # the baselines trained here
own = index([r for r in load("benchmark") if r["model"] == FULL], "data", "pred_len")
trained = index(merged("baselines"), "model", "data", "pred_len")
ON_CPU = [k for k in RIVALS if from_cpu(runs for (name, _, _), runs in trained.items() if name == k)]                  # those of which a run still comes from a CPU


def geometric(values):
    """mean change in % of a list of ratios"""
    values = list(values)
    return None if not values or None in values else 100 * (math.exp(statistics.mean(map(math.log, values))) - 1)


def ratio(a, b):
    return None if None in (a, b) else a / b


def label(name, cite=False):
    return METHOD if name == FULL else name + (f" \\citep{{{MODELS[name]}}}" if cite else "")


def source(name, body):
    with open(os.path.join(ROOT, "figures", "src", name + ".tex"), "w") as f:
        f.write("% written by tables/src/make_tables.py, do not edit\n\\documentclass[border=1pt]{standalone}\n\\input{preamble}\n"
                "\\begin{document}\n\\scriptsize\n\\begin{tikzpicture}\n" + body.strip() + "\n\\end{tikzpicture}\n\\end{document}\n")


# ------------------------------------------------------------------------------------------------ the baselines trained here and in their papers
# Averages over the horizons 96, 192, 336 and 720 with a look-back of 96 steps (MSE, MAE), ETTm1 and ETTm2.  OLinear, S-Mamba and CMamba: baselines.py.  iTransformer and PatchTST: table 3
# of the paper of S-Mamba (arXiv 2403.11144).  TimeMixer: table 2 of the paper of MillGNN (arXiv 2509.03852), which quotes the paper of TimeMixer.
quoted = {name: sets for name, _, _, _, _, sets in BASELINES}
PUBLISHED = {**{k: (quoted[k]["ETTm1"], quoted[k]["ETTm2"]) for k in ("OLinear", "S-Mamba", "CMamba")}, "iTransformer": ((.407, .410), (.288, .332)), "TimeMixer": ((.381, .395), (.275, .323)),
             "PatchTST": ((.387, .400), (.281, .326))}
body, apart = [], []
for k, sets in PUBLISHED.items():
    cells = []
    for d, known in zip(("ETTm1", "ETTm2"), sets):
        here = [None if None in v else statistics.mean(v) for v in ([mean(trained[k, d, h], m) for h in horizons(d)] for m in ("mse", "mae"))]
        cells += [num(v) for v in here] + [num(v) for v in known]
        apart += [ratio(a, b) for a, b in zip(here, known)]
        missing += [f"baseline {k} {d}"] if None in here else []
    body.append(label(k, cite=True) + " & " + " & ".join(cells) + r" \\")
better = {d: [k for k in RIVALS if trained[k, d, 96] and mean(trained[k, d, 96], "mse") < mean(own[d, 96], "mse")] for d in ("ETTm1", "ETTm2", "Weather", "Exchange", "ECL")}      # at 96 steps: the baselines with a lower MSE
for m in ("mse", "mae"):                                                 # ECL, where OLinear and this model are level: three seeds of this model, one of OLinear
    say(f"base.ECL.own.{m}", mean(own["ECL", 96], m), 4)
    say(f"base.ECL.OLinear.{m}", mean(trained["OLinear", "ECL", 96], m), 4)
# DLinear as published is not among the baselines, but it is the model with the lowest MSE on Exchange
for word, v in (("own", mean(own["Exchange", 96], "mse")), ("PatchTST", mean(trained["PatchTST", "Exchange", 96], "mse")), ("DLinear", mean(trained["DLinear-raw", "Exchange", 96], "mse"))):
    say(f"base.Exchange.{word}", v, 3)
apart = [v for v in apart if v is not None]
for word, pick in (("least", min), ("most", max)):
    say(f"base.{word}", 100 * (pick(apart) - 1), 1)
say("base.mean", geometric(apart), 1)
# The same for 96 steps on the other sets.  S-Mamba, iTransformer and PatchTST: table 4 of the paper of S-Mamba; CMamba: table 11 of its paper, which has no Exchange; TimeMixer: table 2 of
# the paper of MillGNN
SHORTEST = {"Weather": {"S-Mamba": (.165, .210), "CMamba": (.150, .187), "iTransformer": (.174, .214), "PatchTST": (.177, .218), "TimeMixer": (.163, .209)},
            "Exchange": {"S-Mamba": (.086, .207), "iTransformer": (.086, .206), "PatchTST": (.088, .205)},
            "ECL": {"S-Mamba": (.139, .235), "CMamba": (.141, .231), "iTransformer": (.148, .240)}}
for words, sets in (("small", ("Weather", "Exchange")), ("ECL", ("ECL",))):
    apart = {(k, d, m): ratio(mean(trained[k, d, 96], m), known[i]) for d in sets for k, known in SHORTEST[d].items() for i, m in enumerate(("mse", "mae"))}
    missing += [f"baseline {k} {d}:96" for (k, d, m), v in apart.items() if v is None and m == "mse"]
    apart = [v for v in apart.values() if v is not None]
    for word, pick in (("least", min), ("most", max)):
        say(f"base.{words}.{word}", 100 * (pick(apart) - 1), 1)
    say(f"base.{words}.mean", geometric(apart), 1)
check = {"own" if r["script"].startswith("scripts/") else "theirs": r for r in load("cmamba_check") if r["seed"] == 2021}                        # CMamba on ETTm1, one seed: the script of our repository and that of its authors
for who in ("own", "theirs"):
    for m in ("mse", "mae"):
        say(f"base.check.{who}.{m}", check[who][m] if who in check else None, 3)
for m in ("mse", "mae"):
    say(f"base.check.zero.{m}", mean(trained["CMamba", "ETTm1", 96], m), 3)                             # the run of the tables, seed 0
ABSENT = [f"{k} on {d}" for k in RIVALS for d in better if not trained[k, d, 96]]                                       # trained nowhere yet
say("base.host", r" on the GPU that also trained \model{}" + (", " + listed(ON_CPU) + " on a CPU" if ON_CPU else "") + (" (still missing: " + listed(ABSENT) + ")" if ABSENT else ""))
write("tables/baselines.tex", table(
    "tab:baselines", "The baselines trained for this section and in the literature: test errors, average over the four horizons. The published errors of iTransformer and PatchTST are quoted from \\citet{wang2025smamba}, those of TimeMixer from \\citet{wu2025millgnn}.", "@{}l cc cc cc cc@{}",
    r" & \multicolumn{4}{c}{ETTm1} & \multicolumn{4}{c}{ETTm2} \\" + "\n" + r" & \multicolumn{2}{c}{here} & \multicolumn{2}{c}{published} & \multicolumn{2}{c}{here} & \multicolumn{2}{c}{published} \\" + "\n"
    + " & MSE & MAE" * 4 + r" \\", "\n".join(body), place="!htb", size="small", sep=5))

# ------------------------------------------------------------------------------------------------ efficiency
EFFICIENCY = ("ETTm1", "Weather", "ECL")
passes = collections.defaultdict(list)
for r in load("efficiency"):
    passes[r["model"], r["data"]].append(r)


def speed(model, data, key):
    """median of the passes"""
    v = [r[key] for r in passes[model, data] if key in r]
    return statistics.median(v) if v else None


def accuracy(model, data, h, m):
    return mean(own[data, h] if model == FULL else trained[model, data, h], m)


def size(params):
    return PEND if params is None else f"{params / 1e6:.2f}M" if params >= 1e6 else f"{params / 1e3:.0f}k"


def time(v):
    return PEND if v is None else f"{v:.0f}" if v >= 100 else f"{v:.1f}"


UPDATES = 3000                                                           # of this model: 6 epochs of at most 500 batches, and all three sets have more than 500 batches per epoch


def updates(model, data, h=96):
    """steps of the optimizer until the end of the training, first seed"""
    return UPDATES if model == FULL else mean(trained[model, data, h], "steps", (0,))


def total(model, data):
    """minutes: updates x time of a step with 16 windows"""
    return updates(model, data) * speed(model, data, "train_ms") / 6e4


body = []
TIMED = [k for k in RIVALS if all(passes[k, d] for d in EFFICIENCY)]     # the baselines whose cost was measured on the GPU
UNTIMED = [k for k in RIVALS if k not in TIMED]
missing += [f"efficiency {k}" for k in UNTIMED]
for d in EFFICIENCY:
    n = (passes[FULL, d] or [dict(n_vars=0)])[0]["n_vars"]
    best = {m: [accuracy(k, d, 96, m) for k in MODELS] for m in ("mse", "mae")}
    for k in MODELS:
        done = updates(k, d)
        body.append(" & ".join([f"{d}, {n} variables" if k == FULL else "", label(k), size(speed(k, d, "params") or mean(trained[k, d, 96], "params", (0,))), time(speed(k, d, "train_ms")), num(speed(k, d, "train_mb"), 0), time(speed(k, d, "forecast_ms")),
                                num(speed(k, d, "forecast_mb"), 0), PEND if done is None else f"{done:,.0f}".replace(",", "\\,"), *(ranked(accuracy(k, d, 96, m), best[m]) for m in ("mse", "mae"))]) + r" \\")
        for key in ("train_ms", "forecast_ms", "train_mb", "forecast_mb", "closed_s", "closed_mb"):
            v = speed(k, d, key)
            if v is not None:
                say(f"eff.{key}.{k}.{d}", v, 0 if v >= 20 else 1)
        if speed(k, d, "train_ms"):
            say(f"eff.total.{k}.{d}", total(k, d), 0 if total(k, d) >= 10 else 1)
    body[-1] += r"\addlinespace[3pt]" if d != EFFICIENCY[-1] else ""
    for k in TIMED:
        for key in ("train_ms", "forecast_ms", "params"):
            say(f"eff.times.{key}.{k}.{d}", ratio(speed(k, d, key), speed(FULL, d, key)), 1)
    for key, digits in (("train_ms", 0), ("forecast_ms", 0), ("train_mb", 0)):
        others = [speed(k, d, key) for k in TIMED]
        for word, pick in (("least", min), ("most", max)):
            say(f"eff.others.{key}.{word}.{d}", None if None in others else pick(others), digits)
    counts = [updates(k, d) for k in TIMED]
    for word, pick in (("least", min), ("most", max)):
        say(f"eff.updates.{word}.{d}", None if None in counts else f"{pick(counts):,.0f}".replace(",", "\\,"))
    slow = [k for k in TIMED if all(speed(k, d, key) > speed(FULL, d, key) for key in ("train_ms", "forecast_ms"))]
    say(f"eff.slower.{d}", listed(slow) or "none")
    say(f"eff.faster.{d}", listed(k for k in TIMED if k not in slow) or "none")
    say(f"eff.totals.{d}", listed(f"{V[f'eff.total.{k}.{d}']} for {k}" for k in sorted(TIMED, key=lambda k: total(k, d))))
say("eff.updates.own", f"{UPDATES:,}".replace(",", "\\,"))
GPU = sorted({r["gpu"] for v in passes.values() for r in v if r.get("gpu")})
say("eff.gpu", GPU[0] if len(GPU) == 1 else None)
COUNT = min(len(passes[k, d]) for k in (FULL, *TIMED) for d in EFFICIENCY)
say("eff.passes", WORDS[COUNT])
say("eff.vary", 100 * (max(max(r[key] for r in passes[k, d]) / min(r[key] for r in passes[k, d]) for k in (FULL, *TIMED) for d in EFFICIENCY for key in ("train_ms", "forecast_ms")) - 1) if COUNT else None)
say("eff.who", f"{WORDS[len(RIVALS)]} baselines" + (" on the same GPU" if not UNTIMED else f", {WORDS[len(TIMED)]} of them on the same GPU"))
say("eff.gap", "" if not UNTIMED else f" The cost of {listed(UNTIMED)} on the GPU is still to be measured, so {'it is' if len(UNTIMED) == 1 else 'they are'} missing in what follows.")
write("tables/efficiency.tex", table(
    "tab:efficiency", "Size, speed and errors on one " + V["eff.gpu"] + " GPU, look-back and horizon of 96 steps. Step: one training step with 16 windows; forecast: 16 windows; median of 100 steps and of " + V["eff.passes"] + " passes. Memory: peak of the tensors on "
    "the GPU, with parameters, gradients and the state of the optimizer. Updates: steps until the end of the training of that model with its own batch size. Errors: \\model{} three seeds, the others one."
    + (f" A grey dash: still to be run on the GPU ({listed(UNTIMED)})." if UNTIMED else ""),
    "@{}llr rr rr r cc@{}", r" & & & \multicolumn{2}{c}{training step} & \multicolumn{2}{c}{forecast} & & & \\" + "\n" + r" & model & parameters & ms & MiB & ms & MiB & updates & MSE & MAE \\", "\n".join(body),
    place="!htb", size="small", sep=5))

parts = {r["data"]: r for r in load("efficiency_parts")}                 # the time that the parts of this model take of a forecast
PARTS = ("carried state", "free response", "leaders", "exchange", "selection", "scan")
for d in ("ETTm1", "ECL"):
    for name in PARTS:
        say(f"eff.part.{name}.{d}", 100 * parts[d]["parts_ms"][name] / parts[d]["parts_ms"]["all"] if d in parts else None)
    say(f"eff.part.selecting.{d}", 100 * sum(parts[d]["parts_ms"][k] for k in ("selection", "scan")) / parts[d]["parts_ms"]["all"] if d in parts else None)
    say(f"eff.part.weights.selection.{d}", 100 * parts[d]["parts_params"]["selection"] / sum(parts[d]["parts_params"].values()) if d in parts else None)

# how the cost of a training step grows with the number of variables: the first N sensors of Traffic
grown = {(r["model"], r["n_vars"]): r for r in load("scaling")}
COUNTS = sorted({n for _, n in grown})
for k in MODELS:
    if (k, 100) in grown and (k, 862) in grown:                          # exponent between 100 and 862 variables
        say(f"scale.power.{k}", math.log(grown[k, 862]["train_ms"] / grown[k, 100]["train_ms"]) / math.log(8.62), 1)
        say(f"scale.ms.{k}", grown[k, 862]["train_ms"])
        say(f"scale.gb.{k}", grown[k, 862]["train_mb"] / 1024, 1)
        say(f"scale.named.{k}", f"{k} ({V[f'scale.ms.{k}']})")
GROWN = [k for k in RIVALS if (k, 862) in grown]
for word, chosen in (("faster", [k for k in GROWN if grown[k, 862]["train_ms"] < grown[FULL, 862]["train_ms"]]), ("slower", [k for k in GROWN if grown[k, 862]["train_ms"] > grown[FULL, 862]["train_ms"]])):
    say(f"scale.{word}", listed(V[f"scale.named.{k}"] for k in sorted(chosen, key=lambda k: grown[k, 862]["train_ms"])) or "none")
also = [k for k in GROWN if grown[k, 862]["train_ms"] > grown[FULL, 862]["train_ms"] and k not in V["eff.slower.ECL"]]
say("scale.also", (", with 862 variables also " + listed(also)) if also else "")                        # slower than this model with 862 variables, but not on ECL
powers = sorted((math.log(grown[k, 862]["train_ms"] / grown[k, 100]["train_ms"]) / math.log(8.62), k) for k in GROWN)
for word, at in (("least", 0), ("next", 1), ("most", -1)):
    say(f"scale.power.{word}", powers[at][0] if powers else None, 1)
say("scale.power.who", powers[0][1] if powers else None)
SOME = [n for n in COUNTS if n <= 400]                                   # up to here the time of this model is the same
for key, short in (("train_ms", "train"), ("forecast_ms", "forecast")):
    v = [grown[FULL, n][key] for n in SOME if (FULL, n) in grown]
    for word, pick in (("least", min), ("most", max)):
        say(f"scale.flat.{short}.{word}", pick(v) if v else None)
closed = [r for (k, _), r in grown.items() if k == FULL] + [r for d in EFFICIENCY for r in passes[FULL, d]]
for word, pick in (("least", min), ("most", max)):
    say(f"scale.closed.{word}", pick(r["closed_s"] for r in closed) if closed else None)
    say(f"scale.closed.gb.{word}", pick(r["closed_mb"] for r in closed) / 1024 if closed else None, 1)

# ------------------------------------------------------------------------------------------------ ablation over all horizons
everything = index([*load("ablation"), *(r for r in load("benchmark") if r["model"] == FULL),
                    *(dict(r, model=f"{part} only", **r[part]) for r in load("benchmark") if r["model"] == FULL for part in ("carried", "reset", "start"))], "model", "data", "pred_len")
ALL = ("ETTh2", "ETTm1", "Weather", "Exchange")                          # every horizon of these sets
VARIANTS = [("reset only", "reset only"), ("carried only", "carried only"), ("closed form only", "start only"), None, ("no relations", "no relations"), ("no leaders", "no leaders"),
            ("no sel. delays", "no delays"), ("no exchange", "no exchange"), None, ("no selection", "no selection"), ("no state", "no state"), ("static scan", "static scan"),
            ("no rotation", "no rotation"), None, ("no clock", "no clock"), ("no mirroring", "no mirror")]


def four(k, d, m, hs=None):
    v = [mean(everything[(k, d, h)], m, (0,)) for h in hs or horizons(d)]
    return None if None in v else statistics.mean(v)


COLUMNS = [*((d, None) for d in ALL), ("Solar", (96,)), ("PEMS08", (12,))]
effect = {(k, d, m): ratio(four(k, d, m, hs), four(FULL, d, m, hs)) for _, k in filter(None, VARIANTS) for d, hs in COLUMNS for m in ("mse", "mae")}


def percent(r, digits=1):
    """a ratio as a change in %"""
    return PEND if r is None else signed(100 * (r - 1), digits)


def joint(k, m, columns=COLUMNS):
    return geometric(effect[k, d, m] for d, _ in columns)


body = [f"full model & " + " & ".join(num(four(FULL, d, "mse", hs)).lstrip("0") for d, hs in COLUMNS) + r" & & \\\midrule"]
for row in VARIANTS:
    if row is None:
        body[-1] += r"\addlinespace[2pt]"
        continue
    name, k = row
    body.append(f"{name} & " + " & ".join(percent(effect[k, d, "mse"]) for d, _ in COLUMNS) + " & " + " & ".join(signed(joint(k, m)) for m in ("mse", "mae")) + r" \\")
    missing += [f"ablation {k} {d}:{h}" for d, hs in COLUMNS for h in hs or horizons(d) if not everything[(k, d, h)]]
    for m in ("mse", "mae"):
        say(f"abo.{k}.{m}", joint(k, m), 1)
        for d, _ in COLUMNS:
            say(f"abo.{k}.{m}.{d}", None if effect[k, d, m] is None else 100 * (effect[k, d, m] - 1), 1)
WHOLE = [d for d, hs in COLUMNS if hs is None]                           # the sets with every horizon: the change at a single one
at = {(k, d, h, m): ratio(four(k, d, m, (h,)), four(FULL, d, m, (h,))) for _, k in filter(None, VARIANTS) for d in WHOLE for h in horizons(d) for m in ("mse", "mae")}
SCAN = ("no state", "static scan", "no rotation")


def extent(key, ratios):
    """smallest and largest of some changes in %"""
    for word, pick in (("least", min), ("most", max)):
        say(f"{key}.{word}", None if None in ratios else signed(100 * (pick(ratios) - 1)))
        say(f"{key}.{word}.plain", None if None in ratios else 100 * abs(pick(ratios) - 1), 1)      # without the sign


for m in ("mse", "mae"):
    for _, k in filter(None, VARIANTS):
        for d in WHOLE:
            extent(f"abh.{k}.{m}.{d}", [at[k, d, h, m] for h in horizons(d)])
            for h in horizons(d):
                say(f"abh.{k}.{m}.{d}.{h}", None if at[k, d, h, m] is None else signed(100 * (at[k, d, h, m] - 1)))
    extent(f"abh.scan.{m}", [at[k, d, h, m] for k in SCAN for d in WHOLE for h in horizons(d)])
    extent(f"abo.scan.{m}", [1 + joint(k, m) / 100 if joint(k, m) is not None else None for k in SCAN])
    each_set, single = [effect[k, d, m] for k in SCAN for d, _ in COLUMNS], [at[k, d, h, m] for k in SCAN for d in WHOLE for h in horizons(d)]
    say(f"abo.scan.{m}.set", None if None in each_set else 100 * max(abs(r - 1) for r in each_set), 1)
    say(f"abh.scan.{m}.mean", None if None in single else 100 * statistics.mean(abs(r - 1) for r in single), 1)
    pairs = [100 * abs(a[m] / b[m] - 1) for d in WHOLE for h in horizons(d) for a, b in itertools.combinations(own[(d, h)].values(), 2)]
    say(f"seed.pair.{m}.mean", statistics.mean(pairs) if pairs else None, 1)      # how much two seeds of the full model differ on the same sets
    say(f"seed.pair.{m}.most", max(pairs) if pairs else None, 1)
LARGE = [("ECL", 96), ("Traffic", 96), ("PEMS04", 12), ("PEMS08", 96)]             # the scan without state on large sets
for m in ("mse", "mae"):
    for k in ("no state", "no selection"):
        v = [ratio(four(k, d, m, (h,)), four(FULL, d, m, (h,))) for d, h in LARGE]
        extent(f"large.{k}.{m}", v)
        say(f"large.{k}.{m}", geometric(v), 1)
    more = index([r for r in load("ablation") + load("benchmark") if (r["data"], r["pred_len"]) == ("PEMS08", 96)], "model")     # the task with the largest change: three seeds
    full, none = ([mean(more[(k,)], m, (s,)) for s in (0, 1, 2)] for k in (FULL, "no state"))
    done = None not in full + none
    say(f"large.three.{m}", 100 * (sum(none) / sum(full) - 1) if done else None, 1)
    say(f"large.three.{m}.pair", 100 * max(abs(a / b - 1) for a, b in itertools.combinations(full, 2)) if done else None, 1)
write("tables/onebyone.tex", table(
    "tab:onebyone", "One change at a time: MSE of the full model, its change in \\%. ETTh2 to Exchange: average of four horizons; Solar, PEMS08: shortest horizon. Last columns: geometric means. One seed.",
    "@{}l" + "c" * len(COLUMNS) + "cc@{}", " & " + " & ".join(d for d, _ in COLUMNS) + r" & MSE & MAE \\", "\n".join(body), size="scriptsize", sep=1.25))

body = []                                                                # the same for every horizon, MSE and MAE
rows, CELLS = [("full model", FULL), *VARIANTS], [(d, h) for d, hs in COLUMNS for h in hs or horizons(d)]
for m in ("mse", "mae"):
    body.append(f"\\multicolumn{{{1 + len(CELLS)}}}{{@{{}}l}}{{\\emph{{{m.upper()}}}}} \\\\")
    for row in filter(None, rows):
        name, k = row
        body.append(f"{name} & " + " & ".join(num(mean(everything[(k, d, h)], m, (0,))).lstrip("0") for d, h in CELLS) + r" \\")
    body[-1] += r"\midrule" if m == "mse" else ""
write("tables/everyhorizon.tex", table(
    "tab:everyhorizon", "Ablation at every horizon: test errors of the full model and of every variant. One seed.", "@{}l" + "".join(" " + "c" * len(hs or horizons(d)) for d, hs in COLUMNS) + "@{}",
    "".join(f" & \\multicolumn{{4}}{{c}}{{{d}}}" if hs is None else f" & {d}" for d, hs in COLUMNS) + r" \\" + "\n & " + " & ".join(str(h) for _, h in CELLS) + r" \\", "\n".join(body), place="!htb", size="scriptsize", sep=3.2))

# ------------------------------------------------------------------------------------------------ robustness
robust = index(merged("robustness"), "model", "data", "pred_len", "kind", "level")
HURT = [("noise", (0.1, 0.2, 0.3, 0.5)), ("missing", (0.1, 0.3, 0.5)), ("spikes", (0.01, 0.02, 0.05))]
LEVELS = [("clean", 0.0), *((k, v) for k, levels in HURT for v in levels)]
ROBUST = {"ETTm1": horizons("ETTm1"), "ETTm2": horizons("ETTm2"), "Weather": (96,)}


def hurt(k, d, kind, level, m):
    """mean over the horizons (and the seeds)"""
    v = [mean(robust[(k, d, h, kind, level)], m) for h in ROBUST[d]]
    return None if None in v else statistics.mean(v)


for m in ("mse", "mae"):
    body = []
    for d in ROBUST:
        for k in MODELS:
            values = [(hurt(k, d, *level, m), [hurt(o, d, *level, m) for o in MODELS]) for level in LEVELS]
            body.append((d + (", 96 steps" if len(ROBUST[d]) == 1 else "") if k == FULL else "") + f" & {label(k)} & " + " & ".join(ranked(v, others) for v, others in values) + r" \\")
            missing += [f"robustness {k} {d}"] if None in [v for v, _ in values] else []
        body[-1] += r"\addlinespace[3pt]" if d != list(ROBUST)[-1] else ""
    write(f"tables/robust_{m}.tex", table(
        f"tab:robust_{m}", f"Test {m.upper()} on disturbed windows, models trained on clean data, average over the four horizons (Weather: 96 steps)." + (" Noise: standard deviation, in units of the training part. Missing: share of the values that are replaced by the last known one. Spikes: share of the values "
        "that jump by five standard deviations. Bold: best, underlined: second. \\model{}: mean of three seeds." if m == "mse" else " Columns as in \\cref{tab:robust_mse}."),
        "@{}ll c cccc ccc ccc@{}", r" & & & \multicolumn{4}{c}{noise} & \multicolumn{3}{c}{missing} & \multicolumn{3}{c}{spikes} \\" + "\n"
        r"data & model & clean & 0.1 & 0.2 & 0.3 & 0.5 & 10\% & 30\% & 50\% & 1\% & 2\% & 5\% \\", "\n".join(body), place="!htb", size="small", sep=5))
for d in ROBUST:
    for k in MODELS:
        for kind, level in LEVELS[1:]:
            for m in ("mse", "mae"):
                v = ratio(hurt(k, d, kind, level, m), hurt(k, d, "clean", 0.0, m))
                say(f"rob.{k}.{d}.{kind}.{level}.{m}", None if v is None else 100 * (v - 1), 0 if v is not None and v > 1.2 else 1)
strong = [ratio(hurt(k, "Weather", "noise", 0.5, "mse"), hurt(k, "Weather", "clean", 0.0, "mse")) for k in RIVALS]
for word, pick in (("least", min), ("most", max)):                       # of the baselines
    say(f"rob.Weather.{word}", None if None in strong else 100 * (pick(strong) - 1))
hit = [V[f"rob.{k}.Weather.spikes.0.05.mse"] for k in MODELS if k not in (FULL, "OLinear")]
for word, pick in (("least", min), ("most", max)):                       # spikes on Weather: the baselines without OLinear
    say(f"rob.Weather.spikes.{word}", None if PEND in hit else pick(map(float, hit)))
variates = [r for r in merged("robustness_variates") if r["data"] == "Weather"]
each = index([r for r in variates if "same" not in r], "model", "kind")
for k in (FULL, "OLinear"):
    known = 0 in each[k, "clean"] and 0 in each[k, "noise"]
    rise = [b - a for a, b in zip(each[k, "clean"][0]["mse"], each[k, "noise"][0]["mse"])] if known else [0]
    say(f"rob.pressure.{k}", 100 * rise[0] / sum(rise) if known else None)                             # variable 0: air pressure
    say(f"rob.rest.{k}", 100 * sum(rise[1:]) / sum(each[k, "clean"][0]["mse"][1:]) if known else None)
alike = [r["mse"][12] for r in variates if r.get("same") == [1, 2]]       # the same noise in temperature and potential temperature; 12: maximum wind speed
wind = [each[FULL, kind][0]["mse"][12] if 0 in each[FULL, kind] else None for kind in ("clean", "noise")] + (alike or [None])
for word, v in zip(("clean", "noise", "same"), wind):
    say(f"rob.wind.{word}", v, 2)
passed = {r["data"]: r["parts"] for r in load("robustness_parts")}       # what every part of this model passes on of noise with a standard deviation of 0.5
for d in ROBUST:
    whole = [sum(v) for v in zip(*passed[d].values())] if d in passed else None
    for part in ("free response", "relations", "selection"):
        say(f"rob.share.{part}.{d}", 100 * sum(passed[d][part]) / sum(whole) if whole else None)
    say(f"rob.gain.{d}", statistics.mean(whole) / 0.25 if whole else None, 2)
    if d == "Weather":
        say("rob.gain.pressure", whole[0] / 0.25 if whole else None)
behind = {(d, h, *level, m, k): ratio(mean(robust[(FULL, d, h, *level)], m), mean(robust[(k, d, h, *level)], m)) for d in ("ETTm1", "ETTm2") for h in ROBUST[d] for level in LEVELS for m in ("mse", "mae") for k in RIVALS}
say("rob.behind", None if None in behind.values() else 100 * (max(behind.values()) - 1), 1)                                                # single horizons: where a baseline is better
gone = {k: [ratio(hurt(k, d, "missing", 0.5, "mse"), hurt(k, d, "clean", 0.0, "mse")) for d in ROBUST] for k in MODELS}
say("rob.gone.own", None if None in gone[FULL] else 100 * (max(gone[FULL]) - 1), 1)                    # half of the values missing: largest rise on the three sets
say("rob.gone.most", None if None in sum(gone.values(), []) else 100 * (max(sum(gone.values(), [])) - 1), 1)
body = []
for d, hs in ROBUST.items():                                             # every horizon, only this model
    for h in hs:
        cells = [num(mean(robust[(FULL, d, h, *level)], m)) for level in LEVELS[:5] for m in ("mse", "mae")]
        first, last = (mean(robust[(FULL, d, h, *LEVELS[k])], "mse") for k in (0, 4))
        body.append((d if h == hs[0] else "") + f" & {h} & " + " & ".join(cells) + f" & {percent(ratio(last, first), 0)}" + r" \\")
    body[-1] += r"\addlinespace[3pt]" if d != list(ROBUST)[-1] else ""
write("tables/noise.tex", table(
    "tab:noise", "\\model{} with Gaussian noise of standard deviation $\\sigma$ added to the windows, every horizon, mean of three seeds. Last column: change of the MSE from $\\sigma=0$ to $\\sigma=0.5$ in \\%.", "@{}lr cc cc cc cc cc r@{}",
    " & " + "".join(f" & \\multicolumn{{2}}{{c}}{{$\\sigma={v:g}$}}" for _, v in LEVELS[:5]) + r" & \\" + "\n" + r"data & $H$" + " & MSE & MAE" * 5 + r" & change \\", "\n".join(body), place="!htb", size="small", sep=5))

# ------------------------------------------------------------------------------------------------ sensitivity to the hyperparameters
SENSITIVE = ("ETTh1", "ETTh2", "ETTm1", "Weather", "Exchange")
PARAMETERS = [("lr", "learning rate", (0.00025, 0.0005, 0.001, 0.002), 0.001), ("channels", "channels", (16, 32, 64, 128), 32), ("state", "state size", (4, 8, 16, 32), 8),
              ("layers", "layers", (1, 2, 3, 4), 1), ("leaders", "leaders", (2, 4, 8, 16), 8), ("mirrored", "mirrored", (100, 300, 1000, 3000), 1000)]
APART = {"ETTh1": 315, "ETTh2": 315, "ETTm1": 1260, "Weather": 4034, "Exchange": 221}                 # windows of 192 steps in the training part that do not overlap
OTHERS = {"ETTh1": 6, "ETTh2": 6, "ETTm1": 6, "Weather": 20, "Exchange": 7}                            # largest number of leaders
varied = index(load("sensitivity"), "model", "data")
SEEDS = (0, 1, 2)


def tried(p, v, default, d, m, part="test"):
    """-> errors of the seeds (test or validation part).  A value that changes nothing on a data set is the default there (more leaders than other variables, more mirrored windows than room)"""
    same = {"leaders": lambda x: min(x, OTHERS[d]), "mirrored": lambda x: min(x, APART[d])}.get(p, lambda x: x)
    group = own[d, 96] if same(v) == same(default) else varied[(f"{p}={v:g}" if p != "lr" else f"lr={v}"), d]
    return [(group[s]["val"] if part == "val" else group[s])[m] for s in SEEDS] if all(s in group for s in SEEDS) else None


result = {(p, v, d, m): tried(p, v, default, d, m) for p, _, values, default in PARAMETERS for v in values for d in SENSITIVE for m in ("mse", "mae")}
average = {key: None if x is None else statistics.mean(x) for key, x in result.items()}
show = lambda p, v: f"{v:g}" if p != "lr" else {0.00025: "0.00025", 0.0005: "0.0005", 0.001: "0.001", 0.002: "0.002"}[v]
body, spread, near = [], {}, {m: [] for m in ("mse", "mae")}
for p, name, values, default in PARAMETERS:
    for v in values:
        cells = []
        for m in ("mse", "mae"):
            for d in SENSITIVE:
                x, lowest = result[p, v, d, m], [average[p, u, d, m] for u in values]
                if x is None or None in lowest:
                    cells.append(PEND)
                    missing.append(f"sensitivity {p}={v:g} {d}") if x is None else None
                    continue
                text = num(statistics.mean(x)).lstrip("0") + f"\\,{{\\tiny$\\pm$\\,{statistics.stdev(x):.3f}}}".replace("0.", ".")
                cells.append(f"\\underline{{{text}}}" if statistics.mean(x) > 1.01 * min(lowest) else text)
            spread[p, v, m] = geometric(ratio(average[p, v, d, m], average[p, default, d, m]) for d in SENSITIVE)
        body.append((name if v == values[0] else "") + f" & {show(p, v)}" + ("$^*$" if v == default else "") + " & " + " & ".join(cells) + r" \\")
    body[-1] += r"\addlinespace[3pt]" if p != PARAMETERS[-1][0] else ""
    for m in ("mse", "mae"):
        changes = [spread[p, v, m] for v in values if v != default]
        say(f"sens.{p}.{m}.most", None if None in changes else max(changes), 1)
        say(f"sens.{p}.{m}.least", None if None in changes else min(changes), 1)
        single = [ratio(average[p, v, d, m], average[p, default, d, m]) for v in values if v != default for d in SENSITIVE]
        say(f"sens.{p}.{m}.single", None if None in single else 100 * max(abs(r - 1) for r in single), 1)
        for d in SENSITIVE:
            lowest = [average[p, u, d, m] for u in values]
            near[m].append(None if None in lowest else average[p, default, d, m] <= 1.01 * min(lowest))
            for v in values:
                if v != default:                                         # the change at one value on one data set, with and without the sign
                    r = ratio(average[p, v, d, m], average[p, default, d, m])
                    say(f"sens.{p}.{show(p, v)}.{m}.{d}", None if r is None else signed(100 * (r - 1)))
                    say(f"sens.{p}.{show(p, v)}.{m}.{d}.plain", None if r is None else 100 * abs(r - 1), 1)
for m in ("mse", "mae"):
    say(f"sens.near.{m}", None if None in near[m] else str(sum(near[m])))
    all_changes = [spread[p, v, m] for p, _, values, default in PARAMETERS for v in values if v != default]
    say(f"sens.span.{m}", None if None in all_changes else max(map(abs, all_changes)), 1)
say("sens.cases", str(len(near["mse"])))
moved = {(p, v, d, m): ratio(average[p, v, d, m], average[p, default, d, m]) for p, _, values, default in PARAMETERS for v in values if v != default for d in SENSITIVE for m in ("mse", "mae")}
MORE = [("channels", 64), ("layers", 2), ("layers", 3), ("layers", 4)]                                                                     # what fits the training part more closely
LIVELY = ("ETTm1", "Weather")                                                                                                             # the two sets that react most
say("sens.calm", None if None in moved.values() else 100 * max(abs(r - 1) for (p, v, d, m), r in moved.items() if d not in LIVELY), 1)
say("sens.gain", None if None in moved.values() else 100 * max(1 - moved[p, v, d, m] for p, v in MORE for d in LIVELY for m in ("mse", "mae")), 1)
validated = {(p, v): geometric(ratio(*(None if x is None else statistics.mean(x) for x in (tried(p, u, default, d, "mse", "val") for u in (v, default)))) for d in SENSITIVE)
             for p, _, values, default in PARAMETERS for v in values if v != default}                                                     # the same change on the validation parts
BEST = ("layers", 4)                                                                                                                      # the best single change for all five sets
say("sens.best.val", None if None in validated.values() else -validated[BEST], 1)
say("sens.best.test", None if spread[(*BEST, "mse")] is None else -spread[(*BEST, "mse")], 1)
say("sens.state.any", None if None in moved.values() else 100 * max(abs(r - 1) for (p, v, d, m), r in moved.items() if p == "state"), 1)
write("tables/sensitivity.tex", table(
    "tab:sensitivity", "Sensitivity at a horizon of 96 steps: one hyperparameter is changed at a time, mean and standard deviation of three seeds. $^*$: default. Underlined: more than 1\\% above the best of the four values. Channels, state size and layers are those of the Mamba-3 scan, "
    "leaders the candidates of every variable, mirrored the number of mirrored windows.",
    "@{}lr" + " c" * 2 * len(SENSITIVE) + "@{}", f" & & \\multicolumn{{{len(SENSITIVE)}}}{{c}}{{MSE}} & \\multicolumn{{{len(SENSITIVE)}}}{{c}}{{MAE}} \\\\\n & & " + " & ".join(SENSITIVE * 2) + r" \\",
    "\n".join(body), place="!htb", size="scriptsize", sep=2.2))

# ------------------------------------------------------------------------------------------------ the figure with the three studies
AXIS = ("scale only axis, axis x line*=bottom, axis y line*=left, axis line style={hair}, tick style={draw=none}, major grid style={hair, line width=0.3pt}, "
        "xticklabel style={text=soft}, yticklabel style={text=soft}, title style={text=ink, yshift=-3pt}, x label style={text=soft, yshift=3pt}, no markers, clip=false")
STYLE = {FULL: "orange, line width=1.1pt", "OLinear": "blue, line width=1pt, dash pattern=on 3pt off 1.6pt"}
GREY = "soft, line width=0.6pt"


def nice(v):
    """a round number near v"""
    base = 10 ** math.floor(math.log10(v))
    return min((1, 2, 5, 10), key=lambda k: abs(math.log(k * base / v))) * base


def curve(points, style):
    return f"\\addplot[{style}] coordinates {{" + " ".join(f"({x:.6g},{y:.6g})" for x, y in points) + "};"


def spaced(ends, gap):
    """heights of the labels at the line ends: as close to the ends as a minimum distance allows"""
    order = sorted(ends, key=ends.get)
    y = [ends[k] for k in order]
    for _ in range(500):
        for a in range(len(y) - 1):
            if y[a + 1] - y[a] < gap:
                middle = (y[a] + y[a + 1]) / 2
                y[a], y[a + 1] = middle - gap / 2, middle + gap / 2
    return dict(zip(order, y))


def strong(k):
    """the name of a model in a figure, this one in bold"""
    return f"\\textbf{{{OURS}}}" if k == FULL else k


def tags(ends, x, gap, width):
    """names at the line ends, with a thin connector.  ends {name: height}, x: last value on the axis, width: length of the connector in cm"""
    return [f"\\draw[hair, line width=0.4pt] (axis cs:{x:.6g},{ends[k]:.6g}) -- ([xshift={width}cm]axis cs:{x:.6g},{y:.6g}) node[anchor=west, text=ink, inner sep=1pt] {{{strong(k)}}};"
            for k, y in spaced(ends, gap).items()]


SHORT = dict(lr="learning rate", channels="channels", state="state size", layers="layers", leaders="leaders", mirrored="mirroring")
BUBBLE = {FULL: "orange", "OLinear": "blue", "S-Mamba": "violet", "CMamba": "brown", "iTransformer": "aqua", "TimeMixer": "magenta", "PatchTST": "green"}
AREA = 0.00036                                                           # cm^2 per MiB, in all panels


def beside(points, radius, lines, width, height, letter=(0.118, 0.095), tall=0.44):
    """Where the labels of the bubbles go.  points, radius {name: (x, y)}, {name: r} in cm, lines {name: the two lines} -> {name: (x, y of the middle of the label, distance)}.
    Tries eight directions and several distances for every label and keeps the arrangement with the least overlap among labels, bubbles and the outside, in which
    every label is closer to its own bubble than to the others"""
    names = sorted(points, key=lambda k: (-radius[k], k))
    options = {}
    for k in names:
        (x, y), r = points[k], radius[k]
        w = max(letter[i] * len(t) for i, t in enumerate(lines[k])) + 0.06
        options[k] = []
        for far, gap in enumerate((0.05, 0.14, 0.26, 0.42, 0.62, 0.85, 1.1)):
            for order, (h, v) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))):
                reach = (r + gap) * (1 if 0 in (h, v) else 0.72)
                cx, cy = x + h * (reach + w / 2), y + v * (reach + tall / 2)
                box = (cx - w / 2, cy - tall / 2, cx + w / 2, cy + tall / 2)
                out = max(0, -box[0]) + max(0, box[2] - width - 0.25) + max(0, -box[1]) + max(0, box[3] - height)
                away = [math.hypot(max(box[0] - points[o][0], 0, points[o][0] - box[2]), max(box[1] - points[o][1], 0, points[o][1] - box[3])) - radius[o] for o in names if o != k]
                unclear = sum(max(0, gap + 0.12 - d) for d in away)
                options[k].append((20 * out + 0.25 * gap + 0.004 * order + 1.5 * unclear, box, (cx, cy, gap)))

    def common(a, b):
        return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    dots = {k: (x - radius[k] - 0.02, y - radius[k] - 0.02, x + radius[k] + 0.02, y + radius[k] + 0.02) for k, (x, y) in points.items()}
    fixed = {k: [cost + 60 * sum(common(box, dot) for dot in dots.values()) for cost, box, _ in options[k]] for k in names}
    best = None
    for start in range(40):                                              # every label in turn goes to its best place, from several starts
        chosen = {k: (start * (7 * i + 3)) % len(options[k]) if start else min(range(len(options[k])), key=fixed[k].__getitem__) for i, k in enumerate(names)}
        for _ in range(30):
            before = dict(chosen)
            for k in names:
                chosen[k] = min(range(len(options[k])), key=lambda j: fixed[k][j] + 40 * sum(common(options[k][j][1], options[o][chosen[o]][1]) for o in names if o != k))
            if chosen == before:
                break
        total = sum(fixed[k][chosen[k]] for k in names) + 40 * sum(common(options[a][chosen[a]][1], options[b][chosen[b]][1]) for a, b in itertools.combinations(names, 2))
        if best is None or total < best[0] - 1e-9:
            best = total, {k: options[k][chosen[k]][2] for k in names}
    return best[1]


def bubbles():
    """error, time of a training step and memory: one panel for every set, the area of a bubble is the memory"""
    wide, tall, left, right, panels = 4.5, 2.9, math.log10(1.25), math.log10(260), []
    for j, d in enumerate(EFFICIENCY):
        show = {k: (speed(k, d, "train_ms"), accuracy(k, d, 96, "mse"), speed(k, d, "train_mb")) for k in (FULL, *TIMED)}
        if any(None in v for v in show.values()):
            missing.append("figure efficiency")
            return
        errors = [v[1] for v in show.values()]
        span = max(errors) - min(errors)
        low, high = min(errors) - 0.18 * span, max(errors) + 0.18 * span
        at_cm = {k: (wide * (math.log10(x) - left) / (right - left), tall * (y - low) / (high - low)) for k, (x, y, _) in show.items()}
        radius = {k: math.sqrt(AREA * v[2] / math.pi) for k, v in show.items()}
        lines = {k: (shown(k), f"{v[2]:.0f} MiB") for k, v in show.items()}
        place = beside(at_cm, radius, lines, wide, tall)
        panels.append(f"\\begin{{axis}}[{AXIS}, at={{({j * 5.76:.2f}cm,0)}}, width={wide}cm, height={tall}cm, xmin={left:.4f}, xmax={right:.4f}, ymin={low:.5f}, ymax={high:.5f}, grid=major, "
                      f"xtick={{0.4771,1,1.4771,2}}, xticklabels={{3,10,30,100}}, ytick distance={nice(span / 3):g}, yticklabel style={{/pgf/number format/fixed, /pgf/number format/fixed zerofill, /pgf/number format/precision=2}}, "
                      f"title={{{d}, {passes[FULL, d][0]['n_vars']} variables}}, xlabel={{training step (ms)}}" + (", ylabel={MSE}, y label style={text=soft, yshift=2pt}" if j == 0 else "") + "]")
        cm = lambda px, py: f"([xshift={px:.3f}cm, yshift={py:.3f}cm]rel axis cs:0,0)"
        for k, (lx, ly, _) in place.items():                             # the grid does not cross the labels
            w = 0.118 * len(lines[k][0])
            panels.append(f"\\fill[white] {cm(lx - w / 2, ly - 0.19)} rectangle {cm(lx + w / 2, ly + 0.19)};")
        for k in sorted(show, key=lambda k: (k == FULL, -show[k][2])):   # this model on top, otherwise small bubbles over large ones
            lx, ly, gap = place[k]
            if gap > 0.3:
                panels.append(f"\\draw[hair, line width=0.5pt] {cm(*at_cm[k])} -- {cm(lx, ly)};")
            panels.append(f"\\filldraw[fill={BUBBLE[k]}, draw=white, line width=0.7pt] {cm(*at_cm[k])} circle ({radius[k] + 0.012:.3f}cm);")
        for k in show:
            lx, ly, _ = place[k]
            panels.append(f"\\node[align=center, text=ink, inner sep=0pt, outer sep=0pt] at {cm(lx, ly)} {{{strong(k)}\\\\[-2.5pt]{{\\tiny\\textcolor{{soft}}{{{show[k][2]:.0f}\\,MiB}}}}}};")
        panels.append(r"\end{axis}")
    source("efficiency", "\n".join(panels))


def studies():
    """three panels, 17 cm wide"""
    panels, tall = [], 2.15
    # (a) a training step and the number of variables
    names = [k for k in MODELS if all((k, n) in grown for n in COUNTS)] if COUNTS else []
    if names:
        value = lambda k, n: math.log10(grown[k, n]["train_ms"])
        ends = {k: value(k, COUNTS[-1]) for k in names}
        low, high = (pick(value(k, n) for k in names for n in COUNTS) for pick in (min, max))
        low, high = low - 0.08 * (high - low), high + 0.06 * (high - low)
        ticks = [t for t in (1, 3, 10, 30, 100, 300, 1000, 3000) if low <= math.log10(t) <= high]
        panels += [f"\\begin{{axis}}[{AXIS}, width=3.5cm, height={tall}cm, xmin={math.log10(COUNTS[0]):.4f}, xmax={math.log10(COUNTS[-1]):.4f}, ymin={low:.4f}, ymax={high:.4f}, grid=major, title={{(a) training step (ms)}}, xlabel={{variables}}, "
                   f"xtick={{1,2,{math.log10(COUNTS[-1]):.4f}}}, xticklabels={{10,100,{COUNTS[-1]}}}, ytick={{{','.join(f'{math.log10(t):.4f}' for t in ticks)}}}, yticklabels={{{','.join(map(str, ticks))}}}]"]
        for k in sorted(names, key=lambda k: (k in STYLE, k == FULL)):
            panels.append(curve([(math.log10(n), value(k, n)) for n in COUNTS], STYLE.get(k, GREY)))
        panels += [*tags(ends, math.log10(COUNTS[-1]), 0.25 / tall * (high - low), 0.13), r"\end{axis}"]
    # (b) noise
    sigma = (0.0, 0.1, 0.2, 0.3, 0.5)
    rise = {k: [0.0, *(geometric(ratio(hurt(k, d, "noise", s, "mse"), hurt(k, d, "clean", 0.0, "mse")) for d in ("ETTm1", "ETTm2")) for s in sigma[1:])] for k in MODELS}
    if not any(None in v for v in rise.values()):
        top = max(v[-1] for v in rise.values())
        for word, pick in (("least", min), ("most", max)):
            say(f"rob.{word}.noise", pick(v[-1] for k, v in rise.items() if k != FULL))
        for k, v in rise.items():
            for s, x in zip(sigma[1:], v[1:]):
                say(f"fig.noise.{k}.{s}", x, 0 if x >= 20 else 1)
        panels += [f"\\begin{{axis}}[{AXIS}, at={{(6.2cm,0)}}, width=3.5cm, height={tall}cm, xmin=0, xmax=0.5, ymin=0, xtick={{0,0.1,0.2,0.3,0.5}}, xticklabels={{0,0.1,0.2,0.3,0.5}}, grid=major, title={{(b) noise in the window: rise of the MSE}}, xlabel={{standard deviation}}, "
                   "yticklabel={\\pgfmathprintnumber{\\tick}\\,\\%}]"]
        for k in sorted(MODELS, key=lambda k: (k in STYLE, k == FULL)):
            panels.append(curve(zip(sigma, rise[k]), STYLE.get(k, GREY)))
        panels += [*tags({k: v[-1] for k, v in rise.items()}, 0.5, top * 0.125, 0.13), r"\end{axis}"]
    # (c) hyperparameters: change of the MSE, mean of five sets
    if not any(spread[p, v, "mse"] is None for p, _, values, _ in PARAMETERS for v in values):
        most = max(abs(spread[p, v, "mse"]) for p, _, values, _ in PARAMETERS for v in values)
        panels += [f"\\begin{{axis}}[{AXIS}, at={{(13.4cm,0)}}, width=3.2cm, height={tall}cm, xmin={-1.15 * most:.3f}, xmax={1.15 * most:.3f}, ymin=-0.5, ymax={len(PARAMETERS) - 0.5}, y dir=reverse, xmajorgrids, title={{(c) hyperparameters}}, "
                   f"xlabel={{change of the MSE in \\%}}, xtick distance={nice(0.8 * most):g}, ytick={{{','.join(map(str, range(len(PARAMETERS))))}}}, yticklabels={{{','.join(SHORT[p] for p, *_ in PARAMETERS)}}}]"]
        for j, (p, _, values, default) in enumerate(PARAMETERS):
            for v in values:
                if v != default:
                    panels.append(f"\\fill[orange] (axis cs:{spread[p, v, 'mse']:.3f},{j}) circle (1.6pt);")
        panels.append(r"\end{axis}")
    if panels:
        source("studies", "\n".join(panels))
    else:
        missing.append("figure studies")


def lookback():
    """windows of different lengths at a horizon of 96 steps: one panel for every set, the lengths evenly spaced, and a table with all numbers.  Only if results/lookback.jsonl
    exists; the errors with windows of 96 steps are those of the other studies"""
    lengths, sets, wide, tall, panels, body = (48, 96, 192, 336, 720), ("ETTm1", "Weather", "ECL"), 4.5, 2.9, [], []
    runs = index([r for r in merged("benchmark", "baselines", "lookback") if r["pred_len"] == 96], "model", "data", "seq_len")
    marks = {FULL: "*", "OLinear": "square*", "S-Mamba": "triangle*", "CMamba": "x", "iTransformer": "diamond*", "TimeMixer": "pentagon*", "PatchTST": "star"}
    style = {k: f"{BUBBLE[k]}, line width={1.3 if k == FULL else 0.7}pt, mark={marks[k]}, mark size={1.7 if k == FULL else 1.5}pt, mark options={{solid}}" for k in MODELS}
    for j, d in enumerate(sets):
        cell = {(k, n, m): mean(runs[k, d, n], m) for k in MODELS for n in lengths for m in ("mse", "mae")}
        missing.extend(f"look-back {k} {d} {n}" for k in MODELS for n in lengths if cell[k, n, "mse"] is None)
        for k in MODELS:
            body.append((d if k == FULL else "") + f" & {label(k)} & " + " & ".join(ranked(cell[k, n, m], [cell[o, n, m] for o in MODELS]) for m in ("mse", "mae") for n in lengths) + r" \\")
        body[-1] += r"\addlinespace[3pt]" if d != sets[-1] else ""
        for n in lengths:
            for m in ("mse", "mae"):
                say(f"look.{d}.{n}.{m}", 100 * (ratio(cell[FULL, n, m], cell[FULL, 96, m]) - 1) if cell[FULL, n, m] and cell[FULL, 96, m] else None, 1)
        known = [v for (_, _, m), v in cell.items() if m == "mse" and v is not None]
        span = max(known) - min(known)
        panels.append(f"\\begin{{axis}}[{AXIS.replace(', no markers', '')}, at={{({j * 5.76:.2f}cm,0)}}, width={wide}cm, height={tall}cm, xmin=-0.15, xmax=4.15, ymin={min(known) - 0.08 * span:.5f}, ymax={max(known) + 0.08 * span:.5f}, grid=major, "
                      f"xtick={{0,...,4}}, xticklabels={{{','.join(map(str, lengths))}}}, ytick distance={nice(span / 4):g}, yticklabel style={{/pgf/number format/fixed, /pgf/number format/fixed zerofill, /pgf/number format/precision=2}}, "
                      f"title={{{d}}}, xlabel={{length of the window (steps)}}" + (", ylabel={MSE}, y label style={text=soft, yshift=2pt}" if j == 0 else "") + "]")
        panels += [curve([(i, cell[k, n, "mse"]) for i, n in enumerate(lengths) if cell[k, n, "mse"] is not None], style[k]) for k in sorted(MODELS, key=lambda k: k == FULL)]
        panels.append(r"\end{axis}")
    widths = {k: 0.78 + 0.145 * len(shown(k)) + 0.35 for k in MODELS}
    x = (2 * 5.76 + wide - sum(widths.values())) / 2
    for k in MODELS:                                                     # the legend, one line below the panels
        panels += [f"\\draw[{style[k]}] plot[mark repeat=2, mark phase=2] coordinates {{({x:.2f},-1.2) ({x + 0.28:.2f},-1.2) ({x + 0.56:.2f},-1.2)}};", f"\\node[anchor=west, text=ink, inner sep=2pt] at ({x + 0.6:.2f},-1.2) {{{strong(k)}}};"]
        x += widths[k]
    source("lookback", "\n".join(panels))
    write("tables/lookback.tex", table(
        "tab:lookback", f"Windows of different lengths at a horizon of 96 steps. {METHOD}: mean of three seeds, baselines: one seed. Lowest error of a set and length in bold, second lowest underlined.", "@{}ll" + " c" * 2 * len(lengths) + "@{}",
        f" & & \\multicolumn{{{len(lengths)}}}{{c}}{{MSE}} & \\multicolumn{{{len(lengths)}}}{{c}}{{MAE}} \\\\\n & & " + " & ".join(map(str, lengths * 2)) + r" \\", "\n".join(body), place="!htb", size="scriptsize", sep=3))


bubbles()
studies()
if on_gpu("lookback"):
    lookback()

# ------------------------------------------------------------------------------------------------ case studies
CASES = [("ETTm2", "oil temperature"), ("ETTm1", "high useful load"), ("ECL", "client 321"), ("Exchange", "last currency")]
UNITS = {"ETTm2": "$^\\circ$C", "ETTm1": "", "ECL": "kW", "Exchange": ""}
SHOWN = (FULL, "OLinear", "S-Mamba", "CMamba", "iTransformer")
cases = {d: read(f"cases/{d}", lambda c: set(SHOWN) <= set(c["variate_errors"])) for d, _ in CASES}     # the windows depend on the models, so a file without one of them does not count
cases = {d: c for d, c in cases.items() if c}
ABSENT = {d: [k for k in SHOWN if k not in c["variate_errors"]] for d, c in cases.items()}               # models that are not trained on a set yet
missing += [f"case {d} {k}" for d, some in ABSENT.items() for k in some]
HOME = {d for d in cases if f"cases/{d}" in CPU}                          # the series for which all models were trained on a CPU
W, H, STEP_X, STEP_Y = 3.17, 1.5, 4.1, 1.95                              # size and distance of the small panels in cm


def small(column, row, low, high, content, title="", side="", note="", last=False, before=48):
    """one panel of a grid: `before` steps of the window and the horizon"""
    ticks = "xtick={-48,0,48,96}, " + ("" if last else "xticklabels={}, ")
    room = 0.06 * (high - low)
    lines = [f"\\begin{{axis}}[{AXIS}, at={{({column * STEP_X:.2f}cm,{-row * STEP_Y:.2f}cm)}}, width={W}cm, height={H}cm, xmin={-before}, xmax=96, ymin={low - room:.5g}, ymax={high + 4 * room:.5g}, {ticks}ytick distance={{{nice((high - low) / 2):g}}}, "
             f"grid=major, scaled y ticks=false, yticklabel style={{/pgf/number format/fixed, /pgf/number format/precision=3}}" + (f", title={{{title}}}" if title else "") + "]",
             "\\draw[soft, line width=0.4pt] ({axis cs:0,0}|-{rel axis cs:0,0}) -- ({axis cs:0,0}|-{rel axis cs:0,1});", *content]
    if side:
        lines.append(f"\\node[rotate=90, anchor=south, text=ink] at ([xshift=-0.95cm]rel axis cs:0,0.5) {{{side}}};")
    if note:
        lines.append(f"\\node[anchor=north east, text=soft, fill=white, inner sep=1pt, font=\\tiny] at (rel axis cs:1,1.02) {{{note}}};")
    return [*lines, r"\end{axis}"]


def ahead(values):
    return list(enumerate(values, 1))


def past(c, before=48):
    return [(t - 95, v) for t, v in enumerate(c["window"]) if t - 95 >= -before]


def limits(c, models, before=48):
    v = [*[y for _, y in past(c, before)], *c["truth"], *[y for k in models for y in c["forecasts"].get(k, [])]]
    return min(v), max(v)


TRUTH = "soft, line width=0.6pt"


def grid(kind, models):
    """rows: models, columns: data sets, truth in grey"""
    out = []
    for j, (d, name) in enumerate(CASES):
        c = cases[d]["windows"][kind]
        low, high = limits(c, models)
        for i, k in enumerate(models):
            there = k in c["forecasts"]
            out += small(j, i, low, high, [curve([*past(c), *ahead(c["truth"])], TRUTH), *([curve(ahead(c["forecasts"][k]), STYLE[FULL] if k == FULL else "blue, line width=0.9pt")] if there else [])], f"{d}, {name}" if i == 0 else "", strong(k) if j == 0 else "",
                         f"MSE {num(c['mse'][k])}, $r={c['correlation'][k]:.2f}$" if there else "still to be run", i == len(models) - 1)
    return out


stage = {}                                                               # the error after every part


TERMS = ("level", "calendar", "free response", "relations", "selection")


def after_parts(d, kind):
    """-> the forecast of this model after every part, one after another; their errors go to `stage` and into the text"""
    c, std, total, out = cases[d]["windows"][kind], cases[d]["std"], [0.0] * 96, []
    for t in TERMS:
        total = [a + b for a, b in zip(total, c["parts"][t])]
        out.append(total)
        stage[d, kind, t] = error = statistics.mean(((a - b) / std) ** 2 for a, b in zip(total, c["truth"]))
        say(f"case.{d}.{kind}.after.{t}", error, 3 if error < 0.1 else 2)
    return out


def built(kind):
    """rows: the parts of the forecast, added one after another"""
    out, terms = [], TERMS
    for j, (d, name) in enumerate(CASES):
        c = cases[d]["windows"][kind]
        stages = after_parts(d, kind)
        v = [y for s in [[y for _, y in past(c)], c["truth"], *stages] for y in s]
        for i, (t, s) in enumerate(zip(terms, stages)):
            error = stage[d, kind, t]
            out += small(j, i, min(v), max(v), [curve([*past(c), *ahead(c["truth"])], TRUTH), curve(ahead(s), STYLE[FULL])], f"{d}, {name}" if i == 0 else "", ("" if t == "level" else "$+$ ") + t if j == 0 else "", f"MSE {error:.3f}", i == len(terms) - 1)
    return out


def extremes():
    out = []
    for j, (d, name) in enumerate(CASES):
        for i, kind in enumerate(("good", "bad")):
            c = cases[d]["windows"][kind]
            out += small(j, i, *limits(c, (FULL, "OLinear")), [curve([*past(c), *ahead(c["truth"])], TRUTH), curve(ahead(c["forecasts"]["OLinear"]), STYLE["OLinear"]), curve(ahead(c["forecasts"][FULL]), STYLE[FULL])], f"{d}, {name}" if i == 0 else "",
                         {"good": "gains", "bad": "loses"}[kind] if j == 0 else "", f"MSE {num(c['mse'][FULL])} / {num(c['mse']['OLinear'])}", i == 1)
    return out


def legend(entries, y):
    """line samples with names, centred under the four columns"""
    out, widths = [], [0.62 + 0.13 * len(name) + 0.6 for _, name, _ in entries]
    x = (3 * STEP_X + W - sum(widths)) / 2
    for (style, _, text), w in zip(entries, widths):
        out += [f"\\draw[{style}] ({x:.2f},{y:.2f}) -- ++(0.5,0);", f"\\node[anchor=west, text=ink, inner sep=2pt] at ({x + 0.5:.2f},{y:.2f}) {{{text}}};"]
        x += w
    return out


if len(cases) == len(CASES):
    source("cases", "\n".join(grid("typical", SHOWN)))
    source("casesparts", "\n".join(built("typical")))
    source("casesextremes", "\n".join([*extremes(), *legend([(TRUTH, "truth", "truth"), (STYLE[FULL], OURS, strong(FULL)), (STYLE["OLinear"], "OLinear", "OLinear")], -STEP_Y - 0.62)]))
    body = []
    for d, name in CASES:
        c = cases[d]
        known = [k for k in MODELS if k in c["variate_errors"]]
        for k in MODELS:
            if k in known:
                cells = [ranked(c["variate_errors"][k][m], [c["variate_errors"][o][m] for o in known]) for m in (0, 1)] + [f"{c['lowest_error'][k]:.0f}"] + [num(c["windows"][w]["mse"][k]) for w in ("typical", "good", "bad")]
                body.append((f"{d}, {name}" if k == FULL else "") + f" & {label(k)} & " + " & ".join(cells) + r" \\")
        body[-1] += r"\addlinespace[3pt]" if d != CASES[-1][0] else ""
        for w in ("good", "bad"):
            after_parts(d, w)
        for w in ("typical", "good", "bad"):
            for k in known:
                say(f"case.{d}.{w}.{k}", c["windows"][w]["mse"][k], 3)
        for k in known:
            say(f"case.{d}.first.{k}", c["lowest_error"][k])
        next_best = min((k for k in known if k != FULL), key=lambda k: c["variate_errors"][k][0])                 # over all windows
        say(f"case.{d}.next", next_best)
        say(f"case.{d}.lead", 100 * (c["variate_errors"][next_best][0] / c["variate_errors"][FULL][0] - 1), 1)
    write("tables/cases.tex", table(
        "tab:cases", "The four series of the case study: errors over all test windows, share of the windows in which a model has the lowest MSE of all models (in \\%), and MSE of the three windows that are shown.", "@{}ll cc r ccc@{}",
        r" & & \multicolumn{2}{c}{all windows} & lowest & \multicolumn{3}{c}{MSE of the window} \\" + "\n" + r"series & model & MSE & MAE & error & typical & gains & loses \\", "\n".join(body), place="!htb", size="small", sep=6))
else:
    missing.append("case studies")
if cases:
    say("case.host", "" if not HOME else " All models of this study were trained on a CPU." if len(HOME) == len(cases) else f" The models for {listed(d for d, _ in CASES if d in HOME)} were trained on a CPU.")
    gaps = listed(f"{k} on {d}" for d, some in ABSENT.items() for k in some)
    guests = {d: [k for k in cases[d]["variate_errors"] if k not in SHOWN] for d, some in ABSENT.items() if some}      # an older list of models: the windows were picked with them
    say("case.gap", (f" Still to be run: {gaps}." if gaps else "") + "".join(
        f" The windows of {d} were picked with {listed(some)} in its place, which has the lowest error in {sum(cases[d]['lowest_error'][k] for k in some):.0f}\\% of them." for d, some in guests.items() if some))
typical = lambda d: cases[d]["windows"]["typical"]
both = lambda k, d: [at[k, d, h, m] for m in ("mse", "mae") for h in horizons(d)]
CLAIMS = [
    ("ablation: on Weather the carried stream alone is worse than the reset one at every horizon, on ETTm1 it is the other way round",
     lambda: all(at["carried only", "Weather", h, "mse"] > max(1, at["reset only", "Weather", h, "mse"]) and at["reset only", "ETTm1", h, "mse"] > max(1, at["carried only", "ETTm1", h, "mse"]) for h in horizons("ETTm1"))),
    ("ablation: on ETTh2 the closed form has a lower MSE than the trained model from 192 steps on", lambda: all(at["start only", "ETTh2", h, "mse"] < 1 for h in (192, 336, 720))),
    ("ablation: the largest loss of the closed form in MAE is that on Weather, and less than one third of it remains without the selection",
     lambda: max((v, d) for (k, d, h, m), v in at.items() if k == "start only" and m == "mae")[1] == "Weather" and joint("no selection", "mae") < joint("start only", "mae") / 3),
    ("ablation: on Weather the relations lower the MSE at every horizon, more at 96 and 192 steps than at 336 and 720, and their gain in MAE falls with every longer horizon",
     lambda: (lambda a, b: min(a) > 1 and min(a[:2]) > max(a[2:]) and b == sorted(b, reverse=True))(*([at["no relations", "Weather", h, m] for h in horizons("Weather")] for m in ("mse", "mae")))),
    ("ablation: the selection lowers both errors of ETTm1 and Weather at every horizon, the MAE most at 96 steps, and raises the MSE of ETTh2 at every horizon",
     lambda: min(both("no selection", "ETTm1") + both("no selection", "Weather")) > 1 and all(max(horizons(d), key=lambda h: at["no selection", d, h, "mae"]) == 96 for d in ("ETTm1", "Weather")) and max(at["no selection", "ETTh2", h, "mse"] for h in horizons("ETTh2")) < 1),
    ("ablation: without the state, with a static scan or without rotation the errors change less than between two seeds, and on each of the six sets the MAE by about 0.5 % at most",
     lambda: all(float(V[f"abh.scan.{m}.mean"]) < float(V[f"seed.pair.{m}.mean"]) for m in ("mse", "mae")) and float(V["abo.scan.mae.set"]) <= 0.5),
    ("ablation: on the large sets the state of the layer contributes less than one quarter of what the selection does", lambda: all(abs(float(V[f"large.no state.{m}"])) < float(V[f"large.no selection.{m}"]) / 4 for m in ("mse", "mae"))),
    ("ablation: the largest change of the MSE of the large sets without the state is that on PEMS08, and over three seeds it is less than the difference between two seeds",
     lambda: max(LARGE, key=lambda t: abs(ratio(four("no state", t[0], "mse", t[1:]), four(FULL, t[0], "mse", t[1:])) - 1)) == ("PEMS08", 96) and abs(float(V["large.three.mse"])) < float(V["large.three.mse.pair"])),
    ("ablation: mirrored windows help Exchange more with every longer horizon and raise the MSE of ETTh2 at every horizon",
     lambda: (lambda v: v == sorted(v) and v[0] > 1)([at["no mirror", "Exchange", h, "mse"] for h in horizons("Exchange")]) and max(at["no mirror", "ETTh2", h, "mse"] for h in horizons("ETTh2")) < 1),
    ("ablation: selected delays and the clock change the errors of the first four sets by less than 1 %", lambda: max(abs(v - 1) for k in ("no delays", "no clock") for d in WHOLE for v in both(k, d)) < 0.01),
    ("baselines: on ECL OLinear and this model are level (both errors within 0.5 %), all others are behind",
     lambda: all(abs(mean(trained["OLinear", "ECL", 96], m) / mean(own["ECL", 96], m) - 1) < 0.005 and min(mean(trained[k, "ECL", 96], m) for k in RIVALS if k != "OLinear" and trained[k, "ECL", 96]) > 1.05 * mean(own["ECL", 96], m) for m in ("mse", "mae"))),
    ("cost: with 7 and with 21 variables a training step and a forecast of this model take longer than those of every other model, and a training step needs the least memory on all three sets",
     lambda: all(speed(FULL, d, key) > max(speed(k, d, key) for k in TIMED) for d in ("ETTm1", "Weather") for key in ("train_ms", "forecast_ms")) and all(speed(FULL, d, "train_mb") < min(speed(k, d, "train_mb") for k in TIMED) for d in EFFICIENCY)),
    ("cost: on ECL there are models that are slower than this one, and they are so in every pass, the others in none; those take less than one half of its time for a step",
     lambda: COUNT >= 3 and V["eff.slower.ECL"] != "none" and all([k for k in TIMED if passes[k, "ECL"][i][key] > passes[FULL, "ECL"][i][key]] == [k for k in TIMED if k in V["eff.slower.ECL"]] for i in range(COUNT) for key in ("train_ms", "forecast_ms"))
     and all(speed(k, "ECL", "train_ms") < 0.5 * speed(FULL, "ECL", "train_ms") for k in TIMED if k not in V["eff.slower.ECL"])),
    ("cost: on ECL this model needs fewer updates than every other model", lambda: all(UPDATES < updates(k, "ECL") for k in TIMED)),
    ("cost: on ECL updates and time of a step together are the least of all models, with the closed form about as much as for S-Mamba (within 10 %)",
     lambda: total(FULL, "ECL") < min(total(k, "ECL") for k in TIMED) and abs((total(FULL, "ECL") + speed(FULL, "ECL", "closed_s") / 60) / total("S-Mamba", "ECL") - 1) < 0.1),
    ("cost: fewer parameters than OLinear and S-Mamba on all three sets, TimeMixer has the fewest of all models",
     lambda: all(speed(k, d, "params") > speed(FULL, d, "params") for k in ("OLinear", "S-Mamba") for d in EFFICIENCY) and all(speed("TimeMixer", d, "params") < speed(k, d, "params") for k in (FULL, *TIMED) if k != "TimeMixer" for d in EFFICIENCY)),
    ("baselines: at 96 steps no baseline has a lower MSE than this model on ETTm1, ETTm2 and Weather, on ECL only OLinear, on Exchange only PatchTST; the original DLinear is better than all of them there",
     lambda: better == {"ETTm1": [], "ETTm2": [], "Weather": [], "Exchange": ["PatchTST"], "ECL": ["OLinear"]} and mean(trained["DLinear-raw", "Exchange", 96], "mse") < min(mean(trained[k, "Exchange", 96], "mse") for k in RIVALS)),
    ("robustness: on ETTm1 and ETTm2 this model has the lowest MSE and MAE at every level, averaged over the horizons; the exceptions are the MSE of ETTm2 on clean windows and with 10 % missing values",
     lambda: {(d, *level, m) for d in ("ETTm1", "ETTm2") for level in LEVELS for m in ("mse", "mae") if hurt(FULL, d, *level, m) >= min(hurt(k, d, *level, m) for k in RIVALS)} == {("ETTm2", "clean", 0.0, "mse"), ("ETTm2", "missing", 0.1, "mse")}),
    ("robustness: on clean windows OLinear is level with this model on ETTm2 (both errors within 0.5 %) and at most 2 % behind on ETTm1",
     lambda: (lambda lead: all(abs(v) < 0.5 if d == "ETTm2" else 0 < v < 2 for (d, _), v in lead.items()))(
         {(d, m): 100 * (hurt("OLinear", d, "clean", 0.0, m) / hurt(FULL, d, "clean", 0.0, m) - 1) for d in ("ETTm1", "ETTm2") for m in ("mse", "mae")})),
    ("robustness: on ETTm1 and ETTm2 the lead over OLinear is larger under the strongest noise, with most missing values and under most spikes than on clean windows",
     lambda: all(ratio(hurt(FULL, d, *level, m), hurt("OLinear", d, *level, m)) < ratio(hurt(FULL, d, "clean", 0.0, m), hurt("OLinear", d, "clean", 0.0, m))
                 for d in ("ETTm1", "ETTm2") for level in (("noise", 0.5), ("missing", 0.5), ("spikes", 0.05)) for m in ("mse", "mae"))),
    ("robustness: at a single horizon only OLinear is ever better by more than 0.2 %, only on ETTm2 from 192 steps on (clean) and at 336 and 720 steps, and not under noise of 0.5 or spikes; CMamba is lower by less than 0.2 % on ETTm2 at 720 steps without or with the weakest noise",
     lambda: (lambda worse: {k[-1] for k in worse} == {"OLinear", "CMamba"} and {k[:2] for k in worse if k[2] != "clean"} == {("ETTm2", 336), ("ETTm2", 720)} and {k[:2] for k in worse if k[2] == "clean"} <= {("ETTm2", 192), ("ETTm2", 336), ("ETTm2", 720)}
              and not any(k[2] == "spikes" or k[2:4] == ("noise", 0.5) for k in worse) and all(v < 1.002 and k[:2] == ("ETTm2", 720) and k[2:4] in (("clean", 0.0), ("noise", 0.1)) for k, v in worse.items() if k[-1] == "CMamba"))({k: v for k, v in behind.items() if v > 1})),
    ("robustness: on Weather the three models with the lowest error on clean windows are this one, CMamba and OLinear, and they are the three that lose most under strong noise", lambda: {frozenset(sorted(MODELS, key=key)[:3]) for key in (
        lambda k: hurt(k, "Weather", "clean", 0.0, "mse"), lambda k: -hurt(k, "Weather", "noise", 0.5, "mse") / hurt(k, "Weather", "clean", 0.0, "mse"))} == {frozenset((FULL, "CMamba", "OLinear"))}),
    ("robustness: on Weather this model is the best up to noise of 0.1 and with missing values, and the last but one at 0.5, before OLinear", lambda: all(hurt(FULL, "Weather", *level, "mse") < min(hurt(k, "Weather", *level, "mse") for k in RIVALS)
        for level in LEVELS if level[0] in ("clean", "missing") or level == ("noise", 0.1)) and sorted(MODELS, key=lambda k: hurt(k, "Weather", "noise", 0.5, "mse"))[-2:] == [FULL, "OLinear"]),
    ("robustness: on Weather spikes in 5 % of the values hurt only OLinear more than this model",
     lambda: float(V["rob.Weather.spikes.most"]) < float(V[f"rob.{FULL}.Weather.spikes.0.05.mse"]) < float(V["rob.OLinear.Weather.spikes.0.05.mse"])),
    ("robustness: on Weather the free response passes on more than one half of the noise, the relations more than one quarter", lambda: float(V["rob.share.free response.Weather"]) > 50 and float(V["rob.share.relations.Weather"]) > 25),
    ("robustness: with the same noise in temperature and potential temperature the error of the wind speed rises by less than one fifth", lambda: wind[2] - wind[0] < 0.2 * (wind[1] - wind[0])),
    ("robustness: the rise of the MSE on Weather is the mean squared change of the forecast (within 5 %)", lambda: abs(statistics.mean(sum(v) for v in zip(*passed["Weather"].values())) / (statistics.mean(each[FULL, "noise"][0]["mse"]) - statistics.mean(each[FULL, "clean"][0]["mse"])) - 1) < 0.05),
    ("sensitivity: the default is within 1 % of the best value in every case for the MSE", lambda: all(near["mse"])),
    ("sensitivity: Weather and ETTm1 react most, and among the five sets their MAE at 96 steps rises most without the selection",
     lambda: all(max(abs(r - 1) for (p, v, d, m), r in moved.items() if d == lively) > float(V["sens.calm"]) / 100 for lively in LIVELY)
     and set(sorted(SENSITIVE, key=lambda d: -ratio(four("no selection", d, "mae", (96,)), four(FULL, d, "mae", (96,))))[:2]) == set(LIVELY)),
    ("sensitivity: with 64 channels or with two to four layers both errors of ETTm1 and Weather are lower", lambda: all(moved[p, v, d, m] < 1 for p, v in MORE for d in LIVELY for m in ("mse", "mae"))),
    ("sensitivity: of all changes, four layers lower the MSE over the five sets most, and it falls on the validation parts as well",
     lambda: min(validated, key=lambda k: spread[(*k, "mse")]) == BEST and validated[BEST] < 0),
    ("sensitivity: the largest change of the MSE is that of the smallest learning rate on Weather, where the last epoch is the best one of both streams with every seed",
     lambda: max((k for k in moved if k[3] == "mse"), key=lambda k: abs(moved[k] - 1)) == ("lr", 0.00025, "Weather", "mse") and all(varied["lr=0.00025", "Weather"][s]["epoch"] == [6, 6] for s in SEEDS)),
    ("sensitivity: fewer mirrored windows lower both errors of ETTm1, and 100 of them raise both errors of Exchange",
     lambda: all(moved["mirrored", v, "ETTm1", m] < 1 for v in (100, 300) for m in ("mse", "mae")) and all(moved["mirrored", 100, "Exchange", m] > 1 for m in ("mse", "mae"))),
    ("sensitivity: two candidate leaders change no error by more than 1 %", lambda: all(abs(r - 1) < 0.01 for (p, v, d, m), r in moved.items() if p == "leaders")),
    ("cases: this model has the lowest MSE over all windows of every series; the next one is OLinear, on Exchange iTransformer; the MAE of OLinear on ETTm1 is level (within 0.5 %)",
     lambda: len(cases) == len(CASES) and all(min(c["variate_errors"], key=lambda k: c["variate_errors"][k][0]) == FULL for c in cases.values()) and all(V[f"case.{d}.next"] == ("iTransformer" if d == "Exchange" else "OLinear") for d in cases)
     and abs(cases["ETTm1"]["variate_errors"]["OLinear"][1] / cases["ETTm1"]["variate_errors"][FULL][1] - 1) < 0.005),
    ("cases: it has the lowest error of the five models more often than by chance on every series, but iTransformer more often on Exchange",
     lambda: len(cases) == len(CASES) and all(c["lowest_error"][FULL] > 100 / len(c["variate_errors"]) for c in cases.values()) and cases["Exchange"]["lowest_error"]["iTransformer"] > cases["Exchange"]["lowest_error"][FULL]),
    ("cases: in the typical window of Exchange this model and OLinear are level and the best; on ETTm1 it is third behind CMamba and OLinear, on ECL only S-Mamba is worse, on ETTm2 it is the worst",
     lambda: (lambda order, mse: order("Exchange")[:2] in ([FULL, "OLinear"], ["OLinear", FULL]) and abs(mse("Exchange")["OLinear"] / mse("Exchange")[FULL] - 1) < 0.01 and order("ETTm1")[:3] == ["CMamba", "OLinear", FULL] and order("ECL")[-2:] == [FULL, "S-Mamba"]
              and order("ETTm2")[-1] == FULL)(lambda d: sorted((k for k in SHOWN if k in typical(d)["mse"]), key=lambda k: typical(d)["mse"][k]), lambda d: typical(d)["mse"])),
    ("cases: in the typical window of ETTm2 the oil does not become colder than at the origin, all models but iTransformer expect a fall by more than 1.5 degrees, and this one the largest",
     lambda: (lambda w: min(w["truth"]) > w["window"][-1] - 0.05 and sorted((min(w["forecasts"][k]) - w["window"][-1], k) for k in SHOWN)[0][1] == FULL
              and [k for k in SHOWN if min(w["forecasts"][k]) > w["window"][-1] - 1.5] == ["iTransformer"])(typical("ETTm2"))),
    ("cases: in the typical window of Exchange no model foresees one quarter of the fall", lambda: (lambda w: all(w["window"][-1] - min(v) < 0.25 * (w["window"][-1] - min(w["truth"])) for v in w["forecasts"].values()))(typical("Exchange"))),
    ("cases: calendar and free response raise the error of the typical window of ETTm2 and lower those of ETTm1 and ECL, where relations and selection do not help",
     lambda: stage["ETTm2", "typical", "level"] < stage["ETTm2", "typical", "calendar"] < stage["ETTm2", "typical", "free response"]
     and all(stage[d, "typical", "level"] > stage[d, "typical", "calendar"] > stage[d, "typical", "free response"] < min(stage[d, "typical", "relations"], stage[d, "typical", "selection"]) for d in ("ETTm1", "ECL"))),
    ("cases: the calendar contributes nothing to the exchange rate, and the free response brings the forecast from the mean of the window close to the last value",
     lambda: (lambda w, std: max(abs(v) for v in w["parts"]["calendar"]) < 0.01 * std and max(abs(a + b + c - w["window"][-1]) for a, b, c in zip(*(w["parts"][t] for t in TERMS[:3]))) < 0.2 * abs(w["parts"]["level"][0] - w["window"][-1]))(typical("Exchange"), cases["Exchange"]["std"])),
    ("cases: the lost window of ETTm2 lies about half a day before the typical one; this model expects the oil to become at least 3 degrees warmer than it does, and its calendar and free response raise the error there as well",
     lambda: (lambda w: 40 <= typical("ETTm2")["start"] - w["start"] <= 56 and max(w["forecasts"][FULL]) > max(w["truth"]) + 3)(cases["ETTm2"]["windows"]["bad"]) and stage["ETTm2", "bad", "level"] < stage["ETTm2", "bad", "calendar"] < stage["ETTm2", "bad", "free response"]),
    ("cost: between 10 and 400 variables the time of a training step and of a forecast of this model changes by less than 5 %, and beyond 100 variables it grows more slowly than that of every other model",
     lambda: all(max(v) < 1.05 * min(v) for v in ([grown[FULL, n][key] for n in SOME] for key in ("train_ms", "forecast_ms"))) and all(float(V["scale.power.T-Mamba"]) < float(V[f"scale.power.{k}"]) for k in GROWN)),
    ("cost: with 862 variables OLinear and S-Mamba are faster, iTransformer, TimeMixer and PatchTST slower; of all others the time of S-Mamba grows most slowly",
     lambda: all((grown[k, 862]["train_ms"] < grown[FULL, 862]["train_ms"]) == (k in ("OLinear", "S-Mamba")) for k in GROWN if k != "CMamba") and V["scale.power.who"] == "S-Mamba"),
]
