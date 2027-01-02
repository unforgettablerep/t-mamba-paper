"""What make_tables.py and studies.py share: reading the records, means over the seeds, the format of numbers and tables."""
import collections
import json
import math
import os
import statistics

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
METHOD, PEND, FULL = r"\model{}", r"\pend", "T-Mamba"
OURS = "Ours"                                                            # the name of this model in every figure
missing = []
CPU = set()                                                              # the .json files that were read from results/cpu, because there are no records from a GPU


def on_gpu(name):
    """are there records from a GPU?  They are in results/, those that exist only from a CPU in results/cpu/"""
    return any(os.path.exists(os.path.join(ROOT, "results", name + kind)) for kind in (".jsonl", ".json"))


def _open(name):
    for folder in ("results", os.path.join("results", "cpu")):
        if os.path.exists(os.path.join(ROOT, folder, name)):
            if folder != "results":
                CPU.add(name.split(".")[0])
            return open(os.path.join(ROOT, folder, name))
    missing.append("file " + name.split(".")[0])
    return None


def load(name):
    f = _open(name + ".jsonl")
    if f is None:
        return []
    with f:
        return [json.loads(line) for line in f]


def merged(*names):
    """The records of several files, those from a CPU first: index() puts a run on a GPU in the place of the same run on a CPU.  cpu: where a record comes from"""
    out = []
    for folder in (os.path.join("results", "cpu"), "results"):
        for path in (os.path.join(ROOT, folder, name + ".jsonl") for name in names):
            if os.path.exists(path):
                with open(path) as f:
                    out += [dict(json.loads(line), cpu=folder != "results") for line in f]
    return out


def from_cpu(groups):
    """does a run of these {seed: run} come from a CPU?"""
    return any(run["cpu"] for runs in groups for run in runs.values())


def read(name, complete=lambda content: True):
    """a .json file; one from a GPU that is not complete counts only if there is none from a CPU"""
    f = _open(name + ".json")
    if f is None:
        return None
    with f:
        content = json.load(f)
    other = os.path.join(ROOT, "results", "cpu", name + ".json")
    if name not in CPU and not complete(content) and os.path.exists(other):
        CPU.add(name)
        with open(other) as f:
            return json.load(f)
    return content


def listed(some):
    """a, b and c"""
    some = list(some)
    return ", ".join(some[:-1]) + " and " * (len(some) > 1) + "".join(some[-1:])


def shown(name):
    """the name of a model in a figure"""
    return OURS if name == FULL else name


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


def rounded(value, digits=3):
    """A value half way between two goes away from zero: the records have four decimals, and the representation of a mean like 0.3675 must not decide"""
    return round(value + math.copysign(1e-9, value), digits)


def num(value, digits=3):
    return PEND if value is None else f"{rounded(value, digits):.{digits}f}"


def pct(value, digits=0):
    return num(value, digits).replace("-", "$-$")


def signed(value, digits=1):
    if value is None or rounded(value, digits) == 0:                    # neither -0.0 nor +0.0
        return PEND if value is None else f"{0:.{digits}f}"
    return ("$-$" if value < 0 else "$+$") + num(abs(value), digits)


def write(path, text):
    with open(os.path.join(ROOT, path), "w") as f:
        f.write("% written by tables/src/make_tables.py, do not edit\n" + text.strip() + "\n")


def table(label, caption, columns, head, body, wide=False, size="small", sep=None, note="", place="t"):
    star = "*" if wide else ""
    gap = "" if sep is None else f"\\setlength{{\\tabcolsep}}{{{sep}pt}}\n"
    return (f"\\begin{{table{star}}}[{place}]\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\begin{{center}}\n\\begin{{{size}}}\n{gap}"
            f"\\begin{{tabular}}{{{columns}}}\n\\toprule\n{head}\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
            f"\\end{{{size}}}\n\\end{{center}}\n{note}\\end{{table{star}}}")


V = {}                                                                   # the numbers of the text


def say(key, value, digits=0):
    if value is None:
        missing.append("number " + key)
    V[key] = value if isinstance(value, str) else num(value, digits)


def ranked(value, others, digits=3, second=True):
    """bold: best of the column, underlined: second"""
    if value is None:
        return PEND
    order = sorted({rounded(o, digits) for o in others if o is not None})
    text, value = num(value, digits), rounded(value, digits)
    return f"\\best{{{text}}}" if value == order[0] else f"\\second{{{text}}}" if second and len(order) > 1 and value == order[1] else text


WORDS = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen"]
