"""Published results with a look-back of 96 steps: test MSE and MAE averaged over the four horizons (96 to 720 steps, PEMS
12 to 96).  None was rerun.  `source` names the table the numbers were copied from.  `checked` says how: "table" = read off
that table while this draft was written; "companion" = taken over from tables/src/reported.py of the companion paper
repository, where they were copied from the named table, and only checked in part here; "search" = quoted by a search engine
from the named paper, which could not be opened itself.  Check the last two kinds again before submission.  PEMS03 and PEMS07
were added later and are "companion" for every model: OLinear and TimeMixer++ from OLinear, Tables 1 and 15, GTR and S-Mamba from GTR,
Tables 1 and 2.
"""

NAMES = ("ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Exchange", "ECL", "Traffic", "Solar", "PEMS03", "PEMS04", "PEMS07", "PEMS08")


def rows(*pairs):
    return {name: pair for name, pair in zip(NAMES, pairs) if pair is not None}


# (label, citation key, venue, source, checked, {data set: (MSE, MAE)})
BASELINES = [
    # Exchange, PEMS03, PEMS04 and PEMS07 could not be found in the same way
    ("vLinear", "vlinear2026", "arXiv'26", "vLinear (arXiv 2601.13768), main table", "search", rows(
        (0.416, 0.420), (0.358, 0.385), (0.369, 0.378), (0.268, 0.310), (0.233, 0.256), None, (0.153, 0.245),
        (0.440, 0.252), (0.209, 0.226), None, None, None, (0.111, 0.195))),
    ("OLinear", "yue2025olinear", "NeurIPS'25", "OLinear (arXiv 2505.08550), Tables 1 and 15", "table", rows(
        (0.424, 0.424), (0.367, 0.388), (0.374, 0.377), (0.270, 0.313), (0.237, 0.260), (0.355, 0.399), (0.159, 0.248),
        (0.451, 0.247), (0.215, 0.217), (0.095, 0.199), (0.091, 0.190), (0.077, 0.164), (0.113, 0.194))),
    # ECL and PEMS04 also agree with the poster in the official repository (macovaseas/GTR, assets/poster.png)
    ("GTR", "cao2026gtr", "ICLR'26", "GTR (arXiv 2602.10847), Tables 1 and 2", "companion", rows(
        (0.439, 0.434), (0.372, 0.400), (0.367, 0.389), (0.268, 0.315), (0.239, 0.268), None, (0.166, 0.260),
        (0.470, 0.280), (0.194, 0.245), (0.087, 0.189), (0.087, 0.189), (0.076, 0.169), (0.142, 0.222))),
    ("TimeFilter", "hu2025timefilter", "ICML'25", "TimeFilter (PMLR 267, arXiv 2501.13041), Tables 1 and 8", "table", rows(
        (0.420, 0.428), (0.364, 0.397), (0.377, 0.393), (0.272, 0.321), (0.239, 0.269), None, (0.158, 0.256),
        (0.407, 0.268), (0.223, 0.250), None, None, None, None)),
    ("TimeMixer++", "wang2025timemixerpp", "ICLR'25", "OLinear (arXiv 2505.08550), Tables 1 and 15", "table", rows(
        (0.419, 0.432), (0.339, 0.380), (0.369, 0.378), (0.269, 0.320), (0.226, 0.262), (0.357, 0.409), (0.165, 0.253),
        (0.416, 0.264), (0.203, 0.258), (0.165, 0.263), (0.136, 0.251), (0.152, 0.258), (0.200, 0.279))),
    ("TimePro", "ma2025timepro", "ICML'25", "TimePro (arXiv 2505.20774), Table 2", "table", rows(
        (0.438, 0.438), (0.377, 0.403), (0.391, 0.400), (0.281, 0.326), (0.251, 0.276), (0.352, 0.399), (0.169, 0.262),
        None, (0.232, 0.266), None, None, None, None)),
    ("S-Mamba", "wang2025smamba", "2025", "S-Mamba (arXiv 2403.11144), Tables 2 to 4", "table", rows(
        (0.455, 0.450), (0.381, 0.405), (0.398, 0.405), (0.288, 0.332), (0.251, 0.276), (0.367, 0.408), (0.170, 0.265),
        (0.414, 0.276), (0.240, 0.273), (0.122, 0.228), (0.103, 0.211), (0.089, 0.188), (0.148, 0.224))),
]
