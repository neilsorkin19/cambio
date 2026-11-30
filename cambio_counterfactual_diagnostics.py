"""Check call-vs-wait utility in interpretable groups on separate game seeds."""

import csv
from pathlib import Path
import numpy as np
from cambio_counterfactual import fixture_set, gather

OWN_ESTIMATE = 6
OWN_UNKNOWNS = 8
PROJECTED_LEAD = 35
PROJECTED_TOP = 36

groups = {
    "game near end, projected lead of 15+": lambda x: x[PROJECTED_TOP] >= 100 and x[PROJECTED_LEAD] >= 15,
    "game near end, projected lead under 15": lambda x: x[PROJECTED_TOP] >= 100 and 0 <= x[PROJECTED_LEAD] < 15,
    "game near end, behind in projected total": lambda x: x[PROJECTED_TOP] >= 100 and x[PROJECTED_LEAD] < 0,
    "not near end, no own unknowns, own estimate at most 6": lambda x: x[PROJECTED_TOP] < 100 and x[OWN_UNKNOWNS] == 0 and x[OWN_ESTIMATE] <= 6,
    "not near end, at least one own unknown, own estimate at most 6": lambda x: x[PROJECTED_TOP] < 100 and x[OWN_UNKNOWNS] > 0 and x[OWN_ESTIMATE] <= 6,
    "not near end, no own unknowns, own estimate 6 through 10": lambda x: x[PROJECTED_TOP] < 100 and x[OWN_UNKNOWNS] == 0 and 6 < x[OWN_ESTIMATE] <= 10,
    "not near end, at least one own unknown, own estimate 6 through 10": lambda x: x[PROJECTED_TOP] < 100 and x[OWN_UNKNOWNS] > 0 and 6 < x[OWN_ESTIMATE] <= 10,
}
def main():
    sums = {g:[] for g in groups}
    for fixtures in fixture_set(96, 6119212):
        rows = gather(fixtures)
        for label, criteria in groups.items():
            vals = [y for x,y in rows if criteria(x)]
            sums[label].append([sum(vals), len(vals)])
    pool = np.random.default_rng(6119212).integers(0,96, size=(2400,96))
    output = []
    for label, games in sums.items():
        arr = np.asarray(games)
        nobs, count = arr.sum(axis=0)
        counts = arr[pool].sum(axis=1)
        low, high = np.quantile(counts[:,0]/np.maximum(1,counts[:,1]), (.025,.975))
        output.append(dict(condition=label, n=int(count), estimate=nobs/count if count else 0, lo=low, hi=high))
    with Path("cambio_counterfactual_results/decision_diagnostics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print(output)


if __name__ == "__main__":
    main()
