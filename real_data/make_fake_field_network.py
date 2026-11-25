#!/usr/bin/env python3
"""Synthetic village network with the Cai et al. design (round x session randomized within village) for smoke-testing
field_benchmark.py, including the conditional randomization test. True spillover for simple-session households:
m_0(g) = 0.25 + 0.35 g, so m_0(0.4) - m_0(0) = 0.14."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(11)
hh, links, rows = [], [], []
hid = 0
for v in range(150):
    n = int(rng.integers(16, 28))
    ids = np.arange(hid, hid + n); hid += n
    grp = rng.permutation(np.arange(n) % 4)          # 4 equal groups: (round, session) completely randomized in village
    delay, intensive = (grp >= 2).astype(int), (grp % 2).astype(int)
    for i, h in enumerate(ids):
        hh.append(dict(hh_id=int(h), village=v, delay=int(delay[i]), intensive=int(intensive[i])))
    for i, h in enumerate(ids):
        if delay[i] != 1:
            continue
        k = 5 if rng.random() < 0.8 else int(rng.integers(1, 5))
        fr = rng.choice(np.delete(ids, i), size=k, replace=False)
        links += [dict(hh_id=int(h), friend_id=int(f)) for f in fr]
        npre = sum(1 for f in fr if delay[f - ids[0]] == 0 and intensive[f - ids[0]] == 1)
        g = npre / k
        age, area, male = rng.normal(50, 10), rng.gamma(2, 3), int(rng.random() < .9)
        p = 0.25 + 0.35 * g + 0.1 * intensive[i] - 0.15 * intensive[i] * g + 0.004 * (age - 50) + 0.005 * area
        rows.append(dict(id=int(h), village=v, network_obs=k, frac=g, intensive=int(intensive[i]), delay=1,
                         age=age, area=area, male=male, takeup=int(rng.random() < np.clip(p, .02, .98))))
pd.DataFrame(hh).to_csv(out / "households.csv", index=False)
pd.DataFrame(links).to_csv(out / "links.csv", index=False)
pd.DataFrame(rows).to_csv(out / "analysis.csv", index=False)
print(len(hh), "households,", len(rows), "focal,", len(links), "links")
