"""Alternative endpoints from archived trajectories and optional source coverage audit."""
import json
from itertools import combinations
from pathlib import Path
import pandas as pd
import numpy as np
from dense_block_campaign import FAMILIES
from dense_block_h1 import build_block, drop_censored, SOURCE
from summarize_crossed_auxiliary import BUDGETS, BASE
from revision_stats import summary


def endpoints():
    rows = []
    for family, budgets in BUDGETS.items():
        block, _ = build_block(FAMILIES[family])
        targets = list(FAMILIES[family].values())
        pool, _ = drop_censored(block, targets, verbose=False)
        cases = sorted((BASE/"full"/family).glob("*.json"))
        if len(cases) != 128:
            raise ValueError(family)
        for path in cases:
            case = json.loads(path.read_text())
            y = pool[case["target"]].to_numpy()
            for b in budgets:
                values = {}
                for arm in ("MM","MP","PM","PP"):
                    selected = y[case["sequential"][arm]["selected"][:b]]
                    v = []
                    for k in (5,10,20):
                        cut = np.sort(y)[-k]
                        share = (k-(y>cut).sum())/(y==cut).sum()
                        v.append(100*((selected>cut).sum()+share*(selected==cut).sum())/k)
                    values[arm] = np.array(v+[selected.max()])
                d = values["MM"]-values["PP"]
                ix = values["MM"]-values["MP"]-values["PM"]+values["PP"]
                for label, contrast in (("C1",d),("C2",ix)):
                    rows.append([family,label,*contrast])
    table = pd.DataFrame(rows, columns=["family","contrast","r5","r10","r20","best"])
    means = table.groupby(["contrast","family"]).mean()
    for label in ("C1","C2"):
        for metric, series in means.loc[label].items():
            print(label, metric, json.dumps(summary(series.to_numpy())))
    return means


def coverage(source=SOURCE):
    mapping = {key: t for f in BUDGETS for key,t in FAMILIES[f].items()}
    chunks = pd.read_csv(source, usecols=["X1","ID2","Y"], chunksize=100000)
    df = pd.concat([c[c.ID2.isin(mapping)] for c in chunks]).dropna()
    df = df[(df.Y>0)&(df.Y<1e9)].copy()
    df["p"] = 9-np.log10(df.Y)
    wide = df.groupby(["X1","ID2"]).p.median().unstack().rename(columns=mapping)
    rows = []
    for family in BUDGETS:
        targets = list(FAMILIES[family].values())
        block, _ = build_block(FAMILIES[family])
        complete = wide[targets].dropna()
        expected = block.set_index("smiles")[targets].sort_index()
        pd.testing.assert_frame_equal(complete.sort_index(), expected, check_names=False,
                                      check_exact=False, atol=1e-7, rtol=1e-7)
        filtered, _ = drop_censored(block, targets, verbose=False)
        for a,b in combinations(targets,2):
            for name, data in (("pair",wide),("four",complete),("filtered",filtered)):
                pair = data[[a,b]].dropna()
                rows.append([family,a,b,name,len(pair),pair[a].corr(pair[b],method="spearman")])
    return pd.DataFrame(rows, columns=["family","a","b","sample","n","rho"])


if __name__ == "__main__":
    print(coverage().to_csv(index=False))
