"""Paired reuse of the paid S0 local messages on fixed, exogenous schedules.

Counts are computed backwards from the readout. A separate forward scalar
pass uses reciprocal counts at the sender. The full-source comparator uses
the same immutable signed factors. No additional LLM calls or tuned labels.
"""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.bounded_sources import WEIGHTS, probabilities, decision, LABELS
from experiments.provenance_control import directed
from sedmp.types import tv

OUT = ROOT / "results/graph_replay"
S0 = ROOT / "results/scifact_s0/analysis.json"
CLASSES = ("CONTRADICT", "NOT_ENOUGH_INFO", "SUPPORT")
MODES = ("raw", "tempered", "preweighted", "unique", "full")


def parents(edges, edge, extrinsic):
    i, j = edge
    return tuple((k, l) for k, l in edges if l == i and (not extrinsic or k != j))


def counts(n, edges, batches, extrinsic=True, root=0):
    """Adjoint of a linear cache-overwrite operation, including partial rounds."""
    multiplicity = [int(i == root) for i in range(n)]
    pending = {edge: int(edge[1] == root) for edge in edges}
    for batch in reversed(batches):
        if len(set(batch)) != len(batch):
            raise ValueError("duplicate edge in simultaneous write")
        # Cancel gradients to the old values overwritten at this update.
        before = pending.copy()
        for e in batch:
            before[e] = 0
        for e in batch:
            multiplicity[e[0]] += pending[e]
            for f in parents(edges, e, extrinsic):
                before[f] += pending[e]
        pending = before
    return tuple(multiplicity)


def forward(x, edges, batches, extrinsic=True, root=0):
    cache = dict.fromkeys(edges, 0.)
    allowed = {e: parents(edges, e, extrinsic) for e in edges}
    for batch in batches:
        update = {e: x[e[0]] + math.fsum(cache[f] for f in allowed[e]) for e in batch}
        cache.update(update)
    return x[root] + math.fsum(v for (i, j), v in cache.items() if j == root)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spec():
    return dict(sample="24 S0 training claims. Secondary exploratory, no holdout.",
                hypotheses=["With 24 sends, raw extrinsic increases mean confidence on cycles and dense graphs.",
                            "Source preweighting matches the full-source distribution at complete coverage.",
                            "Check sign of Brier change rather than assuming sharpening increases error."],
                graphs=["chain","cycle","dense"], sends=24, order_seed=410, tolerance=1e-10,
                placement="all 24 permutations of the four factors, averaged within claim",
                schedules=["sync","layered"], protocols=["extrinsic","inclusive"],
                formulas="Frozen S0 factors w_j*(p_S-p_C) and logits (-3s,1.2,3s). "
                         "Tempered multiplies s by #visible / sum(counts). "
                         "Preweighted divides each visible source factor by its multiplicity before sending.",
                readout="a0. Mean max confidence, 3-class Brier sum, accuracy, log loss, TV to full.",
                s0_sha=sha(S0), implementation=sha(Path(__file__)),
                fusion=sha(ROOT / "experiments/bounded_sources.py"),
                graphs_code=sha(ROOT / "experiments/provenance_control.py"))


def run():
    design = json.loads((OUT/"design.json").read_bytes())
    if spec() != design:
        raise RuntimeError("design mismatch")
    s0 = json.loads(S0.read_bytes())
    if (not s0["audit"]["ok"] or s0["total"]["mixed"] or s0["total"]["invalid"]
            or s0["total"]["cases"] != 24):
        raise RuntimeError("unexpected S0 data")
    summary = []
    per_claim = []
    tolerance = design["tolerance"]
    max_error = 0.
    for graph, mode, protocol in itertools.product(design["graphs"], design["schedules"], design["protocols"]):
        edges = list(directed(graph))
        random.Random(design["order_seed"]).shuffle(edges)
        full_round = [edges] if mode == "sync" else [[e] for e in edges]
        batches = full_round * (design["sends"] // len(edges))
        ext = protocol == "extrinsic"
        c = counts(4, edges, batches, ext)
        if min(c) < 1 or sum(map(len, batches)) != design["sends"]:
            raise RuntimeError("incomplete coverage or cost")
        ident = dict(graph=graph, schedule=mode, protocol=protocol)
        start = len(per_claim)
        for row in s0["rows"]:
            y = CLASSES.index(row["truth"])
            encoded = [row["raw"][f"r{j}"]["probs"] for j in range(4)]
            factors = [w*(p[2]-p[0]) for w,p in zip(WEIGHTS, encoded)]
            exact = math.fsum(factors)
            full = probabilities(exact)
            if tv(full, row["methods"]["prefix4"]["probs"]) > tolerance:
                raise RuntimeError("S0 full score mismatch")
            totals = {m:[] for m in MODES}
            for x in itertools.permutations(factors):
                raw = forward(x, edges, batches, ext)
                corrected = forward([a/k for a,k in zip(x,c)], edges, batches, ext)
                unique = math.fsum(a for a,k in zip(x,c) if k)
                err = max(abs(raw-math.fsum(a*k for a,k in zip(x,c))), abs(corrected-unique))
                max_error = max(max_error, err)
                if err > tolerance:
                    raise RuntimeError("forward/reverse mismatch")
                for method, score in zip(MODES, (raw, raw*4/sum(c), corrected, unique, exact)):
                    # Resolve mathematical boundary ties to neutral, suppressing roundoff.
                    if abs(abs(score)-.4) < 1e-12:
                        score = math.copysign(.4,score)
                    probs = probabilities(score)
                    totals[method].append(dict(confidence=max(probs), log_loss=-math.log(probs[y]),
                        accuracy=int(decision(score)==LABELS[y]), tv=tv(probs,full),
                        brier=math.fsum((p-int(i==y))**2 for i,p in enumerate(probs))))
            for method, samples in totals.items():
                per_claim.append(dict(**ident, case=row["case"], method=method,
                    **{k:math.fsum(s[k] for s in samples)/len(samples) for k in samples[0]}))
        for method in MODES:
            group = [r for r in per_claim[start:] if r["method"]==method]
            summary.append(dict(**ident, method=method, counts=c,
                **{k:math.fsum(r[k] for r in group)/len(group)
                   for k in ("accuracy","brier","confidence","log_loss","tv")}))
    with (OUT/"analysis.json").open("x",encoding="utf8") as f:
        json.dump(dict(spec=design,summary=summary,max_error=max_error,per_claim=per_claim),
                  f,indent=2,allow_nan=False)
    for r in summary:
        if r["protocol"]=="extrinsic" and r["method"] in ("raw","tempered","preweighted"):
            print(r["graph"],r["schedule"],r["counts"],r["method"],
                  *(round(r[k],5) for k in ("accuracy","brier","confidence","log_loss","tv")))
    print("max error",max_error)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action",choices=["freeze","run"])
    if ap.parse_args().action == "freeze":
        OUT.mkdir(exist_ok=True)
        with (OUT/"design.json").open("x",encoding="utf8") as f:
            json.dump(spec(),f,indent=2)
    else:
        run()
