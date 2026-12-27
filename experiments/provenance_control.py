"""Finite-population control for source reuse in binary message passing.

Run from the project root with Python -B. 'freeze' writes a design before any outcomes
are computed. 'run' verifies the seal, enumerates all observations, and writes
new files exclusively to results/provenance_control. No model or network.

With prior odds one and independent sensors given H, the log posterior odds
are the sum of the individual log likelihood ratios. A scalar message can be
represented by its path counts multiplying these ratios. Counts here are for
auditing only. Source-aware messages actually carry a map from immutable source
IDs to local factors. Combining maps by union is equivalent to capping each
count at one, including when a source returns to its origin.
"""
import argparse
import csv
from datetime import datetime, timezone
from fractions import Fraction
from functools import lru_cache
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sedmp.data import links_for

OUT = ROOT / "results/provenance_control"
N = 4
TOPOLOGIES = ("chain", "cycle", "dense")
PROFILES = {"homogeneous": (70,) * N, "heterogeneous": (60, 67, 78, 90)}
ROUNDS = 6
PRIMARY = 4
MATCHED_SENDS = 24
PROTOCOLS = ("inclusive", "extrinsic", "inclusive_unique", "extrinsic_unique",
             "inclusive_tempered", "extrinsic_tempered")
METRICS = ("log_loss", "brier", "accuracy", "tie_probability", "confidence",
           "posterior_mae", "calibration_l1", "coverage_log_gap", "reuse_log_gap",
           "coverage_brier_gap", "reuse_brier_gap")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def design():
    return {
        "hypotheses": [
            "H1: extrinsic equals central on a chain after 3 rounds.",
            "H2: by round 4 extrinsic has positive log regret on cycle and dense graphs.",
            "H3: either source-union protocol matches central once all sensors arrive.",
            "H4: scalar path-count temperature leaves positive log regret at round 4 "
            "for extrinsic on the heterogeneous cycle and dense graph."],
        "tolerance": 1e-10, "nodes": N, "readout": "a0",
        "topologies": list(TOPOLOGIES), "rounds_inclusive": [0, ROUNDS],
        "primary_round": PRIMARY, "secondary_messages_per_graph": MATCHED_SENDS,
        "profiles_percent": {k: list(v) for k, v in PROFILES.items()},
        "assignments": "All unique reliability placements with equal weight, known to inference.",
        "law": "H ~ Bernoulli(0.5). Four sensors X_i conditionally independent given H, "
               "P(X_i=H | H)=r_i. Exact integration over both H and all 16 X vectors.",
        "protocols": [*PROTOCOLS, "central"],
        "communication": "Synchronous updates from empty messages. One packet per directed edge "
                         "per round. Central sees all observations immediately, is an oracle "
                         "reference outside the matched communication budget. Payload counts "
                         "are scalar factors, excluding IDs, framing, and compression.",
        "tempering": "Readout-only positive multiplier = unique visible sources / total path mass. "
                     "Computed from topology and round alone. No fitted parameters.",
        "metrics": list(METRICS), "log_base": "e",
        "definitions": "Brier is binary squared error. Fair coin for MAP ties. "
                       "Confidence is E[max(q,1-q)]. Calibration L1 groups by equal exact "
                       "odds within each known placement before placement averaging. "
                       "MAE compares q to central P(H=1|X). Coverage gap compares the exact "
                       "visible-source posterior to central. Reuse gap compares the method to "
                       "the exact visible-source posterior. Initial prior has zero communication.",
        "files": {name: sha(ROOT / name) for name in (
            "experiments/provenance_control.py", "tests/test_provenance_control.py",
            "sedmp/data.py")},
    }


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    record = {"frozen_utc": datetime.now(timezone.utc).isoformat(), **design()}
    with (OUT / "design.json").open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print("Design SHA256", sha(OUT / "design.json"))


def directed(topology):
    return tuple(sorted((int(u[1:]), int(v[1:]))
                        for a, b in links_for(N, topology) for u, v in ((a, b), (b, a))))


def combine(node, received, unique):
    weights = [int(j == node) for j in range(N)]
    for vector in received:
        for j, count in enumerate(vector):
            weights[j] += count
    return tuple(min(w, 1) for w in weights) if unique else tuple(weights)


def snapshots(topology, protocol, rounds=ROUNDS):
    if protocol not in PROTOCOLS:
        raise ValueError(protocol)
    edges = directed(topology)
    unique = protocol.endswith("_unique")
    extrinsic = protocol.startswith("extrinsic")
    # Only the audit representation of the scalar methods carries one count per ID.
    state = {edge: (0,) * N for edge in edges}
    scalar_payload = 0
    for t in range(rounds + 1):
        readout = combine(0, (v for (i, j), v in state.items() if j == 0), unique)
        scale = (sum(w > 0 for w in readout) / sum(readout)
                 if protocol.endswith("_tempered") else 1.0)
        yield dict(round=t, sends=t*len(edges), factors=scalar_payload, weights=readout,
                   visible=sum(w > 0 for w in readout), scale=scale)
        if t == rounds:
            break
        state = {(i, j): combine(i, (v for (k, dst), v in state.items()
                                      if dst == i and (not extrinsic or k != j)), unique)
                 for i, j in edges}
        scalar_payload += sum(sum(v) if unique else 1 for v in state.values())


@lru_cache(maxsize=None)
def population(profile):
    """Construct joint masses in integers. No topology or prediction enters."""
    outcomes = []
    for x in itertools.product((0, 1), repeat=N):
        mass = tuple(math.prod(r if bit == h else 100-r for bit, r in zip(x, profile))
                     for h in (0, 1))
        odds = tuple(Fraction(r, 100-r) if bit else Fraction(100-r, r)
                     for bit, r in zip(x, profile))
        outcomes.append((mass, odds))
    if sum(sum(m) for m, _ in outcomes) != 2 * 100**N:
        raise ArithmeticError("Probability mass mismatch")
    return tuple(outcomes)


def prediction(ratio, scale):
    # Never compute log(1-q) by subtracting probabilities near 1.
    logit = scale * (math.log(ratio.numerator) - math.log(ratio.denominator))
    z = math.exp(-abs(logit))
    p = (1 if logit >= 0 else z) / (1 + z)
    tail = math.log1p(z)
    return p, tail + max(logit, 0), tail + max(-logit, 0)


@lru_cache(maxsize=None)
def metrics(profile, weights, scale=1.0):
    logloss = brier = correct = ties = confidence = mae = 0.0
    grouped = {}
    for (m0, m1), odds in population(profile):
        ratio = math.prod(o**w for o, w in zip(odds, weights))
        q, loss0, loss1 = prediction(ratio, scale)
        mass = m0 + m1
        logloss += m0*loss0 + m1*loss1
        brier += m0*q*q + m1*(1-q)**2
        correct += (mass / 2 if ratio == 1 else m1 if ratio > 1 else m0)
        ties += mass * (ratio == 1)
        confidence += mass * max(q, 1-q)
        mae += abs(mass*q - m1)
        # Positive scaling preserves equivalence classes of exact odds ratios.
        grouped[ratio] = grouped.get(ratio, 0.) + mass*q - m1
    normalizer = 2 * 100**N
    values = (logloss, brier, correct, ties, confidence, mae, sum(map(abs, grouped.values())))
    return {key: value/normalizer for key, value in zip(METRICS[:7], values)}


def evaluate(profile, weights, scale):
    result = metrics(profile, weights, scale).copy()
    visible = metrics(profile, tuple(int(w > 0) for w in weights))
    exact = metrics(profile, (1,) * N)
    for loss, name in (("log_loss", "log"), ("brier", "brier")):
        result[f"coverage_{name}_gap"] = visible[loss] - exact[loss]
        result[f"reuse_{name}_gap"] = result[loss] - visible[loss]
        if min(visible[loss]-exact[loss], result[loss]-visible[loss]) < -1e-10:
            raise ArithmeticError("Negative population regret")
    return result


def rows():
    for regime, profile in PROFILES.items():
        placements = sorted(set(itertools.permutations(profile)))
        for topology in TOPOLOGIES:
            for protocol in (*PROTOCOLS, "central"):
                states = ([dict(round=0, sends=0, factors=0, weights=(1,)*N, visible=N, scale=1.0)]
                          if protocol == "central" else snapshots(topology, protocol))
                for state in states:
                    reports = [evaluate(p, state["weights"], state["scale"]) for p in placements]
                    means = {k: math.fsum(r[k] for r in reports)/len(reports) for k in METRICS}
                    yield dict(regime=regime, placements=len(placements), topology=topology,
                               protocol=protocol, **state, **means)


def run():
    seal = OUT / "design.json"
    record = json.loads(seal.read_bytes())
    record.pop("frozen_utc")
    if record != design():
        raise RuntimeError("Implementation or design changed after freeze")
    if (OUT / "metrics.csv").exists() or (OUT / "summary.json").exists():
        raise FileExistsError("Existing control results are immutable")
    table = list(rows())
    with (OUT / "metrics.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    eps = record["tolerance"]
    def subset(hypothesis):
        return [r for r in table if hypothesis(r)]
    h1 = subset(lambda r: r["protocol"] == "extrinsic" and r["topology"] == "chain"
                and r["round"] >= 3)
    h2 = subset(lambda r: r["protocol"] == "extrinsic" and r["topology"] != "chain"
                and r["round"] == PRIMARY)
    h3 = subset(lambda r: r["protocol"].endswith("_unique") and r["visible"] == N)
    h4 = subset(lambda r: r["protocol"] == "extrinsic_tempered" and r["topology"] != "chain"
                and r["regime"] == "heterogeneous" and r["round"] == PRIMARY)
    if tuple(map(len, (h1, h2, h3, h4))) != (8, 4, 60, 2):
        raise RuntimeError("Incorrect hypothesis coverage")
    checks = dict(H1=all(r["posterior_mae"] < eps for r in h1),
                  H2=all(r["reuse_log_gap"] > eps for r in h2),
                  H3=all(r["posterior_mae"] < eps for r in h3),
                  H4=all(r["reuse_log_gap"] > eps for r in h4))
    report = dict(completed_utc=datetime.now(timezone.utc).isoformat(), design_sha256=sha(seal),
                  metrics_sha256=sha(OUT/"metrics.csv"), rows=len(table), checks=checks,
                  central=subset(lambda r: r["protocol"] == "central" and r["topology"] == "chain"),
                  primary=subset(lambda r: r["round"] == PRIMARY),
                  equal_sends=subset(lambda r: r["sends"] == MATCHED_SENDS))
    with (OUT / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print("rows", len(table), "checks", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    if parser.parse_args().action == "freeze":
        freeze()
    else:
        run()
