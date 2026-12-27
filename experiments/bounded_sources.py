"""Four ranked sources with label-preserving, on-demand inference.

One independent encoder result per BM25 rank, in (contradict, neutral, support)
order. Each reply carries just the requested source's signed contribution,
never a relay's posterior. Relays immediately cache the reply by origin ID.
The application must ensure that different ranks are different documents.

Certificates compare to the same *frozen* full-source rule, not to task labels
or a new stochastic encoder run. Probabilities are partial if any rank remains.
"""
from collections.abc import Mapping
import math

RANKS = (0, 1, 2, 3)
WEIGHTS = tuple(1 / math.log2(j + 2) for j in RANKS)
LABELS = ("C", "N", "S")
THRESHOLD = 0.4
MARGIN = 1e-12
UNIFORM = (1 / 3,) * 3

# From a0 to the source, lexicographically first shortest path in a tie.
_PATHS = {
    "chain": ((0,), (0, 1), (0, 1, 2), (0, 1, 2, 3)),
    "cycle": ((0,), (0, 1), (0, 1, 2), (0, 3)),
    "dense": ((0,), (0, 1), (0, 2), (0, 3)),
}


def decision(score):
    if not math.isfinite(score):
        raise ValueError("Non-finite score")
    return "S" if score > THRESHOLD else "C" if score < -THRESHOLD else "N"


def probabilities(score):
    """Return the C, N, S softmax distribution for a partial or complete score."""
    logits = (-3 * score, 1.2, 3 * score)
    peak = max(logits)
    if not math.isfinite(peak):
        raise ValueError("Non-finite logit")
    values = [math.exp(v - peak) for v in logits]
    total = math.fsum(values)
    return [v / total for v in values]


def _check_radius(radius):
    if not math.isfinite(radius) or radius < 0:
        raise ValueError("Unseen bound must be finite and nonnegative")


def certificate(score, remaining_bound):
    """Conservative test for an unchanged decision under every legal completion.

    Each unseen p_S - p_C is in [-1, 1]. Thus all complete scores lie in the
    closed interval with the given center and radius. The margin avoids taking
    an early decision on a floating-point boundary. With zero radius we already
    have the exact comparator, even at the two neutral endpoints.
    """
    label = decision(score)
    _check_radius(remaining_bound)
    if remaining_bound == 0:
        return True
    low, high = score - remaining_bound, score + remaining_bound
    if label == "S":
        return low > THRESHOLD + MARGIN
    if label == "C":
        return high < -THRESHOLD - MARGIN
    return low > -THRESHOLD + MARGIN and high < THRESHOLD - MARGIN


def tv_bound(remaining_bound):
    """Upper bound on TV(partial softmax, complete softmax).

    For score perturbation d, the logit increments (-3d,0,3d) have range
    6|d|. The probability ratio Q/P has mean one under P and max/min <=
    K=exp(6|d|). Bounding (Q/P-1)_+ by the secant on [m,Km] and maximizing
    over m in [1/K,1] gives (sqrt(K)-1)/(sqrt(K)+1) = tanh(1.5|d|).
    """
    _check_radius(remaining_bound)
    if remaining_bound == 0:
        return 0.0
    return min(1., math.tanh(1.5 * remaining_bound) + MARGIN)


def _costs(values):
    costs = tuple(float(c) for c in values)
    if len(costs) != len(RANKS) or any(c <= 0 or not math.isfinite(c) for c in costs):
        raise ValueError("Expected four positive finite cost estimates")
    return costs


def schedule(costs, topology="cycle", policy="bound_cost", *, hop_cost=64.0):
    """Full planned order from public metadata only. Hops count both directions."""
    costs = _costs(costs)
    if topology not in _PATHS or not math.isfinite(hop_cost) or hop_cost < 0:
        raise ValueError("Unknown topology or invalid hop cost")
    if not isinstance(policy, str):
        order = list(policy)
        if any(type(j) is not int for j in order) or set(order) != set(RANKS):
            raise ValueError("Explicit order must cover exactly ranks 0 to 3")
        return list(dict.fromkeys(order))
    if policy == "rank":
        return list(RANKS)
    if policy == "reverse":
        return list(reversed(RANKS))
    if policy != "bound_cost":
        raise ValueError("Unknown policy")

    def priority(j):
        hops = 2 * (len(_PATHS[topology][j]) - 1)
        return (-WEIGHTS[j] / (costs[j] + hop_cost * hops), j)

    return sorted(RANKS, key=priority)


def _distribution(value):
    if isinstance(value, Mapping):
        if set(value) != set(LABELS):
            return None
        value = [value[k] for k in LABELS]
    if value is None or isinstance(value, (str, bytes)):
        return None
    try:
        raw = tuple(value)
        if len(raw) != 3 or any(isinstance(x, (str, bytes, bool)) for x in raw):
            return None
        p = tuple(float(x) for x in raw)
        if any(x < 0 or not math.isfinite(x) for x in p):
            return None
        total = math.fsum(p)
        return tuple(x / total for x in p) if total > 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def _readout(cache):
    score = math.fsum(cache[j] for j in RANKS if j in cache)
    radius = math.fsum(WEIGHTS[j] for j in RANKS if j not in cache)
    return dict(score=score, remaining_bound=radius, label=decision(score),
                probs=probabilities(score), certified=certificate(score, radius),
                tv_bound=tv_bound(radius))


def run(read_source, costs, topology="cycle", policy="bound_cost", *, k=None, hop_cost=64.0):
    """Read the first certified prefix, or exactly k unique ranks if k is given.

    read_source(j) is called only on demand. Invalid distributions are neutral
    and charged in full. Callback exceptions propagate, including accidental
    attempts to read withheld sources. Estimated tokens exclude forwarding.
    """
    if k is not None and (type(k) is not int or not 0 <= k <= len(RANKS)):
        raise ValueError("k must be an integer from 0 through 4")
    costs = _costs(costs)
    planned = schedule(costs, topology, policy, hop_cost=hop_cost)
    caches = [{} for _ in RANKS]
    trace, invalid, paths = [], [], []
    state = _readout(caches[0])
    hops = 0
    for rank in planned:
        if (k is None and state["certified"]) or len(trace) == k:
            break
        route = _PATHS[topology][rank]
        path = [f"a{i}" for i in route]
        paths.append(path)
        p = _distribution(read_source(rank))
        if p is None:
            invalid.append(rank)
            p = UNIFORM
        delta = WEIGHTS[rank] * (p[2] - p[0])
        # No relay encodes its own observations or folds in an earlier reply.
        # Commit the same ID and factor at each node along the return path.
        for node in reversed(route):
            caches[node][rank] = delta
        step_hops = 2 * (len(route) - 1)
        hops += step_hops
        state = _readout(caches[0])
        trace.append(dict(rank=rank, weight=WEIGHTS[rank], delta=delta,
                          invalid=rank in invalid, source_probs=list(p),
                          query_path=path, return_path=path[::-1], hops=step_hops,
                          estimated_tokens=costs[rank], **state))
    return dict(**state, order=[e["rank"] for e in trace], calls=len(trace),
                hops=hops, paths=paths, invalid_ranks=invalid, trace=trace,
                estimated_tokens=math.fsum(t["estimated_tokens"] for t in trace))


def prefix(read_source, costs, k, topology="cycle", policy="rank", *, hop_cost=64.0):
    """Fixed-prefix comparator. Ignores early certificates when counting calls."""
    if k is None:
        raise ValueError("Fixed prefix requires k")
    return run(read_source, costs, topology, policy, k=k, hop_cost=hop_cost)
