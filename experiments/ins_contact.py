"""Chronological replay of a training-selected subgraph of SocioPatterns InVS.

The observed data give contact opportunities, not a directed packet trace.
Each retained row produces two consecutive deliveries at its own timestamp.
No protocol, outcome, department, or inferred signal enters case selection.
"""

from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from experiments.unicycle import Network


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/ins_workplace/workplace_InVS_tij.dat.zip"
DIGEST = "bf818f7e819864e134c90ed82f2cda6ca9d9548d43fe4d05002ac068c91258c0"
DAY = 86400
WINDOW = 20
START = 3 * DAY
STOP = 1016440  # inclusive, last global timestamp, not the last selected contact
SEED = 30714361
MIN_DAYS = 2
MIN_WINDOWS = 5
CYCLES = (3, 4, 5, 6)
CAP = 10


def _read():
    raw = DATA.read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("unexpected InVS archive")
    with ZipFile(BytesIO(raw)) as z:
        lines = z.read("tij_InVS.dat").splitlines()
    rows = []
    seen = set()
    for line in lines:
        t, i, j = map(int, line.split())
        u, v = sorted((i, j))
        if u == v or t < 0 or t % WINDOW or (rows and t < rows[-1][0]):
            raise ValueError("invalid contact window")
        if (t, u, v) in seen:
            raise ValueError("duplicate contact window")
        seen.add((t, u, v))
        rows.append((t, u, v))
    if (not rows or rows[-1][0] != STOP or
            sorted({t // DAY for t, _, _ in rows if t < START}) != [0, 1, 2]):
        raise ValueError("unexpected contact period")
    return rows


def _strong(history):
    """Return only edges with repeated-day and minimum duration support."""
    freq = Counter()
    dates = defaultdict(set)
    for t, u, v in history:
        if not 0 <= t < START or u >= v:
            raise ValueError("need normalized training contacts only")
        freq[u, v] += 1
        dates[u, v].add(t // DAY)
    return {e: (w, len(dates[e])) for e, w in freq.items()
            if w >= MIN_WINDOWS and len(dates[e]) >= MIN_DAYS}


def _cycles(adj, c):
    """Each simple cycle (chords allowed) once in canonical orientation."""
    def visit(path):
        if len(path) == c:
            if path[0] in adj[path[-1]] and path[1] < path[-1]:
                yield path
            return
        for u in sorted(adj[path[-1]]):
            if u > path[0] and u not in path:
                yield from visit(path + (u,))

    for start in sorted(adj):
        yield from visit((start,))


def _grow(core, support):
    """Add one new vertex and exactly one crossing edge on each iteration."""
    ids = list(core)
    inside = set(ids)
    parents = []
    while len(ids) < CAP:
        fringe = []
        for (a, b), (w, d) in support.items():
            if (a in inside) == (b in inside):
                continue
            u, v = (a, b) if a in inside else (b, a)
            fringe.append((-w, -d, a, b, u, v))
        if not fringe:
            break
        _, _, _, _, u, v = min(fringe)
        parents.append(ids.index(u))
        ids.append(v)
        inside.add(v)
    return tuple(ids), tuple(parents)


def _plans(history):
    support = _strong(history)
    adj = defaultdict(set)
    for a, b in support:
        adj[a].add(b)
        adj[b].add(a)
    for c in CYCLES:
        for index, core in enumerate(_cycles(adj, c), 1):
            ids, parents = _grow(core, support)
            if not parents:
                continue
            for tag, size in (("short", c + 1), ("long", len(ids))):
                if tag == "long" and size == c + 1:
                    continue
                yield (f"W{c:02d}-{index:02d}-{tag}", ids[:size],
                       Network(c, parents[:size-c]))


def _direct(future, reverse):
    """Serialize by time, then seeded pair order, then seeded orientation."""
    groups = defaultdict(list)
    for t, u, v in future:
        if not START <= t <= STOP or u >= v:
            raise ValueError("need normalized held-out contacts only")
        token = sha256(f"{SEED}|{t}|{u}|{v}".encode("ascii")).digest()
        groups[t].append((token[:-1], u, v, token[-1] & 1))
    for t in sorted(groups):
        for _, u, v, flip in sorted(groups[t], reverse=reverse):
            if bool(flip) != reverse:
                u, v = v, u
            yield t, u, v
            yield t, v, u


def _cases(rows, reverse):
    history = [e for e in rows if e[0] < START]
    plans = tuple(_plans(history))
    directed = tuple(_direct((e for e in rows if e[0] >= START), reverse))
    for name, ids, net in plans:
        slots = {(ids[i], ids[j]): (i, j) for i, j in net.edges}
        events = [(t, *slots[u, v]) for t, u, v in directed if (u, v) in slots]
        yield name, net, events


def cases(reverse=False):
    """Yield (case_id, Network, [(t, sender, receiver), ...]), even when empty.

    START and STOP are shared absolute seconds. A tie reversal changes no
    timestamp or selected edge. Node indices are local to an individual case.
    """
    if not isinstance(reverse, bool):
        raise TypeError("reverse must be Boolean")
    yield from _cases(_read(), reverse)
