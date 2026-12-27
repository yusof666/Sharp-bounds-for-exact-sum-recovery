"""Post-hoc exact-once comparisons. Run with python -B -m experiments.ins_prime_replay.

Only the new results/ins_prime directory is written. Old records are checked
by digest and never rewritten. Every stored time and statistic is an integer.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from experiments.ins_prime import Prime, PrimeWire, largest, required, depths
from experiments.ins_regular import Regular
from experiments.ins_trial import scenario, route
from experiments.ins_words import Finite, Wire
from experiments.unicycle import Network


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/ins_prime"
WORDS = ROOT/"results/ins_words"
REGULAR = ROOT/"results/ins_regular"
ARCHIVES = {
    "results/ins_words/files.json": "0e165c03a98193315a03800a7566001db3d5231f555992f41ccb96cbcb8edc9b",
    "results/ins_regular/episodes.json": "eadf976ac345e1692e818e3396e565e14e27f8b4918872406963f3c1a5ec36ef",
}
B = 32767
FIELDS = {"prime21": [10, 21, 0], "prime22": [10, 22, 0],
          "prime23": [10, 23, 0], "prime25": [10, 25, 0],
          "regular": [10, 25, 0], "verify21": [10, 21, 1], "verify24": [10, 24, 1]}
OLD = {"oldverify": [8, 24, 1], "oldzero": [11, 27, 0], "oldwide": [11, 27, 1]}


def require(ok, msg):
    if not ok:
        raise AssertionError(msg)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def seal(path, obj):
    content = (json.dumps(obj, sort_keys=True, separators=(",", ":"))+"\n").encode()
    if path.exists():
        require(path.read_bytes() == content, ("archive drift", str(path)))
    else:
        with path.open("xb") as f:
            f.write(content)


def compare(g, x, events, epochs, old=None, wide=None):
    truth = sum(x)
    n, c = g.n, g.c
    cap = 2*n*epochs+1
    models = {}
    for name, (a, b, extra) in FIELDS.items():
        if name.startswith("prime"):
            wire = PrimeWire(n, B, a, largest(b))
            app = Prime(g, wire)
        else:
            wire = Wire(n, B, a, b)
            app = Finite(g, x, wire, 4, 4) if extra else Regular(g, x, wire)
        models[name] = app, wire, getattr(wire, "p", 1 << b), {}, [cap]*n, sha256()
    raw, complete = {}, [1 << j for j in range(n)]
    stamp = sha256()
    seen = set()
    wraps = [0, 0]
    t = 0
    for slot, i, j in events:
        t += 1
        require(slot == t and (i, j) not in seen and j in g.neighbors(i), ("service", t))
        seen.add((i, j))
        if t % (2*n) == 0:
            seen.clear()
        m, y = 1, x[i]
        for u in g.neighbors(i):
            if u != j:
                a, b = raw.get((u, i), (0, 0))
                m += a
                y += b
        raw[i, j] = m, y
        stamp.update(f"{t},{i},{j},{m % 256},{y % (1 << 24)};".encode())
        complete[j] |= complete[i]
        wraps[0] += m >= 1024
        wraps[1] += abs(y) > largest(21)//2
        for key, (app, w, modulus, cache, stops, log) in models.items():
            r, z = cache[i, j] = w.packet(g, i, j, x[i], cache)
            require((r, z) == (m % 1024, y % modulus), ("wire drift", key, t))
            bit = app.step(i, j, r, z)
            if key.startswith("prime"):
                require(bit is None, "nonzero side channel")
            log.update(f"{t},{i},{j},{r},{z},{bit if FIELDS[key][2] else '-'};".encode())
            for v in (i, j):
                ans = app.nodes[v].answer
                if stops[v] != cap:
                    require(ans == truth, ("retraction", key, t, v))
                elif ans is not None:
                    require(ans == truth and complete[v] == (1 << n)-1, ("bad answer", key, t, v))
                    stops[v] = t
    require(t == cap-1 and not seen, "wrong horizon")
    stops = {k: data[4] for k, data in models.items()}
    if old is not None:
        require(stamp.hexdigest() == old["trace"], "archived trajectory")
        require(stops["regular"] == wide["zero"], "regular projection changed a stop")
        stops.update(oldverify=old["answers"]["verify"], oldzero=wide["zero"], oldwide=wide["verify"])
    fields = {}
    for key, data in models.items():
        if not key.startswith("prime"):
            continue
        lines = [node.branch.lines for node in data[0].nodes[c:]]
        fields[key] = dict(max_points=max(a.count for a in lines),
                           max_generated=max(a.generated for a in lines),
                           max_in_range=max(a.in_range for a in lines),
                           initialized=sum(a.generated > 0 for a in lines))
    return dict(stops=stops, counts=fields, events=t, old_trace=stamp.hexdigest(),
                wrapped_m10=wraps[0], outside_signed_p21=wraps[1],
                traces={k: data[5].hexdigest() for k, data in models.items()})


def example(sign):
    g = Network(24, [0, 24, 25, 26, 27, 28, 29, 1])
    x = []
    room = 524288
    for v in range(32):
        z = min(room, B) if g.owner[v] else 0
        x.append(sign*z)
        room -= z
    require(sum(x) == sign*524288, "sum")
    down = [(g.parent[i], i) for i in range(24, 32)]
    up = [(v, u) for u, v in reversed(down)]
    ring = [((j*d) % 24, ((j+1)*d) % 24) for d in (1, -1) for j in range(24)]
    period = [up+down+ring]+[up+ring+down[::-1]]*6+[up+ring+down]
    events = [(slot, *pair) for slot, pair in enumerate(sum(period, [])*32, 1)]
    return g, x, events


def summarize(rows, mode):
    data = [r[mode] for r in rows]
    table = {}
    for arm, bits in (FIELDS | OLD).items():
        ticks = [max(r[mode]["stops"][arm])*(64//(2*r["n"])) for r in rows]
        table[arm] = dict(bits=sum(bits), charged=sum(d["events"] for d in data)*sum(bits),
                          early=sum(t <= 24*64 for t in ticks),
                          complete=sum(t <= 96*64 for t in ticks), ticks64=sum(ticks))
        if arm.startswith("prime"):
            for k in ("max_points", "max_generated", "max_in_range"):
                table[arm][k] = max(d["counts"][arm][k] for d in data)
            table[arm]["initialized"] = sum(d["counts"][arm]["initialized"] for d in data)
    pairs = {}
    for a, b in [("prime22", "verify21"), ("prime23", "oldverify"), ("prime25", "regular"),
                 ("prime25", "verify24"), ("regular", "verify24"), ("prime21", "regular")]:
        t = [(max(d["stops"][a]), max(d["stops"][b])) for d in data]
        pairs[a+"_"+b] = [sum(x < y for x, y in t), sum(x == y for x, y in t),
                          sum(x > y for x, y in t)]
    return dict(arms=table, earlier_tie_later=pairs,
                **{k: sum(d[k] for d in data) for k in ("wrapped_m10", "outside_signed_p21", "events")})


def main():
    for path, d in ARCHIVES.items():
        require(digest(ROOT/path) == d, path)
    archive = json.loads((WORDS/"files.json").read_bytes())
    design = WORDS/"design.json"
    require(digest(design) == archive["design.json"], "old design")
    for path, d in json.loads(design.read_bytes())["design"]["files"].items():
        require(digest(ROOT/path) == d, path)
    files = [Path(__file__), Path(__file__).with_name("ins_prime.py"),
             Path(__file__).with_name("ins_regular.py"), ROOT/"tests/test_ins_prime.py"]
    code = {f.relative_to(ROOT).as_posix(): digest(f) for f in files}
    rows = []
    for idx, row in enumerate(json.loads((REGULAR/"episodes.json").read_bytes())):
        seed, n, c = row["seed"], row["n"], row["c"]
        require(seed == 13952231+idx, "seed order")
        f = WORDS/f"s{seed}.json"
        require(digest(f) == archive[f.name], "seed record")
        prior = json.loads(f.read_bytes())
        g, x, table = scenario(n, c, seed, 96)
        require(prior["x"] == list(x) and prior["parents"] == g.parent[c:], "old inputs")
        record = dict(seed=seed, n=n, c=c, depth=max(depths(g)), required=required(g, B))
        for mode in ("random", "plain"):
            record[mode] = compare(g, x, route(g, table, mode, seed), 96,
                                   prior["entries"][mode], row[mode])
        rows.append(record)
        if len(rows) % 24 == 0:
            print(len(rows), flush=True)
    require(len(rows) == 144, "case count")
    corner = []
    for sign in (-1, 1):
        g, x, events = example(sign)
        corner.append(dict(x=x, total=sum(x), record=compare(g, x, events, 256)))
    summary = dict(primes={k: largest(k) for k in (20, 21, 22, 23, 25)},
                   fields=FIELDS | OLD, required=dict(Counter(str(r["required"]) for r in rows)),
                   n=len(rows), epochs=96, seed_first=13952231, seen=True, sources=ARCHIVES, code=code,
                   random=summarize(rows, "random"), plain=summarize(rows, "plain"),
                   depth7=[{k: max(v) for k, v in r["record"]["stops"].items()} for r in corner])
    require(all(t <= 256*64 for d in summary["depth7"] for t in d.values()), "example cap")
    OUT.mkdir(exist_ok=True)
    names = ("rows.json", "depth7.json", "summary.json")
    for name, payload in zip(names, (rows, corner, summary)):
        seal(OUT/name, payload)
    seal(OUT/"files.json", {name: digest(OUT/name) for name in names})
    print(digest(OUT/"files.json"))


if __name__ == "__main__":
    main()
