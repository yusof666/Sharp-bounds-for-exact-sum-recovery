"""Post-hoc stress check on the four later Mercator files, no new sites.

python -B -m experiments.ins_offsets baseline   # phase zero only, read-only
python -B -m experiments.ins_offsets run        # anchor first, then all cells
"""
from bisect import bisect_right
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import fmean
from struct import pack
import sys

from experiments import ins_radio as radio
from experiments.ins_words import Wire, Finite


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"results/ins_followup"
DATA = ROOT/"data/ins_followup"
OUT = ROOT/"results/ins_offsets"
MANIFEST = "31b33d7a70c781592e8bd45b67eb90e7a3143ea14682a81e9f6fabe4b2907cab"
SITES = ("grenoble", "lille", "saclay", "strasbourg")
SEEDS = tuple(range(17062700, 17062710))
NAMES = ("whole", "flat", "noheader", "oracle", "edge")
BASE = ("phase", 0, False, 0)


def require(ok, why):
    if not ok:
        raise AssertionError(why)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((SOURCE/name).read_bytes())


def load():
    require(digest(SOURCE/"files.json") == MANIFEST, "follow-up archive")
    for path, value in read("files.json").items():
        require(digest(SOURCE/path) == value, path)
    for path, value in read("design.json")["design"]["files"].items():
        require(digest(ROOT/path) == value, path)
    pairs = []
    for site in SITES:
        f = DATA/(site+".gz.part")
        require([f.stat().st_size, digest(f)] == read("source.json")["files"][site], site)
        blocks, _, _ = radio.bursts(radio.lines(f))
        p, x, ids = radio.training(blocks)
        old = read(site+".json")["groups"]
        for num, ((g, verts), record) in enumerate(zip(radio.groups(p, x), old, strict=True)):
            src = [x[v] for v in verts]
            loc = {v: i for i, v in enumerate(verts)}
            require([sorted(ids).index(v) for v in verts] == record["vertices"]
                    and src == record["x"] and g.parent[g.c:] == record["parents"]
                    and g.c == record["c"], (site, num, "training"))
            schedule, heard = [], []
            for u, band, _, _, rx in blocks:
                if u in loc and band >= 13:
                    schedule.append((loc[u], band))
                    heard.append({(loc[v], k) for v, k in rx if v in loc})
            pairs.append((site, num, g, src, schedule, heard, record["runs"]["10"]))
    require(len(pairs) == 16 and max(len(g.neighbors(i)) for _, _, g, *_ in pairs
                                    for i in range(g.n)) == 9, "group inventory")
    return pairs


def settings():
    for kind, options in (("phase", range(10)), ("draw", SEEDS)):
        for index in options:
            for reverse in (False, True):
                for shift in range(9):
                    yield kind, index, reverse, shift


def select(schedule, site, num, kind, index):
    """Return chosen indices before looking at any reception bit."""
    out = []
    for i, band in schedule:
        if kind == "phase":
            require(0 <= index < 10, index)
            out.append(tuple(range(index, 100, 10)))
        else:
            require(kind == "draw", kind)
            rng = Random(f"{index}/{site}/{num}/{i}/{band}")
            out.append(tuple(k+rng.randrange(10) for k in range(0, 100, 10)))
    return out


def plan(g, schedule, choices, reverse, shift):
    """Start once per source, not once per band. Every attempt advances."""
    nbr = [sorted(g.neighbors(i), reverse=reverse) for i in range(g.n)]
    cursor = [shift]*g.n
    result = []
    for b, ((i, _), picked) in enumerate(zip(schedule, choices, strict=True)):
        for k in picked:
            j = nbr[i][cursor[i] % len(nbr[i])]
            result.append((b, i, j, k))
            cursor[i] += 1
    return result


def project(tasks, heard):
    return [(i, j, (j, k) in heard[b]) for b, i, j, k in tasks]


def early(g, availability, successes, lengths, cap, *, marker=0, recursive=True):
    """L successful downlink opportunities strictly after the parent is ready."""
    finish = list(availability)
    for j in range(g.c, g.n):
        i = g.parent[j]
        t = finish[i] if recursive else availability[i]
        seq = successes[i, j]
        pos = bisect_right(seq, t)+lengths[j]+marker-1
        finish[j] = seq[pos] if pos < len(seq) else cap
    return finish


def compare(g, x, events):
    n, cap = g.n, len(events)+1
    w = Wire(n, 32767, 10, 21)
    apps = {"whole": Finite(g, x, w, 4, 0), "flat": Finite(g, x, w, 0, 0)}
    control = {a: bytearray() for a in apps}
    first = {a: [cap]*n for a in apps}
    reach, mask = [cap]*n, [1 << i for i in range(n)]
    basis, target = {}, sum(x)
    ledger, packets = sha256(), sha256()
    need = {j: (2*(n-g.size[j])*32767).bit_length() for j in range(g.c, n)}
    success = {(g.parent[j], j): [] for j in need}
    offered = dict.fromkeys(success, 0)
    for t, (i, j, ok) in enumerate(events, 1):
        ledger.update(bytes((i, j, ok)))
        if (i, j) in offered:
            offered[i, j] += 1
        if not ok:
            continue
        if (i, j) in success:
            success[i, j].append(t)
        mask[j] |= mask[i]
        if mask[j] == (1 << n)-1 and reach[j] == cap:
            reach[j] = t
        # Independent exact integer projection onto binary words.
        m, z = 1, x[i]
        for a in g.neighbors(i):
            if a != j:
                b, v = basis.get((a, i), (0, 0))
                m += b
                z += v
        basis[i, j] = m, z
        m, y = m % 1024, z % 2097152
        packets.update(pack(">HII", n*i+j, m, y))
        for name, engine in apps.items():
            bit = engine.step(i, j, m, y)
            control[name].append(bit)
            for u in (i, j):
                ans = engine.nodes[u].answer
                if ans is not None:
                    require(ans == target and reach[u] <= t, ("wrong certificate", name, u, t))
                    first[name][u] = min(first[name][u], t)
                elif first[name][u] != cap:
                    raise AssertionError(("withdrawal", name, u, t))
    require(first["whole"][:g.c] == first["flat"][:g.c], "different ring")
    require(early(g, first["flat"], success, need, cap, marker=1) == first["flat"],
            "flat should be readiness, one opening and exactly L bits")
    first["noheader"] = early(g, first["flat"], success, need, cap)
    first["oracle"] = early(g, reach, success, need, cap)
    first["edge"] = early(g, reach, success, need, cap, recursive=False)
    for j in range(n):
        require(first["edge"][j] <= first["oracle"][j] <= first["noheader"][j]
                <= first["flat"][j], ("idealization", j))
    too_few = [j for (i, j), k in offered.items() if k < need[j]]
    if too_few:
        require(max(first["edge"]) == cap, "raw capacity contradiction")
    return dict(slots=cap-1, charge=32*(cap-1), delivered=len(control["whole"]),
                plan=ledger.hexdigest(), packets=packets.hexdigest(),
                controls={a: sha256(v).hexdigest() for a, v in control.items()},
                times=first, reach=reach, insufficient=too_few,
                budget=[[i, j, need[j], k, len(success[i, j])] for (i, j), k in offered.items()])


def anchor(pairs):
    restored = []
    for site, num, g, x, schedule, heard, old in pairs:
        idx = select(schedule, site, num, "phase", 0)
        r = compare(g, x, project(plan(g, schedule, idx, False, 0), heard))
        for field in ("slots", "charge", "delivered", "plan", "packets"):
            require(r[field] == old[field], (site, num, field))
        for name in ("whole", "flat"):
            for field in ("controls", "times"):
                require(r[field][name] == old[field][name], (site, num, name, field))
        require(r["reach"] == old["times"]["reach"], "reach mismatch")
        restored.append((site, num, r))
    print("phase 0 checked:", len(restored), "groups,", sum(len(r["reach"]) for _, _, r in restored),
          "nodes", flush=True)
    return restored


def stats(records):
    def summarize(rr):
        out = dict(n=len(rr), attempts=sum(r["slots"] for r in rr),
                   deliveries=sum(r["delivered"] for r in rr),
                   shortage=sum(bool(r["insufficient"]) for r in rr))
        for a in NAMES:
            t = [max(r["times"][a]) for r in rr]
            h = [max(r["times"]["whole"]) for r in rr]
            out[a] = dict(complete=sum(v <= r["slots"] for v, r in zip(t, rr)),
                          fraction=fmean(v/r["slots"] for v, r in zip(t, rr)),
                          earlier_whole=sum(x < y for x, y in zip(h, t)),
                          ties=sum(x == y for x, y in zip(h, t)))
        return out

    by = {site: summarize([r for s, _, r in records if site == s]) for site in SITES}
    rates = {a: fmean(z[a]["complete"]/z["n"] for z in by.values()) for a in NAMES}
    fractions = {a: fmean(z[a]["fraction"] for z in by.values()) for a in NAMES}
    better = {a: sum(z["whole"]["fraction"] < z[a]["fraction"] for z in by.values())
              for a in NAMES}
    return dict(sites=by, pooled=summarize([r for _, _, r in records]), rates=rates,
                fractions=fractions, better=better, gain=rates["whole"]-rates["flat"])


def extremes(rows):
    def span(items):
        return [min(items), max(items)]
    return dict(cells=len(rows), attempts=span([r["pooled"]["attempts"] for r in rows]),
                delivered=span([r["pooled"]["deliveries"] for r in rows]),
                shortage=span([r["pooled"]["shortage"] for r in rows]),
                gain=span([r["gain"] for r in rows]),
                arms={a: dict(complete=span([r["pooled"][a]["complete"] for r in rows]),
                              fraction=span([r["fractions"][a] for r in rows]),
                              rate=span([r["rates"][a] for r in rows]),
                              wins=span([r["pooled"][a]["earlier_whole"] for r in rows]),
                              better_sites=span([r["better"][a] for r in rows])) for a in NAMES})


def save(filename, obj):
    data = (json.dumps(obj, sort_keys=True, separators=(",", ":"))+"\n").encode()
    p = OUT/filename
    if p.exists():
        require(p.read_bytes() == data, ("changed record", filename))
    else:
        with p.open("xb") as stream:
            stream.write(data)


def main(command):
    require(command in ("baseline", "run"), "use baseline or run")
    pairs = load()
    base = anchor(pairs)
    stats0 = stats(base)
    archived = read("summary.json")["strides"]["10"]
    for a in ("whole", "flat"):
        require(stats0["pooled"][a]["complete"] == archived["pooled"][a]["complete"]
                and abs(stats0["fractions"][a]-archived["times"][a]) < 1e-14, "mean")
    if command == "baseline":
        return
    cells, cases, cache = [], [], {}
    for k, cfg in enumerate(settings()):
        kind, index, rev, shift = cfg
        rows, selection = [], sha256()
        for site, num, g, x, schedule, heard, _ in pairs:
            indices = select(schedule, site, num, kind, index)
            tasks = plan(g, schedule, indices, rev, shift)
            selection.update(bytes(y for _, i, j, p in tasks for y in (i, j, p)))
            events = project(tasks, heard)
            # Protocol input consists only of directed attempts and outcomes.
            # Reuse a result if that entire list is identical in the same group.
            key = site, num, bytes(y for triplet in events for y in triplet)
            if key not in cache:
                cache[key] = compare(g, x, events)
            rows.append((site, num, cache[key]))
        out = stats(rows)
        if cfg == BASE:
            require(rows == base and out == stats0, "anchor drift")
        cells.append(dict(kind=kind, index=index, reverse=rev, shift=shift,
                          selection=selection.hexdigest(), **out))
        cases.append([[s, n, r["plan"]] for s, n, r in rows])
        if (k+1) % 90 == 0:
            print(k+1, len(cache), flush=True)
    subset = {name: extremes([r for r in cells if r["kind"] == name and not r["reverse"]
                              and r["shift"] == 0]) for name in ("phase", "draw")}
    summary = dict(followup=MANIFEST, code=digest(Path(__file__)), seeds=SEEDS,
                   tests=digest(ROOT/"tests/test_ins_offsets.py"), anchor=stats0,
                   distinct_group_inputs=len(cache), unchanged_order=subset,
                   fixed_zero=extremes([r for r in cells if r["kind"] == "phase" and r["index"] == 0]),
                   all=extremes(cells))
    OUT.mkdir(exist_ok=True)
    records = {f"{s}/{n}/{r['plan']}": r for (s, n, _), r in cache.items()}
    require(len(records) == len(cache), "duplicate key")
    save("records.json", records)
    save("cells.json", cells)
    save("links.json", cases)
    save("summary.json", summary)
    save("files.json", {k: digest(OUT/k) for k in
                        ("records.json", "cells.json", "links.json", "summary.json")})
    print(summary["all"], digest(OUT/"files.json"))


if __name__ == "__main__":
    main(sys.argv[1])

