"""Sender-local service of a single additive unicycle. No data or time oracle.

Use python -B -m experiments.leader_trial freeze|run|verify.
"""
from datetime import datetime,timezone
import json
from pathlib import Path
import random
from statistics import fmean
import sys

from experiments.arc_trial import draw,B
from experiments.graph_replay import sha
from experiments.unicycle import EMPTY,Network,Packet
from experiments.phase_stop import PhaseStop,Stream

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/leader_trial"
FAMILIES = ((16,4),(16,8),(16,12),(32,8),(32,16),(32,24))
REPS,SEED,SWEEPS = 32,5692140,96
MODES = ("shuffle","value","mass","ring_value","first","last","active","small","wait","plain","leader")
REPS_CI = 5000


def design():
    files = ["experiments/"+m+".py" for m in
        ("leader_trial","phase_stop","unicycle","arc_trial","graph_replay")]+["tests/test_leader_trial.py"]
    return dict(files={p:sha(ROOT/p) for p in files},families=[list(t) for t in FAMILIES],
        repeats=REPS,seed=SEED,sweeps=SWEEPS,modes=list(MODES),bound=B,
        cases="Fresh recursive attachment and conditionally independent arc_trial draws. One "
          "schedule of sender tokens and local tie ranks per case, degree-many visits per node. "
          "At a visit sender picks one unserved neighbor; every edge once per sweep.",
        scope="Cold start. Fast structural bit from phase_trial for every scheduler. Parallel "
          "alternative readout simple uses same cycle markers but outward bit only after lock. "
          "No feedback to scheduling. Check every receipt even when readout has stopped.",
        scheduling="Shuffle and value everywhere; mass chooses max change in outgoing count; "
          "ring_value uses abs(value change) at ring senders and mass elsewhere. All other "
          "schedules use mass among alternatives but put designated clockwise neighbor first "
          "or last based on its mass increase d. d=n always first. first always, last never, "
          "active d>0, small 0<d<=n/2, wait d>0 and no label zero, plain contains label zero, "
          "leader also empties the gap d=0 with (m-P) mod n=0 immediately. "
          "No future timing input, scheduler bids, packet suppression or changed graph.",
        fees="Every activation carries 16-bit count, signed 32-bit value, 1 bit of control. "
          "All modes run to 2*n*96 slots. Failures at cap+1. Excludes local ranking work.",
        primary="Equal weight cases, slots normalized by 2n. Compare fast all-node first exact "
          "times. 1-mean(leader)/mean(mass) and vs value. Require both point gains >=5%, "
          "both one-sided 97.5% stratified paired lower limits >0, zero safety failures. "
          "5000 within-(n,c) bootstrap replicates with same indices. An improvement over "
          "static/other rules is not assumed. If a simpler rule is faster disclose it.",
        secondary="First any increment n, all cyclic vertices see it, all attachments locked, "
          "first all-exact, mean local time, no-maturity lock-only comparator. Separate "
          "mature diagnostic uses all tree inputs precollected (n-c bottom-up messages), "
          "empty ring, same sender tokens. Report first clockwise full increment for fixed "
          "h=0 and retrospective min over initial groups, no offline speed claim.")


def scenario(n,c,seed,sweeps=SWEEPS):
    rng = random.Random(seed)
    g = Network(c,[rng.randrange(i) for i in range(c,n)])
    x = draw(n,rng)
    visits = [e[0] for e in g.edges]
    table = []
    for _ in range(sweeps):
        order = rng.sample(visits,len(visits))
        rank = [rng.sample(g.neighbors(i),len(g.neighbors(i))) for i in range(n)]
        table.append((order,rank))
    return g,x,table


def contains(h,prev,prefix,n,delta):
    return (h-prev+prefix-1)%n < delta


def lead(h,prev,prefix,n,delta):
    return contains(h,prev,prefix,n,delta) or (delta==0 and (prev-prefix-h)%n==0)


def choose(g,i,available,x_i,cache,mode,prefix):
    """Only current sender data and static topology; packet computed at sender."""
    candidates = {}
    diffs = {}
    for j in available:
        new = g.merge(i,j,x_i,cache)
        old = cache.get((i,j),EMPTY)
        candidates[j] = Packet(new.mass,new.value)
        diffs[j] = new.mass-old.mass,abs(new.value-old.value)
    if mode=="shuffle":
        j = available[0]
    elif mode=="value" or (mode=="ring_value" and i<g.c):
        j = max(available,key=lambda k:diffs[k][1])
    elif (mode in ("mass","ring_value") or i>=g.c or (i+1)%g.c not in available
          or len(available)==1):
        j = max(available,key=lambda k:diffs[k][0])
    else:
        k = (i+1)%g.c
        prev = cache.get((i,k),EMPTY).mass
        delta = diffs[k][0]
        own = contains(0,prev,prefix[i],g.n,delta)
        early = {"leader":lead(0,prev,prefix[i],g.n,delta),"plain":own,"wait":delta>0 and not own,
                 "small":0<delta<=g.n//2,"active":delta>0,"first":True,"last":False}[mode]
        if early or delta==g.n:
            j = k
        else:
            j = max((j for j in available if j!=k),key=lambda j:diffs[j][0])
    return j,candidates[j]


def run_policy(g,x,table,mode):
    if mode not in MODES:
        raise ValueError(mode)
    n,c = g.n,g.c
    truth = sum(x)
    cap = 2*n*len(table)+1
    prefix = [sum(g.size[:i+1]) for i in range(c)]
    observer = PhaseStop(g)
    cache = {}
    exact,locked,simple,alt_lock = ([cap]*n for _ in range(4))
    alternatives = [Stream(n) for _ in range(n)]
    t = 0
    first = cap
    maxcount = maxvalue = 0
    for order,rank in table:
        available = [q[:] for q in rank]
        for i in order:
            t += 1
            j,p = choose(g,i,available[i],x[i],cache,mode,prefix)
            available[i].remove(j)
            delta = p.mass-cache.get((i,j),EMPTY).mass
            if max(i,j)<c and delta==n:
                first = min(first,t)
            cache[i,j] = p
            if not 0<p.mass<2**16 or not -2**31<=p.value<2**31:
                raise OverflowError(p)
            maxcount,maxvalue = max(maxcount,p.mass),max(maxvalue,abs(p.value))
            b = observer.step(i,j,p)
            if b not in (0,1):
                raise ArithmeticError("invalid bit")
            for u in (i,j):
                v = observer.estimate(u,x[u])
                if v is not None:
                    if v!=truth:
                        raise ArithmeticError(("fast",u,v,truth,t))
                    exact[u] = min(exact[u],t)
                if observer.nodes[u].lock:
                    locked[u] = min(locked[u],t)
                if u<c:
                    simple[u] = exact[u]
                    alt_lock[u] = locked[u]
            # Alternative outward bit = sender locked. Receivers remember
            # the first 1; no earlier notice or line fitting is available.
            if j>=c and g.parent[j]==i and alt_lock[i]!=cap:
                alt_lock[j] = min(alt_lock[j],t)
                if simple[j]==cap:
                    a = g.merge(j,None,x[j],cache)
                    v = alternatives[j].repeat(a.mass,a.value)
                    if v is not None:
                        if v!=truth:
                            raise ArithmeticError(("simple",j,v,truth,t))
                        simple[j] = t
        if any(available):
            raise ArithmeticError("incomplete schedule")
    if t+1!=cap or first!=min(locked[:c]):
        raise ArithmeticError("audit failed")
    return dict(first=first,core=max(locked[:c]),branch=max(locked[c:]),
        alt_branch=max(alt_lock[c:]),exact=max(exact),local=fmean(exact),simple=max(simple),
        counts=maxcount,value=maxvalue,exact_nodes=exact,simple_nodes=simple)


def mature(g,table):
    # With the tree already collected, gaps on clockwise ring start at
    # g.size[i]. A particle carries its entire current group. Only the
    # directed service time of this one outgoing edge at a sender matters.
    n,c = g.n,g.c
    rank = [len(g.neighbors(i)) for i in range(n)]
    prefix = [sum(g.size[:i+1]) for i in range(c)]
    labels = [(g.size[i]-prefix[i])%n for i in range(c)]
    def simulate(h):
        weights = g.size[:c]
        last = [0]*c
        t = 0
        for order,_ in table:
            left,done = rank[:],[False]*c
            for i in order:
                t += 1
                left[i] -= 1
                if i>=c or done[i]:
                    continue
                if left[i] and not lead(h,last[i],prefix[i],n,weights[i]):
                    continue
                if weights[i]==n:
                    return t
                done[i] = True
                last[i] += weights[i]
                weights[(i+1)%c] += weights[i]
                weights[i] = 0
        return 2*n*len(table)+1
    times = [simulate(h) for h in labels]
    if len(set(labels))!=c or 0 not in labels:
        raise ArithmeticError("invalid initial labels")
    return dict(fixed=times[labels.index(0)],offline=min(times),labels=labels,times=times)


def case(n,c,seed,sweeps=SWEEPS):
    g,x,table = scenario(n,c,seed,sweeps)
    return dict(n=n,c=c,seed=seed,parents=g.parent[c:],x=x,depth=PhaseStop(g).depth,
                arms={m:run_policy(g,x,table,m) for m in MODES},mature=mature(g,table))


def statistic(rows):
    keys = ("first","core","branch","alt_branch","exact","simple","local")
    data = {}
    for mode in MODES:
        u = {k:fmean(r["arms"][mode][k]/(2*r["n"]) for r in rows) for k in keys}
        u["all_exact"] = sum(r["arms"][mode]["exact"]<=SWEEPS*2*r["n"] for r in rows)
        u["simple_exact"] = sum(r["arms"][mode]["simple"]<=SWEEPS*2*r["n"] for r in rows)
        data[mode] = u
    data["warm"] = {k:fmean(r["mature"][k]/(2*r["n"]) for r in rows) for k in ("fixed","offline")}
    return data


def summary(rows):
    groups = [[r for r in rows if (r["n"],r["c"])==g] for g in FAMILIES]
    overall = statistic(rows)
    rng = random.Random(SEED+300000)
    metrics = ["leader","mass","value"]
    arrays = [[tuple(r["arms"][m]["exact"]/(2*r["n"]) for m in metrics) for r in g] for g in groups]
    dist = {"mass":[],"value":[]}
    for _ in range(REPS_CI):
        selected = [row for g in arrays for row in rng.choices(g,k=len(g))]
        leader,mass,value = (sum(x) for x in zip(*selected))
        dist["mass"].append(1-leader/mass)
        dist["value"].append(1-leader/value)
    tests = {}
    for m,s in dist.items():
        gain = 1-overall["leader"]["exact"]/overall[m]["exact"]
        lo = sorted(s)[REPS_CI//40]
        tests[m] = dict(gain=gain,lo=lo,passed=gain>=.05 and lo>0)
    return dict(primary=tests,passed=all(t["passed"] for t in tests.values()),safety_failures=0,
          max_count=max(v["counts"] for r in rows for v in r["arms"].values()),
          max_value=max(v["value"] for r in rows for v in r["arms"].values()),
          overall=overall,by_family={str(k):statistic(g) for k,g in zip(FAMILIES,groups)})


def seal(p,data):
    raw = (json.dumps(data,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode()
    if not p.exists():
        with p.open("xb") as f:
            f.write(raw)
    if p.read_bytes()!=raw:
        raise RuntimeError("would overwrite "+str(p))


def main(command):
    OUT.mkdir(exist_ok=True)
    p = OUT/"design.json"
    if command=="freeze" and not p.exists():
        seal(p,dict(utc=datetime.now(timezone.utc).isoformat(),design=design()))
    if json.loads(p.read_bytes())["design"]!=design():
        raise RuntimeError("design mismatch")
    print(sha(p),flush=True)
    if command=="freeze":
        return
    ids = [(n,c,SEED+i*REPS+j) for i,(n,c) in enumerate(FAMILIES) for j in range(REPS)]
    if command=="run":
        rows = []
        for n,c,seed in ids:
            rows.append(case(n,c,seed))
            if len(rows)%REPS==0:
                print(n,c,len(rows),flush=True)
        seal(OUT/"episodes.json",rows)
    elif command=="verify":
        rows = json.loads((OUT/"episodes.json").read_bytes())
    else:
        raise ValueError(command)
    if [(r["n"],r["c"],r["seed"]) for r in rows]!=ids:
        raise RuntimeError("case list")
    data = summary(rows)
    seal(OUT/"summary.json",data)
    print(data["primary"])
    print(sha(OUT/"episodes.json"),sha(OUT/"summary.json"))


if __name__=="__main__":
    main(sys.argv[1])
