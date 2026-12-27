"""Paired simulations of passive and active ring readouts. No model calls.

Run from the project root: python -B experiments/arc_trial.py freeze, then ... run.
The matched-contact protocols are only compared on the exogenous schedule.
"""
import argparse
import itertools
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.arc_observer import Observer, latest, make_arc, sigmoid, center, bernoulli_kl
from experiments.bounded_sources import WEIGHTS, probabilities
from experiments.graph_replay import S0, sha

OUT = ROOT/"results/arc_trial"
SEED, REPS = 460186, 256
B, UNIT = 32767, 1.5/32767
EPS, TOL = .01, 1e-11
SIZES = (4,8,16)
MODES = ("random","residual")
OBS = ("one","two","intersection","history")
ACTIVE = ("tree","delta","relay_one","relay_two","relay_intersection","relay_history")
SIDES = (1,-1)


def design():
    files = ("experiments/arc_trial.py","experiments/arc_observer.py","experiments/graph_replay.py",
             "experiments/bounded_sources.py","tests/test_arc_trial.py","tests/test_arc_observer.py")
    return dict(files={path:sha(ROOT/path) for path in files}, s0=sha(S0),
        nodes=list(SIZES), replicates=REPS, seed=SEED, bound=B, unit=UNIT, eps=EPS, tolerance=TOL,
        source="Balanced H. IID given H. Integer x in [-B,B], mass proportional to "
               "exp((2H-1)*unit*x/2). Exact posterior sigmoid(unit*sum(x)).",
        slots="Up to 2n^2 serial opportunities. Deadline D=3n^2/4. Every 2n slots, two "
              "independent permutations of senders. Second visit sends the other direction.",
        first="Uniform pre-drawn side vs local maximum absolute change in outgoing sum, "
              "same pre-drawn tie break. No bids. Send only changed lengths.",
        passive="Unmodified additive extrinsic caches. All nodes, first hitting times capped at "
                "2n^2 + 1 incl. failures. Compare one or two distinct last packets per direction "
                "to all history. Exact integer feasible interval and KL<=eps. Compare raw, "
                "temperature, two snapshot mean and robust centers at D. For window methods "
                "also retain the single lowest-radius prediction to date, first in ties. "
                "Intersection keeps two more integers to intersect every past two-window bound.",
        primary="n=16 residual. Relative saving in capped mean local first-exact slots, history "
                "vs intersection. Develop memory claim only if >=5%, paired bootstrap "
                "95% lower limit>0 and no certificate violations. 4000 resamples of episodes.",
        active="Random opportunities only. Tree cuts edge (0,n-1) and sends each complete "
               "subtree once. Delta floods only new ordered origins, up to n-1 per direction. "
               "Active scalar relays replace remaining traffic by exact totals once known. "
               "Stop tracking at all nodes exact or cap. Secondary matched limit 4n^2 bytes "
               "and D: freeze before first overflow; silence free, no out-of-band stops.",
        wire="Dedicated directed links. Scalar int32 + uint16 length (0 signals total); "
             "tree int32. Delta uses 1B count and int16 per new source, implicit IDs. "
             "No setup, framing or contention. No free priority service.",
        network_gate="No network efficiency claim unless relay_history improves both mean capped "
                     "all-exact time and mean tracked bytes over every active alternative at n=16 "
                     "and does not lose matched-budget root coverage. No inference on endpoints.",
        replay="Known S0 training, all 24 placements per claim, root 0 only. Q=10^6. "
               "Inflate sum by n/2 units + one guard for original scores. No new calls. "
               "Grouped exploratory only.")


def draw(n, rng):
    sign = rng.choice(SIDES)
    signals = []
    while len(signals)<n:
        x = rng.randint(-B,B)
        if rng.random() < math.exp(UNIT*(sign*x-B)/2):
            signals.append(x)
    return tuple(signals)


def contacts(x,seed,mode):
    """Iterator emits only actual contacts; payload is unavailable to comparison protocols."""
    if mode not in MODES:
        raise ValueError(mode)
    n = len(x)
    cache = {}
    rng = random.Random(seed)
    for _ in range(n):
        chosen = {}
        for first in (True,False):
            order = rng.sample(range(n),n)
            for i in order:
                # Link (i,s) sends i -> i-s. Its parent is (i+s,s).
                if first:
                    coin = rng.choice(SIDES)
                    def change(s):
                        candidate = x[i]+(cache.get(((i+s)%n,s)) or 0)
                        return abs(candidate-cache.get((i,s),0))
                    side = coin if mode=="random" or change(coin)>=change(-coin) else -coin
                    chosen[i] = side
                else:
                    side = -chosen[i]
                if mode=="residual":
                    cache[i,side] = x[i]+cache.get(((i+side)%n,side),0)
                yield i,side


def rotated(x,j):
    return x[j:]+x[:j]


def empty(n):
    return [{s:[] for s in SIDES} for _ in range(n)]


def send(hist,x,i,s):
    incoming = hist[i][s]
    pkt = make_arc(x[i],incoming[-1] if incoming else None)
    if not -(2**31) <= pkt.value < 2**31 or not pkt.length < 2**16:
        raise OverflowError("wire field")
    received = hist[(i-s)%len(x)][s]
    if received and received[-1] == pkt:
        return None
    if received and received[-1].length >= pkt.length:
        raise ArithmeticError("out-of-order packet")
    received.append(pkt)
    return pkt


def robust(readers,j,hist,bounds,method,limits):
    r = readers[j]
    if method == "history":
        return r.interval()
    lo,hi = latest(r.local,bounds,hist[j],1 if method=="one" else 2).interval()
    if method=="intersection":
        low,high = limits[j]
        lo,hi = limits[j] = max(low,lo),min(high,hi)
        if lo>hi:
            raise ArithmeticError("incompatible windows")
    return lo,hi


def risk(lo,hi,total):
    q,radius = center(lo,hi,UNIT)
    regret = bernoulli_kl(sigmoid(UNIT*total),q)
    if not lo<=total<=hi or regret>radius+TOL:
        raise ArithmeticError("unsafe KL certificate")
    return regret,radius


def passive(x,route):
    n,total = len(x),sum(x)
    end,d = 2*n*n,3*n*n//4
    bound = (B,)*n
    hist, readers = empty(n),[Observer(v,bound) for v in x]
    limits = [r.interval() for r in readers]
    last = list(x)
    old = list(x)
    sent = 0
    out = {}
    hits = {key:[end+1]*n for key in ["covered"]+[m+t for m in OBS for t in ("_exact","_safe")]}
    stop_loss = {m:[None]*n for m in OBS}
    best = {m:[risk(v-(n-1)*B,v+(n-1)*B,total) for v in x] for m in OBS}
    for t,(i,s) in enumerate(route,1):
        j = (i-s)%n
        packet = send(hist,x,i,s)
        if packet:
            sent += 6
            readers[j].observe(s,packet)
            old[j],last[j] = last[j],x[j]+sum(a[-1].value for a in hist[j].values() if a)
            mass = 1+sum(a[-1].length for a in hist[j].values() if a)
            if mass >= n:
                hits["covered"][j] = min(t,hits["covered"][j])
            for m in OBS:
                lo,hi = robust(readers,j,hist,bound,m,limits)
                regret,radius = risk(lo,hi,total)
                if radius < best[m][j][1]:
                    best[m][j] = regret,radius
                if lo==hi:
                    hits[m+"_exact"][j] = min(t,hits[m+"_exact"][j])
                if radius <= EPS and stop_loss[m][j] is None:
                    hits[m+"_safe"][j] = t
                    stop_loss[m][j] = regret
        if t == d:
            out["bytes_D"] = sent
            p = sigmoid(UNIT*total)
            losses = {"raw":[],"temp":[],"mean2":[]}
            for j in range(n):
                mass = 1+sum(a[-1].length for a in hist[j].values() if a)
                scores = (last[j],last[j]*min(mass,n)/mass,(last[j]+old[j])/2)
                for m,v in zip(losses,scores):
                    z = v*UNIT
                    # Cross entropy in logits, avoiding saturation.
                    ce = math.log1p(math.exp(-abs(z)))+((1-p)*z if z>=0 else -p*z)
                    h = -p*math.log(p)-(1-p)*math.log1p(-p)
                    losses[m].append(max(0.,ce-h))
            for m,vs in losses.items():
                out[m+"_kl_D"] = fmean(vs)
            for m in OBS:
                rs = [risk(*robust(readers,j,hist,bound,m,limits),total) for j in range(n)]
                out[m+"_kl_D"] = fmean(v[0] for v in rs)
                out[m+"_radius_D"] = fmean(v[1] for v in rs)
                out[m+"_best_kl_D"] = fmean(v[0] for v in best[m])
                out[m+"_best_radius_D"] = fmean(v[1] for v in best[m])
            out["records_D"] = fmean(len(r.table)-2 for r in readers)
    if t != end:
        raise ValueError("incomplete schedule")
    for m,h in hits.items():
        out[m+"_time"] = fmean(h)
        out[m+"_by_D"] = fmean(t<=d for t in h)
        out[m+"_fail"] = fmean(t>end for t in h)
    for m in OBS:
        out[m+"_first_safe_max_kl"] = max((v for v in stop_loss[m] if v is not None),default=0.)
    return out


def traffic(x,route,method):
    """Independent sender caches. Comparators never read scalar packets from another arm."""
    n = len(x)
    hist = empty(n)
    obs = [Observer(v,(B,)*n) for v in x]
    limits = [r.interval() for r in obs]
    maps = [{j:v} for j,v in enumerate(x)]
    sent = {}
    solved = [None]*n
    used,limit = 0,4*n*n
    d = 3*n*n//4
    at_limit = at_deadline = None
    end = 2*n*n
    for t,(i,s) in enumerate(route,1):
        j = (i-s)%n
        size,new = 0,None
        if method=="tree":
            # Each directed subtree reports once when complete.
            if abs(i-j)==1 and (i,s) not in sent:
                leaf = i+s not in range(n)
                if leaf or (i+s,s) in sent:
                    sent[i,s] = x[i]+sent.get((i+s,s),0)
                    size = 4
                    if all((k,k-j) in sent for k in (j-1,j+1) if 0<=k<n):
                        new = x[j]+sum(sent[k,k-j] for k in (j-1,j+1) if 0<=k<n)
        elif method=="delta":
            # Consecutive origins in this direction, already-known prefix implicit.
            ran = sent.get((i,s),0)
            cursor = ran
            # Use *only* the previous ordered stream, not simulator-wide source values.
            extent = min(n-1,1+sent.get(((i+s)%n,s),0))
            while cursor < extent:
                k = (i+s*cursor)%n
                maps[j][k] = maps[i][k]
                cursor += 1
            if cursor > ran:
                size = 1+2*(cursor-ran)
                sent[i,s] = cursor
                if len(maps[j])==n:
                    new = sum(maps[j].values())
        elif method in ACTIVE:
            if solved[i] is not None:
                if (i,s) not in sent:
                    sent[i,s] = solved[i]
                    new,size = solved[i],6
            else:
                packet = send(hist,x,i,s)
                if packet:
                    size = 6
                    obs[j].observe(s,packet)
                    lo,hi = robust(obs,j,hist,(B,)*n,method[6:],limits)
                    if lo==hi:
                        new = lo
        else:
            raise ValueError(method)
        if at_limit is None and (used+size>limit or t>d):
            at_limit = sum(v is not None for v in solved)/n
        used += size
        if new is not None:
            if new != sum(x):
                raise ArithmeticError("incorrect all-reduce")
            solved[j] = new
        if t==d:
            at_deadline = sum(v is not None for v in solved)/n
        if all(v is not None for v in solved):
            break
    done = all(v is not None for v in solved)
    return dict(time=t if done else end+1, wire=used, fail=int(not done),
                by_D=1. if at_deadline is None else at_deadline,
                matched=1. if at_limit is None else at_limit)


def replay():
    data = json.loads(S0.read_bytes())
    if not data["audit"]["ok"] or data["total"]["invalid"] or data["total"]["cases"] != 24:
        raise ValueError("S0 not usable")
    scale = 10**6
    def label(v):
        return "S" if v>.4+1e-12 else "C" if v<-.4-1e-12 else "N"
    groups = []
    for k,row in enumerate(data["rows"]):
        raw = [row["raw"][f"r{j}"]["probs"] for j in range(4)]
        vals = [w*(p[2]-p[0]) for w,p in zip(WEIGHTS,raw)]
        exact = math.fsum(vals)
        if max(abs(p-q) for p,q in zip(probabilities(exact),row["methods"]["prefix4"]["probs"]))>TOL:
            raise ValueError("wrong comparator")
        for mode in MODES:
            sample = []
            for idx,perm in enumerate(itertools.permutations(range(4))):
                x = tuple(round(vals[j]*scale) for j in perm)
                b = tuple(math.ceil(WEIGHTS[j]*scale) for j in perm)
                hist = empty(4)
                r = Observer(x[0],b)
                limits = [r.interval()]
                first = {m:33 for m in OBS}
                record = dict(round_flip=int(label(sum(x)/scale)!=label(exact)))
                for t,(i,s) in enumerate(contacts(x,SEED+24*k+idx,mode),1):
                    pkt = send(hist,x,i,s)
                    if pkt and (i-s)%4==0:
                        r.observe(s,pkt)
                    for m in OBS:
                        lo,hi = robust([r],0,hist,b,m,limits)
                        if not lo <= sum(x) <= hi or not lo-3 <= exact*scale <= hi+3:
                            raise ArithmeticError("unsafe score interval")
                        a,b1 = label((lo-3)/scale),label((hi+3)/scale)
                        if a==b1:
                            if a!=label(exact):
                                raise ArithmeticError("wrong certified label")
                            first[m] = min(first[m],t)
                        if t==12:
                            record[m+"_tv"] = sum(abs(a-b) for a,b in zip(
                                probabilities((lo+hi)/(2*scale)),probabilities(exact)))/2
                for m in OBS:
                    record[m+"_D"] = int(first[m]<=12)
                    record[m+"_end"] = int(first[m]<=32)
                    record[m+"_time"] = first[m]
                sample.append(record)
            groups.append(dict(case=row["case"],mode=mode,**average(sample)))
    return groups


def average(rows):
    return {k:fmean(r[k] for r in rows) for k,v in rows[0].items() if type(v) in (int,float)}


def paired(a,b):
    rng = random.Random(SEED+319)
    def saving(ids):
        return 1-sum(a[i] for i in ids)/sum(b[i] for i in ids)
    ids = range(len(a))
    boot = sorted(saving(rng.choices(ids,k=len(ids))) for _ in range(4000))
    return dict(saving=saving(ids),ci=[boot[99],boot[3899]])


def simulate():
    episodes,stats,net = [],[],[]
    for n in SIZES:
        for rep in range(REPS):
            seed = SEED+n*10000+rep
            x = draw(n,random.Random(seed))
            sample = {}
            for mode in MODES:
                route = list(contacts(x,seed+1000000,mode))
                sample[mode] = passive(x,route)
                if mode=="random":
                    sample["traffic"] = {m:traffic(x,route,m) for m in ACTIVE}
            episodes.append(dict(n=n,rep=rep,x=x,**sample))
        block = episodes[-REPS:]
        for mode in MODES:
            group = [e[mode] for e in block]
            stats.append(dict(n=n,mode=mode,**average(group),max_regret_at_stop=max(
                g[m+"_first_safe_max_kl"] for g in group for m in OBS)))
        for m in ACTIVE:
            net.append(dict(n=n,method=m,**average([e["traffic"][m] for e in block])))
    a,b = ([e["residual"][m+"_exact_time"] for e in block] for m in ("history","intersection"))
    primary = paired(a,b)
    primary["pass"] = primary["saving"]>=.05 and primary["ci"][0]>0
    base = net[-1]
    primary["network_pass"] = all(base["time"]<r["time"] and base["wire"]<r["wire"]
            and base["matched"]>=r["matched"] for r in net[-len(ACTIVE):-1])
    s0 = replay()
    return dict(primary=primary,passive=stats,network=net,replay=[
        dict(mode=m,**average([g for g in s0 if g["mode"]==m])) for m in MODES],
        per_claim=s0,episodes=episodes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action",choices=["freeze","run","verify"])
    action = ap.parse_args().action
    seal,file = OUT/"design.json",OUT/"analysis.json"
    if action=="freeze":
        OUT.mkdir(exist_ok=True)
        with seal.open("x",encoding="utf8") as f:
            json.dump(dict(time=datetime.now(timezone.utc).isoformat(),spec=design()),f,indent=2)
        print("frozen",sha(seal))
        return
    if design()!=json.loads(seal.read_bytes())["spec"]:
        raise RuntimeError("changed specification")
    result = dict(design_sha=sha(seal),**simulate())
    if action=="run":
        with file.open("x",encoding="utf8") as f:
            json.dump(result,f,allow_nan=False)
    elif json.loads(json.dumps(result,allow_nan=False))!=json.loads(file.read_bytes()):
        raise RuntimeError("verification failed")
    print(action,result["primary"],len(result["episodes"]),sha(file))


if __name__=="__main__":
    main()
