"""Historical Intel Lab temperatures, directed link averages, simulated delivery."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
from decimal import Decimal,ROUND_HALF_UP
import gzip
import json
from pathlib import Path
import random
from statistics import fmean,median
import sys
from experiments.ins_field import topology,attempts,trace,ARMS
from experiments.graph_replay import sha
from experiments.leader_trial import seal

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data/ins_intel"
OUT = ROOT/"results/ins_intel"
EPOCHS,SEED,REPS=128,62937053,5000
MODES={"iid":0,"sticky":.75}
SOURCES={"level":0,"center":10000}
INPUTS={"connectivity.txt":"267a2bf3fcfb911df7e6746a9aee38bfbdd124caa566e05d2466d8a11666a6d8",
        "data.txt.gz":"d99288c8f406ca6604d359ceaa0d8adfffa79e7095061a1e27dc4399f48c7225"}


def design():
    for k,h in INPUTS.items():
        if sha(DATA/k)!=h:
            raise ValueError(k)
    files = [ROOT/"experiments"/(k+".py") for k in ("ins_residue","ins_field","ins_early",
         "ins_words","ins_intel","unicycle","graph_replay","leader_trial","serial_sum")]
    files += [ROOT/"tests"/(k+".py") for k in ("test_ins_residue","test_ins_field")]
    return dict(raw=INPUTS,code={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        epochs=EPOCHS,seed=SEED,reps=REPS,modes=MODES,sources=SOURCES,
        input="MIT Intel lab aggregate directed reception probabilities over the full "
          "deployment. The table is a fixed design covariate, not a held-out predictor. "
          "Inspected availability, field counts and connectivity distribution. "
          "March 2004 at hours 00,06,12,18. Median of complete 8-field temperatures per "
          "mote in the given hour, at least one. Clip to [0,60] deg C then round to 1/500. "
          "Known reference 20 deg C for prior or equivalent centered representation, "
          "no fitted parameters. Greedy bottleneck expansion <=32 nodes on min directed "
          "p>=0.35 plus strongest non-tree edge. Keep all hours with n>=8 and a cycle. "
          "Log all exclusions. No imputations. Same sum after adding the known offset.",
        service="Each sweep shuffles directed edges once. The IID Bernoulli and sticky "
          "two-state models use identical uniforms. Fresh success per edge with its own p, "
          "then retain previous outcome with probability rho and redraw otherwise. "
          "Failed opportunities still pay 32 bits and make no state change at either "
          "endpoint. Atomic outcome is shared; no claim of implementable free ACK or "
          "recovery from hidden losses. All attempts charged including after solution. "
          "10+21+1. Tree uses changed service and pays separately. Reach is a causal envelope.",
        arms=list(ARMS),measures="Restricted mean last local certificate time divided by "
          "2n, censored at 128 sweeps plus one attempt. Abort on errors. No resubmission. "
          "Report every mode and representation. Mean within day over eligible hours "
          "and four conditions, then equal weight days. Primary list vs whole and verify. "
          "Per contrast >=5% reduction in ratio of means, one-sided 97.5% lower >0, "
          "no extra cap misses, >=20 days; else retain negative. Conditional paired "
          "circular calendar-block bootstrap, length 3 days, 5000 draws resampling all "
          "31 calendar days and omitting missing days inside each draw. Diagnostics "
          "for 1/7 day blocks, early no opening for 8 contacts, nearest prior, digits, "
          "tree and reach. Compare same input under global centering to reveal sensitivity.")


def connectivity():
    p={}
    for line in (DATA/"connectivity.txt").read_bytes().splitlines():
        r=line.split()
        if len(r)==3 and int(r[1])>0:
            p[int(r[0]),int(r[1])]=float(r[2])
    if len(p)!=54*54 or not 0<=min(p.values())<=max(p.values())<=1:
        raise ValueError("link table")
    return p


def windows():
    values=defaultdict(lambda:defaultdict(list))
    counts=Counter()
    with gzip.open(DATA/"data.txt.gz","rb") as f:
        for line in f:
            counts["raw"]+=1
            r=line.split()
            if len(r)!=8 or not r[0].startswith(b"2004-03-"):
                continue
            counts["complete_march"]+=1
            d,h,i=int(r[0][-2:]),int(r[1][:2]),int(r[3])
            if h in (0,6,12,18) and i in range(1,55):
                v=Decimal(r[4].decode("ascii"))
                if not v.is_finite():
                    raise ValueError("nonfinite")
                values[d,h][i].append(v)
                counts["used_for_medians"]+=1
    p=connectivity()
    excluded=[]
    items=[]
    for d in range(1,32):
        for h in (0,6,12,18):
            v=values[d,h]
            info=topology(v,p,minimum=.35)
            if not info or info[0].n<8:
                excluded.append([d,h,len(v),info[0].n if info else 0])
                continue
            g,ids=info
            data=[median(v[i]) for i in ids]
            x=[int((min(60,max(0,a))*500).to_integral_value(rounding=ROUND_HALF_UP))
               if 0<a<60 else (0 if a<=0 else 30000) for a in data]
            items.append(dict(d=d,h=h,ids=ids,c=g.c,n=g.n,parents=g.parent[g.c:],
                x=x,available=len(v),counts=[len(v[i]) for i in ids],
                clipped=sum(a<0 or a>60 for a in data)))
    return dict(counts=dict(counts),excluded=excluded,items=items)


def simulate(row):
    from experiments.unicycle import Network
    p=connectivity()
    g=Network(row["c"],row["parents"])
    seed=SEED+row["d"]*24+row["h"]
    entries={}
    for k,rho in MODES.items():
        slots=list(attempts(g,row["ids"],p,seed,EPOCHS,rho))
        for a,offset in SOURCES.items():
            x=[v-offset for v in row["x"]]
            entries[k+"_"+a]=trace(g,x,slots,EPOCHS*2*g.n,offset)
        if entries[k+"_level"]["plan"]!=entries[k+"_center"]["plan"]:
            raise ArithmeticError("unpaired")
    return dict(d=row["d"],h=row["h"],n=g.n,entries=entries)


def contrast(days,a,b,length):
    rng=random.Random(SEED+length)
    def gain(keys):
        v=[days[k] for k in keys if k in days]
        return 1-sum(r[a] for r in v)/sum(r[b] for r in v)
    draws=[]
    for _ in range(REPS):
        keys=[]
        while len(keys)<31:
            k=rng.randrange(31)
            keys.extend(1+(k+j)%31 for j in range(length))
        draws.append(gain(keys[:31]))
    draws.sort()
    return dict(gain=gain(range(1,32)),lower=draws[REPS//40],upper=draws[-REPS//40-1])


def analyze(rows):
    if len(set((r["d"],r["h"]) for r in rows))!=len(rows):
        raise ValueError("duplicated window")
    reports={}
    pool=defaultdict(list)
    misses=Counter()
    for k in rows[0]["entries"]:
        group=[r["entries"][k] for r in rows]
        arms={}
        times=[{a:max(z["times"][a])/(2*r["n"]) for a in ARMS} for r,z in zip(rows,group)]
        for r,v in zip(rows,times):
            pool[r["d"]].append(v)
        for a in ARMS:
            bad=sum(t[a]>EPOCHS for t in times)
            misses[a]+=bad
            arms[a]=dict(mean=fmean(t[a] for t in times),miss=bad,
                wins_list=sum(t["list"]<t[a] for t in times),
                ties=sum(t["list"]==t[a] for t in times),
                at32=sum(t[a]<=32 for t in times))
        reports[k]=dict(arms=arms,slots=sum(v["slots"] for v in group),
            delivered=sum(v["delivered"] for v in group),charged=sum(v["charge"] for v in group),
            tree_attempts=sum(v["tree_attempts"] for v in group),
            causes=dict(sum((Counter(z["causes"]["list"]) for z in group),Counter())))
    days={k:{a:fmean(t[a] for t in v) for a in ARMS} for k,v in pool.items()}
    tests={a:{str(b):contrast(days,"list",a,b) for b in (1,3,7)}
           for a in ("whole","verify","early","prior")}
    return dict(n=len(rows),days=len(days),misses=dict(misses),modes=reports,
                daily={a:fmean(q[a] for q in days.values()) for a in ARMS},
                comparisons=tests,passed=len(days)>=20 and all(
                    tests[a]["3"]["gain"]>=.05 and tests[a]["3"]["lower"]>0
                    and misses["list"]<=misses[a] for a in ("whole","verify")))


def main(cmd):
    OUT.mkdir(exist_ok=True)
    p=OUT/"design.json"
    if cmd=="freeze" and not p.exists():
        seal(p,dict(utc=datetime.now(timezone.utc).isoformat(),design=design()))
    if design()!=json.loads(p.read_bytes())["design"]:
        raise ValueError("design drift")
    print(sha(p),flush=True)
    if cmd=="freeze":
        return
    if cmd not in ("run","replay","verify"):
        raise ValueError(cmd)
    q=OUT/"windows.json"
    if cmd!="run" and not q.exists():
        raise FileNotFoundError(q)
    if not q.exists() or cmd=="replay":
        seal(q,windows())
    source=json.loads(q.read_bytes())
    print(len(source["items"]),source["excluded"],flush=True)
    rows=[]
    for r in source["items"]:
        f=OUT/("d%02dh%02d.json"%(r["d"],r["h"]))
        if cmd!="run" and not f.exists():
            raise FileNotFoundError(f)
        if not f.exists() or cmd=="replay":
            seal(f,simulate(r))
        rows.append(json.loads(f.read_bytes()))
        if len(rows)%20==0:
            print(len(rows),flush=True)
    out=analyze(rows)
    seal(OUT/"summary.json",out)
    seal(OUT/"files.json",{f.name:sha(f) for f in OUT.glob("*.json") if f.name!="files.json"})
    print(out["daily"],out["passed"],sha(OUT/"files.json"))


if __name__=="__main__":
    main(sys.argv[1])
