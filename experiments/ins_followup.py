"""Later-date validation locked before requesting any new file bytes."""
from collections import Counter
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
from statistics import fmean
import sys,json

from experiments import ins_radio as radio
from experiments.ins_field import trace
from experiments.ins_ablation import check
from experiments.leader_trial import seal
from experiments.graph_replay import sha

ROOT = radio.ROOT
OUT = ROOT/"results/ins_followup"
DATA = ROOT/"data/ins_followup"
DATES={"lille":"2017.06.26-18.27.05","saclay":"2017.06.25-04.10.04",
       "strasbourg":"2017.06.30-19.13.55","grenoble":"2017.06.28-03.40.13"}
STRIDES=(1,2,5,10,20)
ARMS=(*radio.ARMS,"flat")


def design():
    files=[ROOT/"experiments"/(k+".py") for k in (
        "ins_followup","ins_ablation","ins_radio","ins_intel","ins_early","ins_field",
        "ins_residue","ins_words","unicycle","leader_trial","graph_replay","serial_sum")]
    files.extend(ROOT/"tests"/(k+".py") for k in ("test_ins_radio","test_ins_residue","test_ins_field","test_ins_followup"))
    return dict(files={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        commit=radio.COMMIT,dates=DATES,step=list(STRIDES),earlier=sha(radio.OUT/"files.json"),
        selection="Last listed June 2017 file for each of the same four sites. Same first "
         "transaction with receiver CRC and expected fields, source and packet indices. "
         "Read first 12 MiB, extend by 4 MiB until first complete transaction is known if "
         "needed. No date replacement, no dropping sites. Structural failures invalidate "
         "the four-site test; document exact issue. Group and signal construction unchanged. "
         "No new data seen before design. Later dates on the same infrastructure, not new sites.",
        design="External opportunity projection on bands 13-26. For each source burst and "
         "stride take packet indices 0,step,... below 100. Reset all state each scenario. "
         "Primary contrast whole vs flat. Same full readiness, one-bit opening, whole-block "
         "fallback, only four signed single-candidate tests vs none; no list coding. "
         "32 bit budget even on erasures. Tie and both censored count equally. No reruns "
         "or removals on adverse results. All other methods and strides descriptive.",
        decision="At stride 10 require whole completes >=80% of pooled groups, gains >=30 "
         "percentage points in mean within-site completion (equal site weights), and an "
         "improvement in mean censored event fraction at each of the four sites. Require "
         "difference in gain (whole minus flat completion, stride10 minus stride1) >=25 pp "
         "with equal site weights. All four sites represented, zero false announcements. "
         "Otherwise retain the negative result. Metric is attempts to last certificate, "
         "misses at horizon+1, divided by site-group budget. No iid intervals for shared "
         "hardware. No claim on list outperforming whole. This target is motivated by the "
         "earlier post-hoc ablation. No absolute time or transport claims.")


def run_site(site,f):
    blocks,dup,bad=radio.bursts(radio.lines(f))
    p,x,ids=radio.training(blocks)
    desc=[]
    for g,verts in radio.groups(p,x):
        values=[x[v] for v in verts]
        runs={}
        for step in STRIDES:
            ev=list(radio.project(g,verts,blocks,step))
            if not ev:
                raise ValueError("no delivery attempts")
            r=trace(g,values,ev,len(ev),0,prior=-60*256)
            a=check(g,values,ev,r)
            r["times"]["flat"]=a["first"]
            r["controls"]["flat"]=a["control"]
            runs[str(step)]=r
        desc.append(dict(n=g.n,c=g.c,parents=g.parent[g.c:],x=values,runs=runs,
                         vertices=[sorted(ids).index(v) for v in verts]))
    if not desc:
        raise ValueError("no eligible groups")
    return dict(site=site,sources=len(ids),with_rssi=len(x),used=sum(d["n"] for d in desc),
        start=blocks[0][2],end=blocks[-1][3],groups=desc,duplicates=dup,ignored=bad,
        valid=sum(len(b[4]) for b in blocks),bursts=len(blocks),
        bursts_per_band={str(k):sum(b[1]==k for b in blocks) for k in range(11,27)})


def stats(zz):
    out={}
    for a in ARMS:
        t=[max(z["times"][a]) for z in zz]
        h=[max(z["times"]["whole"]) for z in zz]
        cover=sum(v<=z["slots"] for v,z in zip(t,zz))
        out[a]=dict(complete=cover,rate=cover/len(zz),fraction=fmean(v/z["slots"] for v,z in zip(t,zz)),
            wins_whole=sum(u<v for u,v in zip(h,t)),ties=sum(u==v for u,v in zip(h,t)))
    for k in ("slots","delivered","charge","tree_attempts"):
        out[k]=sum(z[k] for z in zz)
    out["groups"]=len(zz)
    return out


def analyze(rows):
    if set(rows)!=set(DATES):
        raise ValueError("sites")
    stats_by={}
    for step in STRIDES:
        refs={s:[q["runs"][str(step)] for q in r["groups"]] for s,r in rows.items()}
        sites={s:stats(v) for s,v in refs.items()}
        rates={a:fmean(r[a]["rate"] for r in sites.values()) for a in ARMS}
        times={a:fmean(r[a]["fraction"] for r in sites.values()) for a in ARMS}
        stats_by[str(step)]=dict(sites=sites,pooled=stats([z for v in refs.values() for z in v]),
                                 rates=rates,times=times,delta=rates["whole"]-rates["flat"])
    target=stats_by["10"]
    better=sum(q["whole"]["fraction"]<q["flat"]["fraction"] for q in target["sites"].values())
    gap=target["delta"]-stats_by["1"]["delta"]
    gates=[target["pooled"]["whole"]["rate"]>=.8,target["delta"]>=.30,better==4,gap>=.25]
    return dict(strides=stats_by,better=better,gap=gap,gates=gates,passed=all(gates))


def main(cmd):
    OUT.mkdir(exist_ok=True)
    p=OUT/"design.json"
    if cmd=="freeze" and not p.exists():
        seal(p,dict(utc=datetime.now(timezone.utc).isoformat(),design=design()))
    if json.loads(p.read_bytes())["design"]!=design():
        raise ValueError("design mismatch")
    print(sha(p),flush=True)
    if cmd=="freeze":
        return
    sources={s:DATA/(s+".gz.part") for s in DATES}
    meta=OUT/"source.json"
    if cmd=="bind" and not meta.exists():
        seal(meta,dict(utc=datetime.now(timezone.utc).isoformat(),
            files={s:[f.stat().st_size,sha(f)] for s,f in sources.items()}))
    if json.loads(meta.read_bytes())["files"]!={s:[f.stat().st_size,sha(f)] for s,f in sources.items()}:
        raise ValueError("raw source drift")
    if cmd=="bind":
        return
    if cmd not in ("run","replay","verify"):
        raise ValueError(cmd)
    rows={}
    for site,f in sources.items():
        dest=OUT/(site+".json")
        if cmd!="run" and not dest.exists():
            raise FileNotFoundError(dest)
        if cmd=="replay" or not dest.exists():
            seal(dest,run_site(site,f))
        rows[site]=json.loads(dest.read_bytes())
        print(site,rows[site]["used"],flush=True)
    out=analyze(rows)
    seal(OUT/"summary.json",out)
    seal(OUT/"files.json",{f.name:sha(f) for f in OUT.glob("*.json") if f.name!="files.json"})
    print(out["gates"],out["gap"],sha(OUT/"files.json"))


if __name__=="__main__":
    main(sys.argv[1])
