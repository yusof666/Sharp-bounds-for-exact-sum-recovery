"""Frozen finite-word study for the Information Sciences research track.

Run freeze before run. Verify replays from the archive and the fixed seed list.
All experiments are local discrete-event traces, not live exchanges.
"""
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import random
from statistics import fmean
import sys

from experiments.arc_trial import draw
from experiments.ins_words import Finite,Wire,ModularSerial
from experiments.ins_contact import START,STOP,cases
from experiments.leader_trial import scenario,choose,seal
from experiments.phase_stop import PhaseStop
from experiments.unicycle import Packet
from experiments.graph_replay import sha

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/ins_words"
FAMILIES = ((16,4),(16,8),(16,12),(32,8),(32,16),(32,24))
NREP,BASE,B,HORIZON,REPS = 24,13952231,32767,96,5000
MAIN = ("random","burst")
ARMS = {"verify":(4,4),"digits":(0,4),"one":(1,4),"whole":(4,0)}
NAMES = (*ARMS,"serial","fast","tree","reach")


def design():
    files = [Path(__file__),ROOT/"data/ins_workplace/workplace_InVS_tij.dat.zip"]+[
        ROOT/"experiments"/(p+".py") for p in ("ins_contact","ins_words","leader_trial","arc_trial",
           "phase_stop","serial_sum","graph_replay","unicycle")]+[
        ROOT/"tests"/(p+".py") for p in ("test_ins_words","test_ins_contact","test_ins_trial")]
    return dict(files={f.relative_to(ROOT).as_posix():sha(f) for f in files},base=BASE,bound=B,
        horizon=HORIZON,bootstrap=REPS,per_stratum=NREP,strata=list(map(list,FAMILIES)),
        scope="Research only. New seeds. Old simulations inspected for development. "
         "Integer sensor law from arc_trial. Exogenous directed "
         "activations with immediate delivery, no suppressed packets, no extra timer.",
        synthetic="Random order from scenario sender list and tie ranks, directed edges once "
         "each epoch. Burst uses same schedule with 2n additional random activations sampled "
         "with replacement from cycle arcs inserted at one random point per epoch. "
         "Same integer signals and topology, same exogenous trace for all arms. "
         "Secondary plain from leader_trial uses same sender/rank tokens as random, "
         "precomputed with integer counts only. Minimum-width sensitivity on burst.",
        physical="Main 8-bit mass, 24-bit signed modular sum and one paid bit each activation "
         "including waits, zeros and continued forwarding. Tight = n.bit_length and "
         "(2*n*B).bit_length plus one. Fixed horizon even after success. Exact fast "
         "uses unbounded inputs for reference. Tree can change protocol, drop one ring "
         "edge and send an exact partial sum once each direction. Reach is an unlimited "
         "payload causal envelope, not a feasible one-bit reference. No latency claims.",
        methods={k:list(v) for k,v in ARMS.items()},
        intervention="G tests (0,1,4) on candidate differences from 2n recent distinct changes, "
         "block size four or all remaining low bits. No guesses accepted without verification. "
         "ModularSerial is the fixed-tree serial digit baseline with modular arc lifting.",
        metric="T = maximum first certified exact among nodes. T clipped to actual horizon+1 "
         "on any failure, normalized by number of directed contacts per epoch. Also report "
         "node time, coverage at epoch 24, cap misses, ties, reasons, and wire wraps. "
         "Primary ratio 1-mean(T_verify)/mean(T_control) vs digits and serial, mean of "
         "random and burst per seed first. One-sided 97.5% lower percentile per contrast "
         "from 5000 paired bootstrap draws within each (n,c). Require both point savings "
         ">=5%, both lowers >0, no wrong certificates, and verify no more timeouts "
         "than either control pooled. Secondary analyses descriptive including one, "
         "whole, exact fast, tight, plain and contacts. No claims for fastest schedules.",
        contacts="2013 SocioPatterns workplace. Topologies built on first 3 observed days, "
         "previously inspected missing-edge counts. Replay remaining time once including "
         "inactive graphs. Two within-timestamp orders, identical synthetic signals, "
         "no repetitions. Count coverage at final time; report only descriptive counts "
         "because subgraphs share underlying events. No human labels or identity model.",
        conduct="The generated signal, packet or trace never depends on the readout. "
         "Assert every emitted value vs exact integer sum. Any failure invalidates the run. "
         "No retries. Stamps on real traces are relative observation-window end seconds.")


def route(g,table,kind,seed):
    rng = random.Random(BASE*2+seed)
    core = [e for e in g.edges if max(e)<g.c]
    prefix = [sum(g.size[:i+1]) for i in range(g.c)]
    cache = {}
    out = []
    for order,rank in table:
        available = [ns[:] for ns in rank]
        block = []
        for i in order:
            if kind=="plain":
                # No source values enter this route. Primary observers do not get
                # the scheduling cache, tie ranks, epoch boundary or remote slots.
                j,p = choose(g,i,available[i],0,cache,"plain",prefix)
                cache[i,j] = p
            else:
                j = available[i][0]
            available[i].remove(j)
            block.append((i,j))
        if kind=="burst":
            k = rng.randrange(len(block)+1)
            block[k:k] = rng.choices(core,k=2*g.n)
        out.extend(block)
    return [(t,i,j) for t,(i,j) in enumerate(out,1)]


def trace(g,x,events,w,cap,early):
    n,c = g.n,g.c
    direct = {a:Finite(g,x,w,*pars) for a,pars in ARMS.items()}
    serial,fast = ModularSerial(g,w),PhaseStop(g)
    answers = {k:[cap]*n for k in NAMES}
    pending = {k:n for k in NAMES}
    extra = {k:hashlib.sha256() for k in (*direct,"serial","fast")}
    raw = {}
    unbounded = {}
    truth = sum(x)
    reach = [1<<i for i in range(n)]
    nbr = [[j for j in g.neighbors(i) if {i,j}!={0,c-1}] for i in range(n)]
    known = [{} for i in range(n)]
    sent = set()
    occupied = wraps_m = wraps_y = max_m = max_y = 0
    trail = hashlib.sha256()
    def record(k,t,i,y):
        if y is not None:
            if y!=truth:
                raise ArithmeticError(("incorrect certificate",k,t,i,y,truth))
            if answers[k][i]==cap:
                answers[k][i] = t
                pending[k] -= 1
            if answers["reach"][i]==cap:
                raise ArithmeticError("missing causal input")
    for t,i,j in events:
        if t>=cap:
            raise ValueError("bad horizon")
        r,z = raw[i,j] = w.packet(g,i,j,x[i],raw)
        m,y = 1,x[i]
        for a in g.neighbors(i):
            if a!=j:
                a_m,a_y = unbounded.get((a,i),(0,0))
                m += a_m
                y += a_y
        unbounded[i,j] = m,y
        if (r,z)!=(m%w.C,y%w.Q):
            raise ArithmeticError("wire mismatch")
        trail.update(f"{t},{i},{j},{r},{z};".encode())
        wraps_m += int(m!=r)
        wraps_y += int(w.signed(z)!=y)
        max_m,max_y = max(max_m,m),max(max_y,abs(y))
        reach[j] |= reach[i]
        if reach[j]==(1<<n)-1 and answers["reach"][j]==cap:
            answers["reach"][j] = t
            pending["reach"] -= 1
        if j in nbr[i] and (i,j) not in sent and all(u in known[i] for u in nbr[i] if u!=j):
            known[j][i] = x[i]+sum(v for u,v in known[i].items() if u!=j)
            sent.add((i,j))
            occupied += 1
            if len(known[j])==len(nbr[j]):
                record("tree",t,j,x[j]+sum(known[j].values()))
        for k,app in direct.items():
            bit = app.step(i,j,r,z)
            extra[k].update(bytes([bit]))
            for u in (i,j):
                record(k,t,u,app.nodes[u].answer)
        bit = serial.step_mod(i,j,x[i],r,z)
        extra["serial"].update(bytes([bit]))
        flag = fast.step(i,j,Packet(m,y))
        extra["fast"].update(bytes([flag]))
        for u in (i,j):
            record("serial",t,u,serial.estimate(u,x[u]))
            record("fast",t,u,fast.estimate(u,x[u]))
    for k,v in answers.items():
        if v.count(cap)!=pending[k]:
            raise ArithmeticError("counter")
    tallies = {k:dict(Counter(node.how or "pending" for node in eng.nodes[c:]))
               for k,eng in direct.items()}
    return dict(cap=cap,at=early,events=len(events),m_bits=w.m_bits,y_bits=w.y_bits,
        charged=len(events)*(1+w.m_bits+w.y_bits),tree_sends=occupied,
        large_m=wraps_m,large_y=wraps_y,max_m=max_m,max_y=max_y,
        trace=trail.hexdigest(),controls={a:v.hexdigest() for a,v in extra.items()},
        answers=answers,methods=tallies)


def synth(n,c,seed):
    g,x,table = scenario(n,c,seed,HORIZON)
    entries = {}
    for k in (*MAIN,"plain"):
        events = route(g,table,k,seed)
        per = 4*n if k=="burst" else 2*n
        if len(events)!=HORIZON*per:
            raise ArithmeticError("bad count")
        entries[k] = trace(g,x,events,Wire(n,B,8,24),len(events)+1,24*per)
        if k=="burst":
            entries["tight"] = trace(g,x,events,Wire(n,B,n.bit_length(),(2*n*B).bit_length()),
                                     len(events)+1,24*per)
    return dict(seed=seed,parents=g.parent[c:],x=x,n=n,c=c,entries=entries)


def contacts():
    rows = []
    for j,(original,flip) in enumerate(zip(cases(),cases(reverse=True),strict=True)):
        cid,g,events = original
        if cid!=flip[0] or g.parent!=flip[1].parent:
            raise ArithmeticError("trajectory drift")
        x = draw(g.n,random.Random(BASE+50000+j))
        entries = {k:trace(g,x,[(t-START,i,v) for t,i,v in ev],Wire(g.n,B,8,24),
                           STOP-START+1,STOP-START) for k,ev in (("held",events),("reverse",flip[2]))}
        rows.append(dict(case=cid,n=g.n,c=g.c,x=x,parents=g.parent[g.c:],entries=entries))
    return rows


def summary(rows,key):
    out = {}
    group = [r["entries"][key] for r in rows]
    for arm in NAMES:
        all_times = [v["answers"][arm] for v in group]
        finish = [max(row) for row in all_times]
        result = dict(complete=sum(z<v["cap"] for v,z in zip(group,finish)),
            early=sum(z<=v["at"] for v,z in zip(group,finish)),
            fraction=fmean(sum(x<v["cap"] for x in z)/len(z) for v,z in zip(group,all_times)),
            faster=sum(max(v["answers"]["verify"])<z for v,z in zip(group,finish)),
            tie=sum(max(v["answers"]["verify"])==z for v,z in zip(group,finish)))
        if key in ("held","reverse"):
            result["seconds_clipped"] = fmean(finish)
        else:
            result["epochs"] = fmean(z*HORIZON/v["events"] for z,v in zip(finish,group))
            result["node_epochs"] = fmean(fmean(z)*HORIZON/v["events"] for z,v in zip(all_times,group))
        if arm in ARMS:
            result["causes"] = dict(sum((Counter(r["methods"][arm]) for r in group),Counter()))
        out[arm] = result
    return dict(n=len(group),arms=out,events=sum(v["events"] for v in group),
        charged=sum(v["charged"] for v in group),tree_sends=sum(v["tree_sends"] for v in group),
        large_m=sum(v["large_m"] for v in group),large_y=sum(v["large_y"] for v in group),
        max_m=max(v["max_m"] for v in group),max_y=max(v["max_y"] for v in group))


def primary(rows):
    names = ("verify","digits","serial")
    def value(r,a):
        return fmean(max(r["entries"][k]["answers"][a])*HORIZON/r["entries"][k]["events"] for k in MAIN)
    strata = [[tuple(value(r,a) for a in names) for r in rows if (r["n"],r["c"])==pair]
              for pair in FAMILIES]
    base = [fmean(v) for v in zip(*(v for g in strata for v in g))]
    misses = {a:sum(max(r["entries"][k]["answers"][a])==r["entries"][k]["cap"]
                    for r in rows for k in MAIN) for a in names}
    rng = random.Random(BASE+666)
    boot = [tuple(map(sum,zip(*(v for g in strata for v in rng.choices(g,k=len(g))))))
            for _ in range(REPS)]
    tests = {}
    for j,a in enumerate(names[1:],1):
        ratios = sorted(1-v[0]/v[j] for v in boot)
        gain,lo = 1-base[0]/base[j],ratios[REPS//40]
        tests[a] = dict(gain=gain,lower=lo,passed=gain>=.05 and lo>0 and misses["verify"]<=misses[a])
    return dict(means=dict(zip(names,base)),misses=misses,contrasts=tests,
                passed=all(t["passed"] for t in tests.values()))


def analyze(rows,held):
    if len(rows)!=len(FAMILIES)*NREP or len(held)!=52:
        raise ValueError("unexpected sample")
    return dict(primary=primary(rows),synthetic={k:summary(rows,k) for k in (*MAIN,"tight","plain")},
        contacts={k:summary(held,k) for k in ("held","reverse")},
        strata={str(f):{k:summary([r for r in rows if (r["n"],r["c"])==f],k) for k in MAIN}
                for f in FAMILIES})


def main(command):
    OUT.mkdir(exist_ok=True)
    desc = OUT/"design.json"
    if command=="freeze" and not desc.exists():
        seal(desc,dict(utc=datetime.now(timezone.utc).isoformat(),design=design()))
    if json.loads(desc.read_bytes())["design"]!=design():
        raise RuntimeError("locked inputs changed")
    print(sha(desc),flush=True)
    if command=="freeze":
        return
    if command not in ("run","verify","replay"):
        raise ValueError(command)
    rows = []
    for h,(n,c) in enumerate(FAMILIES):
        for j in range(NREP):
            seed = BASE+h*NREP+j
            p = OUT/f"s{seed}.json"
            if command!="run" and not p.exists():
                raise FileNotFoundError(p)
            if not p.exists() or command=="replay":
                seal(p,synth(n,c,seed))
            row = json.loads(p.read_bytes())
            if (row["n"],row["c"],row["seed"])!=(n,c,seed):
                raise ValueError("record mismatch")
            rows.append(row)
        print(n,c,len(rows),flush=True)
    p = OUT/"contact_rows.json"
    if command!="run" and not p.exists():
        raise FileNotFoundError(p)
    if not p.exists() or command=="replay":
        seal(p,contacts())
    held = json.loads(p.read_bytes())
    out = analyze(rows,held)
    seal(OUT/"summary.json",out)
    seal(OUT/"files.json",{f.name:sha(f) for f in OUT.glob("*.json") if f.name!="files.json"})
    print(out["primary"],sha(OUT/"files.json"))


if __name__=="__main__":
    main(sys.argv[1])
