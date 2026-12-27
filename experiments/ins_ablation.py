"""Post-hoc unblocked digit comparator and independent wire projection."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean
from struct import pack

from experiments import ins_radio as radio
from experiments import ins_intel as intel
from experiments.ins_words import Finite,Wire
from experiments.ins_residue import Residue
from experiments.ins_field import attempts
from experiments.leader_trial import seal
from experiments.unicycle import Network

OUT=intel.ROOT/"results/ins_ablation"


def check(g,x,events,old):
    n=g.n
    w=Wire(n,32767,10,21)
    readers={"flat":Finite(g,x,w,0,0),"list":Residue(g,x,w)}
    cap=old["slots"]+1
    first={k:[cap]*n for k in readers}
    exact={}
    total=sum(x)
    plan,main=sha256(),sha256()
    control={k:bytearray() for k in readers}
    t=0
    for i,j,ok in events:
        t+=1
        plan.update(bytes((i,j,int(ok))))
        if not ok:
            continue
        a,z=1,x[i]
        for r in g.neighbors(i):
            if r!=j and (r,i) in exact:
                u,v=exact[r,i]
                a+=u
                z+=v
        exact[i,j]=a,z
        m,y=a%1024,z%2097152
        main.update(pack(">HII",n*i+j,m,y))
        for k,engine in readers.items():
            bit=engine.step(i,j,m,y)
            control[k].append(bit)
            for h in i,j:
                ans=engine.nodes[h].answer
                if ans is not None:
                    if ans!=total:
                        raise ArithmeticError("wrong answer")
                    first[k][h]=min(first[k][h],t)
                elif first[k][h]!=cap:
                    raise ArithmeticError("answer withdrawn")
    if (t!=cap-1 or plan.hexdigest()!=old["plan"] or main.hexdigest()!=old["packets"]
        or first["list"]!=old["times"]["list"] or len(control["list"])!=old["delivered"]
        or sha256(control["list"]).hexdigest()!=old["controls"]["list"]):
        raise ArithmeticError("frozen comparison drift")
    return dict(slots=t,n=n,first=first["flat"],control=sha256(control["flat"]).hexdigest(),
                last={k:max(v) for k,v in (old["times"]|first).items()})


def load(p):
    return json.loads(p.read_bytes())


def analyze(rr,site):
    def avg(v):
        return fmean(fmean(t for key,t in v if key==k) for k in sorted(set(key for key,t in v)))
    base={}
    for a in ("flat","digits","list","whole","verify","early","prior","tree"):
        base[a]=dict(time=avg([(k,z["last"][a]/(z["slots"] if site else 2*z["n"])) for k,z in rr]),
            miss=sum(z["last"][a]>z["slots"] for _,z in rr),
            wins_flat=sum(z["last"]["flat"]<z["last"][a] for _,z in rr),
            ties=sum(z["last"]["flat"]==z["last"][a] for _,z in rr))
    return dict(n=len(rr),slots=sum(z["slots"] for _,z in rr),methods=base)


def run():
    OUT.mkdir(exist_ok=True)
    src={}
    for exp in intel,radio:
        for f,digest in load(exp.OUT/"files.json").items():
            if sha256((exp.OUT/f).read_bytes()).hexdigest()!=digest:
                raise ValueError("source changed")
        if load(exp.OUT/"design.json")["design"]!=exp.design():
            raise ValueError("code changed")
        src[exp.OUT.name]=sha256((exp.OUT/"files.json").read_bytes()).hexdigest()
    records={"all":[],"thin":[],"lab":[]}
    for site in radio.SITES:
        blocks,_,_=radio.bursts(radio.lines(radio.source(site)))
        p,x,_=radio.training(blocks)
        old=load(radio.OUT/(site+".json"))["groups"]
        for (g,verts),r in zip(radio.groups(p,x),old,strict=True):
            for k,step in (("all",1),("thin",10)):
                out=check(g,[x[a] for a in verts],radio.project(g,verts,blocks,step),r["runs"][k])
                records[k].append((site,out))
        print(site,flush=True)
    p=intel.connectivity()
    for row in load(intel.OUT/"windows.json")["items"]:
        d,h=row["d"],row["h"]
        g=Network(row["c"],row["parents"])
        r=load(intel.OUT/("d%02dh%02d.json"%(d,h)))
        for k,rho in intel.MODES.items():
            ev=list(attempts(g,row["ids"],p,intel.SEED+d*24+h,intel.EPOCHS,rho))
            for mode,v in intel.SOURCES.items():
                arm=k+"_"+mode
                out=check(g,[a-v for a in row["x"]],ev,r["entries"][arm])
                records["lab"].append((d,dict(out,hour=h,arm=arm)))
    seal(OUT/"records.json",records)
    result={k:analyze(rr,k!="lab") for k,rr in records.items()}
    seal(OUT/"summary.json",dict(sources=src,stats=result,code=sha256(Path(__file__).read_bytes()).hexdigest(),
                                records=sha256((OUT/"records.json").read_bytes()).hexdigest()))
    print(result)


if __name__=="__main__":
    run()
