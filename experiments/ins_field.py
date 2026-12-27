"""A single slotted link service shared by observers. No signals in routing."""
from collections import Counter
import hashlib
import random
import struct
from experiments.ins_words import Wire,Finite
from experiments.ins_early import Control,Pick,Early
from experiments.ins_residue import Residue
from experiments.unicycle import Network

B=32767
ARMS=("list","whole","verify","prior","early","digits","tree","reach")


def topology(sensors,p,limit=32,minimum=.0):
    """Maximum bottleneck greedy expansion, then add the strongest spare link."""
    edge = []
    for i in sorted(sensors):
        for j in sorted(sensors):
            if i>=j:
                continue
            cost = min(p.get((i,j),0),p.get((j,i),0))
            if cost>0 and cost>=minimum:
                edge.append((-cost,i,j))
    edge.sort()
    if not edge:
        return None
    _,a,b = edge[0]
    adj = {a:[b],b:[a]}
    while len(adj)<limit:
        for _,i,j in edge:
            if (i in adj)!=(j in adj):
                adj.setdefault(i,[]).append(j)
                adj.setdefault(j,[]).append(i)
                break
        else:
            break
    for _,i,j in edge:
        if i in adj and j in adj and j not in adj[i]:
            break
    else:
        return None
    paths = [[i]]
    for path in paths:
        if path[-1]==j:
            break
        paths.extend(path+[k] for k in adj[path[-1]] if k not in path)
    ids = path[:]
    parents = []
    for h,u in enumerate(ids):
        for v in sorted(adj[u]):
            if v not in ids:
                parents.append(h)
                ids.append(v)
    return Network(len(path),parents),ids


def attempts(g,ids,p,seed,epochs,rho):
    rng = random.Random(seed)
    loss = random.Random(seed+3000000)
    before = {}
    for _ in range(epochs):
        block = list(g.edges)
        rng.shuffle(block)
        for e in block:
            i,j = e
            repeat,coin = loss.random(),loss.random()
            if e not in before or repeat>=rho:
                before[e] = coin<p[ids[i],ids[j]]
            yield i,j,before[e]


def trace(g,x,service,slots,offset,prior=10000,m_bits=10,y_bits=21):
    n = g.n
    w = Wire(n,B,m_bits,y_bits)
    apps={"list":Residue(g,x,w),"whole":Finite(g,x,w,4,0),
          "verify":Finite(g,x,w,4,4),"digits":Finite(g,x,w,0,4),
          "prior":Control(g,x,w,Pick,(prior-offset)*n),
          "early":Control(g,x,w,Early,8)}
    times={a:[slots+1]*n for a in ARMS}
    bits={k:bytearray() for k in apps}
    truth=sum(x)
    cache={}
    mask=[1<<i for i in range(n)]
    fixed = [[j for j in g.neighbors(i) if {i,j}!={0,g.c-1}] for i in range(n)]
    known=[{} for _ in range(n)]
    sent=set()
    t=delivered=tree_attempts=0
    ledger=hashlib.sha256()
    wire=hashlib.sha256()
    def log(arm,u,val):
        if val is not None:
            if truth!=val or mask[u]!=(1<<n)-1:
                raise ArithmeticError((arm,t,u,val,truth))
            times[arm][u]=min(times[arm][u],t)
        elif times[arm][u]<=slots:
            raise ArithmeticError("withdrawal")
    for i,j,ok in service:
        t+=1
        ledger.update(bytes((i,j,int(ok))))
        ready = (j in fixed[i] and (i,j) not in sent
                 and all(k in known[i] for k in fixed[i] if k!=j))
        if ready:
            tree_attempts+=1
        if not ok:
            continue
        delivered+=1
        mask[j]|=mask[i]
        if mask[j]==(1<<n)-1:
            times["reach"][j]=min(times["reach"][j],t)
        if ready:
            sent.add((i,j))
            known[j][i]=x[i]+sum(v for u,v in known[i].items() if u!=j)
            if len(known[j])==len(fixed[j]):
                log("tree",j,x[j]+sum(known[j].values()))
        m,y=cache[i,j]=w.packet(g,i,j,x[i],cache)
        wire.update(struct.pack(">HII",i*n+j,m,y))
        for arm,app in apps.items():
            b=app.step(i,j,m,y)
            if b not in (0,1):
                raise ArithmeticError("fee")
            bits[arm].append(b)
            log(arm,i,app.nodes[i].answer)
            log(arm,j,app.nodes[j].answer)
    if t!=slots:
        raise ArithmeticError("attempt count")
    return dict(slots=t,delivered=delivered,charge=t*(m_bits+y_bits+1),successes=len(sent),
                tree_attempts=tree_attempts,plan=ledger.hexdigest(),packets=wire.hexdigest(),
                controls={a:hashlib.sha256(b).hexdigest() for a,b in bits.items()},
                times=times,causes={a:dict(Counter(v.how or "pending" for v in app.nodes[g.c:]))
                                  for a,app in apps.items()})
