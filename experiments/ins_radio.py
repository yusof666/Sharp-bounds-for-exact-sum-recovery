"""Auditable projection of observed 802.15.4 broadcasts to a serial service."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from statistics import fmean
from fractions import Fraction
import json
import sys
import zlib
from experiments.ins_field import topology,trace,ARMS
from experiments.graph_replay import sha
from experiments.leader_trial import seal

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/ins_radio"
OUT=ROOT/"results/ins_radio"
COMMIT="10bf36a0d34f3e929ebab0385dc8cf1f3b72a3b0"
SITES={
"lille":("2017.06.17-23.00.00","11fa9a76c09c356b3bf4ccbd9b3ea80a356ff9368481c7c9b76663abc1b8dede"),
"saclay":("2017.06.18-03.41.21","c2cf7fbb0788b094f11e83235f03d7f8a8d10febc5c9ba27c811c441cd15c0b6"),
"strasbourg":("2017.06.22-12.01.10","372f6a91af8cdf53a21ba6d554fea5648e4768b2508f1f1ba0dd4085c979b300"),
"grenoble":("2017.06.20-16.22.14","2660de40ade5139949debda96e74a88121934e9bf6b965d6f85b0827c0d6491d")}
HEADER=b"timestamp,mac,frequency,length,rssi,crc,expected,srcmac,transctr,pkctr,nbpackets,txpower,txifdur,txpksize,txfillbyte"


def source(site):
    f=DATA/(site+".gz.part")
    if f.stat().st_size!=12*1024**2 or sha(f)!=SITES[site][1]:
        raise ValueError(site)
    return f


def lines(f):
    d=zlib.decompressobj(31)
    tail=b""
    with f.open("rb") as stream:
        while buf:=stream.read(65536):
            rows=(tail+d.decompress(buf)).split(b"\n")
            tail=rows.pop()
            yield from rows


def bursts(rows):
    """Require a complete first sweep of bands, ending before the prefix boundary."""
    if next(rows).rstrip()!=HEADER:
        raise ValueError("schema")
    seen=set()
    duplicate=ignored=0
    blocks=[]
    for line in rows:
        f=line.rstrip().split(b",")
        if len(f)!=15 or f[5]!=b"1" or f[6]!=b"1":
            ignored+=1
            continue
        if f[8]!=b"0":
            break
        t=f[0].decode()
        u,v=f[7].decode(),f[1].decode()
        chan,idx=int(f[2]),int(f[9])
        if f[10]!=b"100" or not 0<=idx<100 or not 11<=chan<=26:
            raise ValueError("unexpected format")
        if not blocks or [u,chan]!=blocks[-1][:2]:
            if (u,chan) in seen or (blocks and (chan<blocks[-1][1] or t<blocks[-1][3])):
                raise ValueError("interleaved bursts")
            seen.add((u,chan))
            blocks.append([u,chan,t,t,{}])
        rec=blocks[-1]
        rec[2]=min(rec[2],t)
        rec[3]=max(rec[3],t)
        if (v,idx) in rec[4]:
            duplicate+=1
        rec[4].setdefault((v,idx),int(f[4]))
    else:
        raise ValueError("no full transaction")
    if {v[1] for v in blocks}!=set(range(11,27)) or any(
            x[3]>y[2] for x,y in zip(blocks,blocks[1:])):
        raise ValueError("incomplete or overlapping radio intervals")
    return blocks,duplicate,ignored


def training(blocks):
    count=Counter()
    score=Counter()
    hear=Counter()
    ids=set()
    for u,chan,_,_,rx in blocks:
        if chan>12:
            continue
        ids.add(u)
        for (v,k),value in rx.items():
            if u!=v:
                count[u,v]+=1
                hear[v]+=1
                score[v]+=value
    p={e:n/200 for e,n in count.items()}
    x={u:min(32767,max(-32767,round(Fraction(256*score[u],hear[u]))))
       for u in ids if hear[u]}
    return p,x,ids


def groups(p,x):
    left=set(x)
    while len(left)>=6:
        out=topology(left,p,limit=10,minimum=.01)
        if out is None or out[0].n<6:
            break
        yield out
        left.difference_update(out[1])


def project(g,ids,blocks,step=1):
    """Every chosen packet has at most one intended receiver. No lookahead."""
    used=[0]*len(ids)
    loc={a:i for i,a in enumerate(ids)}
    for u,chan,_,_,rx in blocks:
        if u not in loc or chan<13:
            continue
        i=loc[u]
        dest=sorted(g.neighbors(i))
        for k in range(0,100,step):
            j=dest[used[i]%len(dest)]
            used[i]+=1
            yield i,j,(ids[j],k) in rx


def run_site(site):
    blocks,dup,bad=bursts(lines(source(site)))
    p,x,ids=training(blocks)
    out=[]
    for g,verts in groups(p,x):
        values=[x[v] for v in verts]
        runs={}
        for mode,stride in (("all",1),("thin",10)):
            ev=list(project(g,verts,blocks,stride))
            if not ev:
                raise ValueError("no evaluation data")
            runs[mode]=trace(g,values,ev,len(ev),0,prior=-60*256)
        out.append(dict(n=g.n,c=g.c,parents=g.parent[g.c:],x=values,runs=runs,
                        vertices=[sorted(ids).index(v) for v in verts]))
    if not out:
        raise ValueError("no eligible groups")
    return dict(site=site,sources=len(ids),with_rssi=len(x),used=sum(t["n"] for t in out),
        start=blocks[0][2],end=blocks[-1][3],groups=out,duplicates=dup,ignored=bad,
        valid=sum(len(b[4]) for b in blocks),bursts=len(blocks),
        bursts_per_band={str(k):sum(b[1]==k for b in blocks) for k in range(11,27)})


def analyze(rows):
    def stats(rr,mode):
        entries=[g["runs"][mode] for r in rr for g in r["groups"]]
        arms={}
        for a in ARMS:
            t=[max(z["times"][a]) for z in entries]
            ref=[max(z["times"]["list"]) for z in entries]
            arms[a]=dict(complete=sum(v<=z["slots"] for v,z in zip(t,entries)),
                events=fmean(t),fraction=fmean(v/z["slots"] for v,z in zip(t,entries)),
                wins_list=sum(v<u for v,u in zip(ref,t)),ties=sum(v==u for v,u in zip(ref,t)))
        return dict(groups=len(entries),arms=arms,
            **{k:sum(z[k] for z in entries) for k in ("slots","delivered","charge","tree_attempts")})
    out={}
    for mode in ("all","thin"):
        parts={r["site"]:stats([r],mode) for r in rows}
        avg={a:fmean(v["arms"][a]["fraction"] for v in parts.values()) for a in ARMS}
        out[mode]=dict(pooled=stats(rows,mode),sites=parts,site_mean=avg)
    return out


def design():
    code=[ROOT/"experiments"/(k+".py") for k in ("ins_residue","ins_early","ins_words","ins_field",
            "ins_radio","unicycle","leader_trial","graph_replay","serial_sum")]
    code+=[ROOT/"tests"/(k+".py") for k in ("test_ins_radio","test_ins_field","test_ins_residue")]
    return dict(url="https://raw.githubusercontent.com/openwsn-berkeley/mercator_data/"+COMMIT+
        "/datasets/raw/{site}/{stamp}.csv.gz",files={k:[s,sha(source(k))] for k,(s,v) in SITES.items()},
        code={p.relative_to(ROOT).as_posix():sha(p) for p in code},
        scope="First June 2017 file per French site. Compressed prefix bytes 0 through 12582911. "
        "Prechecked schema, source and group counts and chronology. Stop before transctr changes. "
        "Channels 11 and 12 provide both receive fractions and initial local mean RSSI*256 "
        "rounded half-even, clipped to +/-32767. Greedy expansion using weaker direction >=.01, "
        "then strongest spare link. Disjoint groups <=10, stop when cannot grow to >=6. "
        "All 13-26 transmissions in recorded source bursts used once, ordered by packet counter. "
        "100 scheduled packet positions per observed burst. One intended receiver per position "
        "by cyclic neighbor order, anchored at evaluation start, no access to reception status. "
        "Only CRC-valid expected receptions, first per destination and counter. No inference of "
        "bursts entirely absent. Ordered nonoverlapping bursts required. Secondary every tenth "
        "packet with the same neighbor rule reset. No repeated playback, no restarts or imputation.",
        costs="Identical 32-bit application budget per attempt (10+21+1), delivered events atomic. "
        "Atomic success known to both ends. Monitored 100-byte frames were not our actual protocol. "
        "No claims for ACK, physical latency, collision changes or energy. Tree has extra freedom.",
        metric="Fraction of scheduled attempts to last correct certificate, censor at cap+1. "
        "Mean within site then across four sites. Completion and all paired signs reported. "
        "Compare list, old whole and verify, digits, prior nearest -60 dBm, early, tree, reach. "
        "Descriptive external check only. No independent treatment of groups or packet observations. "
        "Any error aborts. No claim of general improvement if an honest comparator is faster.")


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
    if cmd not in ("run","replay","verify"):
        raise ValueError(cmd)
    rows=[]
    for site in SITES:
        f=OUT/(site+".json")
        if cmd!="run" and not f.exists():
            raise FileNotFoundError(f)
        if cmd=="replay" or not f.exists():
            seal(f,run_site(site))
        r=json.loads(f.read_bytes())
        print(site,r["sources"],r["used"],len(r["groups"]),flush=True)
        rows.append(r)
    out=analyze(rows)
    seal(OUT/"summary.json",out)
    seal(OUT/"files.json",{f.name:sha(f) for f in OUT.glob("*.json") if f.name!="files.json"})
    print(out["all"]["site_mean"],sha(OUT/"files.json"))


if __name__=="__main__":
    main(sys.argv[1])
