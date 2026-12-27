"""Zero-error passive stopping from local masses and a single structural bit.

Every invocation of step is a delivered activation of the original additive
service, including repeated values. Bits never depend on the source scores.
No observer receives the global slot or another agent's state. SweepClock
is a separate, deliberately privileged comparator.
"""
from collections import defaultdict


class Lines:
    """Exact slopes for integer signals. Store only paired, distinct counts.

    In each residue class r of mass, y - floor(m/n)*S has <= c values.
    Different classes together have <= c^2 (r, intercept) pairs.
    """
    def __init__(self,n,c):
        self.n,self.c = n,c
        self.points = defaultdict(list)
        self.trials = None
        self.size = 0
        self.last = -1
        self.value = None

    def compatible(self,s):
        return all(len({y-q*s for q,y in pts})<=self.c for pts in self.points.values())

    def add(self,m,y):
        if m < self.last:
            raise ValueError("mass rollback")
        if self.value is not None or m==self.last:
            return self.value
        self.last = m
        q,r = divmod(m,self.n)
        vals = self.points[r]
        vals.append((q,y))
        self.size += 1
        if self.trials is None:
            if len(vals)<=self.c:
                return None
            candidates = set()
            for j,(u,v) in enumerate(vals):
                for i in range(j):
                    a,b = vals[i]
                    if (v-b)%(u-a)==0:
                        candidates.add((v-b)//(u-a))
            self.trials = {s for s in candidates if self.compatible(s)}
        else:
            self.trials = {s for s in self.trials if len({v-a*s for a,v in vals})<=self.c}
        if not self.trials:
            raise ArithmeticError("inconsistent intercept bound")
        if len(self.trials)==1:
            self.value = next(iter(self.trials))
        if self.value is None and self.size>self.c**3:
            raise ArithmeticError("distinct-count bound exceeded")
        return self.value


class Stream:
    """Directed ring tape stored at one endpoint (no shared simulator state)."""
    def __init__(self,n):
        self.n = n
        self.recent = {0:0}
        self.residues = {}
        self.last = 0
        self.seen_one = False
        self.returned = False

    def repeat(self,m,y):
        r = m%self.n
        if r in self.residues:
            k,z = self.residues[r]
            if m!=k:
                if (y-z)%((m-k)//self.n):
                    raise ArithmeticError("nonintegral repetition")
                return (y-z)//((m-k)//self.n)
        self.residues[r] = m,y
        return None

    def remember(self,m,y):
        if not self.last<=m<=self.last+self.n:
            raise ArithmeticError("invalid ring increment")
        if m in self.recent and self.recent[m]!=y:
            raise ArithmeticError("inconsistent unchanged mass")
        self.recent[m] = y
        self.last = m
        for u in list(self.recent):
            if u<m-self.n:
                del self.recent[u]


class Reader:
    def __init__(self,net,i,mode):
        self.net,self.i,self.mode = net,i,mode
        self.ring = i<net.c
        self.incoming = {}
        self.tapes = {}
        if self.ring:
            for j in ((i+1)%net.c,(i-1)%net.c):
                self.tapes[i,j] = Stream(net.n)
                self.tapes[j,i] = Stream(net.n)
        self.ready = self.lock = False
        self.announced = set()
        self.lines = Lines(net.n,net.c)
        self.stable = Stream(net.n)
        self.estimate = None
        self.reason = None

    def conclude(self,v,reason):
        if v is None:
            return
        if self.estimate is None:
            self.estimate,self.reason = v,reason
        elif self.estimate!=v:
            raise ArithmeticError("inconsistent readouts")

    def component(self):
        return all(self.incoming.get(u,(0,0))[0]==self.net.size[u] for u in self.net.children[self.i])

    def mark(self,j):
        """Only count, local readiness and flags are accessed in this method."""
        i,c = self.i,self.net.c
        if self.mode in ("clock","untagged"):
            return 0
        if max(i,j)<c:
            upstream = (2*i-j)%c
            src = self.tapes[upstream,i]
            if i==0:
                return int(self.component() and not src.seen_one)
            return int(self.component() and src.seen_one and not src.returned)
        if self.net.parent[j]!=i or not self.ready:
            return 0
        if j not in self.announced:
            self.announced.add(j)
            return 1
        return int(self.lock and self.mode=="fast")

    def certify_ring(self,i,j,m,y,bit):
        tape = self.tapes[i,j]
        if m-tape.last==self.net.n:
            self.conclude(y-tape.recent[tape.last],"increment")
            if self.mode not in ("clock","untagged"):
                self.ready = self.lock = True
        if bit:
            tape.seen_one = True
        elif tape.seen_one:
            tape.returned = True
        if self.mode not in ("clock","untagged"):
            fresh = (j==0 and bit) or (j!=0 and tape.returned)
            if fresh:
                # The last n contributions are exactly one lap. An earlier
                # ancestor of mass m-n is known to both endpoints of this edge.
                self.ready = True
                self.conclude(y-tape.recent[m-self.net.n],"pulse")
            if self.component() and all(t.seen_one for (a,d),t in self.tapes.items() if d==self.i):
                self.ready = True
        if self.ready:
            self.conclude(tape.repeat(m,y),"direction")
        tape.remember(m,y)

    def deliver(self,i,j,p,bit):
        """Read only this observer's local observations; local source used by observe."""
        m,y = p.mass,p.value
        if j==self.i:
            self.incoming[i] = m,y
        if max(i,j)<self.net.c:
            self.certify_ring(i,j,m,y,bit)
        elif j==self.i and self.net.parent[j]==i and bit:
            if self.ready:
                self.lock = True
            self.ready = True

    def observe(self,x):
        if not self.ready or self.estimate is not None:
            return
        if self.ring:
            # At most two incoming orientations. A repeated count is ignored.
            for (a,j),t in self.tapes.items():
                if j==self.i:
                    m,y = self.incoming.get(a,(0,0))
                    self.conclude(t.repeat(m,y),"direction")
        else:
            m = 1+sum(a for a,_ in self.incoming.values())
            y = x+sum(b for _,b in self.incoming.values())
            if self.lock:
                self.conclude(self.stable.repeat(m,y),"one_class")
            if self.estimate is None:
                self.conclude(self.lines.add(m,y),"lines")


class PhaseStop:
    """Driver dispatches only to sender and receiver. No policy can change the route."""
    def __init__(self,net,mode="fast"):
        if mode not in ("fast","pulse","clock","untagged"):
            raise ValueError(mode)
        self.net,self.mode = net,mode
        self.nodes = [Reader(net,i,mode) for i in range(net.n)]
        self.depths = [0]*net.c
        for i in range(net.c,net.n):
            self.depths.append(self.depths[net.parent[i]]+1)
        self.depth = max(self.depths)

    def step(self,i,j,p):
        # Source tags and recipient caches use only incident observations.
        tx,rx = self.nodes[i],self.nodes[j]
        b = tx.mark(j)
        tx.deliver(i,j,p,b)
        rx.deliver(i,j,p,b)
        return b

    def end_sweep(self):
        """Clock-only ablation; caller guarantees a whole directed cover."""
        if self.mode!="clock":
            raise ValueError("no public sweep clock")
        self.tick = getattr(self,"tick",0)+1
        for i,node in enumerate(self.nodes):
            if self.tick>=self.depth+self.depths[i]:
                node.ready = True

    def estimate(self,i,x_i):
        node = self.nodes[i]
        node.observe(x_i)
        return node.estimate
