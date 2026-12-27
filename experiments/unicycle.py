"""Passive local bounds for serial extrinsic addition on a cycle of rooted trees.

The backbone is 0,...,c-1. Other nodes have one parent of smaller index.
The solver does not see the realized route. Baseline projections use only
the fields named in their update routines. No control field affects routing.
"""
from dataclasses import dataclass


@dataclass(frozen=True,slots=True)
class Packet:
    mass: int = 0
    value: int = 0
    length: int = 0      # number of backbone injections
    start: int = 0       # start of their span, increasing orientation
    mark: int = 0        # independent three-state alternative, backbone only


EMPTY = Packet()


class Network:
    def __init__(self,c,parents):
        if c<3 or any(not 0<=v<c+i for i,v in enumerate(parents)):
            raise ValueError("invalid cycle or orientation")
        self.c = c
        self.n = c+len(parents)
        self.parent = [None]*c+list(parents)
        self.owner = list(range(c))
        self.children = [[] for _ in self.parent]
        self.size = [1]*self.n
        for i,p in enumerate(parents,c):
            self.owner.append(self.owner[p])
            self.children[p].append(i)
        for i in reversed(range(c,self.n)):
            self.size[self.parent[i]] += self.size[i]
        self.edges = tuple((i,j) for i in range(self.n) for j in self.neighbors(i))
        self.weights = tuple(self.size[:c])

    def neighbors(self,i):
        base = [(i-1)%self.c,(i+1)%self.c] if i<self.c else [self.parent[i]]
        return base+self.children[i]

    def merge(self,i,j,local,cache):
        """Form i->j from i's current inputs. j=None returns i's local aggregate."""
        incoming = [cache.get((u,i),EMPTY) for u in self.neighbors(i) if u!=j]
        mass = 1+sum(p.mass for p in incoming)
        value = local+sum(p.value for p in incoming)
        if i>=self.c:
            p = cache.get((self.parent[i],i),EMPTY) if j!=self.parent[i] else EMPTY
            return Packet(mass,value,p.length,p.start)
        c = self.c
        left,right = (i-1)%c,(i+1)%c
        a = cache.get((left,i),EMPTY) if j!=left else EMPTY
        b = cache.get((right,i),EMPTY) if j!=right else EMPTY
        mark = 0
        if j in (left,right) and mass-a.mass-b.mass==self.size[i]:
            upstream = a if j==right else b
            if i==0:
                mark = 2 if upstream.mark else 1
            else:
                mark = upstream.mark
        return Packet(mass,value,1+a.length+b.length,(i-a.length)%c,mark)

    def local_records(self,i,local,cache):
        """Use individual directions on the cycle, the mixed aggregate off it."""
        if i<self.c:
            for j in ((i-1)%self.c,(i+1)%self.c):
                if (j,i) in cache:
                    yield cache[j,i]
            arms = [cache.get((u,i),EMPTY) for u in self.children[i]]
            yield Packet(1+sum(v.mass for v in arms),local+sum(v.value for v in arms),1,i)
        else:
            p = self.merge(i,None,local,cache)
            # Before any parent path reaches the cycle this is part of one component.
            yield p if p.length else Packet(p.mass,p.value,1,self.owner[i])
        # Combined belief is observable with length but no phase on a backbone node.
        if i<self.c:
            yield self.merge(i,None,local,cache)


def intersect(a,b):
    lo,hi = max(a[0],b[0]),min(a[1],b[1])
    if lo>hi:
        raise ArithmeticError("no completion")
    return lo,hi


def capacity(n,c,b,p):
    """Use only mass, value and length. No knowledge of the starting residue."""
    copies = max(1,(p.length+c-1)//c)
    gap = copies*n-p.mass
    if gap<0:
        raise ValueError("invalid multiplicity bound")
    return -((b*gap-p.value)//copies),(b*gap+p.value)//copies


def repeat_bound(n,c,b,p):
    """Only mass and value. Every injected backbone vertex contributes at least one."""
    return capacity(n,c,b,Packet(p.mass,p.value,p.mass))


class Constraints:
    """Intervals of the form lo <= P[j]-P[i]+q*S <= hi.

    Solve for the projection onto the integer S by detecting violated closed
    walks of affine difference constraints. Ignore correlations of missing slots.
    """
    def __init__(self,weights,b,owner,local):
        self.w = tuple(weights)
        self.c,self.n,self.b = len(weights),sum(weights),b
        self.rows = {}
        self.bounds = (local-(self.n-1)*b,local+(self.n-1)*b)
        self.changed = True
        for i,m in enumerate(self.w):
            v = local if i==owner else 0
            d = (m-int(i==owner))*b
            self.insert(i,1,v-d,v+d)

    def insert(self,i,h,lo,hi):
        q,j = divmod(i+h,self.c)
        key = i,j,q
        new = lo,hi
        if key in self.rows:
            new = intersect(self.rows[key],new)
            if self.rows[key]==new:
                return
        self.rows[key] = new
        self.changed = True

    def add(self,p):
        c = self.c
        q,r = divmod(p.length,c)
        mass = self.n*q+sum(self.w[(p.start+t)%c] for t in range(r))
        d = (mass-p.mass)*self.b
        if d<0 or p.length<1:
            raise ValueError("invalid partial block")
        self.insert(p.start,p.length,p.value-d,p.value+d)
        # Retain the capacity bound even when the phase constraints are relaxed.
        self.bounds = intersect(self.bounds,capacity(self.n,c,self.b,p))

    def violation(self,s):
        """Return (negative cost, slope) of a violated closed walk, or None."""
        c = self.c
        cost = [[None]*c for _ in range(c)]
        grad = [[0]*c for _ in range(c)]
        for i in range(c):
            cost[i][i] = 0
        for (i,j,q),(lo,hi) in self.rows.items():
            for a,d,v,g in ((i,j,hi-q*s,-q),(j,i,-lo+q*s,q)):
                if cost[a][d] is None or v<cost[a][d]:
                    cost[a][d],grad[a][d] = v,g
                    if a==d and v<0:
                        return v,g
        for k in range(c):
            for i in range(c):
                if i==k or cost[i][k] is None:
                    continue
                for j in range(c):
                    if cost[k][j] is None:
                        continue
                    candidate = cost[i][k]+cost[k][j]
                    if cost[i][j] is None or candidate<cost[i][j]:
                        cost[i][j] = candidate
                        grad[i][j] = grad[i][k]+grad[k][j]
                        if i==j and candidate<0:
                            return candidate,grad[i][j]
        return None

    def interval(self):
        if not self.changed:
            return self.bounds
        lo,hi = self.bounds
        for side in (1,-1):
            while True:
                s = lo if side==1 else hi
                failed = self.violation(s)
                if failed is None:
                    break
                cost,slope = failed
                if slope*side<=0:
                    raise ArithmeticError("infeasible closed walk")
                jump = (-cost+abs(slope)-1)//abs(slope)
                if side==1:
                    lo += jump
                else:
                    hi -= jump
                if lo>hi:
                    raise ArithmeticError("no integer completion")
        self.bounds = lo,hi
        self.changed = False
        return self.bounds


class Lap:
    """A three-symbol header on each directed cycle edge, anchor at vertex 0.

    A receiver stores up to n+1 distinct local mass/value pairs per direction.
    Opposite-direction messages use independent windows.
    """
    def __init__(self,network,receiver,local,b):
        if receiver>=network.c:
            raise ValueError("lap method is backbone-only")
        self.i = receiver
        self.n,self.c,self.b = network.n,network.c,b
        self.history = {j:{0:0} for j in ((receiver-1)%self.c,(receiver+1)%self.c)}
        self.delta = self.verified = (local-(self.n-1)*b,local+(self.n-1)*b)

    def observe(self,sender,p):
        """Only read count, sum and the optional mark. No span metadata."""
        h = self.history[sender]
        last = next(reversed(h))
        gap = p.mass-last
        if not 0<=gap<=self.n:
            raise ArithmeticError("not an incremental backbone arc")
        v = p.value-h[last]
        d = (self.n-gap)*self.b
        self.delta = intersect(self.delta,(v-d,v+d))
        self.verified = intersect(self.verified,self.delta)
        if p.mark==2 or (self.i==0 and p.mark==1):
            total = p.value-h[p.mass-self.n]
            self.verified = intersect(self.verified,(total,total))
        h[p.mass] = p.value
        for mass in list(h):
            if mass < p.mass-self.n:
                del h[mass]
        if len(h)>self.n+1:
            raise ArithmeticError("window overflow")
