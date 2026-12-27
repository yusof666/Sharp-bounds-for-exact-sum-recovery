"""Zero extra bits under an explicitly known exact-once-per-cover guarantee.

No endpoint gets a boundary signal or a global tick. The fixed-length base
words are never changed. This guarantee is stronger than mere fairness.
"""
from experiments.phase_stop import Lines


def depths(g):
    d = [0]*g.c
    for v in range(g.c,g.n):
        d.append(d[g.parent[v]]+1)
    return d


def max_jump(n,depth):
    return 2*n*(depth+1) if depth else n


def required(g,bound):
    """Sufficient mass and sum widths in bits, including the sign."""
    if bound<1:
        raise ValueError("positive integer bound required")
    m = max_jump(g.n,max(depths(g)))
    return m.bit_length(),(2*bound*m).bit_length()


class _Arc:
    """A local directed-edge tape. Distances are relative to the newest mass."""
    def __init__(self):
        self.k = self.last = 0
        self.recent = {0:0}
        self.first_mature = None

    def step(self,w,c,D,m,y):
        self.k = min(self.k+1,D+c)
        d = (m-self.last)%w.C
        delta = w.signed(y-self.recent[0])
        if d>w.n or abs(delta)>d*w.bound:
            raise ValueError("inconsistent directional word")
        self.last = m
        if d:
            self.recent = {j+d:v for j,v in self.recent.items() if j+d<=w.n}
            self.recent[0] = y
        if d==w.n:
            return delta
        if self.k>D:
            if self.first_mature is None:
                self.first_mature = 0
            else:
                self.first_mature = min(w.n,self.first_mature+d)
            # Both endpoints are mature records, or a whole mature lap
            # is guaranteed even when the ancestor predates maturity.
            if self.k==D+c or (self.first_mature==w.n and w.n in self.recent):
                if w.n not in self.recent:
                    raise ArithmeticError("violated cover guarantee")
                return w.signed(y-self.recent[w.n])
        return None


class _Branch:
    """Consecutive wrapped words are lifted only after a local maturity delay."""
    def __init__(self,w,c,D,h):
        self.start = D+h
        self.jump = max_jump(w.n,h)
        self.k = self.mass = self.total = 0
        self.previous = None
        self.lines = Lines(w.n,c)

    def step(self,w,m,y):
        self.k = min(self.start,self.k+1)
        if self.k<self.start:
            return None
        if self.previous is not None:
            d = (m-self.previous[0])%w.C
            v = w.signed(y-self.previous[1])
            if d>self.jump or abs(v)>w.bound*d:
                raise ValueError("inconsistent downward word")
            self.mass += d
            self.total += v
        self.previous = m,y
        return self.lines.add(self.mass,self.total)


class _Endpoint:
    def __init__(self,g,w,v,D,h):
        self.answer = None
        self.how = None
        self.c,self.D = g.c,D
        self.parent = g.parent[v]
        if h:
            self.branch = _Branch(w,g.c,D,h)
        else:
            self.arcs = {(a,b):_Arc() for u in ((v+1)%g.c,(v-1)%g.c)
                         for a,b in ((u,v),(v,u))}

    def update(self,w,i,j,m,y):
        if self.answer is not None:
            return
        if self.parent is None and max(i,j)<self.c:
            v = self.arcs[i,j].step(w,self.c,self.D,m,y)
            why = "arc"
        elif self.parent==i:
            v = self.branch.step(w,m,y)
            why = "lines"
        else:
            return
        if v is not None:
            if abs(v)>w.n*w.bound:
                raise ArithmeticError("inconsistent total")
            self.answer,self.how = v,why


class Regular:
    """g and Wire are public. x only checks the harness and is never retained.

    step's constant zero is a simulation placeholder, not an extra packet bit.
    """
    def __init__(self,g,x,w):
        if len(x)!=g.n or w.n!=g.n or max(map(abs,x))>w.bound:
            raise ValueError("geometry or source")
        h = depths(g)
        D = max(h)
        m = max_jump(g.n,D)
        if w.C<=m or w.Q<=2*m*w.bound:
            raise ValueError(f"Regular needs at least {required(g,w.bound)} bits")
        self.w = w
        self.nodes = [_Endpoint(g,w,i,D,z) for i,z in enumerate(h)]
        self.sweep_bound = D+g.c if D==0 else 2*D+g.c**3*(g.c+D)

    def step(self,i,j,m,y):
        if not 0<=m<self.w.C or not 0<=y<self.w.Q:
            raise ValueError("invalid word")
        self.nodes[i].update(self.w,i,j,m,y)
        self.nodes[j].update(self.w,i,j,m,y)
        return 0
