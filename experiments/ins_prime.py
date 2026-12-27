"""Zero-bit observer with a *changed* additive service, prime value modulus.

Assumes a known exactly-once directed cover, with arbitrary order per cover.
The two transmitted words contain no spare-symbol flags. Endpoints see only
their own deliveries and local sends, not a sweep counter or remote state.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import isqrt


@lru_cache(None)
def is_prime(p):
    if not isinstance(p, int) or p < 2:
        return False
    return p == 2 or (p % 2 == 1 and all(p % k for k in range(3, isqrt(p)+1, 2)))


@lru_cache(None)
def largest(bits):
    """Largest odd prime representable in the given field."""
    if not isinstance(bits, int) or bits < 2:
        raise ValueError("need at least two bits")
    return next(v for v in range((1 << bits)-1, 2, -2) if is_prime(v))


def depths(g):
    h = [0]*g.c
    for v in range(g.c, g.n):
        h.append(1+h[g.parent[v]])
    return h


def thresholds(n, c, D, bound):
    """Both strict. For a pure cycle there is no branch slope problem."""
    if not (n >= c >= 3 and bound > 0 and 0 <= D <= n-c):
        raise ValueError("invalid geometry")
    if not D:
        return n, 2*bound*n
    return 2*n*(D+1), max(2*bound*n, 2*(D+1)*c**3)


def required(g, bound):
    count, value = thresholds(g.n, g.c, max(depths(g)), bound)
    bits = value.bit_length()
    while largest(bits) <= value:
        bits += 1
    return count.bit_length(), bits


@dataclass(frozen=True)
class PrimeWire:
    n: int
    bound: int
    m_bits: int
    p: int

    def __post_init__(self):
        if not all(type(v) is int for v in (self.n, self.bound, self.m_bits, self.p)):
            raise TypeError("integer parameters required")
        if self.n < 3 or self.bound < 1 or self.m_bits < 2 or not is_prime(self.p):
            raise ValueError("invalid source or prime")

    @property
    def C(self):
        return 1 << self.m_bits

    def center(self, x):
        return (x+self.p//2) % self.p-self.p//2

    def packet(self, g, i, j, source, cache):
        m, y = 1, source % self.p
        for u in g.neighbors(i):
            if u != j:
                a, v = cache.get((u, i), (0, 0))
                # Reduce after every addition, not modulo the bit capacity.
                m = (m+a) % self.C
                y = (y+v) % self.p
        return m, y


class Arc:
    """Ring memory is bounded through the D+c local visit deadline."""
    def __init__(self):
        self.pos = self.visits = 0
        self.mature = None
        self.log = {0: 0}

    def add(self, w, c, D, m, y):
        self.visits += 1
        jump = (m-self.pos) % w.C
        if jump > w.n or abs(w.center(y-self.log[self.pos])) > w.bound*jump:
            raise ArithmeticError("invalid arc increment")
        self.pos += jump
        self.log[self.pos] = y
        lag = self.pos-w.n
        self.log = {k: z for k, z in self.log.items() if k >= lag}
        if self.visits > D and self.mature is None:
            self.mature = self.pos
        safe = self.mature is not None and lag >= self.mature and lag in self.log
        if jump == w.n or safe or self.visits == D+c:
            if lag not in self.log:
                raise ArithmeticError("missing ancestor")
            return w.center(y-self.log[lag])


class FieldLines:
    """Each residue has at most c intercepts. Only pair slopes are tried."""
    def __init__(self, w, c):
        self.w, self.c = w, c
        self.points = {}
        self.candidates = None
        self.count = self.generated = self.in_range = 0

    def add(self, mass, y):
        w, c = self.w, self.c
        u, r = divmod(mass, w.n)
        values = self.points.setdefault(r, [])
        if u >= w.p or (values and values[-1][0] >= u):
            raise ArithmeticError("invalid abscissa span or repeated point")
        values.append((u, y))
        self.count += 1
        if self.candidates is None:
            if len(values) <= c:
                if self.count > c**3:
                    raise ArithmeticError("true class bound violated")
                return None
            trial = {((b-a)*pow(j-i, -1, w.p)) % w.p
                     for (i, a), (j, b) in combinations(values, 2)}
            self.generated = len(trial)
            self.candidates = {s for s in trial if abs(w.center(s)) <= w.n*w.bound}
            self.in_range = len(self.candidates)
            groups = self.points.values()
        else:
            groups = [values]
        for points in groups:
            if len(points) > c:
                self.candidates = {s for s in self.candidates
                                   if len({(z-k*s) % w.p for k, z in points}) <= c}
        if not self.candidates:
            raise ArithmeticError("empty slope set")
        if len(self.candidates) == 1:
            return w.center(next(iter(self.candidates)))
        if self.count > c**3:
            raise ArithmeticError("slope failed to separate")


class Branch:
    def __init__(self, w, c, D, h):
        self.skip = D+h-1
        self.limit = 2*w.n*(h+1)
        self.last = None
        self.mass = 0
        self.lines = FieldLines(w, c)

    def add(self, w, m, y):
        if self.skip:
            self.skip -= 1
            return None
        if self.last is not None:
            dm = (m-self.last[0]) % w.C
            if dm > self.limit or (not dm and y != self.last[1]):
                raise ArithmeticError("invalid branch increment")
            if not dm:
                return None
            self.mass += dm
        self.last = m, y
        # The first mass is the relative origin. The unknown value origin
        # contributes only a constant to each intercept and need not be lifted.
        return self.lines.add(self.mass, y)


class Observer:
    def __init__(self, w, c, D, h, parent):
        self.c, self.D, self.parent = c, D, parent
        self.arcs = {}
        self.branch = Branch(w, c, D, h) if h else None
        self.answer = None

    def add(self, w, i, j, m, y):
        if self.answer is not None:
            return
        if self.branch is not None:
            if i == self.parent:
                self.answer = self.branch.add(w, m, y)
        elif i < self.c and j < self.c:
            if (i, j) not in self.arcs:
                self.arcs[i, j] = Arc()
            self.answer = self.arcs[i, j].add(w, self.c, self.D, m, y)
        if self.answer is not None and abs(self.answer) > w.n*w.bound:
            raise ArithmeticError("out-of-range sum")


class Prime:
    def __init__(self, g, w):
        h = depths(g)
        D = max(h)
        m, p = thresholds(g.n, g.c, D, w.bound)
        if g.n != w.n or w.C <= m or w.p <= p:
            raise ValueError("insufficient fields for exact-once readout")
        self.w = w
        self.nodes = [Observer(w, g.c, D, d, g.parent[i]) for i, d in enumerate(h)]
        self.deadline = 2*D+g.c**3*(g.c+D) if D else g.c

    def step(self, i, j, m, y):
        if not (type(m) is int and type(y) is int and 0 <= m < self.w.C and 0 <= y < self.w.p):
            raise ValueError("unused or invalid wire symbol")
        self.nodes[i].add(self.w, i, j, m, y)
        self.nodes[j].add(self.w, i, j, m, y)
