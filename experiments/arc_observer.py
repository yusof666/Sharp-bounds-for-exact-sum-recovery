"""Causal local readout on a bidirectional ring with nonbacktracking sums.

All factors, packets and bounds are integers in a common public unit.
No edge priorities, remote sends, marginal source values or labels are inputs
to the observer. Positive side means origins +1,+2,... relative to the root.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True, slots=True)
class Arc:
    length: int
    value: int

    def __post_init__(self):
        if type(self.length) is not int or self.length <= 0 or type(self.value) is not int:
            raise ValueError("positive integer length and integer sum required")


def make_arc(local, parent=None):
    return Arc(1, local) if parent is None else Arc(parent.length+1, parent.value+local)


def cut(n, local, side, packet):
    """P[index] + slope*S = z, for P[k] the sum at +1,...,+k."""
    laps, tail = divmod(packet.length, n)
    if side == 1:
        return tail, laps, packet.value
    if side == -1:
        return n-1-tail, -laps-1, -local-packet.value
    raise ValueError("side must be +/-1")


class Observer:
    """Exact interval for bounded integer inputs consistent with *sums only*.

    One record per residue suffices. Repeated cuts with different slopes
    fix S. Endpoints are public virtual cuts. Bounds use the root's order.
    """
    def __init__(self, local, bounds):
        if not isinstance(bounds, (list,tuple)) or len(bounds) < 3 or any(
                type(b) is not int or b < 0 for b in bounds):
            raise ValueError("expected n>=3 nonnegative integer bounds")
        if type(local) is not int or abs(local) > bounds[0]:
            raise ValueError("invalid local factor")
        self.n, self.local = len(bounds), local
        self.prefix = [0]
        for b in bounds[1:]:
            self.prefix.append(self.prefix[-1]+b)
        self.table = {0:(0,0), self.n-1:(-1,-local)}
        self.pinned = None

    def observe(self, side, packet):
        i, a, z = cut(self.n,self.local,side,packet)
        if i not in self.table:
            self.table[i] = a,z
            return
        old_a, old_z = self.table[i]
        if a == old_a:
            if z != old_z:
                raise ValueError("contradictory observations")
            return
        total, rem = divmod(z-old_z, a-old_a)
        if rem or self.pinned not in (None,total):
            raise ValueError("incompatible integer totals")
        self.pinned = total

    def interval(self):
        lo, hi = self.local-self.prefix[-1], self.local+self.prefix[-1]
        if self.pinned is not None:
            lo, hi = max(lo,self.pinned), min(hi,self.pinned)
        prev, a0, z0 = 0,0,0
        for i in range(1,self.n):
            if i not in self.table:
                continue
            a,z = self.table[i]
            slope, d, b = a-a0,z-z0,self.prefix[i]-self.prefix[prev]
            if slope < 0:
                slope, d = -slope,-d
            if slope:
                lo = max(lo,-((b-d)//slope))
                hi = min(hi,(b+d)//slope)
            elif abs(d) > b:
                raise ValueError("inconsistent arc")
            prev,a0,z0 = i,a,z
        if lo > hi:
            raise ValueError("empty identified set")
        return lo,hi


def latest(local,bounds,history,k=1):
    """Last k distinct-length packets per side, or none if k=0."""
    reader = Observer(local,bounds)
    for side in (1,-1):
        count, last = 0, None
        for packet in reversed(history[side]):
            if count == k:
                break
            if last != packet.length:
                reader.observe(side,packet)
                last = packet.length
                count += 1
    return reader


def sigmoid(z):
    t = math.exp(-abs(z))
    return (1 if z >= 0 else t)/(1+t)


def bernoulli_kl(p, q):
    if p == q:
        return 0.
    if not 0 <= p <= 1 or not 0 <= q <= 1:
        raise ValueError("invalid probability")
    if q in (0,1):
        return math.inf
    a = p*math.log(p/q) if p else 0.
    b = (1-p)*(math.log1p(-p)-math.log1p(-q)) if p < 1 else 0.
    return max(0.,a+b)


def entropy(p):
    return -p*math.log(p)-(1-p)*math.log1p(-p) if 0 < p < 1 else 0.


def center(lo, hi, unit=math.log(2)):
    """Equalize the two endpoint regrets for binary log score (in nats)."""
    if lo > hi or not math.isfinite(unit) or unit <= 0:
        raise ValueError("invalid interval or unit")
    p,r = sigmoid(lo*unit), sigmoid(hi*unit)
    if p == r:
        return p,0.
    if r-p < 1e-10:
        q = (p+r)/2
    else:
        q = sigmoid((entropy(p)-entropy(r))/(r-p))
    q = min(r,max(p,q))
    if q == 1. or q == 0.:
        raise ArithmeticError("need higher precision for this range")
    return q,max(bernoulli_kl(p,q),bernoulli_kl(r,q))
