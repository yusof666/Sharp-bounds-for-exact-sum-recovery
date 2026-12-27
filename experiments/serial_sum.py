"""One-bit, asynchronous, two-way tree sum with low-order digits first.

The extra bit may depend on data. The original mass/value packets and activation
sequence are untouched. No participant is given a sweep clock or remote caches.
"""

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True, slots=True)
class _Link:
    size: int                    # size of the sender's component across this cut
    raw: bool                    # inward tree edge with an exact primary payload
    ends: tuple                  # exclusive end of each framed block
    deadlines: tuple             # sweep upper bounds for prefixes of widths 1..L

    @property
    def width(self):
        return len(self.deadlines)


def _plan_link(inputs, b, raw):
    size = 1 + sum(link.size for link in inputs)
    width = (2 * b * size).bit_length()
    if raw:
        finish = 1 + max((link.deadlines[-1] for link in inputs), default=0)
        return _Link(size, True, (), (finish,) * width)
    if not inputs:
        # The only summand is the local source. No start symbol is needed.
        return _Link(1, False, (), tuple(range(1, width + 1)))
    # Minimize the guaranteed finish of this link for fixed upstream plans.
    # A header after sweep t puts the first digit no later than sweep t+2.
    finish, split = [0], [0]
    for r in range(1, width + 1):
        ready = max(link.deadlines[min(r, link.width) - 1] for link in inputs)
        when, neg_p = min((max(finish[p], ready) + 1 + r - p, -p) for p in range(r))
        finish.append(when)
        split.append(-neg_p)
    ends, deadlines = [], [0] * width
    r = width
    while r:
        p = split[r]
        ends.append(r)
        deadlines[p:r] = range(finish[r] - r + p + 1, finish[r] + 1)
        r = p
    return _Link(size, False, tuple(reversed(ends)), tuple(deadlines))


@lru_cache(maxsize=128)
def _plan(c, parents, b):
    """Choose the cut and all blocks from public topology and the alphabet."""
    n = c + len(parents)
    best = None
    for cut in range(c):
        edges = [(i, (i + 1) % c) for i in range(c) if i != cut]
        edges.extend((i, p) for i, p in enumerate(parents, c))
        adjacent = [[] for _ in range(n)]
        for i, j in edges:
            adjacent[i].append(j)
            adjacent[j].append(i)
        # Topological order of directed subtree dependencies, no recursion.
        order, previous = [0], [-1] * n
        for i in order:
            for j in adjacent[i]:
                if j != previous[i]:
                    order.append(j)
                    previous[j] = i
        inward = [(i, previous[i]) for i in reversed(order[1:])]
        outward = [(previous[i], i) for i in order[1:]]
        links = {}
        for i, j in inward + outward:
            inputs = [links[k, i] for k in adjacent[i] if k != j]
            raw = i >= c and parents[i - c] == j
            links[i, j] = _plan_link(inputs, b, raw)
        bounds = [max(links[k, i].deadlines[-1] for k in adjacent[i]) for i in range(n)]
        payload = sum(link.width for link in links.values() if not link.raw)
        headers = sum(len(link.ends) for link in links.values())
        key = (max(bounds), sum(bounds), payload + headers, cut)
        if best is None or key < best[0]:
            best = (key, links, tuple(bounds), payload, headers)
    return best


class _Stream:
    """One endpoint's local copy of a deterministic parser."""

    __slots__ = ("link", "limit", "first", "position", "stop", "word")

    def __init__(self, link, b):
        self.link, self.limit = link, 2 * b * link.size
        self.first = True
        self.position, self.word = 0, 0
        self.stop = link.width if link.size == 1 else 0

    def ready(self, bits):
        return self.position >= min(bits, self.link.width)

    def next_stop(self):
        return next(r for r in self.link.ends if r > self.position)

    def consume(self, bit, mass, value):
        if self.position == self.link.width:
            return
        if self.link.raw:
            if mass == self.link.size:
                self.word = value + self.limit // 2
                self.position = self.link.width
            return
        if self.first:
            self.first = False
            if mass == self.link.size:
                # With size one the primary payload is necessarily the source.
                # Otherwise only an explicit equality certificate authorizes it.
                if self.link.size == 1 or bit:
                    self.word = value + self.limit // 2
                    self.position = self.link.width
                return
        if self.position == self.stop:
            if bit:
                self.stop = self.next_stop()
            return
        self.word |= bit << self.position
        self.position += 1
        # No larger integer with this prefix fits the alphabet.
        if self.word + (1 << self.position) > self.limit:
            self.position = self.link.width


class _Node:
    __slots__ = ("incoming", "outgoing", "previous", "lo", "hi")

    def __init__(self, n, b):
        self.incoming, self.outgoing, self.previous = {}, {}, {}
        self.lo, self.hi = -n * b, n * b

    def observe_arc(self, edge, m, y, n, b):
        """Only for a directed backbone edge, at either incident endpoint."""
        old_m, old_y = self.previous.get(edge, (0, 0))
        dm, dy = m - old_m, y - old_y
        if not 0 <= dm <= n or abs(dy) > dm * b:
            raise ArithmeticError("invalid serial backbone increment")
        self.previous[edge] = m, y
        radius = (n - dm) * b
        self.lo = max(self.lo, dy - radius)
        self.hi = min(self.hi, dy + radius)

    def total(self, x, n, b):
        """Pure query. Intersect side ranges, congruence and incident increments."""
        low = high = x - (n - 1) * b
        precision = None
        for stream in self.incoming.values():
            low += stream.word
            high += stream.word
            if stream.position < stream.link.width:
                p = stream.position
                high += ((stream.limit - stream.word) >> p) << p
                precision = p if precision is None else min(precision, p)
        residue = low
        low, high = max(low, self.lo), min(high, self.hi)
        if precision is not None:
            step = 1 << precision
            low += (residue - low) % step
            high -= (high - residue) % step
        if low > high:
            raise ArithmeticError("empty local feasible set")
        return low if low == high else None

    def prefix(self, target, x, bits, n, b):
        """Return a representative modulo 2**bits or None."""
        z = x + b
        for neighbor, stream in self.incoming.items():
            if neighbor == target:
                continue
            if not stream.ready(bits):
                reverse = self.incoming[target]
                if reverse.ready(bits):
                    total = self.total(x, n, b)
                    if total is not None:
                        return (total + n * b - reverse.word) % (1 << bits)
                return None
            z += stream.word
        return z

    def send(self, j, x, mass, value, n, b):
        stream = self.outgoing.get(j)
        if stream is None or stream.link.raw or stream.position == stream.link.width:
            return 0
        if stream.first and mass == stream.link.size:
            if stream.link.size == 1:
                return 0
            z = self.prefix(j, x, stream.link.width, n, b)
            return int(z is not None and z == value + stream.limit // 2)
        if stream.position == stream.stop:
            return int(self.prefix(j, x, stream.next_stop(), n, b) is not None)
        z = self.prefix(j, x, stream.stop, n, b)
        if z is None:
            raise ArithmeticError("a committed block lost its prefix")
        return (z >> stream.position) & 1


class SerialSum:
    """Local simulation; a scheduled delivery always uses one extra wire bit.

    Public bounds: sweep_bound, node_bounds, payload_bits, header_bits.
    Payload and header bounds exclude waits. slots counts ALL charged bits.
    """

    def __init__(self, net, b):
        if not isinstance(b, int) or b < 1:
            raise ValueError("b must be a positive integer")
        self.c, self.n, self.b = net.c, net.n, b
        key, links, self.node_bounds, self.payload_bits, self.header_bits = _plan(
            self.c, tuple(net.parent[self.c:]), b)
        self.sweep_bound = key[0]
        self.cut = (key[-1], (key[-1] + 1) % self.c)
        self.slots = 0
        self._nodes = [_Node(self.n, b) for _ in range(self.n)]
        for (i, j), link in links.items():
            # Never share dynamic parser state across the wire.
            self._nodes[i].outgoing[j] = _Stream(link, b)
            self._nodes[j].incoming[i] = _Stream(link, b)

    def step(self, i, j, x_i, packet):
        """Deliver one original packet with its bit. No receiver source required."""
        mass, value = packet.mass, packet.value
        sender = self._nodes[i]
        if i < self.c and j < self.c:
            sender.observe_arc((i, j), mass, value, self.n, self.b)
        bit = sender.send(j, x_i, mass, value, self.n, self.b)
        if j in sender.outgoing:
            sender.outgoing[j].consume(bit, mass, value)
        receiver = self._nodes[j]
        if i < self.c and j < self.c:
            receiver.observe_arc((i, j), mass, value, self.n, self.b)
        if i in receiver.incoming:
            receiver.incoming[i].consume(bit, mass, value)
        self.slots += 1
        return bit

    def estimate(self, i, x_i):
        """Return a certified total, or None. Calling this has no side effects."""
        return self._nodes[i].total(x_i, self.n, self.b)
