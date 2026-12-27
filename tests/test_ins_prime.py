"""Synthetic checks of the prime-modulus observer, independent integer oracle."""
import itertools
import random
import unittest

from experiments.ins_prime import FieldLines, Prime, PrimeWire, largest, required, thresholds
from experiments.unicycle import Network


def run(g, x, w, orders, horizon=None):
    app = Prime(g, w)
    total = sum(x)
    raw, reduced, finish = {}, {}, {}
    wraps = [0, 0]
    for k in range(1, (horizon or app.deadline)+1):
        order = next(orders)
        if sorted(order) != sorted(g.edges):
            raise AssertionError("bad order")
        for i, j in order:
            m, v = 1, x[i]
            for u in g.neighbors(i):
                if u != j:
                    a, z = raw.get((u, i), (0, 0))
                    m += a
                    v += z
            raw[i, j] = m, v
            p = reduced[i, j] = w.packet(g, i, j, x[i], reduced)
            if p != (m % (1 << w.m_bits), v % w.p):
                raise AssertionError("integer projection")
            wraps[0] += m >= w.C
            wraps[1] += abs(v) > w.p//2
            if app.step(i, j, *p) is not None:
                raise AssertionError("unexpected metadata")
            for u in (i, j):
                node = app.nodes[u]
                if u in finish or node.answer is not None:
                    if node.answer != total:
                        raise AssertionError(("bad answer", k, u, node.answer, total))
                    finish.setdefault(u, k)
                if node.branch:
                    f = node.branch.lines
                    if f.count > g.c**3+1 or f.generated > g.c*(g.c+1)//2:
                        raise AssertionError("storage")
        if horizon is None and len(finish) == g.n:
            break
    if len(finish) != g.n:
        raise AssertionError(("missing", finish))
    return wraps


class PrimeChecks(unittest.TestCase):
    def test_exact_widths_and_unused_symbols(self):
        g = Network(24, [0, 24, 25, 26, 27, 28, 29, 1])
        self.assertEqual(required(g, 32767), (10, 21))
        self.assertEqual(largest(21), 2097143)
        self.assertEqual(thresholds(32, 24, 7, 32767), (512, 2097088))
        with self.assertRaises(ValueError):
            PrimeWire(32, 32767, 10, 1 << 21)
        for a, b in ((9, 21), (10, 20)):
            with self.assertRaises(ValueError):
                Prime(g, PrimeWire(32, 32767, a, largest(b)))
        w = PrimeWire(32, 32767, 10, largest(21))
        app = Prime(g, w)
        for value in (-1, w.p, (1 << 21)-1):
            with self.assertRaises(ValueError):
                app.step(0, 1, 1, value)
        for z in (-w.p//2+1, -1048544, -1, 0, 1, 1048544, w.p//2):
            self.assertEqual(w.center(z % w.p), z)

    def test_all_triangle_orders(self):
        g = Network(3, [])
        w = PrimeWire(3, 1, 2, 7)
        for order in itertools.permutations(g.edges):
            run(g, (1, 1, 1), w, itertools.repeat(order), horizon=4)

    def test_one_leaf_all_inputs(self):
        g = Network(3, [0])
        a, b = required(g, 1)
        self.assertEqual((a, b), (5, 7))
        with self.assertRaises(ValueError):
            Prime(g, PrimeWire(4, 1, a, 107))  # 2*(D+1)*c**3 = 108
        w = PrimeWire(4, 1, a, 109)
        rng = random.Random(30002)
        for x in itertools.product((-1, 0, 1), repeat=4):
            run(g, x, w, (rng.sample(g.edges, 8) for _ in itertools.count()))

    def test_repeated_wraps_and_extremes(self):
        rng = random.Random(167012)
        for g in [Network(4, [0, 4, 5, 1]), Network(5, [1, 1, 5, 6, 7])]:
            a, b = required(g, 32767)
            w = PrimeWire(g.n, 32767, a, largest(b))
            for x in [[-32767]*g.n, [32767]*g.n,
                      [rng.randint(-32767, 32767) for _ in range(g.n)]]:
                wraps = run(g, x, w, (rng.sample(g.edges, 2*g.n) for _ in itertools.count()), 200)
                self.assertTrue(all(wraps))

    def test_pair_candidates_against_all_bounded_slopes(self):
        w = PrimeWire(4, 13, 5, 109)
        for answer in (-52, -51, 0, 51, 52):
            f = FieldLines(w, 3)
            sequence = []
            for k in range(28):
                mass = 4*k
                y = (k*answer + [33, 64, 2][k % 3]) % w.p
                sequence.append((k, y))
                result = f.add(mass, y)
                if len(sequence) >= 4:
                    allowed = {s for s in range(-52, 53)
                               if len({(z-i*s) % 109 for i, z in sequence}) <= 3}
                    self.assertEqual({w.center(z) for z in f.candidates}, allowed)
                    self.assertLessEqual(f.generated, 6)
                if result is not None:
                    break
            self.assertEqual(result, answer)

    def test_depth_seven_collision_pair(self):
        g = Network(24, [0, 24, 25, 26, 27, 28, 29, 1])
        w = PrimeWire(32, 32767, 10, 2097143)
        down = [(g.parent[v], v) for v in range(24, 32)]
        up = [(j, i) for i, j in reversed(down)]
        ring = [(d*i % 24, d*(i+1) % 24) for d in (1, -1) for i in range(24)]
        sequence = [up+down+ring]+[up+ring+down[::-1]]*6+[up+ring+down]
        words = []
        for s in (1, -1):
            x = [0]+[s*32767]*16+[s*16]+[0]*14
            self.assertEqual(sum(x), s*524288)
            self.assertTrue(all(run(g, x, w, itertools.cycle(sequence), 256)))
            words.append((16*sum(x)) % w.p)
        self.assertNotEqual(*words)
        self.assertEqual((16*524288) % 2**24, (-16*524288) % 2**24)


if __name__ == "__main__":
    unittest.main()
