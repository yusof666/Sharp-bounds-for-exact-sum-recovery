"""Synthetic-only checks of packet choices and optimistic lower times."""
import unittest

from experiments.ins_offsets import SEEDS, compare, early, plan, project, select, settings
from experiments.unicycle import Network


class Offsets(unittest.TestCase):
    def test_grid_and_systematic_samples(self):
        self.assertEqual(len(set(settings())), 360)
        schedule = [(0, 13), (1, 13), (0, 14)]
        draws = [select(schedule, "unit", 0, "phase", k) for k in range(10)]
        for b in range(len(schedule)):
            self.assertEqual(sorted(v for item in draws for v in item[b]), list(range(100)))
        for seed in SEEDS:
            idx = select(schedule, "unit", 0, "draw", seed)
            self.assertEqual(idx, select(schedule, "unit", 0, "draw", seed))
            for entries in idx:
                self.assertEqual([e//10 for e in entries], list(range(10)))

    def test_neighbors_and_loss_independence(self):
        g = Network(3, [0])
        schedule = [(0, 13), (1, 13), (0, 17)]
        picked = select(schedule, "unit", 0, "phase", 0)
        for rev in (False, True):
            for shift in range(9):
                tasks = plan(g, schedule, picked, rev, shift)
                drop = project(tasks, [set() for _ in schedule])
                keep = project(tasks, [{(v, k) for v in range(4) for k in range(100)}
                                       for _ in schedule])
                self.assertEqual([(i, j) for i, j, _ in drop], [(i, j) for i, j, _ in keep])
                self.assertFalse(any(q for _, _, q in drop))
                self.assertTrue(all(q for _, _, q in keep))
                order = [3, 2, 1] if rev else [1, 2, 3]
                self.assertEqual([j for i, j, _ in drop if i == 0],
                                 [order[(shift+k) % 3] for k in range(20)])

    def test_strict_readiness_and_chained_delays(self):
        g = Network(3, [0, 3])
        ready = [3, 4, 5, 4, 8]
        success = {(0, 3): [2, 3, 4, 7, 10], (3, 4): [5, 6, 8, 9, 11]}
        need = {3: 2, 4: 2}
        self.assertEqual(early(g, ready, success, need, 12), [3, 4, 5, 7, 9])
        self.assertEqual(early(g, ready, success, need, 12, marker=1), [3, 4, 5, 10, 12])
        self.assertEqual(early(g, ready, success, need, 12, recursive=False), [3, 4, 5, 7, 6])

    def test_capacity_failure_and_long_trace(self):
        g = Network(3, [0, 3])
        x = [-200, -400, 10, -20, 300]
        small = compare(g, x, [(i, j, True) for i, j in g.edges]*4)
        self.assertEqual(small["insufficient"], [3, 4])
        self.assertEqual(max(small["times"]["flat"]), 41)
        large = compare(g, x, [(i, j, True) for i, j in g.edges]*100)
        self.assertEqual(large["insufficient"], [])
        for times in large["times"].values():
            self.assertLessEqual(max(times), 1000)


if __name__ == "__main__":
    unittest.main()
