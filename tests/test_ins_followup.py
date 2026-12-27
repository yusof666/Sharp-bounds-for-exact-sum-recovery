import unittest
from experiments.ins_followup import DATES,STRIDES,ARMS,analyze


class Gate(unittest.TestCase):
    def fixtures(self):
        def group():
            runs={}
            for s in STRIDES:
                t={a:[25,30] for a in ARMS}
                if s==10:
                    t["flat"]=[50,101]
                runs[str(s)]=dict(slots=100,delivered=90,tree_attempts=10,charge=3200,times=t)
            return dict(runs=runs)
        return {k:dict(groups=[group() for _ in range(j+1)]) for j,k in enumerate(DATES)}

    def test_dates_and_site_gate(self):
        rows=self.fixtures()
        self.assertTrue(analyze(rows)["passed"])
        rows["lille"]["groups"][0]["runs"]["10"]["times"]["flat"]=[15]
        z=analyze(rows)
        self.assertFalse(z["passed"])
        self.assertEqual(z["better"],3)
        self.assertEqual(z["strides"]["10"]["delta"],.75)
        rows.pop("lille")
        with self.assertRaises(ValueError):
            analyze(rows)

    def test_interaction(self):
        rows=self.fixtures()
        for v in rows.values():
            for q in v["groups"]:
                q["runs"]["1"]["times"]["flat"]=[101]
        z=analyze(rows)
        self.assertEqual(z["gap"],0)
        self.assertFalse(z["passed"])
