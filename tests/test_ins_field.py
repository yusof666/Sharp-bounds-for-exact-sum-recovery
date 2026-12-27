"""Synthetic checks, no Intel observations."""
import random
import unittest
from experiments.ins_field import attempts,topology,trace,ARMS
from experiments.ins_early import Control,Pick,Early
from experiments.ins_words import Wire
from experiments.unicycle import Network


class Field(unittest.TestCase):
    def test_greedy(self):
        p={(i,j):.5 for i in range(11) for j in range(11)}
        p[3,4]=p[4,3]=.9
        p[0,1]=.1
        g,idx=topology(range(11),p,limit=8,minimum=.35)
        self.assertEqual(len(set(idx)),8)
        self.assertEqual(len(g.edges),16)
        self.assertTrue(all(p[idx[i],idx[j]]>=.35 for i,j in g.edges))
        self.assertIsNone(topology(range(11),p,minimum=.8))
        self.assertIsNone(topology([],p))

    def test_freeze_and_erasure(self):
        g=Network(6,[0,1,6,8])
        p={(i,j):.5 for i,j in g.edges}
        x=[0,30000,20000,11111,1,5599,7,1234,256,9876]
        s=list(attempts(g,list(range(10)),p,8,60,.75))
        t=trace(g,x,s,len(s),0)
        delivered=[v for v in s if v[-1]]
        r=trace(g,x,delivered,len(delivered),0)
        for field in ("packets","controls","causes"):
            self.assertEqual(t[field],r[field])
        mapping=[i for i,(_,_,ok) in enumerate(s,1) if ok]+[len(s)+1]
        for a in ARMS:
            self.assertEqual([mapping[q-1] for q in r["times"][a]],t["times"][a])
        self.assertEqual(t["charge"],32*len(s))
        self.assertLess(r["charge"],t["charge"])

    def test_local(self):
        for seed in range(16):
            rng=random.Random(seed)
            g=Network(4,[0,0,4,5,4,6,4])
            x=[rng.randint(-151,151) for _ in g.parent]
            w=Wire(g.n,151,8,12)
            arms=[Control(g,x,w,Pick,sum(x)//2),Control(g,x,w,Early,8)]
            cache={}
            for _ in range(90):
                order=list(g.edges)
                rng.shuffle(order)
                for i,j in order:
                    m,y=cache[i,j]=w.packet(g,i,j,x[i],cache)
                    for a in arms:
                        a.step(i,j,m,y)
                        u,v=a.nodes[i],a.nodes[j]
                        for obj in u,v:
                            self.assertIn(obj.answer,(None,sum(x)))
                        if j in u.outputs:
                            self.assertIsNot(u.outputs[j],v.input)
                            self.assertEqual(vars(u.outputs[j]),vars(v.input))
            for a in arms:
                self.assertEqual([v.answer for v in a.nodes],[sum(x)]*g.n)
