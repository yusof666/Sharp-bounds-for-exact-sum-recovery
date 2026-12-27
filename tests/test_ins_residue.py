"""Small exhaustive and independently lifted checks for the progression parser."""
import itertools
import random
import unittest
from experiments.ins_residue import Residue,proposal,support,Tape
from experiments.ins_words import Wire,Finite
from experiments.unicycle import Network


class Checks(unittest.TestCase):
    def test_all_congruences(self):
        for n,B in [(4,1),(5,2),(6,4),(9,7)]:
            w = Wire(n,B,7,(2*n*B).bit_length())
            for k in range(1,(w.C-1)//n+1):
                for v in range(w.Q):
                    item = proposal(w,(k*n+101)%w.C,(v+3)%w.Q,101,3)
                    oracle = [z for z in range(-B*n,B*n+1) if (k*z-v)%w.Q==0]
                    if item is None:
                        self.assertTrue(not oracle or k%w.Q==0)
                    else:
                        z,p = item
                        first,num = support(z,p,-B*n,B*n)
                        self.assertEqual([first+j*p for j in range(num)],oracle)

    def test_every_source(self):
        g = Network(3,[0,3])
        w = Wire(5,1,5,4)
        for x in itertools.product(range(-1,2),repeat=5):
            self.check(g,w,x,0,28)

    def check(self,g,w,x,seed,count):
        sol = Residue(g,x,w)
        rng = random.Random(seed)
        true = sum(x)
        cache = {}
        ring = [a for a in g.edges if max(a)<g.c]
        for _ in range(count):
            block = list(g.edges)
            rng.shuffle(block)
            k = rng.randrange(len(block))
            block[k:k] = rng.choices(ring,k=2*g.n)
            for i,j in block:
                m,y = cache[i,j] = w.packet(g,i,j,x[i],cache)
                u,v = sol.nodes[i],sol.nodes[j]
                before = (u.answer,v.answer)
                bit = sol.step(i,j,m,y)
                self.assertIn(bit,(0,1))
                for old,r in zip(before,(u,v)):
                    self.assertIn(r.answer,(None,true))
                    if old is not None:
                        self.assertEqual(r.answer,old)
                if j in u.outputs:
                    s,q = u.outputs[j],v.input
                    self.assertIsNot(s,q)
                    self.assertEqual(vars(s),vars(q))
                    self.assertEqual(s.word,true%(1<<s.pos))
                    if s.selected:
                        a,p,h = s.selected
                        self.assertTrue(a<=true<a+p*h and (true-a)%p==0)
                        self.assertEqual(s.index,((true-a)//p)%(1<<s.slots))
                    self.assertLessEqual(len(s.tested),s.limit)
        self.assertEqual([r.answer for r in sol.nodes],[true]*g.n)

    def test_wrapped_and_bursty(self):
        for seed in range(20):
            rng = random.Random(seed)
            g = Network(4,[0,1,4,6,5,4,8,9])
            w = Wire(12,63,4+seed%6,11)
            x = [rng.randint(-63,63) for i in g.parent]
            self.check(g,w,x,seed,75)

    def test_list_index_and_invalid_guess(self):
        w = Wire(16,32767,10,20)
        for truth in (420000,-420000,0,1888):
            lo,hi = -15*w.bound,15*w.bound
            a,b = Tape(w,1,4),Tape(w,1,4)
            for j in range(25):
                m = (4*w.n*j)%w.C
                y = (4*truth*j)%w.Q
                bit = a.send(m,y,(lo,hi),truth)
                b.put(b.next(m,y,(lo,hi)),bit,(lo,hi))
                self.assertEqual(vars(a),vars(b))
                if b.result is not None:
                    break
            self.assertEqual(b.result,truth)
            self.assertEqual(b.how,"list")
            self.assertLessEqual(j,3)
        a = Tape(w,1,4)
        for t in range(26):
            a.send((1+t)*16,(t*173)%w.Q,(lo,hi),-100)
        self.assertEqual(a.result,-100)
        self.assertEqual(a.how,"digits")
