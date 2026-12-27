"""Synthetic sweeps only, prior to the radio replay."""
import unittest
from experiments.ins_radio import HEADER,bursts,training,groups,project


def rows():
    yield HEADER
    for band in range(11,27):
        for i in range(8):
            for j in range(8):
                if i==j:
                    continue
                for k in (0,2,4):
                    yield f"{band}{i},n{j},{band},100,-50,1,1,n{i},0,{k},100,0,10,100,0x0a".encode()
    yield b"400,n0,11,100,-51,1,1,n1,1,4,100,0,10,100,0x0a"


class Radio(unittest.TestCase):
    def test_prefix_integrity(self):
        z=list(rows())
        with self.assertRaises(ValueError):
            bursts(iter(z[:-1]))
        with self.assertRaises(ValueError):
            bursts(iter(z[:50]+z[1:]))
        z.insert(1,z[1])
        z.insert(1,z[1].replace(b",1,1,",b",0,1,"))
        blocks,dup,bad=bursts(iter(z))
        self.assertEqual((len(blocks),dup,bad),(128,1,1))

    def test_no_leakage_or_multicast(self):
        blocks,_,_=bursts(iter(rows()))
        p,x,ids=training(blocks)
        self.assertEqual(len(ids),8)
        self.assertEqual(set(p.values()),{.03})
        self.assertEqual(set(x.values()),{-50*256})
        a=list(groups(p,x))
        self.assertEqual(len(a),1)
        g,chosen=a[0]
        full=list(project(g,chosen,blocks))
        self.assertEqual(len(full),14*8*100)
        self.assertEqual(sum(t[2] for t in full),14*8*3)
        for b in blocks:
            if b[1]>=13:
                b[-1].clear()
        self.assertEqual(training(blocks),(p,x,ids))
        empty=list(project(g,chosen,blocks))
        self.assertEqual([t[:2] for t in full],[t[:2] for t in empty])
        self.assertEqual(sum(t[2] for t in empty),0)
        self.assertEqual(len(list(project(g,chosen,blocks,10))),14*8*10)
