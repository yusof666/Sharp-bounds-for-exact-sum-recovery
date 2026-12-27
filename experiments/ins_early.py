"""Two adversarial controls for the finite-word experiment.

A strong prior can select one integer from each progression. Alternatively,
try early confirmations with no opening bit, then revert to the whole parser.
"""
from collections import deque
from experiments.ins_residue import Residue, Local,Tape,support


class Pick(Tape):
    def __init__(self,w,s,limit,center):
        super().__init__(w,s,limit)
        self.center = center
        self.map = {}

    def next(self,m,y,interval):
        kind,arg = super().next(m,y,interval)
        if kind!="test":
            return kind,arg
        first,p,num = arg
        i = min(num-1,max(0,(self.center-first+p//2)//p))
        self.map = {first+i*p:(first,p,num)}
        return "pick",first+i*p

    def put(self,action,bit,interval):
        if action[0]!="pick":
            return super().put(action,bit,interval)
        key = action[1]
        first,p,num = self.map[key]
        self.tested.add((first%p,p))
        if bit:
            self.result,self.how = key,"picked"

    def send(self,m,y,interval,answer):
        kind,arg = action = self.next(m,y,interval)
        if kind=="done":
            return 0
        if kind=="open":
            bit = int(answer is not None)
        elif kind=="digit":
            bit = (answer>>arg)&1
        else:
            assert kind=="pick"
            bit = int(answer==arg)
        self.put(action,bit,interval)
        return bit


class Early(Tape):
    def __init__(self,w,s,limit,opportunities):
        super().__init__(w,s,limit)
        self.left = opportunities

    def next(self,m,y,interval):
        if self.result is not None or not self.left:
            return super().next(m,y,interval)
        self.sample(m,y)
        # No private subtree information is shared before the opening.
        for z,p in reversed(self.pending):
            first,num = support(z,p,-self.w.n*self.w.bound,self.w.n*self.w.bound)
            if num==1:
                return "early",first
        return "early",None

    def put(self,action,bit,interval):
        if action[0]!="early":
            return super().put(action,bit,interval)
        self.left -= 1
        if bit:
            if interval is None or action[1] is None:
                raise ArithmeticError("bad early confirmation")
            self.result,self.how = action[1],"early"

    def send(self,m,y,interval,answer):
        if not self.left or self.result is not None:
            return super().send(m,y,interval,answer)
        action = self.next(m,y,interval)
        bit = int(answer is not None and answer==action[1])
        self.put(action,bit,interval)
        return bit


class Control(Residue):
    def __init__(self,g,x,w,kind,arg):
        super().__init__(g,x,w)
        def link(j):
            return kind(w,g.size[j],4,arg)
        for i,v in enumerate(self.nodes):
            if i>=g.c:
                v.input = link(i)
            v.outputs = {j:link(j) for j in g.children[i]}
