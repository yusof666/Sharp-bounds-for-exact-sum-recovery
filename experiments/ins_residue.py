"""Try a shared progression of sums. A paid bit certifies membership only.

As in the scalar whole-block comparator, the parent knows the full answer
before opening and both endpoints use only the actual history of this link.
"""
from collections import deque
from math import gcd
from experiments.ins_words import Endpoint


def proposal(w,m,y,a,b):
    """The two-lap hypothesis k*S = y-b (mod Q) may be completely wrong."""
    k,r = divmod((m-a)%w.C,w.n)
    if not k or r:
        return None
    d = gcd(k,w.Q)
    v = (y-b)%w.Q
    if v%d:
        return None
    p = w.Q//d
    if p==1:
        return None
    z = ((v//d)*pow(k//d,-1,p))%p
    if (z+w.n*w.bound)%p>2*w.n*w.bound:
        return None
    return z,p


def support(z,p,lo,hi):
    first = lo+(z-lo)%p
    return first,max(0,1+(hi-first)//p)


class Tape:
    def __init__(self,w,s,limit):
        self.w,self.s,self.limit = w,s,limit
        self.width = w.length(s)
        self.points = deque(maxlen=2*w.n)
        self.pending = deque(maxlen=2*w.n)
        self.opened = False
        self.tested = set()
        self.pos = self.word = self.index = self.slots = 0
        self.selected = self.result = self.how = None
        self.aliases = 0

    def sample(self,m,y):
        if (len(self.tested)>=self.limit or self.selected
                or (self.points and self.points[-1]==(m,y))):
            return
        for a,b in reversed(self.points):
            item = proposal(self.w,m,y,a,b)
            if item and item not in self.tested:
                self.pending.append(item)
                break
        self.points.append((m,y))

    def next(self,m,y,interval):
        if self.result is not None:
            return "done",None
        if self.selected:
            return "index",self.selected
        self.sample(m,y)
        if not self.opened:
            return "open",None
        while self.pending and len(self.tested)<self.limit:
            z,p = self.pending.pop()
            if (z,p) in self.tested or p<=(1<<self.pos) or (z-self.word)%(1<<self.pos):
                continue
            first,num = support(z,p,*interval)
            if num and 1+(num-1).bit_length()<self.width-self.pos:
                return "test",(first,p,num)
        return "digit",self.pos

    def put(self,action,bit,interval):
        kind,arg = action
        if bit not in (0,1):
            raise ArithmeticError("wire bit")
        if kind=="open":
            if bit and interval is None:
                raise ArithmeticError("premature opening")
            self.opened = bool(bit)
        elif kind=="digit":
            self.word |= bit<<self.pos
            self.pos += 1
            if self.pos==self.width:
                v,n = support(self.word,1<<self.width,*interval)
                if n!=1:
                    raise ArithmeticError("bad full word")
                self.result,self.how = v,"digits"
        elif kind=="test":
            first,p,num = arg
            self.tested.add((first%p,p))
            if bit:
                self.aliases = num
                if num==1:
                    self.result,self.how = first,"singleton"
                else:
                    self.selected = arg
        elif kind=="index":
            first,p,num = arg
            self.index |= bit<<self.slots
            self.slots += 1
            if self.slots==(num-1).bit_length():
                if self.index>=num:
                    raise ArithmeticError("invalid list index")
                self.result,self.how = first+p*self.index,"list"

    def send(self,m,y,interval,answer):
        kind,arg = action = self.next(m,y,interval)
        if kind=="done":
            return 0
        if kind=="open":
            bit = int(answer is not None)
        elif kind=="digit":
            bit = (answer>>arg)&1
        elif kind=="test":
            first,p,num = arg
            idx,r = divmod(answer-first,p)
            bit = int(r==0 and 0<=idx<num)
        elif kind=="index":
            first,p,num = arg
            bit = ((answer-first)//p>>self.slots)&1
        self.put(action,bit,interval)
        return bit


class Local(Endpoint):
    def __init__(self,g,i,x,w,limit):
        super().__init__(g,i,x,w,0,0,1)
        self.input = Tape(w,g.size[i],limit) if i>=g.c else None
        self.outputs = {j:Tape(w,g.size[j],limit) for j in g.children[i]}

    def send(self,j,m,y):
        if j not in self.outputs:
            return super().send(j,m,y)
        s = self.net.size[j]
        pair = self.up.get(j)
        bounds = self.bounds(s,pair[1]) if pair and pair[0]==s else None
        return self.outputs[j].send(m,y,bounds,self.answer)

    def receive(self,i,m,y,bit):
        if self.input is None or i in self.outputs:
            return super().receive(i,m,y,bit)
        tape = self.input
        if tape.result is not None:
            return
        bounds = None
        if tape.opened or bit:
            if not self.complete():
                raise ArithmeticError("incomplete subtree")
            a = self.x+sum(b for m0,b in self.up.values())
            bounds = self.bounds(tape.s,a)
        tape.put(tape.next(m,y,bounds),bit,bounds)
        self.answer,self.how = tape.result,tape.how


class Residue:
    def __init__(self,g,x,w,limit=4):
        if g.n!=len(x) or g.n!=w.n or limit<0 or max(map(abs,x))>w.bound:
            raise ValueError("source or geometry")
        self.nodes = [Local(g,i,z,w,limit) for i,z in enumerate(x)]

    def step(self,i,j,m,y):
        bit = self.nodes[i].send(j,m,y)
        self.nodes[j].receive(i,m,y,bit)
        return bit
