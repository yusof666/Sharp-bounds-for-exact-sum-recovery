"""Finite-word observer for fixed additive service. No clocks or global counts.

All outgoing packets are delivered, including zeros; the source-dependent bit
never enters the base summation. Every endpoint owns its own state.
"""
from collections import deque
from dataclasses import dataclass
from experiments.serial_sum import SerialSum


@dataclass(frozen=True,slots=True)
class Wire:
    n: int
    bound: int
    m_bits: int
    y_bits: int

    def __post_init__(self):
        if not (self.bound>0 and self.n>=3 and self.C>self.n and self.Q>2*self.n*self.bound):
            raise ValueError("not enough room for one ring increment")

    @property
    def C(self):
        return 1<<self.m_bits

    @property
    def Q(self):
        return 1<<self.y_bits

    def signed(self,t):
        return (t+self.Q//2)%self.Q-self.Q//2

    def length(self,s):
        return (2*(self.n-s)*self.bound).bit_length()

    def packet(self,net,u,v,x,cache):
        m,y = 1,x
        for i in net.neighbors(u):
            if i!=v:
                a,b = cache.get((i,u),(0,0))
                m += a
                y += b
        return m%self.C,y%self.Q


class Arc:
    """Record at most n+1 distinct samples by distance from the last mass."""
    def __init__(self):
        self.last = 0
        self.recent = {0:0}
        self.seen = self.returned = False

    def add(self,w,m,y,flag,into_anchor):
        d = (m-self.last)%w.C
        if d>w.n or abs(w.signed(y-self.recent[0]))>d*w.bound:
            raise ValueError("bad local increment")
        self.last = m
        if d:
            self.recent = {j+d:value for j,value in self.recent.items() if j+d<=w.n}
            self.recent[0] = y
        if flag:
            self.seen = True
        elif self.seen:
            self.returned = True
        if d==w.n or (flag if into_anchor else self.returned):
            return w.signed(y-self.recent[w.n])
        return None


class Down:
    """A deterministic, synchronized per-endpoint parser.

    Waiting 0*1, a committed block of low bits, then the same grammar again.
    Verifications never release an unconfirmed guess. Rejection need not
    imply inequality; the sender may have only partial knowledge.
    """
    def __init__(self,w,s,limit,chunk,history):
        self.w,self.width = w,w.length(s)
        self.limit,self.chunk = limit,chunk or self.width
        self.points = deque(maxlen=history)
        self.pending = deque(maxlen=history)
        self.tested = set()
        self.word = self.pos = self.end = 0
        self.result = None
        self.how = None

    def sample(self,m,y):
        w = self.w
        if not self.limit or len(self.tested)>=self.limit:
            return
        if self.points and self.points[-1]==(m,y):
            return
        # Untrusted proposal: nearest earlier packet with a plausible lap gap.
        for a,b in reversed(self.points):
            k,r = divmod((m-a)%w.C,w.n)
            if not k or r:
                continue
            z,f = divmod(w.signed(y-b),k)
            if f==0 and abs(z)<=w.bound*w.n and z not in self.tested:
                self.pending.append(z)
                break
        self.points.append((m,y))

    def next(self,m,y):
        if self.result is not None:
            return "done",0
        self.sample(m,y)
        if self.end==self.pos:
            return "mark",min(self.width,self.pos+self.chunk)
        if len(self.tested)<self.limit:
            while self.pending:
                a = self.pending.pop()
                if a not in self.tested and (a-self.word)%(1<<self.pos)==0:
                    return "test",a
        return "data",self.pos

    def consume(self,action,bit,subsum):
        if bit not in (0,1):
            raise ValueError("wire bit")
        kind,arg = action
        if kind=="mark" and bit:
            self.end = arg
        elif kind=="test":
            self.tested.add(arg)
            if bit:
                self.result,self.how = arg,"verified"
        elif kind=="data":
            self.word |= bit<<arg
            self.pos += 1
            if self.pos==self.width:
                self.result = subsum[0]+(self.word-subsum[0])%(1<<self.width)
                if self.result>subsum[1]:
                    raise ArithmeticError("decoded outside interval")
                self.how = "digits"


class Endpoint:
    def __init__(self,net,i,x,w,limit,chunk,history):
        self.i,self.x,self.net,self.w = i,x,net,w
        self.up = {}
        self.answer = self.how = None
        self.arc = {}
        if i<net.c:
            for j in ((i-1)%net.c,(i+1)%net.c):
                self.arc[i,j],self.arc[j,i] = Arc(),Arc()
        def parser(j):
            return Down(w,net.size[j],limit,chunk,history)
        self.input = None if i<net.c else parser(i)
        self.outputs = {j:parser(j) for j in net.children[i]}

    def complete(self):
        return all(self.up.get(j,(0,0))[0]==self.net.size[j] for j in self.net.children[self.i])

    def bounds(self,s,total):
        width = (self.net.n-s)*self.w.bound
        return total-width,total+width

    def prefix(self,bits):
        if self.answer is not None:
            return self.answer
        if self.input is not None and self.input.pos>=bits:
            return self.input.word
        return None

    def send(self,j,m,y):
        i,c = self.i,self.net.c
        if max(i,j)<c:
            src = self.arc[(2*i-j)%c,i]
            wave = not src.seen if i==0 else src.seen and not src.returned
            bit = int(wave and self.complete())
            self.ring(i,j,m,y,bit)
            return bit
        if j not in self.outputs:
            return 0
        state = self.outputs[j]
        action = kind,arg = state.next(m,y)
        if kind=="mark":
            bit = int(self.prefix(arg) is not None)
        elif kind=="test":
            bit = int(self.answer==arg)
        elif kind=="data":
            bit = (self.prefix(state.end)>>arg)&1
        else:
            return 0
        if (bit or kind!="mark") and not self.complete():
            raise ArithmeticError("premature commitment")
        state.consume(action,bit,self.bounds(self.net.size[j],self.up.get(j,(0,0))[1]))
        return bit

    def ring(self,i,j,m,y,bit):
        v = self.arc[i,j].add(self.w,m,y,bit,j==0)
        if v is not None:
            if self.answer is not None and self.answer!=v:
                raise ArithmeticError("ring inconsistency")
            self.answer,self.how = v,"ring"

    def receive(self,i,m,y,bit):
        j = self.i
        if max(i,j)<self.net.c:
            self.ring(i,j,m,y,bit)
        elif i in self.outputs:
            self.up[i] = m,self.w.signed(y)
        else:
            z = self.input
            action = z.next(m,y)
            if action[0]=="done":
                return
            if (bit or action[0]!="mark") and not self.complete():
                raise ArithmeticError("local subtree not ready")
            total = self.x+sum(pair[1] for pair in self.up.values())
            z.consume(action,bit,self.bounds(self.net.size[j],total))
            self.answer,self.how = z.result,z.how


class Finite:
    def __init__(self,net,x,w,limit=4,chunk=0,history=None):
        if w.n!=net.n or len(x)!=w.n or max(map(abs,x))>w.bound:
            raise ValueError("geometry or source")
        if min(limit,chunk)<0 or (history is not None and history<1):
            raise ValueError("invalid control")
        self.nodes = [Endpoint(net,i,v,w,limit,chunk,history or 2*w.n) for i,v in enumerate(x)]

    def step(self,i,j,m,y):
        bit = self.nodes[i].send(j,m,y)
        self.nodes[j].receive(i,m,y,bit)
        return bit


class ModularSerial(SerialSum):
    """Original tree digit pipeline, using wrapped arc differences."""
    def __init__(self,net,w):
        super().__init__(net,w.bound)
        self.wire = w

    def step_mod(self,i,j,x_i,m,y):
        w = self.wire
        a,b = self._nodes[i],self._nodes[j]
        if max(i,j)<self.c:
            for node in (a,b):
                u,v = node.previous.get((i,j),(0,0))
                delta = (m-u)%w.C
                change = w.signed(y-v)
                if delta>w.n or abs(change)>delta*w.bound:
                    raise ValueError("bad arc")
                node.previous[i,j] = m,y
                radius = (w.n-delta)*w.bound
                node.lo = max(node.lo,change-radius)
                node.hi = min(node.hi,change+radius)
        # The initial link shortcut with a one-vertex side is safe only on
        # inward tree links (exact) or a first ring send (increment <= n).
        val = w.signed(y)
        bit = a.send(j,x_i,m,val,w.n,w.bound)
        if j in a.outgoing:
            a.outgoing[j].consume(bit,m,val)
            b.incoming[i].consume(bit,m,val)
        return bit
