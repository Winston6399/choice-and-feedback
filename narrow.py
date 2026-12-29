"""Exact minimum-observation algorithm when every load difference is 1 or 2.

The split graph puts an outgoing and an incoming copy at each registration
site. A feasible instance then has only path components. Each pair of
successive tight moves on a path, together with the intervening moves, is a
fixed-order obstruction. One response per two tight moves is sufficient.

With strip=True (default), arbitrary large differences are allowed outside
the residual core. None means 'outside this theorem', not 'infeasible'.
"""
from collections import defaultdict
from dataclasses import dataclass
from itertools import zip_longest
from gate import peel, _prepare


def parallel(chains):
    return tuple(tuple(j for j in row if j is not None)
                 for row in zip_longest(*chains, fillvalue=None))


@dataclass(frozen=True)
class PathPlan:
    reason: str = ""
    witness: tuple = ()
    watch: tuple = ()
    other: tuple = ()
    chains: tuple = ()       # (monitored anchor, sequence of gap-two offers from it)
    tails: tuple = ()        # unbracketed gap-two paths
    suffix: tuple = ()       # universal suffix from optional pre-peeling
    lower: tuple = ()        # pairwise disjoint fixed-order obstructions
    paths: tuple = ()        # (ordered tight moves, gap-two runs between them)

    @property
    def ok(self):
        return not self.reason

    @property
    def reads(self):
        return len(self.watch) if self.ok else None

    def windows(self, accepted):
        """Read only responses in the first group. Each next group is unordered."""
        if not self.ok:
            raise ValueError(self.reason)
        before, after = [], []
        for w, seq in self.chains:
            if w in accepted:
                before.append(seq)
            else:
                after.append(tuple(reversed(seq)))
        ans = (self.watch,) + parallel(before) + (self.other,) + parallel(after+list(self.tails))
        return tuple(w for w in ans if w) + self.suffix


def path_plan(loads, moves, strip=True):
    moves, _, _ = _prepare(loads,moves)
    gaps = [loads[a]-loads.get(b,0) for a,b in moves]
    if any(g<=0 for g in gaps):
        i = next(i for i,g in enumerate(gaps) if g<=0)
        return PathPlan('bad_single', (i,))
    if max(gaps,default=0) <= 2:
        work, suffix = tuple(range(len(moves))), ()
    elif strip:
        result = peel(loads, moves)
        work, suffix = result.core, result.windows
        if any(gaps[i]>2 for i in work):
            return None
    else:
        return None

    adj = defaultdict(list)
    where = {}
    for i in work:
        e=moves[i]
        if e in where:
            return PathPlan('parallel', (where[e],i))
        where[e]=i
        for v in ((0,e[0]), (1,e[1])):
            adj[v].append(i)
            if len(adj[v]) >= 3:
                return PathPlan('degree_three', tuple(adj[v]))
    used = set()
    watch, other, chains, tails, lower = [], [], [], [], []
    paths = []
    for v,row in adj.items():
        if len(row)!=1 or row[0] in used:
            continue
        path=[]
        while True:
            i=next((i for i in adj[v] if i not in used),None)
            if i is None:
                break
            used.add(i)
            path.append(i)
            a,b=moves[i]
            v=(1,b) if v[0]==0 else (0,a)
        tight=[j for j,i in enumerate(path) if gaps[i]==1]
        if not tight:
            tails.append(tuple(path))
            continue
        paths.append((tuple(path[t] for t in tight),
                      tuple(tuple(path[l+1:r]) for l,r in zip(tight,tight[1:]))))
        if tight[0]>0:
            tails.append(tuple(reversed(path[:tight[0]])))
        if tight[-1]<len(path)-1:
            tails.append(tuple(path[tight[-1]+1:]))
        for k,t in enumerate(tight):
            (watch if k%2 else other).append(path[t])
        for k,(l,r) in enumerate(zip(tight,tight[1:])):
            a,b=moves[path[l]]
            u,v2=moves[path[r]]
            block=tuple(path[l:r+1])
            if l+1==r:
                return PathPlan('two_tight',block)
            if b!=u and v2!=a:
                return PathPlan('unlinked',block)
            middle=tuple(path[l+1:r])
            if k%2:
                chains.append((path[l],middle))
            else:
                chains.append((path[r],tuple(reversed(middle))))
                lower.append(block)
    if len(used) != len(work):
        # One whole cycle suffices. A gap-two cycle fails even if all accept.
        # A mixed cycle has two tight neighbors or a noncomplementary block.
        i=next(j for j in work if j not in used)
        v=(0,moves[i][0])
        cycle=[]
        while True:
            j=next((j for j in adj[v] if j not in used),None)
            if j is None:
                break
            cycle.append(j)
            used.add(j)
            a,b=moves[j]
            v=(1,b) if v[0]==0 else (0,a)
        return PathPlan('cycle',tuple(cycle))
    assert len(lower)==len(watch)
    return PathPlan(watch=tuple(watch),other=tuple(other),chains=tuple(chains),
                    tails=tuple(tails),suffix=tuple(suffix),lower=tuple(lower),
                    paths=tuple(paths))


def staircase(r):
    """One project of each load 0,...,r. r>=4 for the strict-optimum property."""
    if type(r) is not int or r<1:
        raise ValueError("positive integer r required")
    d={x:x for x in range(r+1)}
    m=tuple((x,y) for x in range(1,r+1) for y in (x-1,x-2) if y>=0)
    return d,m


if __name__ == '__main__':
    from solve import EXAMPLES, Instance
    for n,rows in EXAMPLES.items():
        inst=Instance(rows)
        _,moves=inst.separate(tuple(row[-1] for row in rows))
        plan=path_plan(inst.d,moves)
        print(n, 'reads', plan.reads, 'ask', plan.watch, 'obstruction', plan.reason)
        if plan.ok:
            print(' no', plan.windows(set()), ' yes', plan.windows(set(plan.watch)))
    for r in range(2,15):
        d, m=staircase(r)
        s=path_plan(d,m)
        assert s.reads==r//2
        print('r',r,'people',sum(d.values()),'moves',len(m),'reads',s.reads)
