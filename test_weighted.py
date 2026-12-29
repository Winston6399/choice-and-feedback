"""Check the cost theorem against direct enumerations of physical worlds.
No use of slacks, graph peeling, helper tests or the vertex-cover reduction
inside Oracle. Values use f(k)=1-2**(-k) with exact integer scaling.
"""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import product
from pathlib import Path
from random import Random
import csv
import json

from narrow import staircase
from weighted import weighted_plan, example
from test_paths import extended, all_narrow
from solve import EXAMPLES, Instance

OUT=Path(__file__).resolve().parent/'results'


def subsets(ids):
    for mask in range(1<<len(ids)):
        yield tuple(i for k,i in enumerate(ids) if (mask>>k)&1)


class Oracle:
    """Unrestricted adaptive decisions vs an unordered first observation group.
    Build one directed acyclic graph of physical beliefs per test market.
    Evaluate it many times with different read costs.
    """
    def __init__(self, d, m):
        sites = tuple(dict.fromkeys([*d,*(x for e in m for x in e)]))
        self.initial = tuple(d.get(i,0) for i in sites)
        self.index = tuple((sites.index(a),sites.index(b)) for a,b in m)
        self.ids = tuple(range(len(m)))
        n=sum(d.values())
        self.f=tuple(2**n-2**(n-x) for x in range(n+1))
        self.transitions = {}

        @lru_cache(None)
        def move(s,i):
            a,b = self.index[i]
            y = list(s)
            y[a] -= 1
            y[b] += 1
            if sum(self.f[t] for t in y)<sum(self.f[t] for t in s):
                return None
            return tuple(y)
        self.move=move
        self.nodes = [()]  # index zero is a completed state
        self.blind = [True]

        @lru_cache(None)
        def visit(ids, worlds):
            if not ids:
                return 0
            actions = []
            for i in ids:
                after = frozenset(move(s,i) for s in worlds)
                if None in after:
                    continue
                rest=tuple(j for j in ids if i!=j)
                no = visit(rest, worlds)
                yes = visit(rest, after)
                blind = visit(rest, worlds|after)
                actions.append((i,blind,no,yes))
            self.nodes.append(actions)
            self.blind.append(any(self.blind[b] for i,b,u,v in actions))
            return len(self.nodes)-1
        self.root=visit(self.ids, frozenset([self.initial]))
        self.first=[]
        for ids in subsets(self.ids):
            states=self.batch(frozenset([self.initial]),ids)
            if states is None:
                continue
            rest=tuple(i for i in self.ids if i not in ids)
            if all(self.blind[visit(rest,frozenset([s]))] for s in states):
                self.first.append(ids)
        visit.cache_clear()

    def batch(self, worlds, ids, accepted=None):
        """All orders within a batch. Test every next action after any subset
        of accepted predecessors. Optionally condition on exact read replies.
        """
        can=ids if accepted is None else tuple(i for i in ids if i in accepted)
        # With known replies, safety is audited for every accepted step.
        possible={():worlds}
        for xs in subsets(can):
            if not xs:
                continue
            result=set()
            for i in xs:
                prev=tuple(x for x in xs if x!=i)
                for s in possible[prev]:
                    y=self.move(s,i)
                    if y is None:
                        return None
                    result.add(y)
            possible[xs]=frozenset(result)
        if accepted is None:
            return frozenset().union(*possible.values())
        return possible[can]

    def prices(self, fees):
        inf=sum(w for w in fees if w is not None)+1
        w=[inf if x is None else x for x in fees]
        values=[0]
        for actions in self.nodes[1:]:
            low=inf
            for i,blind,no,yes in actions:
                low=min(low,values[blind],w[i]+max(values[no],values[yes]))
            values.append(low)
        multi=values[self.root]
        first=min((sum(w[i] for i in row) for row in self.first),default=inf)
        return tuple(x if x<inf else None for x in (multi,first))

    def trace(self, plan, winners):
        schedule=plan.schedule(winners)
        assert sorted(j for t,row in schedule for j in row)==list(self.ids)
        assert tuple(j for t,row in schedule if t=='read' for j in row)==plan.watch
        worlds=frozenset([self.initial])
        for tag,row in schedule:
            worlds=self.batch(worlds,row,winners if tag=='read' else None)
            assert worlds is not None,(plan,winners,schedule)


def audit(d,m,prices,counts):
    o=Oracle(d,m)
    counts['markets']+=1
    counts['max_moves']=max(counts['max_moves'],len(m))
    seen=set()
    for fees in prices:
        both=o.prices(fees)
        counts['price_vectors']+=1
        if both[0] is not None and both[1] is None:
            counts['single_infeasible_only']+=1
        if both[1] is not None and both[0]<both[1]:
            counts['strict_cost_gain']+=1
        for single,value in enumerate(both):
            p=weighted_plan(d,m,fees,one_batch=bool(single))
            assert p is not None and p.cost==value,(d,m,fees,both,single,p)
            counts['prices_checked']+=1
            if not p.ok:
                continue
            assert p.cost==sum(fees[i] for i in p.watch)
            assert p.batches<=2-single
            if p.groups in seen:
                continue
            seen.add(p.groups)
            for yes in subsets(p.watch):
                o.trace(p,set(yes))
                counts['conditional_traces']+=1


def run():
    OUT.mkdir(exist_ok=True)
    counts=Counter()
    rng=Random(100921)
    def randomfees(m):
        return [rng.choice([0,1,2,9,None,Fraction(1,3)]) for i in m]
    for r in range(2,5):
        d,m=staircase(r)
        tight=[i for i,(a,b) in enumerate(m) if a-b==1]
        with_prices=[]
        for v in product([None,0,1,9],repeat=r):
            f=[0]*len(m)
            for i,x in zip(tight,v):
                f[i]=x
            with_prices.append(f)
        # The gap-two moves are all free to read in the preceding set.
        for _ in range(15):
            with_prices.append(randomfees(m))
        audit(d,m,with_prices,counts)
        print('staircase',r,dict(counts),flush=True)
    for n in range(1,6):
        for d,m in all_narrow(n):
            audit(d,m,[randomfees(m)],counts)
    for n,rows in EXAMPLES.items():
        inst=Instance(rows)
        m=inst.separate(tuple(row[-1] for row in rows))[1]
        audit(inst.d,m,[randomfees(m) for _ in range(10)],counts)
    for s,lengths in [(2,[1]),(2,[2]),(3,[0,1]),(3,[1,0]),(4,[0,0,0])]:
        d,m=extended(s,lengths)
        m=list(m)
        rng.shuffle(m)
        audit(d,m,[randomfees(m) for _ in range(20)],counts)
    # Two blocks, including ones that only share a physical project.
    d={0:2,1:1,2:0,3:2,4:1,5:0}
    m=((0,1),(1,2),(0,2),(3,4),(4,5),(3,5))
    audit(d,m,[randomfees(m) for _ in range(20)],counts)
    d={0:4,1:3,2:2,3:1,4:0}
    m=((0,1),(1,2),(0,2),(2,3),(3,4),(2,4))
    audit(d,m,[randomfees(m) for _ in range(20)],counts)
    for k in range(60):
        r=rng.choice([2,3,4])
        d,m=staircase(r)
        m=[e for e in m if rng.random()<0.85]
        rng.shuffle(m)
        audit(d,m,[randomfees(m) for _ in range(3)],counts)
    print(dict(counts),flush=True)
    assert counts['strict_cost_gain'] and counts['single_infeasible_only']
    # Large paths: ensure the same algorithm does not recurse on chain length.
    d,m=staircase(20000)
    p=weighted_plan(d,m,[1]*len(m))
    assert p.cost==10000 and p.batches==1
    assert sum(len(x) for tag,x in p.schedule(set()))==len(m)
    counts['large_path_moves']=len(m)
    stats=[]
    for v in (1,2,3,9,99,None):
        d,m,fees=example(v)
        oracle=Oracle(d,m)
        a,b=oracle.prices(fees)
        assert a==2 and b==(None if v is None else v+1)
        for single,value in zip((False,True),(a,b)):
            p=weighted_plan(d,m,fees,one_batch=single)
            assert value==p.cost
            stats.append(dict(outer_price=v if v is not None else 'forbidden',
                              allowed_batches=1 if single else 2, feasible=p.ok,
                              cost=value,batches=p.batches,
                              watch=' '.join(f'{m[i][0]}->{m[i][1]}' for i in p.watch)))
    with (OUT/'read_price.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=stats[0])
        w.writeheader()
        w.writerows(stats)
    (OUT/'read_price_tests.json').write_text(json.dumps(counts,indent=2),encoding='utf-8')


if __name__=='__main__':
    run()
