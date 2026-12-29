"""Minimum worst-case cost of *reading* immediate replies, with at most two
observation batches. All offers, even those one cannot monitor, must be sent.
Costs are nonnegative integers or Fractions; None means reading is forbidden.
The model gives no side observations. Sending itself has no cost.

The theorem applies when every initial gap is 1 or 2, or after stripping an
always-safe suffix. See 证明与算法 section 6.2. Python 3.10+, standard library.
"""
from dataclasses import dataclass
from fractions import Fraction
from narrow import path_plan, parallel, staircase


def cover(path, w, one_batch):
    """Optimal cost, then prefer one batch if tied. One batch forces alternating
    membership. In two, take any vertex cover and 2-color its selected runs.
    """
    def label(ids):
        return (sum(w[i] for i in ids), len(ids), ids)
    single = min(label(path[::2]), label(path[1::2]))
    if one_batch:
        return single[0], single[2]
    # Omit -> predecessor must be taken. Take -> use better predecessor.
    skip, take = (0, 0), (w[path[0]], 1)
    prev = [None]
    for i in path[1:]:
        use = int(take < skip)
        prev.append(use)
        best = (skip, take)[use]
        skip, take = take, (best[0]+w[i], best[1]+1)
    cost = min(skip, take)[0]
    if single[0] == cost:
        return cost, single[2]
    chosen = []
    state = int(take < skip)
    for k in range(len(path)-1, -1, -1):
        if state:
            chosen.append(path[k])
            state = prev[k]
        else:
            state = 1
    return cost, tuple(reversed(chosen))


@dataclass(frozen=True)
class WeightedPlan:
    cost: int | Fraction | None = None
    reason: str = ''
    witness: tuple = ()
    groups: tuple = ((), (), ())  # read #1, read #2, then unmonitored tight
    early: tuple = ((), ())       # (earlier monitored endpoint, moves from it)
    tails: tuple = ()
    suffix: tuple = ()

    @property
    def ok(self):
        return self.cost is not None

    @property
    def watch(self):
        return self.groups[0]+self.groups[1]

    @property
    def batches(self):
        return sum(bool(row) for row in self.groups[:2]) if self.ok else None

    def stream(self):
        """Yield ('read', indices) or ('blind', indices). Send back the set of
        accepted indices from this batch for 'read' and None for 'blind'.
        No outcome is requested for an unmonitored offer. Each emitted batch
        works in arbitrary order. The number of blind batches can exceed two.
        """
        if not self.ok:
            raise ValueError(self.reason)
        late = list(self.tails)
        for s in range(2):
            if not self.groups[s]:
                continue
            replies = set((yield 'read', self.groups[s]))
            if not replies.issubset(self.groups[s]):
                raise ValueError('reply outside current read batch')
            before = []
            for anchor, chain in self.early[s]:
                if anchor in replies:
                    before.append(chain)
                else:
                    late.append(tuple(reversed(chain)))
            for row in parallel(before):
                yield 'blind', row
        if self.groups[2]:
            yield 'blind', self.groups[2]
        for row in parallel(late)+self.suffix:
            yield 'blind', row

    def schedule(self, accepted):
        """Offline illustration. Only the membership of watched offers is read."""
        gen = self.stream()
        out, reply = [], None
        try:
            while True:
                tag, row = gen.send(reply)
                out.append((tag, row))
                reply = {i for i in row if i in accepted} if tag=='read' else None
        except StopIteration:
            return tuple(out)


def weighted_plan(loads, moves, costs, *, one_batch=False, strip=True):
    """None is out of scope. A result with ok=False certifies infeasibility.
    one_batch=True requires collecting all observed replies together at the
    outset. Otherwise up to two read batches suffice for unrestricted optimum.
    """
    moves, costs = tuple(moves), tuple(costs)
    if len(moves)!=len(costs) or any(
            v is not None and ((type(v) is not int and not isinstance(v, Fraction)) or v<0)
            for v in costs):
        raise ValueError('supply one nonnegative int, Fraction or None per offer')
    # An integer sentinel avoids floating-point arithmetic, even for large fees.
    limit = sum(v for v in costs if v is not None)+1
    w = tuple(limit if v is None else v for v in costs)
    plan = path_plan(loads, moves, strip=strip)
    if plan is None:
        return None
    if not plan.ok:
        return WeightedPlan(reason=plan.reason,witness=plan.witness)
    group = [[], [], []]
    early = [[], []]
    total = 0
    for path, chains in plan.paths:
        price, watch = cover(path, w, one_batch)
        if price>=limit:
            if one_batch:
                return WeightedPlan(reason='no_allowed_parity', witness=path)
            j = next(k for k in range(len(chains))
                     if costs[path[k]] is None and costs[path[k+1]] is None)
            bad = (path[j],)+chains[j]+(path[j+1],)
            return WeightedPlan(reason='neither_endpoint_readable',witness=bad)
        total += price
        chosen = set(watch)
        phase = {}
        last = 2
        for v in path:
            s = int(last==0) if v in chosen else 2
            phase[v] = last = s
            group[s].append(v)
        for x,y,seq in zip(path, path[1:], chains):
            assert phase[x]!=phase[y]
            if phase[x] > phase[y]:
                x,y,seq = y,x,tuple(reversed(seq))
            early[phase[x]].append((x,seq))
    return WeightedPlan(total, groups=tuple(map(tuple,group)), early=tuple(map(tuple,early)),
                        tails=plan.tails, suffix=plan.suffix)


def example(outer=9):
    d,m = staircase(4)
    # indices 0,1,3,5 are tight. All intervening gap-two replies cost zero.
    prices = [outer,1,0,1,0,outer,0]
    return d,m,prices


if __name__=='__main__':
    for fee in (9,None):
        d,m,prices = example(fee)
        for single in (True,False):
            p = weighted_plan(d,m,prices,one_batch=single)
            print('outer price', fee, 'one batch?',single, 'cost',p.cost, 'reason',p.reason)
            if p.ok:
                print('read batches',p.batches,'watch',tuple(m[i] for i in p.watch))
                for branch in (set(),set(p.watch)):
                    print(' accepted among watched',branch,p.schedule(branch))
