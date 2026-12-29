"""Choose offers exactly, breaking ties by rank loss and then fewer offers.

Run 'python -B solve.py' for three examples. Standard library only.
Modes: M (one window), P (fixed windows), A (adaptive order, no suppressions),
Q (number of immediate, individual replies that may be read),
W (baseline floor), U (unconstrained terminal optimum, for comparison).
"""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction
from heapq import heappop, heappush
from itertools import count
from gate import peel, check, check_core
from contingent import feedback, floor_failure
from monitor import minimum_reads
from narrow import path_plan

HALF = Fraction(1, 2)


class Network:
    """Successive shortest integral augmentations with signed costs on a small graph."""
    def __init__(self):
        self.graph = defaultdict(list)

    def edge(self, u, v, cap, cost):
        to = [v, cap, cost, None]
        back = [u, 0, -cost, to]
        to[3] = back
        self.graph[u].append(to)
        self.graph[v].append(back)
        return to

    def dispatch(self, start, end, units):
        ans = 0
        for _ in range(units):
            prev = {}
            dist = {start: 0}
            queue = deque([start])
            waiting = {start}
            while queue:
                u = queue.popleft()
                waiting.remove(u)
                if u == end:
                    continue
                for arc in self.graph[u]:
                    v, cap, price, _ = arc
                    if cap and (v not in dist or dist[u]+price < dist[v]):
                        dist[v] = dist[u]+price
                        prev[v] = (u, arc)
                        if v not in waiting:
                            queue.append(v)
                            waiting.add(v)
            ans += dist[end]
            v = end
            while v != start:
                v, arc = prev[v]
                arc[1] -= 1
                arc[3][1] += 1
        return ans


@dataclass(frozen=True)
class Solution:
    plan: tuple
    users: tuple        # move number -> zero-based person ID
    moves: tuple        # in user order, excluding stays and inactive persons
    score: Fraction
    rank: int
    certificate: object
    nodes: int
    cuts: int
    peak_branch: int

    @property
    def key(self):
        return self.score, -self.rank, -len(self.moves)


class Instance:
    """Each menu starts with the default, followed by optional alternatives.
    Empty menu = inactive. Non-None labels must be hashable. By default, rank
    loss = zero-based menu position. Custom nonnegative integer losses allowed.
    """
    def __init__(self, menus, costs=None, p=HALF):
        self.p = Fraction(p)
        if not 0 < self.p < 1:
            raise ValueError("0 < p < 1 required; use Fraction for exact input")
        self.menus = tuple(map(tuple, menus))
        for row in self.menus:
            if None in row or len(set(row)) != len(row):
                raise ValueError("Use distinct labels within each menu, None is reserved")
        self.base = tuple(row[0] if row else None for row in self.menus)
        self.d = Counter(a for a in self.base if a is not None)
        self.n = n = sum(self.d.values())
        if costs is None:
            costs = [dict(zip(row, range(len(row)))) for row in self.menus]
        self.costs = tuple(dict(c) for c in costs)
        if len(self.costs) != len(self.menus):
            raise ValueError("Supply one cost mapping per row")
        for row, c in zip(self.menus, self.costs):
            if (set(c) != set(row) or (row and c[row[0]] != 0)
                    or any(type(z) is not int or z < 0 for z in c.values())):
                raise ValueError("Costs must be nonnegative integers and staying free")
        den, neg = self.p.denominator, self.p.denominator-self.p.numerator
        self.scale = den**n
        self.values = tuple(self.scale-neg**k*den**(n-k) for k in range(n+1))
        self.big = (sum(max(c.values(), default=0) for c in self.costs)+1)*(n+1)

    def separate(self, plan):
        users = tuple(i for i, (a, b) in enumerate(zip(self.base, plan)) if a != b)
        return users, tuple((self.base[i], plan[i]) for i in users)

    def key(self, plan):
        if len(plan) != len(self.base):
            raise ValueError("Wrong plan size")
        d = Counter(x for x in plan if x is not None)
        value = sum(self.values[k] for k in d.values())
        cost = sum(0 if x is None else self.costs[i][x] for i, x in enumerate(plan))
        moves = sum(a != b for a, b in zip(self.base, plan))
        return Fraction(value, self.scale), -cost, -moves

    def regret(self, moves):
        """Worst loss versus unilateral refusal, others' final actions fixed.
        Equal project utilities, uniform lottery for each occupied reserve seat.
        Returns (unconditional probability loss, a witnessing set of move IDs).
        """
        out = Counter(a for a,b in moves)
        inc = Counter(b for a,b in moves)
        loss, pair = Fraction(0), None
        for a,b in dict.fromkeys(moves):
            x = self.d[a]-out[a]+1
            y = self.d[b]+inc[b]
            if x < y:
                diff = Fraction(self.values[x],self.scale*x)-Fraction(self.values[y],self.scale*y)
                if diff > loss:
                    loss, pair = diff, (a,b)
        if pair is None:
            return loss, ()
        a,b = pair
        return loss, tuple(j for j,(u,v) in enumerate(moves) if u==a or v==b)

    def flow(self, caps, guard=True):
        """Upper bound by relaxation. A shared capacity is placed on each move type."""
        net = Network()
        links, maxload = {}, Counter()
        freq = Counter()
        n = self.n
        for i, row in enumerate(self.menus):
            if not row:
                continue
            net.edge("s", ("i", i), 1, 0)
            a = row[0]
            for b in row:
                if a == b:
                    dest = ("j", b)
                else:
                    if (guard and self.d[a] <= self.d[b]) or caps.get((a, b), n) < 1:
                        continue
                    dest = ("pair", a, b)
                    freq[a, b] += 1
                penalty = self.costs[i][b]*(n+1) + int(a != b)
                links[i, b] = net.edge(("i", i), dest, 1, penalty)
                maxload[b] += 1
        for (a, b), z in freq.items():
            net.edge(("pair", a, b), ("j", b), min(caps.get((a, b), n), z), 0)
        for b, top in maxload.items():
            for k in range(1, top+1):
                gain = self.values[k]-self.values[k-1]
                net.edge(("j", b), "t", 1, -gain*self.big)
        price = net.dispatch("s", "t", n)
        plan = [None]*len(self.base)
        for (i, b), arc in links.items():
            if not arc[1]:
                assert plan[i] is None
                plan[i] = b
        plan = tuple(plan)
        value, rank, changes = self.key(plan)
        assert price == -value*self.scale*self.big - rank*(n+1) - changes
        return plan

    def inspect(self, moves, mode, limit=None):
        """Only a failure must supply a witness. W returns a negative subset."""
        if mode == "U":
            return (), None
        if mode == "W":
            return floor_failure(self.d, moves, self.p), None
        if mode == "A":
            ans = feedback(self.d, moves)
            return ans.witness, ans.policy
        if mode == "Q":
            ans = path_plan(self.d, moves)
            if ans is not None:
                if not ans.ok:
                    return ans.witness, None
                if limit is not None and ans.reads > limit:
                    # The blocks are disjoint and each needs its own observed reply.
                    return tuple(i for block in ans.lower[:limit+1] for i in block), None
                return (), ans
            ans = minimum_reads(self.d, moves)
            if ans.ok and (limit is None or ans.reads <= limit):
                return (), ans
            return peel(self.d, moves).core, None
        if mode == "M" or limit == 1:
            out = Counter(a for a, b in moves)
            inc = Counter(b for a, b in moves)
            for a, b in moves:
                if out[a]+inc[b] > self.d[a]-self.d[b]+1:
                    return tuple(i for i, (u, v) in enumerate(moves) if u == a or v == b), None
            return (), (tuple(range(len(moves))),) if moves else ()
        seq = peel(self.d, moves)
        if seq.fits(limit):
            return (), seq.windows
        if seq.core:
            assert check_core(self.d, moves, seq.core)
            return seq.core, None
        return tuple(range(len(moves))), None

    def solve(self, mode="P", limit=None, shrink=True, aggregate=True, max_regret=None):
        """Exact finite search. May visit exponentially many nodes in hard cases.

        aggregate=False is a control using individual prohibitions (same flow).
        """
        if mode not in ("M", "P", "A", "Q", "W", "U"):
            raise ValueError("Mode must be M, P, A, Q, W or U")
        if limit is not None and (mode not in ("P","Q") or type(limit) is not int
                                  or limit < (1 if mode=="P" else 0)):
            raise ValueError("A window limit P must be positive; read limit Q nonnegative")
        if max_regret is not None:
            max_regret = Fraction(max_regret)
            if not 0 <= max_regret <= 1:
                raise ValueError("Specify the maximum probability loss in [0,1]")

        def check_plan(edges):
            if max_regret is not None:
                loss, support = self.regret(edges)
                if loss > max_regret:
                    return support, None
            return self.inspect(edges, mode, limit)
        best = None
        queued = {frozenset()}
        tie = count()
        heap = []
        nodes = cuts = peak = 0

        def enqueue(state):
            nonlocal nodes
            if aggregate:
                plan = self.flow(dict(state), mode != "U")
            else:
                menus = [tuple(x for x in row if (i, x) not in state)
                         for i, row in enumerate(self.menus)]
                costs = [{b: self.costs[i][b] for b in row} for i, row in enumerate(menus)]
                plan = Instance(menus, costs, self.p).flow({}, mode != "U")
            nodes += 1
            bound = self.key(plan)
            heappush(heap, (tuple(-x for x in bound), next(tie), state, plan))

        enqueue(frozenset())
        while heap:
            _, _, state, plan = heappop(heap)
            users, moves = self.separate(plan)
            witness, cert = check_plan(moves)
            if not witness:
                if mode in ("M", "P"):
                    assert check(self.d, moves, cert)
                    assert limit is None or len(cert) <= limit
                value, rank, _ = self.key(plan)
                best = Solution(plan, users, moves, value, -rank, cert, nodes, cuts, peak)
                break
            cuts += 1
            active = list(witness)
            if shrink:
                for j in witness:
                    fewer = [k for k in active if k != j]
                    bad, _ = check_plan(tuple(moves[k] for k in fewer))
                    if bad:
                        active = fewer
            assert active
            if aggregate:
                freq = Counter(moves[j] for j in active)
                peak = max(peak, len(freq))
                for e, r in freq.items():
                    cap = dict(state)
                    assert cap.get(e, self.n) >= r
                    cap[e] = r-1
                    new = frozenset(cap.items())
                    if new not in queued:
                        queued.add(new)
                        enqueue(new)
            else:
                peak = max(peak, len(active))
                for j in active:
                    new = state | {(users[j], moves[j][1])}
                    if new not in queued:
                        queued.add(new)
                        enqueue(new)
        assert best is not None  # all defaults are feasible
        return best


EXAMPLES = {
    5: ("AB", "AC", "A", "BD", "BE"),
    6: ("AB", "AB", "A", "A", "BC", "BD"),
    8: ("AB", "AB", "AC", "A", "A", "BC", "BD", "CD"),
}


def chain(L):
    """Binary menus whose unique full optimum needs exactly L fixed windows."""
    if type(L) is not int or L < 1:
        raise ValueError("Need L >= 1")
    m = L // 2
    rows = [('A0', 'B1'), ('A0',), ('A0',)]
    for k in range(1, m+1):
        a = f'A{k}'
        rows += [(a, f'B{k}'), (a, f'B{k+1}') if 2*k < L else (a,), (a,), (a,)]
    for k in range(1, (L+1)//2+1):
        rows += [(f'B{k}', f'X{k}'), (f'B{k}', f'Y{k}')]
    return Instance(rows)


def demo():
    for n, rows in EXAMPLES.items():
        case = Instance(rows)
        print(f"\nn={n} initial={case.key(case.base)[0]}")
        for style in ('M', 'P', 'A', 'W'):
            ans = case.solve(style)
            print(style, ans.score, ans.moves, ans.certificate, "flow solves", ans.nodes)


if __name__ == "__main__":
    demo()
