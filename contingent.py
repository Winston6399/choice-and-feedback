"""Every recommendation must be offered exactly once. Only its time can change.

feedback() gives a policy tree, or proves no decision tree can succeed even
with immediate, truthful observations of which earlier moves actually occurred.
No blocking, rerouting, or knowledge of the next response is permitted.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from dataclasses import dataclass
from gate import peel


def components(moves):
    """Connected components in the split graph, as ordered tuples of row IDs."""
    links = defaultdict(list)
    for i, (a, b) in enumerate(moves):
        links[0, a].append(i)
        links[1, b].append(i)
    used = set()
    parts = []
    for i in range(len(moves)):
        if i in used:
            continue
        stack = [i]
        comp = []
        while stack:
            j = stack.pop()
            if j in used:
                continue
            used.add(j)
            comp.append(j)
            a, b = moves[j]
            stack.extend(links.pop((0, a), ()))
            stack.extend(links.pop((1, b), ()))
        parts.append(tuple(sorted(comp)))
    return tuple(parts)


@dataclass(frozen=True)
class Verdict:
    # ('take', person, yes, no), ('sequence', ((i,j), ...)), ('then', (p,q,...))
    policy: tuple | None
    witness: tuple
    states: int

    @property
    def ok(self):
        return self.policy is not None


def feedback(loads, moves):
    moves = tuple(moves)
    base = Counter(loads)
    peel(base, moves)  # also validate the public input
    sites = tuple(dict.fromkeys(v for e in moves for v in e))

    def pack(d):
        return tuple(d[v] for v in sites)

    def change(d, i):
        a, b = moves[i]
        new = d.copy()
        new[a] -= 1
        new[b] += 1
        return new

    @lru_cache(maxsize=None)
    def decide(counts, rows):
        d = Counter(dict(zip(sites, counts)))
        edges = tuple(moves[i] for i in rows)
        for j, (a, b) in enumerate(edges):
            if d[a] <= d[b]:  # all other agents may decline
                return None, (rows[j],)
        static = peel(d, edges)
        if not static.core:
            return ('sequence', tuple(tuple(rows[j] for j in w) for w in static.windows)), ()
        if len(static.core) < len(rows):
            core = tuple(rows[j] for j in static.core)
            policy, fail = decide(counts, core)
            if fail:
                return None, fail
            tail = ('sequence', tuple(tuple(rows[j] for j in w) for w in static.windows))
            return ('then', (policy, tail)), ()
        parts = components(edges)
        if len(parts) > 1:
            # Sign of inter-component interaction is always favorable.
            plans = []
            for part in parts:
                p, fail = decide(counts, tuple(rows[j] for j in part))
                if fail:
                    return None, fail
                plans.append(p)
            return ('then', tuple(plans)), ()
        # A refusal-free run has to end with some nondecreasing move.
        final = d.copy()
        for a, b in edges:
            final[a] -= 1
            final[b] += 1
        if not any(final[a] >= final[b]-1 for a, b in edges):
            return None, rows
        seen = set()
        for i in rows:
            if moves[i] in seen:
                continue
            seen.add(moves[i])
            rest = tuple(x for x in rows if x != i)
            after = change(d, i)
            if any(after[moves[j][0]] <= after[moves[j][1]] for j in rest):
                continue
            yes, _ = decide(pack(after), rest)
            if yes is None:
                continue
            no, _ = decide(counts, rest)
            if no is not None:
                return ('take', i, yes, no), ()
        return None, rows

    policy, witness = decide(pack(base), tuple(range(len(moves))))
    return Verdict(policy, witness, decide.cache_info().currsize)


def play(loads, moves, policy, accepts):
    """Replay a policy on an acceptance set. Raise on any omission or harmful step."""
    d = Counter(loads)
    trace = []
    used = set()

    def ask(i):
        a, b = moves[i]
        assert i not in used and d[a] > d[b]
        used.add(i)
        yes = i in accepts
        if yes:
            d[a] -= 1
            d[b] += 1
        trace.append((i, yes))
        return yes

    def follow(p):
        if p[0] == 'sequence':
            for window in p[1]:
                for i in window:
                    ask(i)
        elif p[0] == 'then':
            for q in p[1]:
                follow(q)
        else:
            assert p[0] == 'take'
            follow(p[2] if ask(p[1]) else p[3])

    follow(policy)
    assert len(trace) == len(moves)
    return tuple(trace), d


def floor_failure(loads, moves, p):
    """Exact W separation. A negative subset survives peeling, contains a
    negative split component, and can be pushed to all-or-none per type.
    Exponential only in distinct types per unresolved split component.
    """
    moves = tuple(moves)
    if not 0 < p < 1:
        raise ValueError("Need a rational 0 < p < 1")
    core = peel(loads, moves).core
    groups = tuple(moves[i] for i in core)
    for part in components(groups):
        idx = defaultdict(list)
        for j in part:
            idx[groups[j]].append(core[j])
        pairs = tuple(idx)
        sites = set(v for e in pairs for v in e)
        local = Counter({v: loads.get(v, 0) for v in sites})
        n = sum(local.values())
        den, num = p.denominator, p.denominator-p.numerator
        miss = [num**k*den**(n-k) for k in range(n+1)]
        baseline = sum(miss[local[v]] for v in sites)
        empty = baseline
        previous = 0
        for k in range(1, 1 << len(pairs)):
            gray = k ^ (k >> 1)
            bit = (previous ^ gray).bit_length() - 1
            a, b = pairs[bit]
            x = len(idx[a, b]) * (1 if (gray >> bit) & 1 else -1)
            empty -= miss[local[a]] + miss[local[b]]
            local[a] -= x
            local[b] += x
            empty += miss[local[a]] + miss[local[b]]
            if empty > baseline:
                return tuple(sorted(i for j, edge in enumerate(pairs) if (gray >> j) & 1
                                    for i in idx[edge]))
            previous = gray
    return ()


if __name__ == '__main__':
    # A triangle: a fixed order fails, but the second offer can depend on the first.
    initial = dict(A=3, B=2, C=1)
    moves = tuple(map(tuple, ("AB", "AC", "BC")))
    ans = feedback(initial, moves)
    assert ans.ok and peel(initial, moves).core
    print("Policy", ans)
    for mask in range(8):
        who = {i for i in range(3) if mask >> i & 1}
        print(play(initial, moves, ans.policy, who))
