"""Exact (Fraction) census model of patch-conditioned regression recovery.

Inspired by the abstract of *Patch-Conditioned Regression Recovery from
Partial Success in Coding Agents* (arXiv:2612.41320).  This lab does NOT
reproduce the authors' Repair-the-Repair benchmark; it formalises its own
toy model and enumerates it exactly (no Monte Carlo).

Model
-----
- ``n`` tests, the first ``t`` are *target* tests, the rest *regression*
  tests.  A state is a bitmask of passing tests.
- A *partial-success* state: every target test passes, at least one
  regression test fails.  *Full recovery*: every test passes.
- An *edit* is a flip mask: applying it toggles those tests.  The agent
  chooses one edit from a *library* (its candidate patches).  Libraries
  are enumerated by census: every subset of size ``m`` of a pool of flip
  masks (flips of at most ``k`` tests), uniformly weighted, crossed with
  every partial-success state, uniformly weighted.
- Policies pick an edit (ties broken uniformly, expectations exact):
  ``uniform``, ``greedy_total`` (max passing tests), ``target_lex``,
  ``regression_lex``, ``two_obligation`` (never break the target fix;
  among such edits maximise regression passes; abstain if none),
  ``two_obligation_forced`` (fall back to greedy), ``conservative``
  (break nothing currently passing; abstain if none), ``oracle``
  (full recovery if reachable, else greedy).
- Outcome classes from a partial state: ``full``,
  ``keep_fix`` (target intact, regression still broken),
  ``fix_reg_lose_fix`` (regression all pass, target broken),
  ``both_broken``.
"""

from fractions import Fraction
from itertools import combinations
from functools import lru_cache

ZERO = Fraction(0)
ONE = Fraction(1)


def popcount(x):
    return bin(x).count("1")


def target_mask(n, t):
    return (1 << t) - 1


def regression_mask(n, t):
    return ((1 << n) - 1) ^ target_mask(n, t)


def full_mask(n):
    return (1 << n) - 1


def is_partial(state, n, t):
    tm, rm = target_mask(n, t), regression_mask(n, t)
    return (state & tm) == tm and (state & rm) != rm


def partial_states(n, t):
    return [s for s in range(1 << n) if is_partial(s, n, t)]


def outcome_class(state, n, t):
    tm, rm = target_mask(n, t), regression_mask(n, t)
    target_ok = (state & tm) == tm
    reg_ok = (state & rm) == rm
    if target_ok and reg_ok:
        return "full"
    if target_ok:
        return "keep_fix"
    if reg_ok:
        return "fix_reg_lose_fix"
    return "both_broken"


def edit_pool(n, max_flip):
    """All flip masks toggling 1..max_flip tests."""
    pool = []
    for k in range(1, max_flip + 1):
        for bits in combinations(range(n), k):
            mask = 0
            for b in bits:
                mask |= 1 << b
            pool.append(mask)
    return pool


def libraries(n, max_flip, m):
    return combinations(edit_pool(n, max_flip), m)


# ---------------------------------------------------------------- policies

def _argmax_edits(state, library, key):
    best = None
    chosen = []
    for e in library:
        v = key(state ^ e)
        if best is None or v > best:
            best, chosen = v, [e]
        elif v == best:
            chosen.append(e)
    return chosen


def policy_choices(policy, state, library, n, t):
    """List of edits the policy may pick (uniform tie-breaking).

    An empty list means abstain (state unchanged).
    """
    tm, rm = target_mask(n, t), regression_mask(n, t)
    if policy == "uniform":
        return list(library)
    if policy == "greedy_total":
        return _argmax_edits(state, library, popcount)
    if policy == "target_lex":
        return _argmax_edits(
            state, library,
            lambda s: (popcount(s & tm), popcount(s)))
    if policy == "regression_lex":
        return _argmax_edits(
            state, library,
            lambda s: (popcount(s & rm), popcount(s)))
    if policy in ("two_obligation", "two_obligation_forced"):
        safe = [e for e in library if ((state ^ e) & tm) == tm]
        if safe:
            return _argmax_edits(state, safe,
                                 lambda s: popcount(s & rm))
        if policy == "two_obligation":
            return []
        return _argmax_edits(state, library, popcount)
    if policy == "conservative":
        safe = [e for e in library if (state & e) == 0]
        if not safe:
            return []
        return _argmax_edits(state, safe, popcount)
    if policy == "obligation_count":
        # explicit two obligations as salience, not a hard constraint:
        # maximise (#obligations satisfied, total passing)
        return _argmax_edits(
            state, library,
            lambda s: (((s & tm) == tm) + ((s & rm) == rm), popcount(s)))
    if policy == "greedy_or_abstain":
        best = max([popcount(state)]
                   + [popcount(state ^ e) for e in library])
        if popcount(state) == best and all(
                popcount(state ^ e) < best for e in library):
            return []
        return [e for e in library if popcount(state ^ e) == best]
    if policy == "oracle":
        full = full_mask(n)
        hits = [e for e in library if (state ^ e) == full]
        if hits:
            return hits
        return _argmax_edits(state, library, popcount)
    raise ValueError(policy)


POLICIES = ("uniform", "greedy_total", "greedy_or_abstain", "target_lex",
            "regression_lex", "two_obligation", "two_obligation_forced",
            "obligation_count", "conservative", "oracle")


def policy_outcomes(policy, state, library, n, t):
    """Exact distribution over outcome classes + expected pass counts."""
    choices = policy_choices(policy, state, library, n, t)
    results = [state] if not choices else [state ^ e for e in choices]
    w = Fraction(1, len(results))
    tm, rm = target_mask(n, t), regression_mask(n, t)
    out = {"full": ZERO, "keep_fix": ZERO, "fix_reg_lose_fix": ZERO,
           "both_broken": ZERO, "abstain": ONE if not choices else ZERO,
           "exp_pass": ZERO, "exp_target_pass": ZERO, "exp_reg_pass": ZERO}
    for s in results:
        out[outcome_class(s, n, t)] += w
        out["exp_pass"] += w * popcount(s)
        out["exp_target_pass"] += w * popcount(s & tm)
        out["exp_reg_pass"] += w * popcount(s & rm)
    return out


def census_policies(n, t, max_flip, m, policies=POLICIES):
    """Average policy outcomes over all libraries x partial states."""
    states = partial_states(n, t)
    totals = {p: None for p in policies}
    count = 0
    for library in libraries(n, max_flip, m):
        for state in states:
            count += 1
            for p in policies:
                o = policy_outcomes(p, state, library, n, t)
                if totals[p] is None:
                    totals[p] = dict(o)
                else:
                    for k, v in o.items():
                        totals[p][k] += v
    for p in policies:
        for k in totals[p]:
            totals[p][k] /= count
    totals["_instances"] = count
    return totals


def census_reachability(n, t, max_flip, m):
    """Recovery@1 reachability facts over libraries x partial states."""
    states = partial_states(n, t)
    full = full_mask(n)
    tm, rm = target_mask(n, t), regression_mask(n, t)
    count = 0
    reach = 0
    exp_full_edits = ZERO
    no_safe_improve = 0
    no_safe_at_all = 0
    every_edit_breaks_target = 0
    for library in libraries(n, max_flip, m):
        for state in states:
            count += 1
            hits = sum(1 for e in library if (state ^ e) == full)
            if hits:
                reach += 1
            exp_full_edits += Fraction(hits, m)
            safe_improve = any(
                ((state ^ e) & tm) == tm
                and popcount((state ^ e) & rm) > popcount(state & rm)
                for e in library)
            safe_any = any(((state ^ e) & tm) == tm for e in library)
            if not safe_improve:
                no_safe_improve += 1
            if not safe_any:
                no_safe_at_all += 1
                every_edit_breaks_target += 1
    return {
        "instances": count,
        "p_full_reachable_1": Fraction(reach, count),
        "exp_share_full_edits": exp_full_edits / count,
        "p_no_safe_improve": Fraction(no_safe_improve, count),
        "p_every_edit_breaks_target": Fraction(every_edit_breaks_target,
                                               count),
    }


def census_instruction_effect(n, t, max_flip, m, policy="two_obligation"):
    """Per-instance comparison: ``policy`` vs greedy_total.

    For each (library, partial state) compare the exact full-recovery
    probability, keep-fix probability and regression-repair probability
    (regression all pass) of the two policies.
    """
    states = partial_states(n, t)
    count = 0
    stats = {k: 0 for k in (
        "full_better", "full_equal", "full_worse",
        "keep_better", "keep_equal", "keep_worse",
        "reg_better", "reg_equal", "reg_worse")}
    for library in libraries(n, max_flip, m):
        for state in states:
            count += 1
            g = policy_outcomes("greedy_total", state, library, n, t)
            w = policy_outcomes(policy, state, library, n, t)
            for name, key in (("full", "full"), ("keep", None),
                              ("reg", None)):
                if name == "keep":
                    gv = g["full"] + g["keep_fix"]
                    wv = w["full"] + w["keep_fix"]
                elif name == "reg":
                    gv = g["full"] + g["fix_reg_lose_fix"]
                    wv = w["full"] + w["fix_reg_lose_fix"]
                else:
                    gv, wv = g[key], w[key]
                if wv > gv:
                    stats[name + "_better"] += 1
                elif wv < gv:
                    stats[name + "_worse"] += 1
                else:
                    stats[name + "_equal"] += 1
    return {k: Fraction(v, count) for k, v in stats.items()} | {
        "instances": count}


# ------------------------------------------------------------- multi-round

def bfs_distance(state, library, n):
    """Min edits (reusable) from state to full; None if unreachable."""
    full = full_mask(n)
    if state == full:
        return 0
    seen = {state}
    frontier = [state]
    dist = 0
    while frontier:
        dist += 1
        nxt = []
        for s in frontier:
            for e in library:
                ns = s ^ e
                if ns == full:
                    return dist
                if ns not in seen:
                    seen.add(ns)
                    nxt.append(ns)
        frontier = nxt
    return None


def policy_success_within(policy, state, library, n, t, horizon):
    """Exact P(reach full within horizon rounds) repeating the policy.

    The policy is re-applied each round with fresh tie-breaking; once
    full, stays full (success is absorbing, checked before acting).
    """
    full = full_mask(n)

    @lru_cache(maxsize=None)
    def value(s, h):
        if s == full:
            return ONE
        if h == 0:
            return ZERO
        choices = policy_choices(policy, s, library, n, t)
        if not choices:
            return ZERO
        return sum(value(s ^ e, h - 1) for e in choices) / len(choices)

    return value(state, horizon)


def census_multi_round(n, t, max_flip, m, horizon=4):
    states = partial_states(n, t)
    count = 0
    dist_counts = {}
    success = {p: [ZERO] * (horizon + 1)
               for p in ("greedy_total", "target_lex", "two_obligation",
                         "conservative")}
    for library in libraries(n, max_flip, m):
        for state in states:
            count += 1
            d = bfs_distance(state, library, n)
            key = d if d is not None and d <= horizon else ">%d/none" % horizon
            dist_counts[key] = dist_counts.get(key, 0) + 1
            for p in success:
                for h in range(1, horizon + 1):
                    success[p][h] += policy_success_within(
                        p, state, library, n, t, h)
    out = {"instances": count,
           "distance_share": {k: Fraction(v, count)
                              for k, v in sorted(dist_counts.items(),
                                                 key=lambda kv: str(kv[0]))}}
    for p, arr in success.items():
        out[p] = [arr[h] / count for h in range(horizon + 1)]
    # oracle success within h = share with distance <= h
    oracle = []
    for h in range(horizon + 1):
        oracle.append(sum(Fraction(c, count) for d, c in dist_counts.items()
                          if isinstance(d, int) and d <= h))
    out["oracle"] = oracle
    return out


def census_state_dependence(n, t, max_flip, m):
    """Same library ("issue"), different partial states: how much do
    recovery prospects differ?  Also the partial-success trap: distance
    from the partial state to full vs from the pre-patch state (target
    failing, regression intact) to full."""
    states = partial_states(n, t)
    pre_patch = regression_mask(n, t)  # target bits 0, regression bits 1
    lib_count = 0
    mixed_reach = 0
    all_reach = 0
    none_reach = 0
    exp_range_reach = ZERO
    instances = 0
    trap_farther = trap_equal = trap_closer = 0
    trap_pass_more_but_farther = 0
    dist_gap_sum = ZERO
    dist_gap_count = 0
    for library in libraries(n, max_flip, m):
        lib_count += 1
        reach_flags = []
        d_pre = bfs_distance(pre_patch, library, n)
        for state in states:
            instances += 1
            reach = any((state ^ e) == full_mask(n) for e in library)
            reach_flags.append(reach)
            d_part = bfs_distance(state, library, n)
            if d_pre is not None and d_part is not None:
                dist_gap_sum += (d_part - d_pre)
                dist_gap_count += 1
                if d_part > d_pre:
                    trap_farther += 1
                    if popcount(state) > popcount(pre_patch):
                        trap_pass_more_but_farther += 1
                elif d_part == d_pre:
                    trap_equal += 1
                else:
                    trap_closer += 1
        share = Fraction(sum(reach_flags), len(states))
        exp_range_reach += share
        if all(reach_flags):
            all_reach += 1
        elif any(reach_flags):
            mixed_reach += 1
        else:
            none_reach += 1
    return {
        "libraries": lib_count,
        "instances": instances,
        "p_library_mixed_reach": Fraction(mixed_reach, lib_count),
        "p_library_all_reach": Fraction(all_reach, lib_count),
        "p_library_none_reach": Fraction(none_reach, lib_count),
        "trap_farther_share": Fraction(trap_farther, dist_gap_count),
        "trap_equal_share": Fraction(trap_equal, dist_gap_count),
        "trap_closer_share": Fraction(trap_closer, dist_gap_count),
        "trap_pass_more_but_farther_share": Fraction(
            trap_pass_more_but_farther, dist_gap_count),
        "mean_distance_gap": dist_gap_sum / dist_gap_count,
        "comparable_instances": dist_gap_count,
    }


# ---------------------------------------------------------- scoring weights

def weighted_choices(state, library, n, t, rho):
    """Maximise rho * target_pass + regression_pass (rho = Fraction)."""
    tm, rm = target_mask(n, t), regression_mask(n, t)
    return _argmax_edits(
        state, library,
        lambda s: rho * popcount(s & tm) + popcount(s & rm))


def census_weights(n, t, max_flip, m, rhos):
    states = partial_states(n, t)
    totals = {rho: {"full": ZERO, "keep": ZERO, "reg": ZERO}
              for rho in rhos}
    count = 0
    for library in libraries(n, max_flip, m):
        for state in states:
            count += 1
            for rho in rhos:
                choices = weighted_choices(state, library, n, t, rho)
                w = Fraction(1, len(choices))
                for e in choices:
                    cls = outcome_class(state ^ e, n, t)
                    if cls == "full":
                        totals[rho]["full"] += w
                    if cls in ("full", "keep_fix"):
                        totals[rho]["keep"] += w
                    if cls in ("full", "fix_reg_lose_fix"):
                        totals[rho]["reg"] += w
    for rho in rhos:
        for k in totals[rho]:
            totals[rho][k] /= count
    totals["_instances"] = count
    return totals


# ------------------------------------------------------- uncertain edits

def noisy_outcomes(state, edit, n, eps):
    """Intended flip mask, but with prob eps one extra uniformly chosen
    bit also flips (side effect).  Returns list of (state, Fraction)."""
    base = state ^ edit
    out = [(base, ONE - eps)]
    for b in range(n):
        out.append((base ^ (1 << b), eps / n))
    return out


def _noisy_weights(edit, n, eps):
    """Integer weights for noisy transitions: list of (delta, weight)
    and common denominator.  eps = a/b: base weight (b-a)*n, each
    side-effect bit weight a, denominator b*n."""
    a, b = eps.numerator, eps.denominator
    weights = [(edit, (b - a) * n)]
    for bit in range(n):
        weights.append((edit ^ (1 << bit), a))
    return weights, b * n


def optimal_noisy_value(library, n, t, eps, horizon):
    """DP: max P(full within horizon) with feedback after each edit.

    Actions: any library edit, or abstain (stay).  Returns dict
    state -> value for all states.
    """
    full = full_mask(n)
    actions = list(library) + [0]
    weighted = {e: _noisy_weights(e, n, eps) for e in library}

    @lru_cache(maxsize=None)
    def value(s, h):
        if s == full:
            return ONE
        if h == 0:
            return ZERO
        best = ZERO
        for e in actions:
            if e == 0:
                v = value(s, h - 1)
            else:
                weights, denom = weighted[e]
                v = sum(w * value(s ^ d, h - 1)
                        for d, w in weights) / denom
            if v > best:
                best = v
        return best

    return {s: value(s, horizon) for s in range(1 << n)}


def blind_noisy_value(state, library, n, eps, horizon):
    """Best precommitted edit sequence (no feedback), exact."""
    full = full_mask(n)
    actions = list(library) + [0]
    weighted = {e: _noisy_weights(e, n, eps) for e in library}
    # integer-weight distributions; scale tracks the common denominator
    best = ZERO

    def rec(s_dist, h, gained_weight, scale):
        nonlocal best
        if h == 0:
            value = Fraction(gained_weight, scale)
            if value > best:
                best = value
            return
        for e in actions:
            if e == 0:
                rec(s_dist, h - 1, gained_weight, scale)
                continue
            weights, denom = weighted[e]
            new_dist = {}
            gained = gained_weight * denom
            for s, p in s_dist.items():
                for d, w in weights:
                    ns = s ^ d
                    if ns == full:
                        gained += p * w
                    else:
                        new_dist[ns] = new_dist.get(ns, 0) + p * w
            rec(new_dist, h - 1, gained, scale * denom)

    rec({state: 1}, horizon, 0, 1)
    return best


def greedy_noisy_success(state, library, n, t, eps, horizon,
                         aware=True):
    """Repeat nominal greedy (aware=False) or expected-pass greedy
    (aware=True) under noisy edits, with feedback.  Exact DP."""
    full = full_mask(n)
    weighted = {e: _noisy_weights(e, n, eps) for e in library}

    @lru_cache(maxsize=None)
    def choices(s):
        if aware:
            def key(e):
                weights, _ = weighted[e]
                return sum(w * popcount(s ^ d) for d, w in weights)
            best = max(key(e) for e in library)
            return tuple(e for e in library if key(e) == best)
        return tuple(_argmax_edits(s, library, popcount))

    @lru_cache(maxsize=None)
    def value(s, h):
        if s == full:
            return ONE
        if h == 0:
            return ZERO
        ch = choices(s)
        total = ZERO
        for e in ch:
            weights, denom = weighted[e]
            total += sum(w * value(s ^ d, h - 1)
                         for d, w in weights) / denom
        return total / len(ch)

    return value(state, horizon)


def census_noisy(n, t, max_flip, m, eps, horizon=3):
    states = partial_states(n, t)
    count = 0
    totals = {"optimal_feedback": ZERO, "blind": ZERO,
              "greedy_aware": ZERO, "greedy_nominal": ZERO}
    for library in libraries(n, max_flip, m):
        values = optimal_noisy_value(library, n, t, eps, horizon)
        for state in states:
            count += 1
            totals["optimal_feedback"] += values[state]
            totals["blind"] += blind_noisy_value(state, library, n, eps,
                                                 horizon)
            totals["greedy_aware"] += greedy_noisy_success(
                state, library, n, t, eps, horizon, aware=True)
            totals["greedy_nominal"] += greedy_noisy_success(
                state, library, n, t, eps, horizon, aware=False)
    for k in totals:
        totals[k] /= count
    totals["instances"] = count
    return totals


# ------------------------------------------------- code-variable coupling

def census_variables(n, t, v):
    """Program = v code variables; flipping variable j toggles a column
    mask over the n tests.  Census: every ordered v-tuple of column
    masks (2^n each), crossed with every partial state.  Library = the
    v column flips (duplicates/dead variables allowed)."""
    states = partial_states(n, t)
    full = full_mask(n)
    tm = target_mask(n, t)
    count = 0
    reach1 = 0
    reachable = 0
    dist_counts = {}
    no_safe_improve = 0
    rank_counts = {}

    def rank_of(cols):
        basis = []
        for c in cols:
            x = c
            for b in basis:
                x = min(x, x ^ b)
            if x:
                basis.append(x)
                basis.sort(reverse=True)
        return len(basis)

    rm = regression_mask(n, t)
    for cols in _product_masks(n, v):
        rank_counts[rank_of(cols)] = rank_counts.get(rank_of(cols), 0) + 1
        library = tuple(cols)
        # min subset size whose xor equals each reachable delta
        subset_dist = {0: 0}
        for c in cols:
            for delta, d in list(subset_dist.items()):
                nd = delta ^ c
                if nd not in subset_dist or d + 1 < subset_dist[nd]:
                    subset_dist[nd] = d + 1
        for state in states:
            count += 1
            if any((state ^ e) == full for e in library):
                reach1 += 1
            d = subset_dist.get(state ^ full)
            if d is not None:
                reachable += 1
            key = d if d is not None else "none"
            dist_counts[key] = dist_counts.get(key, 0) + 1
            rm = regression_mask(n, t)
            if not any(((state ^ e) & tm) == tm
                       and popcount((state ^ e) & rm)
                       > popcount(state & rm) for e in library):
                no_safe_improve += 1
    total_programs = (1 << n) ** v
    return {
        "programs": total_programs,
        "instances": count,
        "p_full_1": Fraction(reach1, count),
        "p_reachable_ever": Fraction(reachable, count),
        "distance_share": {k: Fraction(c, count)
                           for k, c in sorted(dist_counts.items(),
                                              key=lambda kv: str(kv[0]))},
        "p_no_safe_improve": Fraction(no_safe_improve, count),
        "rank_share": {k: Fraction(c, total_programs)
                       for k, c in sorted(rank_counts.items())},
    }


def _product_masks(n, v):
    if v == 0:
        yield ()
        return
    for rest in _product_masks(n, v - 1):
        for mask in range(1 << n):
            yield rest + (mask,)


# ------------------------------------------------------------- observation

def census_observation(n, t, max_flip, m):
    """Value of information: the agent must commit to one edit per
    observation class.  Observation partitions of partial states:
    full state / regression bits only / target bits only (constant on
    partial states) / number of failing regression tests / nothing.
    Choice maximises mean full-recovery over the class (ties: mean
    keep-fix).  Census over libraries."""
    states = partial_states(n, t)
    tm, rm = target_mask(n, t), regression_mask(n, t)
    full = full_mask(n)

    def obs(kind, s):
        if kind == "full_state":
            return s
        if kind == "regression_bits":
            return s & rm
        if kind == "fail_count":
            return popcount(rm & ~s)
        if kind == "nothing":
            return 0
        raise ValueError(kind)

    kinds = ("full_state", "regression_bits", "fail_count", "nothing")
    totals = {k: {"full": ZERO, "keep": ZERO} for k in kinds}
    lib_count = 0
    for library in libraries(n, max_flip, m):
        lib_count += 1
        for kind in kinds:
            classes = {}
            for s in states:
                classes.setdefault(obs(kind, s), []).append(s)
            for members in classes.values():
                best = None
                for e in library:
                    full_share = Fraction(
                        sum(1 for s in members if (s ^ e) == full),
                        len(members))
                    keep_share = Fraction(
                        sum(1 for s in members
                            if ((s ^ e) & tm) == tm), len(members))
                    score = (full_share, keep_share)
                    if best is None or score > best[0]:
                        best = (score, full_share, keep_share)
                weight = Fraction(len(members), len(states))
                totals[kind]["full"] += weight * best[1]
                totals[kind]["keep"] += weight * best[2]
    for k in kinds:
        for key in totals[k]:
            totals[k][key] /= lib_count
    totals["libraries"] = lib_count
    return totals
