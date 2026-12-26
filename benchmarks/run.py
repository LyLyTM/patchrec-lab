"""Benchmark patchrec-lab: 10 exact census tables (Fraction, no Monte
Carlo).  Run: python3 benchmarks/run.py"""

import os
import sys
import time
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from patchrec.core import (  # noqa: E402
    POLICIES, census_instruction_effect, census_multi_round,
    census_noisy, census_observation, census_policies,
    census_reachability, census_state_dependence, census_variables,
    census_weights,
)

F = Fraction


def fmt(x):
    if isinstance(x, Fraction):
        return "%.4f" % float(x)
    return str(x)


def row(label, values):
    print("%-28s %s" % (label, "  ".join(fmt(v) for v in values)))


def main():
    start = time.time()
    n, t = 5, 2

    print("== 1. Recovery@1 reachability, n=5 t=2 pool flip<=2, by "
          "library size m ==")
    print("%-28s %s" % ("m", "P(full reachable)  P(no safe improve)  "
                        "P(every edit breaks target)"))
    for m in range(1, 7):
        r = census_reachability(n, t, 2, m)
        row(str(m), [r["p_full_reachable_1"], r["p_no_safe_improve"],
                     r["p_every_edit_breaks_target"]])

    print("\n== 2. Policies, m=4 (9555 library x partial-state "
          "instances) ==")
    print("%-28s %s" % ("policy", "full  keep_fix  fix_reg_lose_fix  "
                        "both_broken  abstain  E[pass]"))
    c = census_policies(n, t, 2, 4)
    for p in POLICIES:
        o = c[p]
        row(p, [o["full"], o["keep_fix"], o["fix_reg_lose_fix"],
                o["both_broken"], o["abstain"], o["exp_pass"]])

    print("\n== 3. Explicit two obligations vs greedy_total, "
          "per-instance, m=4 ==")
    for policy in ("two_obligation", "obligation_count"):
        e = census_instruction_effect(n, t, 2, 4, policy=policy)
        print(policy)
        for name in ("full", "keep", "reg"):
            row("  " + name + " better/equal/worse",
                [e[name + "_better"], e[name + "_equal"],
                 e[name + "_worse"]])

    print("\n== 4. Multi-round recovery, m=3, horizon 4 ==")
    mr = census_multi_round(n, t, 2, 3, horizon=4)
    print("distance share:", {k: fmt(v)
                              for k, v in mr["distance_share"].items()})
    for p in ("oracle", "greedy_total", "target_lex", "two_obligation",
              "conservative"):
        row(p + " P(full<=h) h=1..4", mr[p][1:])

    print("\n== 5. Candidate-state dependence + partial-success trap, "
          "m=3 ==")
    d = census_state_dependence(n, t, 2, 3)
    for k in ("p_library_mixed_reach", "p_library_all_reach",
              "p_library_none_reach", "trap_farther_share",
              "trap_equal_share", "trap_closer_share",
              "trap_pass_more_but_farther_share", "mean_distance_gap"):
        row(k, [d[k]])
    print("comparable instances (both distances finite):",
          d["comparable_instances"], "/", d["instances"])

    print("\n== 6. Scoring weight rho (target pass weight), m=4 ==")
    rhos = [F(0), F(1, 4), F(1, 2), F(1), F(2), F(4)]
    w = census_weights(n, t, 2, 4, rhos)
    print("%-28s %s" % ("rho", "full  keep  reg-repaired"))
    for rho in rhos:
        row(str(rho), [w[rho]["full"], w[rho]["keep"], w[rho]["reg"]])

    print("\n== 7. Noisy edits (side-effect prob eps), m=3, horizon 3 ==")
    print("%-28s %s" % ("eps", "optimal-feedback  blind  "
                        "greedy-aware  greedy-nominal"))
    for eps in (F(0), F(1, 10), F(1, 4), F(1, 2)):
        r = census_noisy(n, t, 2, 3, eps, horizon=3)
        row(str(eps), [r["optimal_feedback"], r["blind"],
                       r["greedy_aware"], r["greedy_nominal"]])

    print("\n== 8. Code-variable coupling census ==")
    for (nn, tt, v) in ((5, 2, 3), (4, 2, 4)):
        r = census_variables(nn, tt, v)
        print("n=%d t=%d v=%d programs=%d" % (nn, tt, v, r["programs"]))
        row("  P(full@1)", [r["p_full_1"]])
        row("  P(reachable ever)", [r["p_reachable_ever"]])
        row("  P(no safe improve)", [r["p_no_safe_improve"]])
        print("  distance share:", {k: fmt(x) for k, x in
                                    r["distance_share"].items()})
        print("  rank share:", {k: fmt(x) for k, x in
                                r["rank_share"].items()})

    print("\n== 9. Value of observation, m=3 (optimal edit per "
          "observation class) ==")
    o = census_observation(n, t, 2, 3)
    for kind in ("full_state", "regression_bits", "fail_count",
                 "nothing"):
        row(kind + " full/keep", [o[kind]["full"], o[kind]["keep"]])

    print("\n== 10. Scaling: n and edit size, m=4 ==")
    for (nn, tt) in ((4, 2), (5, 2), (6, 2), (6, 3)):
        r = census_reachability(nn, tt, 2, 4)
        row("n=%d t=%d reach/no-safe/breaks" % (nn, tt),
            [r["p_full_reachable_1"], r["p_no_safe_improve"],
             r["p_every_edit_breaks_target"]])
    for mf in (1, 2, 3):
        r = census_reachability(n, t, mf, 4)
        row("pool flip<=%d reach/no-safe/breaks" % mf,
            [r["p_full_reachable_1"], r["p_no_safe_improve"],
             r["p_every_edit_breaks_target"]])

    print("\ntotal %.1f s" % (time.time() - start))


if __name__ == "__main__":
    main()
