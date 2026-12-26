import unittest
from fractions import Fraction

from patchrec.core import (
    POLICIES, bfs_distance, blind_noisy_value, census_instruction_effect,
    census_multi_round, census_noisy, census_observation,
    census_policies, census_reachability, census_state_dependence,
    census_variables, census_weights, edit_pool, full_mask,
    is_partial, libraries, noisy_outcomes, optimal_noisy_value,
    outcome_class, partial_states, policy_outcomes, popcount,
    regression_mask, target_mask, weighted_choices,
)

F = Fraction


class TestModel(unittest.TestCase):
    def test_partial_states_count(self):
        # target bits fixed pass; regression not all pass: 2^3 - 1 = 7
        self.assertEqual(len(partial_states(5, 2)), 7)
        self.assertEqual(len(partial_states(4, 2)), 3)
        for s in partial_states(5, 2):
            self.assertTrue(is_partial(s, 5, 2))

    def test_outcome_classes_partition(self):
        seen = set()
        for s in range(32):
            seen.add(outcome_class(s, 5, 2))
        self.assertEqual(seen, {"full", "keep_fix", "fix_reg_lose_fix",
                                "both_broken"})
        self.assertEqual(outcome_class(full_mask(5), 5, 2), "full")
        self.assertEqual(outcome_class(regression_mask(5, 2), 5, 2),
                         "fix_reg_lose_fix")

    def test_edit_pool_sizes(self):
        self.assertEqual(len(edit_pool(5, 1)), 5)
        self.assertEqual(len(edit_pool(5, 2)), 15)
        self.assertEqual(len(edit_pool(5, 3)), 25)
        self.assertTrue(all(1 <= popcount(e) <= 2
                            for e in edit_pool(5, 2)))

    def test_policy_outcomes_sum_to_one(self):
        for library in libraries(5, 2, 3):
            for state in partial_states(5, 2):
                for p in POLICIES:
                    o = policy_outcomes(p, state, library, 5, 2)
                    total = (o["full"] + o["keep_fix"]
                             + o["fix_reg_lose_fix"] + o["both_broken"])
                    self.assertEqual(total, 1)
            break

    def test_two_obligation_never_breaks_target(self):
        for library in libraries(5, 2, 2):
            for state in partial_states(5, 2):
                o = policy_outcomes("two_obligation", state, library,
                                    5, 2)
                self.assertEqual(o["fix_reg_lose_fix"], 0)
                self.assertEqual(o["both_broken"], 0)
                self.assertEqual(o["exp_target_pass"], 2)

    def test_conservative_never_loses_passes(self):
        for library in libraries(5, 2, 2):
            for state in partial_states(5, 2):
                o = policy_outcomes("conservative", state, library, 5, 2)
                self.assertGreaterEqual(o["exp_pass"], popcount(state))


class TestCensus(unittest.TestCase):
    def test_reachability_formula(self):
        # complement of a partial state has size = #failing regression
        # tests (1..3); in the flip<=2 pool iff <=2 (6 of 7 states), and
        # then in a size-m library with prob m/15: P = (6/7)(m/15).
        for m in range(1, 7):
            r = census_reachability(5, 2, 2, m)
            self.assertEqual(r["p_full_reachable_1"], F(2 * m, 35))

    def test_all_sensible_policies_hit_full_ceiling(self):
        c = census_policies(5, 2, 2, 3)
        ceiling = census_reachability(5, 2, 2, 3)["p_full_reachable_1"]
        for p in POLICIES:
            if p == "uniform":
                self.assertLess(c[p]["full"], ceiling)
            else:
                self.assertEqual(c[p]["full"], ceiling, p)

    def test_instruction_effect_full_always_equal(self):
        e = census_instruction_effect(5, 2, 2, 3)
        self.assertEqual(e["full_equal"], 1)
        self.assertEqual(e["keep_worse"], 0)
        self.assertEqual(e["reg_better"], 0)
        self.assertGreater(e["keep_better"], 0)
        self.assertGreater(e["reg_worse"], 0)

    def test_multi_round_oracle_is_distance_cdf(self):
        mr = census_multi_round(5, 2, 2, 3, horizon=4)
        self.assertEqual(mr["oracle"][1], F(6, 35))
        shares = mr["distance_share"]
        self.assertEqual(sum(shares.values()), 1)
        for p in ("greedy_total", "target_lex", "two_obligation",
                  "conservative"):
            for h in range(5):
                self.assertLessEqual(mr[p][h], mr["oracle"][h])
            self.assertEqual(mr[p][1], mr["oracle"][1])

    def test_bfs_distance(self):
        # edits flip bit0, bit1: from 0 reach full(0b11) in 2
        self.assertEqual(bfs_distance(0, (0b01, 0b10), 2), 2)
        self.assertIsNone(bfs_distance(0, (0b01,), 2))
        self.assertEqual(bfs_distance(0b11, (0b01,), 2), 0)

    def test_state_dependence_shares(self):
        d = census_state_dependence(5, 2, 2, 3)
        total = (d["p_library_mixed_reach"] + d["p_library_all_reach"]
                 + d["p_library_none_reach"])
        self.assertEqual(total, 1)
        # the all-regression-failing partial state can never recover in
        # one flip<=2 edit, so no library recovers from every state
        self.assertEqual(d["p_library_all_reach"], 0)
        trap = (d["trap_farther_share"] + d["trap_equal_share"]
                + d["trap_closer_share"])
        self.assertEqual(trap, 1)

    def test_weights_monotone_keep(self):
        rhos = [F(0), F(1, 4), F(1, 2), F(1), F(2), F(4)]
        w = census_weights(5, 2, 2, 3, rhos)
        keeps = [w[r]["keep"] for r in rhos]
        regs = [w[r]["reg"] for r in rhos]
        self.assertEqual(keeps, sorted(keeps))
        self.assertEqual(regs, sorted(regs, reverse=True))
        # any positive target weight already hits the full ceiling here
        ceiling = census_reachability(5, 2, 2, 3)["p_full_reachable_1"]
        for r in rhos[1:]:
            self.assertEqual(w[r]["full"], ceiling)

    def test_weighted_choices_extremes(self):
        state = target_mask(5, 2)  # both target pass, all regression fail
        library = (0b00100, 0b11000, 0b11100)
        # rho=0: maximise regression only -> flip all three regression
        self.assertEqual(weighted_choices(state, library, 5, 2, F(0)),
                         [0b11100])
        # huge rho: never break target
        choices = weighted_choices(state, library, 5, 2, F(100))
        for e in choices:
            self.assertEqual(((state ^ e) & target_mask(5, 2)),
                             target_mask(5, 2))


class TestNoisy(unittest.TestCase):
    def test_noisy_outcomes_sum(self):
        for eps in (F(0), F(1, 10), F(1, 2), F(1)):
            outs = noisy_outcomes(0b10101, 0b00011, 5, eps)
            self.assertEqual(sum(p for _, p in outs), 1)

    def test_noisy_eps0_matches_deterministic(self):
        library = (0b00100, 0b01000, 0b10000)
        state = target_mask(5, 2) | 0b00100  # one regression passing
        values = optimal_noisy_value(library, 5, 2, F(0), 3)
        # two failing regression bits, singleton edits: distance 2
        self.assertEqual(values[state], 1)
        values1 = optimal_noisy_value(library, 5, 2, F(0), 1)
        self.assertEqual(values1[state], 0)

    def test_feedback_beats_blind(self):
        c = census_noisy(5, 2, 2, 2, F(1, 4), horizon=3)
        self.assertGreaterEqual(c["optimal_feedback"], c["blind"])
        self.assertGreaterEqual(c["optimal_feedback"],
                                c["greedy_aware"])
        self.assertGreaterEqual(c["optimal_feedback"],
                                c["greedy_nominal"])

    def test_blind_eps0_equals_distance(self):
        library = (0b00100, 0b01000)
        state = target_mask(5, 2)
        # need flip bits 2,3,4; bit4 unreachable -> 0 even blind
        self.assertEqual(blind_noisy_value(state, library, 5, F(0), 3), 0)
        library2 = (0b00100, 0b11000)
        self.assertEqual(blind_noisy_value(state, library2, 5, F(0), 2), 1)


class TestVariablesAndObservation(unittest.TestCase):
    def test_variables_census_small(self):
        v = census_variables(4, 2, 2)
        self.assertEqual(v["programs"], 256)
        self.assertEqual(sum(v["distance_share"].values()), 1)
        self.assertEqual(sum(v["rank_share"].values()), 1)
        self.assertLessEqual(v["p_full_1"], v["p_reachable_ever"])

    def test_observation_information_order(self):
        o = census_observation(5, 2, 2, 3)
        # regression bits determine the partial state (target all pass)
        self.assertEqual(o["full_state"]["full"],
                         o["regression_bits"]["full"])
        self.assertGreaterEqual(o["full_state"]["full"],
                                o["fail_count"]["full"])
        self.assertGreaterEqual(o["fail_count"]["full"],
                                o["nothing"]["full"])
        ceiling = census_reachability(5, 2, 2, 3)["p_full_reachable_1"]
        self.assertEqual(o["full_state"]["full"], ceiling)


if __name__ == "__main__":
    unittest.main()
