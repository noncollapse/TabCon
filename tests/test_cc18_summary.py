import unittest

from tabcon.evaluation import cc18, wald_cc18


class CC18SummaryTest(unittest.TestCase):
    def test_each_fold_and_oracle_repeat_has_equal_weight(self):
        common = dict(system="test", noise_regime="a", target_regime="b", fold=0)
        small = dict(common, task_id=1, dataset="small", n_query=2)
        large = dict(common, task_id=2, dataset="large", n_query=8)
        rows = [
            dict(small, oracle_repeat=0, coverage_95=0.5, length_95=1.0),
            dict(large, oracle_repeat=0, coverage_95=1.0, length_95=3.0),
            dict(large, oracle_repeat=1, coverage_95=0.25, length_95=5.0),
        ]
        for module in (cc18, wald_cc18):
            with self.subTest(evaluator=module.__name__):
                summary = module.summarize_cc18(rows)
                overall = summary["overall"]["test"]
                self.assertEqual(overall["n_groups"], 3)
                self.assertEqual(overall["n_query_total"], 18)
                self.assertAlmostEqual(overall["coverage_95"], 1.75 / 3)
                self.assertAlmostEqual(overall["length_95"], 3.0)
                pooled = summary["overall_query_weighted"]["test"]
                self.assertAlmostEqual(pooled["coverage_95"], 11 / 18)
                self.assertAlmostEqual(pooled["length_95"], 66 / 18)
                with self.assertRaisesRegex(ValueError, "Duplicate CC18"):
                    module.summarize_cc18([*rows, rows[0]])
