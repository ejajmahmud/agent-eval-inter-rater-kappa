import contextlib
import io
import json
import unittest
from agent_eval_inter_rater_kappa import InterRaterAgreementAnalyzer, interpret_kappa
from agent_eval_inter_rater_kappa.cli import main


class TestAgentEvalInterRaterKappa(unittest.TestCase):
    def test_cohens_kappa_known_value_and_confusion_matrix(self):
        an = InterRaterAgreementAnalyzer()
        # 8 items: 6 agree (4 yes, 2 no), 2 disagree -> po=0.75, p_yes=(5/8)*(5/8), p_no=(3/8)*(3/8) -> pe=34/64=0.53125
        # kappa = (0.75 - 0.53125) / (1 - 0.53125) = 0.21875 / 0.46875 = 7/15 ~= 0.466667
        a = ["yes", "yes", "yes", "yes", "no", "no", "yes", "no"]
        b = ["yes", "yes", "yes", "yes", "no", "no", "no", "yes"]
        res = an.cohens_kappa(a, b, "j1", "j2")
        self.assertAlmostEqual(res.percent_agreement, 0.75, places=5)
        self.assertAlmostEqual(res.cohens_kappa, 7.0 / 15.0, places=5)
        self.assertEqual(res.interpretation, "Moderate")
        self.assertEqual(res.confusion_matrix["yes"]["no"], 1)

    def test_weighted_kappa_ordinal_penalizes_distant_disagreements(self):
        an = InterRaterAgreementAnalyzer()
        a = [1, 2, 3, 4, 5, 1, 2, 5]
        b = [1, 2, 3, 4, 4, 2, 2, 5]  # small 1-step disagreements only
        res = an.cohens_kappa(a, b, weights="quadratic")
        self.assertGreater(res.weighted_kappa, res.cohens_kappa)
        self.assertGreater(res.weighted_kappa, 0.85)

    def test_fleiss_kappa_multi_judge_and_disputed_items(self):
        an = InterRaterAgreementAnalyzer()
        rep = an.analyze_judges(
            {
                "j1": ["pass", "pass", "fail", "pass", "fail"],
                "j2": ["pass", "pass", "fail", "fail", "fail"],
                "j3": ["pass", "pass", "fail", "pass", "fail"],
            },
            item_ids=["eval-1", "eval-2", "eval-3", "eval-4", "eval-5"],
        )
        self.assertEqual(rep.disputed_item_ids, ["eval-4"])
        self.assertEqual(rep.n_raters, 3)
        self.assertGreater(rep.fleiss_kappa, 0.6)

    def test_perfect_single_class_agreement_edge_case(self):
        an = InterRaterAgreementAnalyzer()
        res = an.cohens_kappa(["ok", "ok", "ok"], ["ok", "ok", "ok"])
        self.assertEqual(res.cohens_kappa, 1.0)
        self.assertEqual(interpret_kappa(-0.1), "Poor")

    def test_cli_runs_default_report(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main([])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["n_raters"], 3)
        self.assertEqual(out["disputed_item_ids"], ["item-3"])
