import unittest

from experiments.m3_tables import group_summary, measures, paired_differences


class StudyAnalysis(unittest.TestCase):
    def test_gated_and_unconditional_denominators(self):
        def sample(counts, accepted):
            return dict(counts=counts, gated_counts=accepted, n=sum(counts), accepted=sum(accepted),
                        rejected=1-sum(accepted)/sum(counts), tv=.1, sliced_w1=.2,
                        observed=3, half_target=2, gated_tv_vs_reference=.3)
        g = sample([80,0,0,0,0,0,12,8],[68,0,0,0,0,0,2,0])
        r = sample([80,0,0,0,0,0,10,10],[76,0,0,0,0,0,10,9])
        m = measures(dict(generated=g,reference=r,control=r),.2)
        self.assertEqual(m["recovery"],1)
        self.assertEqual(m["accepted_per_all"],.02)
        self.assertAlmostEqual(m["gate_recovery"],2/19)
        self.assertAlmostEqual(m["conditional_recovery"],(2/70)/(19/95))
        g = sample([80,0,0,0,0,0,12,8],[0]*8)
        m = measures(dict(generated=g,reference=r,control=r),.2)
        self.assertEqual(m["gate_recovery"],0)
        self.assertIsNone(m["conditional_recovery"])

    def test_seed_and_pair_units(self):
        summaries = group_summary([dict(m="a",x=i) for i in (1.,2.,3.)],["m"],["x"])
        self.assertEqual((summaries[0]["mean"],summaries[0]["sample_sd"]),(2.,1.))
        one = group_summary([dict(m="a",x=3)],["m"],["x"])[0]
        self.assertIsNone(one["sample_sd"])
        common = dict(dimension=2,batch=64,target=.01,seed=11,data_digest="a",reference_digest="b")
        rows = [common | dict(method=k,id=k,tv=v) for k,v in (("wflow",.3),("drifting",.1))]
        self.assertAlmostEqual(paired_differences(rows)[0]["tv"],.2)
        rows[1]["data_digest"]="different"
        with self.assertRaises(ValueError):
            paired_differences(rows)
