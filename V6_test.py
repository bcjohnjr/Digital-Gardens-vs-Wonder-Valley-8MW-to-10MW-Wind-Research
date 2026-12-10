from pathlib import Path
import unittest,json
import pandas as pd,numpy as np
from V6_community_model import verify_base,HEAT
R=Path(__file__).resolve().parent
class TestV6(unittest.TestCase):
 def test_base(self):verify_base()
 def test_population_food(self):
  d=pd.read_csv(R/'V6_node_community_ledger.csv');self.assertEqual(len(d),51)
  for _,g in d.groupby('scenario'):
   self.assertEqual(g.population_2021_archived.sum(),787934);self.assertAlmostEqual(g.annual_free_produce_t.sum(),115038.364,5);self.assertAlmostEqual(g.annual_free_seafood_t.sum(),36244.964,5);self.assertAlmostEqual(g.heat_credit_allocated_t_y.sum(),HEAT*1e6,5)
 def test_credit_balance(self):
  d=pd.read_csv(R/'V6_dispatch_summary.csv');self.assertTrue(np.allclose(d.DBC_firmed_programme_net_Mt_y,d.DBC_partial_net_before_new_credit_Mt_y+d.gas_firming_Mt_y-d.additional_nonpower_credit_Mt_y));self.assertTrue(np.allclose(d.additional_nonpower_credit_Mt_y,d.avoided_gasoline_Mt_y-d.EV_embodied_Mt_y+d.produce_net_Mt_y+d.seafood_net_Mt_y))
 def test_equal_service(self):
  c=pd.read_csv(R/'V6_carbon_comparison.csv');self.assertEqual(len(c),256);self.assertTrue(np.allclose(c.DBC_advantage_Mt_y,c.WV_Mt_y-c.DBC_Mt_y));self.assertTrue((c.DBC_wins==(c.DBC_advantage_Mt_y>0)).all())
 def test_dispatch(self):
  d=pd.read_csv(R/'V6_dispatch_summary.csv');self.assertEqual(len(d),16);self.assertLess(d.balance_error_MW.max(),1e-6);self.assertEqual(d[d.stress=='central'].unserved_GWh_16yr.max(),0);self.assertTrue((d[d.stress=='combined_adverse'].gas_firming_Mt_y>0).all())
 def test_optional_not_in_totals(self):
  d=pd.read_csv(R/'V6_optional_credits.csv');self.assertEqual(len(d),24);self.assertTrue((d[d.module=='digester methane screen'].conditional_result_tCO2e<0).any());self.assertTrue((d[d.module=='timber net stock screen'].conditional_result_tCO2e<0).any())
if __name__=='__main__':unittest.main(verbosity=2)
