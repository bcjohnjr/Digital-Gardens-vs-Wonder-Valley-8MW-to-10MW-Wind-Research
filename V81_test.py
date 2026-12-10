from pathlib import Path
import pandas as pd,numpy as np,json
R=Path(__file__).resolve().parent
s=pd.read_csv(R/'V81_dispatch_summary.csv');c=pd.read_csv(R/'V81_comparisons.csv');e=pd.read_csv(R/'V81_economics.csv');n=pd.read_csv(R/'V81_node_community_ledger.csv');a=json.loads((R/'V81_assumptions.json').read_text());v=json.loads((R/'V81_validation.json').read_text());x=pd.read_csv(R/'V81_extra_heat_dispatch.csv');z=pd.read_csv(R/'V81_expanded_conditional.csv')
assert len(n)==85 and n.query('uptake_of_eligible_ICE==1').household_low_carbon_vehicles.sum()==310539
assert len(s)==18 and len(c)==288 and len(x)==4 and len(z)==288
assert np.isclose(s.dryer_heat_Mt.iloc[0],.18603057039670576) and np.allclose(s.heat_total_Mt,s.dryer_heat_Mt+s.residential_heat_Mt)
assert np.allclose(s.farm_Mt,23.5484*36.51*68/1e6) and s.HVO_ML.max()<976.4516+1e-6
assert np.allclose(s.EV_GWh,s.incremental_EV*a['km_y']*a['EV_kWh_km']/1e6) and v['baseline_regressions']==2 and v['max_balance_error_MW']<1e-6
assert np.allclose(c.DBC_advantage_Mt,c.WV_Mt-c.DBC_Mt)
q=s.query("uptake==1 and schedule=='managed'");assert q.query("stress=='central'").unserved_GWh_16yr.iloc[0]==0
assert (c.query("uptake==1 and schedule=='managed' and CCS==100 and comparison=='matched'").DBC_advantage_Mt<0).all()
assert (c.query("uptake==1 and schedule=='managed' and CCS==100 and comparison=='programme-specific'").DBC_advantage_Mt>0).all()
assert np.allclose(e.surcharge_CAD_GPUh,e.annual_funding_CAD/(31.750588464e9/1.5*e.utilisation))
assert np.allclose(e.annual_funding_CAD,e.no_firming_CAD+e.firm_capital_CAD+e.firm_OM_CAD+e.firm_gas_CAD)
print('PASS: household ledger, case counts, heat and farm no-double-count, charge conservation, V5 regression, balances, comparison arithmetic, matched/programme separation, funding reconciliation.')

a2=pd.read_csv(R/"V81_abatement.csv");assert len(a2)==12 and (a2.avoided_t_y>0).all()
