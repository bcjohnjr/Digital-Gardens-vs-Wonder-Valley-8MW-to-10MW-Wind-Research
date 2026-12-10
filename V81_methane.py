"""Conditional enteric methane mitigation; purchased dry feed additive at delivered lifecycle intensity.
Not a feed formulation recommendation. No credit in regulatory/unverified baseline.
"""
from pathlib import Path
import itertools, json
import pandas as pd
R=Path(__file__).resolve().parent
A=json.loads((R/'V81_methane_assumptions.json').read_text())
rows=[]
for n,coverage,eff,ci,price,penalty in itertools.product(A['eligible_heads'],A['coverage'],A['efficacy'],A['delivered_kgCO2e_kg'],A['CAD_kg'],A['output_penalty_t_per_treated_headyear']):
    treated=n*coverage
    ch4=treated*A['baseline_kg_CH4_headyear']*eff/1000
    dry=treated*A['dry_matter_intake_kg_day']*A['inclusion_fraction']*365/1000
    gross=ch4*A['GWP100'];burden=dry*ci;output=treated*penalty;net=gross-burden-output;cost=dry*1000*price
    rows.append(dict(eligible_heads=n,annual_treatment_fraction=coverage,treated_headyears=treated,methane_reduction_fraction=eff,delivered_intensity_kgCO2e_kg=ci,delivered_price_CAD_kg=price,output_penalty_t_per_headyear=penalty,avoided_CH4_t=ch4,dry_additive_t=dry,gross_CO2e_t=gross,additive_CO2e_t=burden,output_replacement_CO2e_t=output,net_CO2e_t=net,annual_cost_CAD=cost,CAD_per_net_t=cost/net if net>0 else None))
d=pd.DataFrame(rows);d.to_csv(R/'V81_methane_sensitivity.csv',index=False)
central=d.query('eligible_heads==25000 and annual_treatment_fraction==0.8 and methane_reduction_fraction==0.4 and delivered_intensity_kgCO2e_kg==10 and delivered_price_CAD_kg==20 and output_penalty_t_per_headyear==0.1').iloc[0]
assert abs(central.net_CO2e_t-23860)<1e-8
assert abs(central.dry_additive_t-438)<1e-8
assert abs(central.avoided_CH4_t-1120)<1e-8
c=pd.read_csv(R/'V81_comparisons.csv'); c=c.query("uptake==1 and schedule=='managed'")
e=pd.read_csv(R/'V81_economics.csv'); e=e.query("uptake==1 and schedule=='managed' and utilisation==0.7")
comp=[]
for row in c.itertuples():
 for status,credit,cost in [('approval/participation unverified',0,0),('conditional funded feed programme',central.net_CO2e_t,central.annual_cost_CAD)]:
  # comparator receives equal intervention in matched case, proportional in independent transition case
  share=row.background_share
  for econ in e[e.stress==row.stress].itertuples():
   dbc=row.DBC_Mt-credit/1e6;wv=row.WV_Mt-share*credit/1e6
   denom=econ.annual_funding_CAD/econ.surcharge_CAD_GPUh
   comp.append(dict(stress=row.stress,CCS=row.CCS,comparison=row.comparison,background_share=share,case=status,DBC_feed_credit_t=credit,WV_feed_credit_t=share*credit,DBC_Mt=dbc,WV_Mt=wv,DBC_advantage_Mt=wv-dbc,annual_feed_cost_CAD=cost,firm_capex_CAD_kW=econ.firm_capex_CAD_kW,DBC_annual_funding_CAD=econ.annual_funding_CAD+cost,DBC_surcharge_CAD_GPUh=(econ.annual_funding_CAD+cost)/denom))
pd.DataFrame(comp).to_csv(R/'V81_methane_comparisons.csv',index=False)
assert (d.eligible_heads<=A['regional_all_cattle_context']).all()
assert (d.loc[d.annual_treatment_fraction==0,'net_CO2e_t']==0).all()
assert (d.loc[d.annual_treatment_fraction==0,'annual_cost_CAD']==0).all()
print(f'PASS: {len(d)} methane sensitivity rows; central conditional net {central.net_CO2e_t:,.0f} t/y; {central.dry_additive_t:,.0f} t dry feed/y; C${central.annual_cost_CAD:,.0f}/y.')
