"""Capacity audit and integrated operating-cost sensitivity; no additional heat-delivery credit."""
from pathlib import Path
import ast,re
import pandas as pd
R=Path(__file__).resolve().parent
s=pd.read_csv(R/'V5_hourly_summary.csv');p=pd.read_csv(R/'V5_commercial_portfolio_results.csv');a=pd.read_csv(R/'V5_commercial_activity_results.csv')
rows=[]
for _,r in s[(s.stress=='central') & (s.portfolio!='Historical full service')].iterrows():
 q=p[(p.scenario=='Central')&(p.portfolio==r.portfolio)].iloc[0];u=a[(a.scenario=='Central')&(a.portfolio==r.portfolio)].utility_CAD.sum()
 d=r.incremental_fuel_trade_CAD_m_y*1e6;net=q.net_CAD+u-d;cash=q.community_selected_cash_CAD
 # same avoided-heat credit as baseline (no commercial heat-displacement credit); WV gross scales to same electricity request.
 b=39.77182082663497;e=r.annual_electricity_TWh
 dg=1.519853205+r.incremental_partial_CO2e_Mt_y
 row=dict(portfolio=r.portfolio,annual_commercial_net_tariff_CAD=q.net_CAD,commercial_utility_allowance_CAD=u,incremental_fuel_trade_CAD=d,net_if_utility_charges_replaced_CAD=net,community_cash_CAD=cash,conditional_remaining_CAD=cash-net,annual_electricity_TWh=e,DBC_partial_net_Mt_y=dg,WV_no_CCS_partial_net_Mt_y=14.109167851*e/b-.496687328,WV_90_CCS_partial_net_Mt_y=3.187699048*e/b-.496687328,WV_95_CCS_partial_net_Mt_y=2.463374383*e/b-.496687328)
 for x in [.55,.7,.8,.9]:row[f'surcharge_CAD_per_GPUh_u{int(x*100)}']=(cash-net)/(32.861982e9/1.5*x)
 rows.append(row)
pd.DataFrame(rows).to_csv(R/'V5_integrated_cost_carbon_sensitivity.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
# Mapped capacity alternative; community heat/RAS and entitlements unchanged. Fixed capacities, changed facility denominator.
f=pd.read_csv(R/'V5_historical_and_map_summary.csv');f=f[(f.group=='map-size sensitivity')&(f.case=='central')]
b=f[f.portfolio=='facility plus dryer only'].iloc[0];c=f[f.portfolio=='community full service'].iloc[0];base=661262123.0442867-502550025.68914983+(c.fuel_trade_CAD_m_y-b.fuel_trade_CAD_m_y)*1e6
rows=[]
for _,r in f[~f.portfolio.isin(['facility plus dryer only','community full service'])].iterrows():
 q=p[(p.scenario=='Central')&(p.portfolio==r.portfolio)].iloc[0];u=a[(a.scenario=='Central')&(a.portfolio==r.portfolio)].utility_CAD.sum();delta=(r.fuel_trade_CAD_m_y-c.fuel_trade_CAD_m_y)*1e6;net=q.net_CAD+u-delta
 # same wind/PV/battery assets, unchanged heat credits; delta in modeled fuel/import inventories vs historical baseline.
 h=s[(s.stress=='central')&(s.portfolio=='Historical full service')].iloc[0];dg=1.519853205+(r.HVO_ML_y-h.HVO_ML_y)*.00091275+(r.import_TWh_y-h.import_TWh_y)*.1+(r.B100_GWh_y-h.B100_GWh_y)*.0002
 row=dict(portfolio=r.portfolio,IT_TWh_y=r.mapped_IT_TWh_y,electricity_TWh_y=r.load_TWh_y,community_incremental_fuel_trade_CAD=(c.fuel_trade_CAD_m_y-b.fuel_trade_CAD_m_y)*1e6,selected_cash_before_CAD=base,net_commercial_reconciled_CAD=net,remaining_CAD=base-net,DBC_partial_net_Mt_y=dg,WV_no_CCS_partial_net_Mt_y=14.109167851*r.load_TWh_y/h.annual_electricity_TWh-.496687328,WV_95_CCS_partial_net_Mt_y=2.463374383*r.load_TWh_y/h.annual_electricity_TWh-.496687328)
 for x in [.55,.7,.8,.9]:row[f'surcharge_CAD_per_GPUh_u{int(x*100)}']=(base-net)/(r.mapped_IT_TWh_y*1e9/1.5*x)
 rows.append(row)
pd.DataFrame(rows).to_csv(R/'V5_map_sizing_economic_sensitivity.csv',index=False)
