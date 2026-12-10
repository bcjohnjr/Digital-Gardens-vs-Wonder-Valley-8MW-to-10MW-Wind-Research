"""Additional conditional screens; not measured CCS/water performance or firming design."""
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parent
base=39.77182082663497; credit=.496687328; g90=3.187699048;g95=2.463374383;g100=2*g95-g90
rows=[dict(scope='historical full service',portfolio='Historical full service',electricity_TWh_y=base,DBC_net_Mt_y=1.519853205,WV_0_net_Mt_y=14.109167851-credit,WV_90_net_Mt_y=g90-credit,WV_95_net_Mt_y=g95-credit)]
for filename,scope,col in [('V5_integrated_cost_carbon_sensitivity.csv','historical IT commercial','annual_electricity_TWh'),('V5_map_sizing_economic_sensitivity.csv','map-sized IT commercial','electricity_TWh_y')]:
 for r in pd.read_csv(R/filename).to_dict('records'):
  e=r[col];rows.append(dict(scope=scope,portfolio=r['portfolio'],electricity_TWh_y=e,DBC_net_Mt_y=r['DBC_partial_net_Mt_y'],WV_0_net_Mt_y=r['WV_no_CCS_partial_net_Mt_y'],WV_90_net_Mt_y=g90*e/base-credit,WV_95_net_Mt_y=r['WV_95_CCS_partial_net_Mt_y']))
for r in rows:
 r['WV_100_gross_Mt_y']=g100*r['electricity_TWh_y']/base;r['WV_100_net_Mt_y']=r['WV_100_gross_Mt_y']-credit;r['DBC_minus_WV_100_net_Mt_y']=r['DBC_net_Mt_y']-r['WV_100_net_Mt_y']
pd.DataFrame(rows).to_csv(R/'V5_capture_sensitivity.csv',index=False)
h=pd.read_csv(R/'V5_hourly_summary.csv');m=pd.read_csv(R/'V5_historical_and_map_summary.csv');out=[]
for fn,scope,it,rem in [('V5_integrated_cost_carbon_sensitivity.csv','historical IT commercial',32.861982,'conditional_remaining_CAD'),('V5_map_sizing_economic_sensitivity.csv','map-sized IT commercial',31.750588464,'remaining_CAD')]:
 for r in pd.read_csv(R/fn).to_dict('records'):
  name=r['portfolio'];peak=float(h.loc[(h.portfolio==name)&(h.stress=='combined_adverse'),'peak_shortfall_MW'].iloc[0]) if scope.startswith('historical') else float(m.loc[(m.group=='map-size sensitivity')&(m.portfolio==name)&(m.case=='combined_adverse'),'peak_shortfall_MW'].iloc[0])
  for basis,pk in [('historical baseline peak',float(h.loc[(h.portfolio=='Historical full service')&(h.stress=='combined_adverse'),'peak_shortfall_MW'].iloc[0])),('portfolio-specific peak',peak)]:
   for u in [.55,.7,.8,.9]:
    hours=it*1e9/1.5*u
    for cost in [0,1250,3000]:
     cap=pk*1000*cost;annual=cap*.08;out.append(dict(scope=scope,portfolio=name,peak_basis=basis,peak_MW=pk,utilisation=u,capex_CAD_per_kW=cost,capex_CAD=cap,annual_capital_charge_CAD=annual,paid_GPU_equivalent_hours=hours,remaining_selected_cost_CAD=r[rem],surcharge_CAD_per_paid_GPUh=(r[rem]+annual)/hours))
pd.DataFrame(out).to_csv(R/'V5_firming_cost_sensitivity.csv',index=False)
water=[('dry CCGT',2),('wet CCGT',198),('wet CCS CCGT',378)]
pd.DataFrame([dict(scenario=n,US_gal_per_MWh=f,annual_electricity_TWh=base,consumption_million_m3=base*f*3.78541/1000,developer_stated_allocation_million_m3=6,scope='Generation cooling only; excludes IT and other uses') for n,f in water]).to_csv(R/'V5_water_sensitivity.csv',index=False)
