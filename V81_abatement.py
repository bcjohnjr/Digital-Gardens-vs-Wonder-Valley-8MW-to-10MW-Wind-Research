"""Incremental covenant funding versus household/combined expenditure, fixed V8 distance."""
from pathlib import Path
import pandas as pd,json,numpy as np
R=Path(__file__).resolve().parent
A=json.loads((R/'V81_assumptions.json').read_text());s=pd.read_csv(R/'V81_dispatch_summary.csv');e=pd.read_csv(R/'V81_economics.csv');rows=[]
def ann(r,n):return r/(1-(1+r)**-n)
for stress in ['central','combined_adverse']:
 b=s.query("stress==@stress and uptake==0").iloc[0];f=s.query("stress==@stress and uptake==1 and schedule=='managed'").iloc[0];avoided=(b.DBC_net_Mt-f.DBC_net_Mt)*1e6;v=f.incremental_EV
 for cap in [1250,3000]:
  q=e.query('stress==@stress and utilisation==0.7 and firm_capex_CAD_kW==@cap');z=q.query('uptake==0').iloc[0];t=q.query("uptake==1 and schedule=='managed'").iloc[0];delta=t.annual_funding_CAD-z.annual_funding_CAD
  # The zero-uptake covenant already funds all chargers; add their incremental resource allowance separately for stand-alone conversion screen.
  charge=v*(A['charger_cost_CAD']*ann(A['finance_rate'],10)+A['charger_OandM_CAD_y']);ice=31798;counterfactual=v*(ice*ann(A['finance_rate'],A['EV_life_y'])+A['EV_maintenance_CAD_y']);premium=v*(A['EV_cost_CAD']-ice)*ann(A['finance_rate'],A['EV_life_y']);
  for gasprice in [1.4,1.8,2.2]:
   fuel=f.gasoline_ML*1e6*gasprice;net=delta-counterfactual+charge-fuel
   rows.append(dict(stress=stress,firm_capex_CAD_kW=cap,gasoline_CAD_L=gasprice,incremental_EV=v,avoided_t_y=avoided,gross_incremental_funding_CAD_y=delta,gross_CAD_t=delta/avoided,ICE_price_CAD=ice,EV_price_CAD=A['EV_cost_CAD'],annual_EV_premium_CAD_y=premium,avoided_baseline_vehicle_and_maintenance_CAD_y=counterfactual,incremental_charger_resource_CAD_y=charge,avoided_household_fuel_spend_CAD_y=fuel,free_vehicle_transfer_capital_CAD_y=v*A['EV_cost_CAD']*ann(A['finance_rate'],A['EV_life_y']),net_combined_expenditure_CAD_y=net,net_combined_expenditure_CAD_t=net/avoided,per_vehicle_gasoline_L=f.gasoline_ML*1e6/v,per_vehicle_free_charging_fuel_saving_CAD=fuel/v,per_vehicle_paid_grid_charge_CAD=A['km_y']*A['EV_kWh_km']*.15,whole_covenant_CAD_per_household=t.annual_funding_CAD/f.household_target))
d=pd.DataFrame(rows);assert (d.avoided_t_y>0).all();assert np.allclose(d.net_combined_expenditure_CAD_y,d.gross_incremental_funding_CAD_y-d.avoided_baseline_vehicle_and_maintenance_CAD_y+d.incremental_charger_resource_CAD_y-d.avoided_household_fuel_spend_CAD_y);d.to_csv(R/'V81_abatement.csv',index=False);print(d.query('gasoline_CAD_L==1.8').to_string(index=False))
