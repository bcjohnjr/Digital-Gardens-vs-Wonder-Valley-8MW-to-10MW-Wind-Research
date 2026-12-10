"""Independent, deliberately uncredited screens; do not aggregate without evidence."""
from pathlib import Path
import itertools,csv
R=Path(__file__).resolve().parent
# V5 subtracts these quantities from the annual 1,000 ML HVO ceiling.
reserve_L=49159*400+38848*100
rows=[]
for fraction,ci in itertools.product([0,.5,1],[25,50,75]):
 energy_MJ=reserve_L*fraction*36.51
 rows.append(dict(module='reserved HVO road use',activity=reserve_L*fraction,activity_unit='L/year',parameter_1=ci,parameter_1_label='HVO pathway gCO2e/MJ',parameter_2=93,parameter_2_label='fossil diesel reference gCO2e/MJ',conditional_result_tCO2e=energy_MJ*(93-ci)/1e6,result_boundary='annual avoided lifecycle; disjoint from EV gasoline; equal energy, equal efficiency; reserve delivery unverified'))
# Example per 1,000 tonnes of wet waste. No energy or fertilizer credit. Baseline CH4 and gross digester CH4 are independent scenario inputs, not assumed equal.
for baseline,leak in itertools.product([0,5,20],[.01,.03,.10]):
 wet=1000;generated=50;destruction=.98
 baseline_ch4=wet*baseline;project_ch4=wet*generated*(leak+(1-leak)*(1-destruction));
 rows.append(dict(module='digester methane screen',activity=wet,activity_unit='wet tonnes/year',parameter_1=baseline,parameter_1_label='baseline emitted kg CH4/t wet waste',parameter_2=leak,parameter_2_label='fraction generated CH4 leaks',conditional_result_tCO2e=(baseline_ch4-project_ch4)*27/1000,result_boundary='annual avoided methane only; assumed 50 kg CH4 generated/t, 98% destruction; excludes energy, digestate, N2O, transport'))
# Carbon stock, not an annual credit. Counterfactual net retention, not gross storage. Identical equation for both projects.
for retention,burden in itertools.product([0,.5,1],[.1,.3]):
 dry=1000;stored=dry*.5*44/12*retention
 rows.append(dict(module='timber net stock screen',activity=dry,activity_unit='dry tonnes installed',parameter_1=retention,parameter_1_label='fraction of stock additional and retained at specified horizon',parameter_2=burden,parameter_2_label='incremental treatment/construction tCO2e per dry t',conditional_result_tCO2e=stored-dry*burden,result_boundary='one-time conditional stock minus burden; NOT annual emissions credit; net retention must include forest counterfactual, end-of-life and permanence; use for both DBC/WV'))
with (R/'V6_optional_credits.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
