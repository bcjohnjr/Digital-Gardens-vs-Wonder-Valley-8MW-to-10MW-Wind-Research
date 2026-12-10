"""Reconstruction of archived NOV8_13/NOV8_14 scenario logic from the recovered engine,
plus explicit 4.6 kW/resident sizing sensitivity. Original archive remains unchanged.
"""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent;SRC=R
from V5_evidence_model import load_inputs,run_case,ANNUAL,COL,HVO_CAP
inp,years,_,_=load_inputs();z=np.load(SRC/'V5_model_inputs.npz');b=json.loads((SRC/'V5_reoptimized_grid_case.json').read_text());ref=np.asarray(list(b['wind_capacity_GW_by_site'].values())+[b['solar_GW'],b['battery_GWh']]);rob=np.array([1.92,1.944,.144,1.944,1.664,17.311875961238112,25.000727923953733]);Q=9.994991591724158;RAS=.34758920476
raw=pd.read_csv(SRC/'V5_weather_qc_hourly.csv.gz',usecols=['time_utc','temperature_C']);raw.time_utc=pd.to_datetime(raw.time_utc,utc=True,errors='coerce');raw=raw[raw.temperature_C.between(-60,50)];monthly=raw.groupby([raw.time_utc.dt.year,raw.time_utc.dt.month]).temperature_C.mean().unstack().reindex(range(2010,2026));monthly=monthly.fillna(monthly.mean()).fillna(monthly.stack().mean())
w=[]
for y in years:
 t=pd.date_range(f'{y}-01-01',f'{y+1}-01-01',freq='h',inclusive='left',tz='UTC');t=t[~((t.month==2)&(t.day==29))];f=np.maximum(18-monthly.loc[y].loc[t.month].to_numpy(),1);w.append(f/f.sum())
w=np.stack(w);flat=np.ones_like(w)/8760
comp={'residential':2.459735*(.25*flat+.75*w)*1e6,'aquaculture':4.770790*(.7*flat+.3*w)*1e6,'digester':.056215*flat*1e6,'drying':(Q-2.459735-4.770790-.056215)*flat*1e6};thermal=sum(comp.values());ras=RAS*1e6*flat
summary=[];annual=[]
def run(group,portfolio,case,c,L,wind,access,engine,extra={}):
 a,h=run_case(c,dict(inp,L=L,IC=inp['IC']*access,EC=inp['EC']*access),engine=engine,wind=wind,record=True)
 assert a[:,10].max()<1e-5 and a[:,11].max()<1e-6 and a[:,0].max()<=HVO_CAP+1e-6
 d=pd.DataFrame(a,columns=ANNUAL);d.insert(0,'year',years);d.insert(0,'case',case);d.insert(0,'portfolio',portfolio);d.insert(0,'group',group);annual.append(d)
 row=dict(group=group,portfolio=portfolio,case=case,load_TWh_y=a[:,13].mean(),unserved_GWh_16yr=a[:,1].sum(),unserved_hours=int((h[:,9]>1e-7).sum()),peak_shortfall_MW=a[:,9].max(),HVO_ML_y=a[:,0].mean(),import_TWh_y=a[:,2].mean(),export_TWh_y=a[:,3].mean(),B100_GWh_y=a[:,8].mean(),fuel_trade_CAD_m_y=a[:,0].mean()*1.8+(a[:,5]-a[:,6]).mean()*1000,**extra)
 summary.append(row);return row
for portfolio,c in [('reference',ref),('enlarged',rob)]:
 for name,wind,access,engine,season in [('central',1,1,5100,True),('wind_minus10',.9,1,5100,True),('half_access',1,.5,5100,True),('firm_160MW_site',1,1,2720,True),('combined_adverse',.9,.5,2720,True),('central_flat_load',1,1,5100,False)]:
  heat=thermal if season else Q*1e6*flat
  run('historical full service',portfolio,name,c,inp['L']+heat/(.9*3.5)+ras,wind,access,engine)
for name,conn,mult in [('full_service',1,3),('limited_plant',1,1),('half_connected',.5,2),('no_network',0,2)]:
 delivered=np.minimum(thermal*conn,Q*1e6/8760*mult);scale=delivered/thermal;credit=.310656757740502*(comp['residential']*scale).sum()/comp['residential'].sum()+.18603057039670576*(comp['drying']*scale).sum()/comp['drying'].sum()
 for stress,wind,access,engine in [('central',1,1,5100),('combined_adverse',.9,.5,2720)]:
  run('historical heat service',name,stress,rob,inp['L']+delivered/(.9*3.5)+ras,wind,access,engine,dict(delivered_heat_TWh_y=delivered.sum()/16/1e6,conditional_heat_credit_Mt_y=credit))
# Sensitivity: resize facility component of hourly load to the population-sized map, keeping dryer and all community demand unchanged.
node=pd.read_csv(R/'V5_node_capacity.csv');mapped_IT=node.IT_MW.sum()*8760/1e6;ratio=mapped_IT/32.861982366;resized=z['L']*ratio+z['boost'];port=pd.read_csv(R/'V5_commercial_portfolio_results.csv');port=port[port.scenario.eq('Central')]
for stress,wind,access,engine in [('central',1,1,5100),('combined_adverse',.9,.5,2720)]:
 run('map-size sensitivity','facility plus dryer only',stress,rob,resized,wind,access,engine)
 base=resized+thermal/(.9*3.5)+ras
 run('map-size sensitivity','community full service',stress,rob,base,wind,access,engine)
 for r in port.itertuples():
  add=r.direct_electric_kWh/1000*flat+r.heat_pump_electric_kWh/1000*(.5*flat+.5*w)
  run('map-size sensitivity',r.portfolio,stress,rob,base+add,wind,access,engine,dict(mapped_IT_TWh_y=mapped_IT))
s=pd.DataFrame(summary);s.to_csv(R/'V5_historical_and_map_summary.csv',index=False);pd.concat(annual).to_csv(R/'V5_historical_and_map_annual.csv',index=False)
# reference values from pinned later ledgers CSV093, CSV098 (GWh over 16 years).
expected={('reference','central'):15727.52138108714,('reference','combined_adverse'):109948.78537390954,('enlarged','central'):0,('enlarged','combined_adverse'):12291.118765676547}
for (p,c),v in expected.items():
 r=s[(s.group=='historical full service')&(s.portfolio==p)&(s.case==c)].iloc[0];assert abs(r.unserved_GWh_16yr-v)<1e-5,(p,c,r.unserved_GWh_16yr,v)
for p,v in [('full_service',12291.118765676561),('limited_plant',10147.067991901036),('half_connected',6508.139486277729),('no_network',3360.204239548411)]:
 r=s[(s.group=='historical heat service')&(s.portfolio==p)&(s.case=='combined_adverse')].iloc[0];assert abs(r.unserved_GWh_16yr-v)<1e-5,(p,r.unserved_GWh_16yr,v)
print(s.to_string(index=False),flush=True)
