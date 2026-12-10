"""Reconstruct NOV8_13 full-service profiles using recovered NOV8_06 input arrays
and pinned later portfolio; replay central/adverse, adding commercial energy loads.
No physical heat-network/temperature validation. Run from any directory.
"""
from pathlib import Path
import sys, json, ast
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent
SRC=ROOT
from V5_evidence_model import load_inputs,run_case,ANNUAL,COL,HVO_CAP
C=np.array([1.92,1.944,.144,1.944,1.664,17.311875961238112,25.000727923953733])
Q=9.994991591724158; RAS=.34758920476
inp,years,_,_=load_inputs()
raw=pd.read_csv(SRC/'V5_weather_qc_hourly.csv.gz',usecols=['time_utc','temperature_C'])
raw.time_utc=pd.to_datetime(raw.time_utc,utc=True,errors='coerce');raw=raw[raw.temperature_C.between(-60,50)]
monthly=raw.groupby([raw.time_utc.dt.year,raw.time_utc.dt.month]).temperature_C.mean().unstack().reindex(range(2010,2026));monthly=monthly.fillna(monthly.mean()).fillna(monthly.stack().mean())
weights=[]; times=[]
for y in years:
 t=pd.date_range(f'{y}-01-01',f'{y+1}-01-01',freq='h',inclusive='left',tz='UTC'); t=t[~((t.month==2)&(t.day==29))]; times.extend(t)
 f=np.maximum(18-monthly.loc[y].loc[t.month].to_numpy(),1);weights.append(f/f.sum())
w=np.stack(weights);flat=np.ones_like(w)/8760
thermal=(2.459735*(.25*flat+.75*w)+4.770790*(.70*flat+.30*w)+(Q-2.459735-4.770790)*flat)*1e6
hp=thermal/(.9*3.5);ras=RAS*1e6*flat
base=inp['L']+hp+ras
assert abs(base.mean()*8760/1e6-39.77182082663504)<1e-8
port=pd.read_csv(ROOT/'V5_commercial_portfolio_results.csv');port=port[port.scenario.eq('Central')]
variants=[('Historical full service',0.,0.,0.)]+[(r.portfolio,r.direct_electric_kWh/1000,r.delivered_heat_kWh/1000,r.heat_pump_electric_kWh/1000) for r in port.itertuples()]
annual=[];summary=[];checks=[]
for stress,wind,access,engine in [('central',1,1,5100),('combined_adverse',.9,.5,2720)]:
 for name,direct,heat,elec in variants:
  # New direct electricity uniformly spread; new useful heat half flat, half degree-day weighted.
  newheat=heat*(.5*flat+.5*w); newhp=elec*(.5*flat+.5*w); newdirect=direct*flat
  demand=base+newdirect+newhp
  a,h=run_case(C,dict(inp,L=demand,IC=inp['IC']*access,EC=inp['EC']*access),engine=engine,wind=wind,record=True)
  df=pd.DataFrame(a,columns=ANNUAL);df.insert(0,'year',years);df.insert(0,'stress',stress);df.insert(0,'portfolio',name);annual.append(df)
  b=pd.DataFrame(h,columns=COL);prev=np.r_[0,b.soc_MWh.to_numpy()[:-1]]
  balance=b.wind_MW+b.solar_MW+b.hydro_MW-b.curtail_MW+b.import_MW+b.B100_MW+b.HVO_MW+b.discharge_MW+b.unserved_MW-b.load_MW-b.charge_MW-b.export_MW-b.network_loss_MW
  err=float(abs(balance).max());socerr=float(abs(b.soc_MWh-prev-.94*b.charge_MW+b.discharge_MW/.94).max());assert err<1e-6 and socerr<1e-6 and a[:,0].max()<=HVO_CAP+1e-6
  summary.append(dict(portfolio=name,stress=stress,annual_electricity_TWh=a[:,13].mean(),new_electricity_GWh=(direct+elec)/1000,new_useful_heat_GWh=heat/1000,unserved_GWh_16yr=a[:,1].sum(),unserved_hours=int((h[:,9]>1e-7).sum()),peak_shortfall_MW=a[:,9].max(),HVO_ML_y=a[:,0].mean(),import_TWh_y=a[:,2].mean(),export_TWh_y=a[:,3].mean(),B100_GWh_y=a[:,8].mean(),fuel_trade_CAD_m_y=a[:,0].mean()*1.8+(a[:,5]-a[:,6]).mean()*1000,max_balance_error_MW=err,max_SOC_error_MWh=socerr))
  # retain every simulated hour for all cases, with load components and no claim of delivered thermal service
  b.insert(0,'time_utc',times);b['new_direct_MW']=newdirect.ravel();b['new_HP_MW']=newhp.ravel();b['new_useful_heat_requested_MWh']=newheat.ravel();b.to_csv(ROOT/('V5_hourly_'+stress+'_'+str(variants.index((name,direct,heat,elec)))+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0,'compresslevel':1},float_format='%.8f')
  print(stress,name,round(a[:,13].mean(),6),round(a[:,1].sum(),3),flush=True)
s=pd.DataFrame(summary)
for stress in s.stress.unique():
 ix=s.stress.eq(stress);r=s[ix].iloc[0];s.loc[ix,'incremental_fuel_trade_CAD_m_y']=s.loc[ix,'fuel_trade_CAD_m_y']-r.fuel_trade_CAD_m_y
 s.loc[ix,'incremental_partial_CO2e_Mt_y']=(s.loc[ix,'HVO_ML_y']-r.HVO_ML_y)*.00091275+(s.loc[ix,'import_TWh_y']-r.import_TWh_y)*.1+(s.loc[ix,'B100_GWh_y']-r.B100_GWh_y)*.0002
# Check against archived NOV8_13 figures, independently of commercial expansion.
r=s.iloc[0];a=s[s.stress.eq('combined_adverse')].iloc[0]
assert abs(r.HVO_ML_y-555.2506516050864)<1e-5 and abs(r.import_TWh_y-5.185843696843053)<1e-7 and abs(a.unserved_GWh_16yr-12291.118765676547)<1e-5
s.to_csv(ROOT/'V5_hourly_summary.csv',index=False);pd.concat(annual).to_csv(ROOT/'V5_hourly_annual.csv',index=False)
(ROOT/'V5_hourly_validation.json').write_text(json.dumps({'hours_per_case':16*8760,'cases':len(s),'baseline_archive_match':True,'max_balance_error_MW':s.max_balance_error_MW.max(),'max_SOC_error_MWh':s.max_SOC_error_MWh.max(),'scope':'Fixed-build pooled electrical replay; direct electricity flat; useful heat and heat-pump load 50% flat and 50% monthly HDD; no new heat delivery, AC/N-1 or whole LCA validation.'},indent=2))
