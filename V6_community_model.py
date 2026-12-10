"""V6 conditional programme comparison; flat, offline; V5 inputs immutable."""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
from V5_evidence_model import load_inputs,run_case,ANNUAL,HVO_CAP
R=Path(__file__).resolve().parent
HEAT=.496687328; HIST_E=39.77182082663497; HIST_DBC=1.519853205
WV_GROSS={0:14.109167851,90:3.187699048,95:2.463374383,100:2*2.463374383-3.187699048}
BUILD=np.array([1.92,1.944,.144,1.944,1.664,17.311875961238112,25.000727923953733]);FIRM_EF=WV_GROSS[0]/HIST_E

def verify_base():
 for r in pd.read_csv(R/'V6_base_manifest.csv').itertuples():
  assert hashlib.sha256((R/r.filename).read_bytes()).hexdigest()==r.sha256,r.filename

def ledger(nodes,s):
 d=nodes.copy();d['scenario']=s.scenario
 d['ev_equivalents']=d.population_2021_archived*s.ev_per_resident
 d['displaced_ICE_km_y']=d.ev_equivalents*s.km_per_ev_y
 d['displaced_gasoline_L_y']=d.displaced_ICE_km_y*s.ice_L_per_100km/100
 d['avoided_gasoline_t_y']=d.displaced_gasoline_L_y*s.gasoline_kgCO2_L/1000
 d['EV_embodied_increment_t_y']=d.ev_equivalents*s.incremental_EV_embodied_t_per_ev_y
 d['EV_wall_MWh_y']=d.displaced_ICE_km_y*s.ev_wall_kWh_per_km/1000
 for k,col in [('produce','annual_free_produce_t'),('seafood','annual_free_seafood_t')]:
  d[k+'_displaced_t_y']=d[col]*getattr(s,k+'_substitution')
  d[k+'_baseline_avoided_tCO2e_y']=d[k+'_displaced_t_y']*getattr(s,k+'_baseline_kgCO2e_kg')
  d[k+'_residual_tCO2e_y']=d[col]*getattr(s,k+'_residual_kgCO2e_kg')
  d[k+'_net_tCO2e_y']=d[k+'_baseline_avoided_tCO2e_y']-d[k+'_residual_tCO2e_y']
 d['heat_credit_allocated_t_y']=d.population_2021_archived/d.population_2021_archived.sum()*HEAT*1e6
 d['additional_nonpower_credit_t_y']=d.avoided_gasoline_t_y-d.EV_embodied_increment_t_y+d.produce_net_tCO2e_y+d.seafood_net_tCO2e_y
 return d

def main():
 verify_base();nodes=pd.read_csv(R/'V5_node_capacity.csv');sc=pd.read_csv(R/'V6_scenarios.csv');assert len(nodes)==17 and nodes.population_2021_archived.sum()==787934
 ledgers={s.scenario:ledger(nodes,s) for s in sc.itertuples()};pd.concat(ledgers.values()).to_csv(R/'V6_node_community_ledger.csv',index=False)
 inp,years,_,_=load_inputs();z=np.load(R/'V5_model_inputs.npz')
 raw=pd.read_csv(R/'V5_weather_qc_hourly.csv.gz',usecols=['time_utc','temperature_C']);raw.time_utc=pd.to_datetime(raw.time_utc,utc=True,errors='coerce');raw=raw[raw.temperature_C.between(-60,50)];m=raw.groupby([raw.time_utc.dt.year,raw.time_utc.dt.month]).temperature_C.mean().unstack().reindex(range(2010,2026));m=m.fillna(m.mean()).fillna(m.stack().mean())
 weights=[];charges=[]
 for y in years:
  t=pd.date_range(f'{y}-01-01',f'{y+1}-01-01',freq='h',inclusive='left',tz='UTC');t=t[~((t.month==2)&(t.day==29))];f=np.maximum(18-m.loc[y].loc[t.month].to_numpy(),1);weights.append(f/f.sum())
  local=(t.hour.to_numpy()-8)%24;v=.5/8760+.5*((local>=18)&(local<24))/(365*6);assert abs(v.sum()-1)<1e-12;charges.append(v)
 w=np.stack(weights);flat=np.ones_like(w)/8760;charge=np.stack(charges)
 thermal=(2.459735*(.25*flat+.75*w)+4.770790*(.7*flat+.3*w)+(9.994991591724158-2.459735-4.770790)*flat)*1e6
 port=pd.read_csv(R/'V5_commercial_portfolio_results.csv');p=port[(port.scenario=='Central')&(port.portfolio=='Core heat-linked')].iloc[0]
 base_extra=thermal/(.9*3.5)+.34758920476*1e6*flat+p.direct_electric_kWh/1000*flat+p.heat_pump_electric_kWh/1000*(.5*flat+.5*w)
 hv=pd.read_csv(R/'V5_hourly_summary.csv');ref=hv[(hv.portfolio=='Historical full service')&(hv.stress=='central')].iloc[0]
 ms=pd.read_csv(R/'V5_historical_and_map_summary.csv');cap=pd.read_csv(R/'V5_capture_sensitivity.csv');results=[];annual=[];comp=[]
 for size,facility,scope in [('historical',inp['L'],'historical IT commercial'),('17-community',z['L']*(nodes.IT_MW.sum()*8760/1e6/32.861982366)+z['boost'],'map-sized IT commercial')]:
  baseline=cap[(cap.scope==scope)&(cap.portfolio=='Core heat-linked')].iloc[0]
  for stress,wind,access,engine in [('central',1,1,5100),('combined_adverse',.9,.5,2720)]:
   for scenario in ['V5_no_EV',*ledgers]:
    g=ledgers.get(scenario); sums=g.sum(numeric_only=True) if g is not None else pd.Series(dtype=float)
    get=lambda k:float(sums.get(k,0))
    evMWh=get('EV_wall_MWh_y');L=facility+base_extra+evMWh*charge
    a,h=run_case(BUILD,dict(inp,L=L,IC=inp['IC']*access,EC=inp['EC']*access),engine=engine,wind=wind,record=True)
    assert a[:,10].max()<1e-5 and a[:,11].max()<1e-6 and a[:,0].max()<=HVO_CAP+1e-6
    d=pd.DataFrame(a,columns=ANNUAL);d.insert(0,'year',years);d.insert(0,'scenario',scenario);d.insert(0,'stress',stress);d.insert(0,'size',size);annual.append(d)
    e=a[:,13].mean();hvo=a[:,0].mean();imp=a[:,2].mean();b100=a[:,8].mean();unserved=a[:,1].mean()/1000;firm=unserved*FIRM_EF
    dbc=HIST_DBC+(hvo-ref.HVO_ML_y)*.00091275+(imp-ref.import_TWh_y)*.1+(b100-ref.B100_GWh_y)*.0002
    cost=hvo*1.8+(a[:,5]-a[:,6]).mean()*1000
    if scenario=='V5_no_EV':
     target=hv[(hv.portfolio=='Core heat-linked')&(hv.stress==stress)].iloc[0] if size=='historical' else ms[(ms.group=='map-size sensitivity')&(ms.portfolio=='Core heat-linked')&(ms.case==stress)].iloc[0]
     assert abs(a[:,1].sum()-target.unserved_GWh_16yr)<1e-5 and abs(hvo-target.HVO_ML_y)<1e-5
     if stress=='central':assert abs(dbc-baseline.DBC_net_Mt_y)<1e-8
     base_dbc=dbc; base_firm=firm; base_cost=cost
    cred=get('additional_nonpower_credit_t_y')/1e6
    row=dict(size=size,stress=stress,scenario=scenario,EV_equivalents=get('ev_equivalents'),EV_GWh_y=evMWh/1000,gasoline_ML_y=get('displaced_gasoline_L_y')/1e6,avoided_gasoline_Mt_y=get('avoided_gasoline_t_y')/1e6,EV_embodied_Mt_y=get('EV_embodied_increment_t_y')/1e6,produce_net_Mt_y=get('produce_net_tCO2e_y')/1e6,seafood_net_Mt_y=get('seafood_net_tCO2e_y')/1e6,additional_nonpower_credit_Mt_y=cred,electricity_TWh_y=e,HVO_ML_y=hvo,import_TWh_y=imp,export_TWh_y=a[:,3].mean(),B100_GWh_y=b100,unserved_GWh_16yr=a[:,1].sum(),peak_shortfall_MW=a[:,9].max(),unserved_hours=int((h[:,9]>1e-7).sum()),balance_error_MW=a[:,11].max(),DBC_partial_net_before_new_credit_Mt_y=dbc,DBC_additional_dispatch_Mt_y=dbc-base_dbc,gas_firming_Mt_y=firm,incremental_firming_Mt_y=firm-base_firm,DBC_firmed_programme_net_Mt_y=dbc+firm-cred,incremental_fuel_trade_CAD_m_y=cost-base_cost,EV_incremental_net_credit_Mt_y=get('avoided_gasoline_t_y')/1e6-get('EV_embodied_increment_t_y')/1e6-(dbc-base_dbc)-(firm-base_firm))
    results.append(row)
    for c,gross in WV_GROSS.items():
     for share in [0,.5,1]:
      wv=gross*baseline.electricity_TWh_y/HIST_E-share*HEAT
      comp.append(dict(size=size,stress=stress,scenario=scenario,comparison='programme-specific',WV_heat_credit_fraction=share,CCS_percent=c,DBC_Mt_y=row['DBC_firmed_programme_net_Mt_y'],WV_Mt_y=wv,DBC_advantage_Mt_y=wv-row['DBC_firmed_programme_net_Mt_y'],DBC_wins=wv>row['DBC_firmed_programme_net_Mt_y']))
     wv=gross*e/HIST_E-HEAT-cred
     comp.append(dict(size=size,stress=stress,scenario=scenario,comparison='matched expanded service',WV_heat_credit_fraction=1,CCS_percent=c,DBC_Mt_y=row['DBC_firmed_programme_net_Mt_y'],WV_Mt_y=wv,DBC_advantage_Mt_y=wv-row['DBC_firmed_programme_net_Mt_y'],DBC_wins=wv>row['DBC_firmed_programme_net_Mt_y']))
    print(size,stress,scenario,round(row['DBC_firmed_programme_net_Mt_y'],4),round(row['unserved_GWh_16yr'],2),flush=True)
 out=pd.DataFrame(results);out.to_csv(R/'V6_dispatch_summary.csv',index=False);pd.concat(annual).to_csv(R/'V6_dispatch_annual.csv',index=False);co=pd.DataFrame(comp);co.to_csv(R/'V6_carbon_comparison.csv',index=False)
 co['additional_credit_to_tie_t_y']=np.maximum(0,-co.DBC_advantage_Mt_y)*1e6;co.to_csv(R/'V6_break_even.csv',index=False)
 assert len(out)==16 and len(co)==256 and np.isfinite(out.select_dtypes('number')).all().all()
 (R/'V6_validation.json').write_text(json.dumps({'base_files_verified':len(pd.read_csv(R/'V6_base_manifest.csv')),'cases':len(out),'hours_per_case':16*8760,'total_hourly_steps':len(out)*16*8760,'V5_baseline_regressions':4,'max_balance_error_MW':float(out.balance_error_MW.max()),'comparisons':len(co),'all_17_nodes':True,'scope':'conditional partial inventories; no verified uptake or food lifecycle inventory; hypothetical gas energy-only firming'},indent=2))
if __name__=='__main__':main()
