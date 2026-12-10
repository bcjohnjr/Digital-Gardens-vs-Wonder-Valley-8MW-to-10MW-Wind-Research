"""Conditional covenant accounting and 16-year dispatch; all files at repository root."""
from pathlib import Path
import json, hashlib
import numpy as np,pandas as pd
from V6_community_model import HEAT,HIST_E,HIST_DBC,WV_GROSS,BUILD,FIRM_EF,verify_base
from V5_evidence_model import load_inputs,run_case,ANNUAL,HVO_CAP
R=Path(__file__).resolve().parent
A=json.loads((R/'V81_assumptions.json').read_text())
def ann(rate,n):return rate/(1-(1+rate)**(-n))
def main():
 verify_base();n=pd.read_csv(R/'V5_node_capacity.csv').merge(pd.read_csv(R/'V7_households.csv'),on='node',validate='one_to_one');assert len(n)==17 and n.households_2021.sum()==310539
 H=n.households_2021.sum();dryer=A['dryer_credit_t'];oldres=HEAT*1e6-dryer;newres=oldres/A['old_heat_connection'];newheat=(newres+dryer)/1e6;extraheat=A['old_household_heat_TWh']*(1/A['old_heat_connection']-1)
 inp,years,_,_=load_inputs();z=np.load(R/'V5_model_inputs.npz');raw=pd.read_csv(R/'V5_weather_qc_hourly.csv.gz',usecols=['time_utc','temperature_C']);raw.time_utc=pd.to_datetime(raw.time_utc,utc=True,errors='coerce');raw=raw[raw.temperature_C.between(-60,50)];m=raw.groupby([raw.time_utc.dt.year,raw.time_utc.dt.month]).temperature_C.mean().unstack().reindex(range(2010,2026));m=m.fillna(m.mean()).fillna(m.stack().mean())
 weights=[];charges=[]
 for y in years:
  t=pd.date_range(f'{y}-01-01',f'{y+1}-01-01',freq='h',inclusive='left',tz='UTC');t=t[~((t.month==2)&(t.day==29))];f=np.maximum(18-m.loc[y].loc[t.month].to_numpy(),1);weights.append(f/f.sum());local=(t.hour.to_numpy()-8)%24;charges.append(.5/8760+.5*((local>=18)&(local<24))/(365*6))
 w=np.stack(weights);flat=np.ones_like(w)/8760;charge=np.stack(charges);resprofile=.25*flat+.75*w
 thermal=(A['old_household_heat_TWh']*resprofile+4.770790*(.7*flat+.3*w)+(9.994991591724158-A['old_household_heat_TWh']-4.770790)*flat)*1e6
 p=pd.read_csv(R/'V5_commercial_portfolio_results.csv').query("scenario=='Central' and portfolio=='Core heat-linked'").iloc[0];base_extra=thermal/(.9*3.5)+.34758920476*1e6*flat+p.direct_electric_kWh/1000*flat+p.heat_pump_electric_kWh/1000*(.5*flat+.5*w)
 hv=pd.read_csv(R/'V5_hourly_summary.csv');ref=hv.query("portfolio=='Historical full service' and stress=='central'").iloc[0];ms=pd.read_csv(R/'V5_historical_and_map_summary.csv');base=pd.read_csv(R/'V5_map_sizing_economic_sensitivity.csv').iloc[0]
 facility=z['L']*(n.IT_MW.sum()*8760/1e6/32.861982366)+z['boost'];baseL=facility+base_extra
 # Daily charging window ranked by renewable output minus non-EV load. Perfect forecast, no inter-day shifting.
 print('input keys',list(inp),flush=True)
 results=[];annual=[];comp=[];ledgers=[];optional=[]
 for u in [0,.25,.5,.75,1]:
  d=n.copy();d['eligible_ICE_proxy']=d.households_2021*(1-A['already_low_carbon_fraction']);d['incremental_EV']=d.eligible_ICE_proxy*u;d['household_low_carbon_vehicles']=d.households_2021*A['already_low_carbon_fraction']+d.incremental_EV
  d['gasoline_L_y']=d.incremental_EV*A['km_y']*A['ICE_L_100km']/100;d['gasoline_avoided_t_y']=d.gasoline_L_y*A['gasoline_kg_L']/1000;d['EV_embodied_t_y']=d.incremental_EV*A['EV_embodied_t_y'];d['EV_wall_MWh_y']=d.incremental_EV*A['km_y']*A['EV_kWh_km']/1000
  d['residential_heat_credit_t_y']=d.households_2021/H*newres;d['drying_credit_allocated_t_y']=d.population_2021_archived/d.population_2021_archived.sum()*dryer
  for label,col in [('produce','annual_free_produce_t'),('seafood','annual_free_seafood_t')]:d[label+'_net_t_y']=d[col]*(A['food_substitution']*A[label+'_reference']-A[label+'_residual'])
  d['uptake_of_eligible_ICE']=u;ledgers.append(d)
  for stress,wind,access,engine in [('central',1,1,5100),('combined_adverse',.9,.5,2720)]:
   if u==0:
    a,h=run_case(BUILD,dict(inp,L=baseL,IC=inp['IC']*access,EC=inp['EC']*access),engine=engine,wind=wind,record=True);target=ms.query("group=='map-size sensitivity' and portfolio=='Core heat-linked' and case==@stress").iloc[0];assert abs(a[:,1].sum()-target.unserved_GWh_16yr)<1e-5 and abs(a[:,0].mean()-target.HVO_ML_y)<1e-5
    basecost=a[:,0].mean()*1.8+(a[:,5]-a[:,6]).mean()*1000
    if stress=='central':central_basecost=basecost
    baseline_dispatch=a.copy()
    # Choose hours with highest renewable potential relative to load; use actual baseline hourly renewable output and surplus/dispatch as ranking.
    # h columns are defined in V5_evidence_model; use baseline net balancing burden, lower burden preferred.
    from V5_evidence_model import COL as HOURLY
    print('hourly fields',HOURLY,flush=True)
    # use a named renewable field if available, otherwise the observed baseline grid export + curtailment minus imports and engine power
    hi={k:i for i,k in enumerate(HOURLY)}
    score=np.zeros(len(h));
    for k,i in hi.items():
     lk=k.lower()
     if ('curtail' in lk or 'export' in lk):score+=h[:,i]
     if ('import' in lk or 'hvo' in lk or 'unserved' in lk or 'b100' in lk):score-=h[:,i]
    score=score.reshape(len(years),365,24);sel=np.argsort(score,axis=2,kind='stable')[:,:,-8:];managed=np.zeros_like(score);np.put_along_axis(managed,sel,1/(365*8),axis=2);managed=managed.reshape(len(years),8760);assert np.allclose(managed.sum(1),1)
    if stress=='central':mcentral=managed.copy()
    else:madverse=managed.copy()
   managed=mcentral if stress=='central' else madverse
   for schedule,evprofile in [('evening',charge),('managed',managed)]:
    if u==0 and schedule=='managed':continue
    ev=d.EV_wall_MWh_y.sum();newL=baseL+extraheat*1e6*resprofile/(.9*3.5)+ev*evprofile
    a,h=run_case(BUILD,dict(inp,L=newL,IC=inp['IC']*access,EC=inp['EC']*access),engine=engine,wind=wind,record=True)
    assert a[:,10].max()<1e-5 and a[:,11].max()<1e-6 and a[:,0].max()<=HVO_CAP+1e-6
    e,hvo,imp,b100=a[:,13].mean(),a[:,0].mean(),a[:,2].mean(),a[:,8].mean();firm=a[:,1].mean()/1000*FIRM_EF
    dbc_before=HIST_DBC+(hvo-ref.HVO_ML_y)*.00091275+(imp-ref.import_TWh_y)*.1+(b100-ref.B100_GWh_y)*.0002
    mobility=(d.gasoline_avoided_t_y.sum()-d.EV_embodied_t_y.sum())/1e6;food=(d.produce_net_t_y.sum()+d.seafood_net_t_y.sum())/1e6
    farm=A['farm_HVO_ML']*A['HVO_MJ_L']*(A['diesel_g_MJ']-A['HVO_g_MJ'])/1e6
    credit=mobility+food+farm;dbc=dbc_before+firm-(newheat-HEAT)-credit;cost=hvo*1.8+(a[:,5]-a[:,6]).mean()*1000
    row=dict(uptake=u,stress=stress,schedule=schedule,household_target=H,low_carbon_vehicles=d.household_low_carbon_vehicles.sum(),incremental_EV=d.incremental_EV.sum(),gasoline_ML=d.gasoline_L_y.sum()/1e6,EV_GWh=ev/1000,mobility_Mt=mobility,food_Mt=food,farm_Mt=farm,residential_heat_Mt=newres/1e6,dryer_heat_Mt=dryer/1e6,heat_total_Mt=newheat,extra_household_heat_TWh=extraheat,electricity_TWh=e,HVO_ML=hvo,import_TWh=imp,export_TWh=a[:,3].mean(),B100_GWh=b100,unserved_GWh_16yr=a[:,1].sum(),peak_MW=a[:,9].max(),balance_error_MW=a[:,11].max(),gas_firm_Mt=firm,DBC_before_new_credits_Mt=dbc_before,DBC_net_Mt=dbc,annual_fuel_trade_CAD_m=cost)
    results.append(row);dd=pd.DataFrame(a,columns=ANNUAL);dd.insert(0,'year',years);dd.insert(0,'uptake',u);dd.insert(0,'schedule',schedule);dd.insert(0,'stress',stress);annual.append(dd)
    for c,g in WV_GROSS.items():
     for scheme,bg in [('matched',1),('programme-specific',0),('independent transition',.5),('independent transition',1)]:
      # Full equivalent heating is granted in every comparator. In independent transition, same non-power benefits scaled; mobility grid demand explicitly charged.
      wv=g*e/HIST_E-newheat-credit if scheme=='matched' else g*(e-ev/1e6)/HIST_E-newheat-bg*credit+bg*ev/1e6*A['BC_grid_kg_kWh']
      comp.append(dict(uptake=u,stress=stress,schedule=schedule,CCS=c,comparison=scheme,background_share=bg,DBC_Mt=dbc,WV_Mt=wv,DBC_advantage_Mt=wv-dbc))
    print(stress,u,schedule,round(dbc,4),round(e,4),round(a[:,1].sum(),1),flush=True)
 out=pd.DataFrame(results);out.to_csv(R/'V81_dispatch_summary.csv',index=False);pd.concat(annual).to_csv(R/'V81_dispatch_annual.csv',index=False);pd.concat(ledgers).to_csv(R/'V81_node_community_ledger.csv',index=False);co=pd.DataFrame(comp);co.to_csv(R/'V81_comparisons.csv',index=False)
 # Budget: existing map selected-cost recovery minus displaced placeholder; gross itemized financing screen (possible overlap with archived heat/dryer O&M explicitly disclosed).
 econ=[]
 for row in out.itertuples():
  adverse=out[(out.uptake==row.uptake)&(out.schedule==row.schedule)&(out.stress=='combined_adverse')].iloc[0];v=row.low_carbon_vehicles;rate=A['finance_rate'];fleet=v*A['EV_cost_CAD']*ann(rate,A['EV_life_y']);maintenance=v*A['EV_maintenance_CAD_y'];incremental_only_fleet=row.incremental_EV*(A['EV_cost_CAD']*ann(rate,A['EV_life_y'])+A['EV_maintenance_CAD_y']);chargers=H*A['charger_cost_CAD']*ann(rate,10)+H*A['charger_OandM_CAD_y'];heat=H*A['heat_network_CAD_household']*(ann(rate,40)+.015);dryer_cost=A['dryer_capex_CAD']*(ann(.06,20)+.03)+A['dryer_water_removed_t']*8;farm=A['farm_HVO_ML']*1e6*A['farm_HVO_CAD_L'];delta=(row.annual_fuel_trade_CAD_m-central_basecost)*1e6
  pre=base.remaining_CAD-A['old_allowance_CAD']+fleet+maintenance+chargers+heat+dryer_cost+farm+delta
  for capex,gasprice in [(1250,5),(3000,8)]:
   cap=adverse.peak_MW*1000*capex;capital=cap*.08;om=cap*.02;gas=(row.unserved_GWh_16yr/16)*1000/0.57*3.412*gasprice;total=pre+capital+om+gas
   for util in [.55,.7,.8,.9]:econ.append(dict(uptake=row.uptake,schedule=row.schedule,stress=row.stress,utilisation=util,existing_selected_CAD=base.remaining_CAD,removed_placeholder_CAD=A['old_allowance_CAD'],fleet_annual_CAD=fleet,vehicle_maintenance_CAD=maintenance,incremental_only_fleet_and_maintenance_CAD=incremental_only_fleet,charger_annual_CAD=chargers,heat_network_annual_CAD=heat,dryer_annual_CAD=dryer_cost,farm_fuel_CAD=farm,additional_dispatch_trade_CAD=delta,firm_capacity_MW=adverse.peak_MW,firm_capex_CAD_kW=capex,firm_capital_CAD=capital,firm_OM_CAD=om,firm_gas_CAD=gas,annual_funding_CAD=total,incremental_only_funding_CAD=total-fleet-maintenance+incremental_only_fleet,no_firming_CAD=pre,surcharge_CAD_GPUh=total/(base.IT_TWh_y*1e9/1.5*util)))
 pd.DataFrame(econ).to_csv(R/'V81_economics.csv',index=False)
 # Independently varied extra agricultural fuel, cannabis and food displacement. No unverified external volumes credited in core.
 for ml in [0,25,50]:
  for ci in [25,50,75]:optional.append(dict(module='additional farm fuel',quantity=ml,unit='ML HVO/year',substitution=1,residual_CI=ci,net_Mt=ml*A['HVO_MJ_L']*(A['diesel_g_MJ']-ci)/1e6,annual_extra_cost_CAD=ml*1e6*A['farm_HVO_CAD_L']))
 for t in [0,1,5,10]:
  for s in [.8,1]:
   for residual in [500,1000,2500]:optional.append(dict(module='licensed cannabis displacement',quantity=t,unit='t dried flower/year',substitution=s,residual_CI=residual,net_Mt=t*(s*2283-residual)/1e6,annual_extra_cost_CAD=t*1000*500))
 for label,col in [('produce','annual_free_produce_t'),('seafood','annual_free_seafood_t')]:
  for s in [.5,.8,1]:
   for mult in [.75,1,1.25]:optional.append(dict(module=label,quantity=n[col].sum(),unit='t/year',substitution=s,residual_CI=A[label+'_residual']*mult,net_Mt=n[col].sum()*(s*A[label+'_reference']-A[label+'_residual']*mult)/1e6,annual_extra_cost_CAD=np.nan))
 # One-factor mobility screens at fixed electricity use (only non-power parameters changed); efficiency change needs dispatch rerun and is not claimed here.
 for intensity in [7.5,8.5,9.5]:optional.append(dict(module='ICE fuel intensity (fixed EV distance and load)',quantity=intensity,unit='L/100km',substitution=1,residual_CI=A['EV_embodied_t_y'],net_Mt=(H*(1-A['already_low_carbon_fraction'])*A['km_y']*intensity/100*A['gasoline_kg_L']/1000-H*(1-A['already_low_carbon_fraction'])*A['EV_embodied_t_y'])/1e6,annual_extra_cost_CAD=np.nan))
 for embodied in [.2,.35,.6]:optional.append(dict(module='EV annualised incremental manufacturing',quantity=embodied,unit='t/vehicle/year',substitution=1,residual_CI=embodied,net_Mt=H*(1-A['already_low_carbon_fraction'])*(A['km_y']*A['ICE_L_100km']/100*A['gasoline_kg_L']/1000-embodied)/1e6,annual_extra_cost_CAD=np.nan))
 # Additional disjoint non-residential useful heat, not asserted to exist: replay 0.5/1 TWh, fossil heat proxy 0.225 kg/kWh useful; no credit for already-clean heat.
 extra=[]
 for stress,wind,access,engine,profile in [('central',1,1,5100,mcentral),('combined_adverse',.9,.5,2720,madverse)]:
  core=out.query("uptake==1 and schedule=='managed' and stress==@stress").iloc[0]
  for th in [.5,1.]:
   L=baseL+(extraheat+th)*1e6*resprofile/(.9*3.5)+core.EV_GWh*1000*profile
   a,h=run_case(BUILD,dict(inp,L=L,IC=inp['IC']*access,EC=inp['EC']*access),engine=engine,wind=wind,record=False)
   dbc0=HIST_DBC+(a[:,0].mean()-ref.HVO_ML_y)*.00091275+(a[:,2].mean()-ref.import_TWh_y)*.1+(a[:,8].mean()-ref.B100_GWh_y)*.0002
   net=core.DBC_net_Mt+(dbc0-core.DBC_before_new_credits_Mt)+(a[:,1].mean()/1000*FIRM_EF-core.gas_firm_Mt)-th*.225
   ev=core.EV_GWh/1000;credit=core.mobility_Mt+core.food_Mt+core.farm_Mt
   extra.append(dict(stress=stress,extra_disjoint_fossil_heat_TWh=th,additional_heat_credit_Mt=th*.225,load_TWh=a[:,13].mean(),unserved_GWh_16yr=a[:,1].sum(),peak_MW=a[:,9].max(),DBC_Mt=net,WV100_matched_Mt=WV_GROSS[100]*a[:,13].mean()/HIST_E-newheat-th*.225-credit,WV100_no_parallel_Mt=WV_GROSS[100]*(a[:,13].mean()-ev)/HIST_E-newheat-th*.225,balance_error_MW=a[:,11].max()))
 pd.DataFrame(extra).to_csv(R/'V81_extra_heat_dispatch.csv',index=False)
 # Fully substituted food + illustrative independently procured cannabis (not verified demand or footprint). Same credits go to matched comparator.
 full_food=(n.annual_free_produce_t.sum()*(A['produce_reference']-A['produce_residual'])+n.annual_free_seafood_t.sum()*(A['seafood_reference']-A['seafood_residual']))/1e6
 ex=[]
 for r in co.query("uptake==1 and schedule=='managed'").itertuples():
  core=out.query("uptake==1 and schedule=='managed' and stress==@r.stress").iloc[0]
  for farm_ml in [0,25,50]:
   for cann_t in [0,5,10]:
    more=full_food-core.food_Mt+farm_ml*A['HVO_MJ_L']*(A['diesel_g_MJ']-A['HVO_g_MJ'])/1e6+cann_t*(.8*2283-500)/1e6
    ex.append(dict(stress=r.stress,CCS=r.CCS,comparison=r.comparison,background_share=r.background_share,extra_farm_ML=farm_ml,cannabis_t=cann_t,food_substitution=1,additional_credit_Mt=more,DBC_Mt=r.DBC_Mt-more,WV_Mt=r.WV_Mt-more*r.background_share,extra_fuel_and_cannabis_CAD=farm_ml*1e6*A['farm_HVO_CAD_L']+cann_t*1000*500))
 pd.DataFrame(ex).to_csv(R/'V81_expanded_conditional.csv',index=False)
 # Thresholds are grid brackets and linear interpolations, not a validated continuous optimum.
 bounds=[]
 for (stress,scheme,bg,ccs),q in co.groupby(['stress','comparison','background_share','CCS']):
  q=pd.concat([q[(q.uptake==0)&(q.schedule=='evening')],q[q.schedule=='managed']]).sort_values('uptake');u=q.uptake.to_numpy();a=q.DBC_advantage_Mt.to_numpy();win=np.flatnonzero(a>=0)
  if len(win)==0:lo=hi=estimate=np.nan;status='no crossing on tested grid'
  elif win[0]==0:lo=hi=estimate=0.;status='already at or below comparator'
  else:
   i=win[0];lo=u[i-1];hi=u[i];estimate=lo-a[i-1]*(hi-lo)/(a[i]-a[i-1]);status='linear interpolation only'
  bounds.append(dict(stress=stress,comparison=scheme,background_share=bg,CCS=ccs,lower_tested_fraction=lo,upper_tested_fraction=hi,interpolated_uptake_fraction=estimate,status=status))
 pd.DataFrame(bounds).to_csv(R/'V81_uptake_break_even.csv',index=False)

 pd.DataFrame(optional).to_csv(R/'V81_optional_sensitivity.csv',index=False)
 assert len(out)==18 and len(co)==288
 (R/'V81_validation.json').write_text(json.dumps(dict(cases=len(out),baseline_regressions=2,hourly_steps=(len(out)+6)*16*8760,extra_heat_cases=4,max_balance_error_MW=float(out.balance_error_MW.max()),households=int(H),comparisons=len(co),scope='conditional programme; municipal current fossil inventory not verified'),indent=2))
if __name__=='__main__':main()
