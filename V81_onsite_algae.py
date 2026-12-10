"""Conditional on-site Asparagopsis production; marine effluent scrubbers and recovered-heat dryers."""
from pathlib import Path
import json, numpy as np,pandas as pd
from V81_model import A,ann
from V6_community_model import HEAT,HIST_E,HIST_DBC,WV_GROSS,BUILD,FIRM_EF,verify_base
from V5_evidence_model import load_inputs,run_case,ANNUAL,COL
R=Path(__file__).resolve().parent
B=json.loads((R/'V81_onsite_algae_assumptions.json').read_text())
def mass():
 t=B['eligible_heads']*B['coverage'];d=t*B['dry_feed_kg_head_y']/1000;g=d/B['saleable_fraction'];wet=g/B['fresh_DM'];water=wet-g/B['final_DM'];N=B['seafood_t']*B['marine_fraction']*B['FCR']*B['feed_N']*(1-B['fish_N_retention'])*B['dissolved_N_fraction']*B['capture_fraction'];need=g*B['algae_N'];area=g*1000/B['yield_kg_m2'];dryer=water*B['dryer_heat_kWh_kg_water'];heat=g*B['culture_heat_kWh_kg']+dryer;el=g*B['culture_electric_kWh_kg']+water*B['dryer_electric_kWh_kg_water']+heat/(.9*3.5);cap=area*B['capex_CAD_m2']+B['dryer_retrofit_CAD'];fixed=cap*(ann(.05,20)+.02)+g*1000*B['opex_CAD_kg']
 assert need<=N and water>0
 assert abs(B['dryer_fan_kWh_kg_water']+B['dryer_dehumidification_controls_kWh_kg_water']-B['dryer_electric_kWh_kg_water'])<1e-12
 return dict(treated_headyears=t,delivered_DW_t=d,grown_DW_t=g,wet_t=wet,water_removed_t=water,available_N_t=N,required_N_t=need,min_marine_fraction=B['marine_fraction']*need/N,area_m2=area,heat_MWh=heat,dryer_heat_MWh=dryer,dryer_fan_MWh=water*B['dryer_fan_kWh_kg_water'],dryer_dehumidification_controls_MWh=water*B['dryer_dehumidification_controls_kWh_kg_water'],electric_MWh=el,nonenergy_t=g*B['nonenergy_kgCO2e_kg'],capex_CAD=cap,fixed_annual_CAD=fixed)
def main():
 verify_base(); d=mass();pd.DataFrame([d]).to_csv(R/'V81_onsite_algae_mass.csv',index=False)
 n=pd.read_csv(R/'V5_node_capacity.csv');inp,years,_,_=load_inputs();z=np.load(R/'V5_model_inputs.npz');raw=pd.read_csv(R/'V5_weather_qc_hourly.csv.gz',usecols=['time_utc','temperature_C']);raw.time_utc=pd.to_datetime(raw.time_utc,utc=True,errors='coerce');raw=raw[raw.temperature_C.between(-60,50)];m=raw.groupby([raw.time_utc.dt.year,raw.time_utc.dt.month]).temperature_C.mean().unstack().reindex(range(2010,2026));m=m.fillna(m.mean()).fillna(m.stack().mean())
 weights=[]
 for y in years:
  t=pd.date_range(f'{y}-01-01',f'{y+1}-01-01',freq='h',inclusive='left',tz='UTC');t=t[~((t.month==2)&(t.day==29))];f=np.maximum(18-m.loc[y].loc[t.month].to_numpy(),1);weights.append(f/f.sum())
 w=np.stack(weights);flat=np.ones_like(w)/8760;resprofile=.25*flat+.75*w
 thermal=(A['old_household_heat_TWh']*resprofile+4.770790*(.7*flat+.3*w)+(9.994991591724158-A['old_household_heat_TWh']-4.770790)*flat)*1e6
 p=pd.read_csv(R/'V5_commercial_portfolio_results.csv').query("scenario=='Central' and portfolio=='Core heat-linked'").iloc[0];base_extra=thermal/(.9*3.5)+.34758920476*1e6*flat+p.direct_electric_kWh/1000*flat+p.heat_pump_electric_kWh/1000*(.5*flat+.5*w)
 baseL=z['L']*(n.IT_MW.sum()*8760/1e6/32.861982366)+z['boost']+base_extra;extraheat=A['old_household_heat_TWh']*(1/A['old_heat_connection']-1)
 s=pd.read_csv(R/'V81_dispatch_summary.csv').query("uptake==1 and schedule=='managed'");c=pd.read_csv(R/'V81_comparisons.csv').query("uptake==1 and schedule=='managed'");e=pd.read_csv(R/'V81_economics.csv').query("uptake==1 and schedule=='managed' and utilisation==0.7")
 dispatch=[];annual=[]
 for stress,wind,access,engine in [('central',1,1,5100),('combined_adverse',.9,.5,2720)]:
  grid=dict(inp,IC=inp['IC']*access,EC=inp['EC']*access);a,h=run_case(BUILD,dict(grid,L=baseL),engine=engine,wind=wind,record=True);score=np.zeros(len(h))
  for i,k in enumerate(COL):
   if 'curtail' in k.lower() or 'export' in k.lower():score+=h[:,i]
   if any(x in k.lower() for x in ['import','hvo','unserved','b100']):score-=h[:,i]
  score=score.reshape(len(years),365,24);sel=np.argsort(score,axis=2,kind='stable')[:,:,-8:];managed=np.zeros_like(score);np.put_along_axis(managed,sel,1/(365*8),axis=2);managed=managed.reshape(len(years),8760);old=s[s.stress==stress].iloc[0];L=baseL+extraheat*1e6*resprofile/(.9*3.5)+old.EV_GWh*1000*managed
  a0,_=run_case(BUILD,dict(grid,L=L),engine=engine,wind=wind,record=False);assert abs(a0[:,1].sum()-old.unserved_GWh_16yr)<1e-5 and abs(a0[:,0].mean()-old.HVO_ML)<1e-6
  a1,_=run_case(BUILD,dict(grid,L=L+d['electric_MWh']*flat),engine=engine,wind=wind,record=False);delta=a1.mean(0)-a0.mean(0);assert abs(delta[13]*1e6-d['electric_MWh'])<1e-4 and a1[:,11].max()<1e-6
  emissions=(delta[0]*.00091275+delta[2]*.1+delta[8]*.0002+delta[1]/1000*FIRM_EF)*1e6;trading=(delta[0]*1.8+(delta[5]-delta[6])*1000)*1e6
  dispatch.append(dict(stress=stress,incremental_load_MWh=d['electric_MWh'],incremental_HVO_ML=delta[0],incremental_import_TWh=delta[2],incremental_unserved_GWh_y=delta[1],incremental_electric_t=emissions,incremental_trade_CAD=trading,peak_unserved_MW=a1[:,9].max(),balance_error_MW=a1[:,11].max()));dd=pd.DataFrame(a1,columns=ANNUAL);dd.insert(0,'year',years);dd.insert(0,'stress',stress);annual.append(dd);print(stress,emissions,flush=True)
 ds=pd.DataFrame(dispatch);ds.to_csv(R/'V81_onsite_algae_dispatch.csv',index=False);pd.concat(annual).to_csv(R/'V81_onsite_algae_annual.csv',index=False);peak=ds.query("stress=='combined_adverse'").peak_unserved_MW.iloc[0];out=[]
 for r in c.itertuples():
  x=ds[ds.stress==r.stress].iloc[0]
  for status,eff in [('not deployed',0),('failed efficacy',0)]+[('conditional',v) for v in B['efficacy'] if v>0]:
   deployed=status!='not deployed';gross=d['treated_headyears']*B['CH4_kg_head_y']*eff/1000*B['GWP'];nonenergy=d['nonenergy_t'] if deployed else 0;penalty=d['treated_headyears']*B['output_penalty_t_head_y'] if deployed else 0;electricity=x.incremental_electric_t if deployed else 0;net=gross-nonenergy-penalty-electricity
   wv_electric=(WV_GROSS[r.CCS]/HIST_E*d['electric_MWh'] if r.comparison=='matched' else d['electric_MWh']*A['BC_grid_kg_kWh']) if deployed else 0;wv_credit=r.background_share*(gross-nonenergy-penalty-wv_electric)
   for ec in e[e.stress==r.stress].itertuples():
    cap=max(0,peak-ec.firm_capacity_MW)*1000*ec.firm_capex_CAD_kW*.1 if deployed else 0;gas=x.incremental_unserved_GWh_y*1000/.57*3.412*(5 if ec.firm_capex_CAD_kW==1250 else 8) if deployed else 0;cost=d['fixed_annual_CAD']+x.incremental_trade_CAD+cap+gas if deployed else 0;denom=ec.annual_funding_CAD/ec.surcharge_CAD_GPUh
    out.append(dict(stress=r.stress,CCS=r.CCS,comparison=r.comparison,background_share=r.background_share,status=status,efficacy=eff,firm_capex_CAD_kW=ec.firm_capex_CAD_kW,gross_t=gross,nonenergy_t=nonenergy,output_penalty_t=penalty,electric_t=electricity,net_DBC_credit_t=net,WV_credit_t=wv_credit,DBC_Mt=r.DBC_Mt-net/1e6,WV_Mt=r.WV_Mt-wv_credit/1e6,annual_incremental_CAD=cost,CAD_per_net_t=cost/net if net>0 else None,surcharge_CAD_GPUh=(ec.annual_funding_CAD+cost)/denom))
 q=pd.DataFrame(out);q['DBC_advantage_Mt']=q.WV_Mt-q.DBC_Mt;q.to_csv(R/'V81_onsite_algae_comparisons.csv',index=False);assert (q.query("status=='not deployed'").net_DBC_credit_t==0).all() and (q.query("status=='failed efficacy'").net_DBC_credit_t<0).all()
 pd.DataFrame([dict(yield_kg_DW_m2_y=y,area_m2=d['grown_DW_t']*1000/y,capex_CAD=d['grown_DW_t']*1000/y*B['capex_CAD_m2']+B['dryer_retrofit_CAD']) for y in [5,15,30]]).to_csv(R/'V81_onsite_algae_sizing.csv',index=False);print('PASS: algae mass/N balance, baseline regression, incremental load, hourly power balance, approval baseline and matched comparisons.')
if __name__=='__main__':main()
