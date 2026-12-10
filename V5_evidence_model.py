"""Flat adapter of recovered NOV8_06 dispatch engine; unused optimisation omitted."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from numba import njit
ROOT=Path(__file__).resolve().parent
HVO_CAP=1000-(49159*400+38848*100)/1e6
B100_MWh=20e6*.90*35.4/3600*.54
HVO_L_PER_MWH=3600/(36.51*.54)
COL=['wind_MW','solar_MW','hydro_MW','load_MW','network_loss_MW','import_MW','export_MW','B100_MW','HVO_MW','unserved_MW','curtail_MW','charge_MW','discharge_MW','soc_MWh','import_cap_MW','export_cap_MW','loss_residual_MW','balance_residual_MW']
ANNUAL=['HVO_ML','unserved_GWh','import_TWh','export_TWh','curtail_TWh','import_cost_CAD_bn','export_revenue_CAD_bn','loss_GWh','B100_GWh','max_unserved_MW','max_loss_residual_MW','max_balance_residual_MW','max_engine_MW','load_TWh','wind_TWh','solar_TWh','hydro_TWh','end_soc_MWh']

def loss_quadratic():
 buses=pd.read_csv(ROOT/'V5_assumed_buses.csv');lines=pd.read_csv(ROOT/'V5_assumed_branches.csv')
 bi={n:i for i,n in enumerate(buses.bus)};ids=[i for i in range(len(buses)) if i!=bi['GRID']]
 b=np.zeros((len(buses),len(buses)));fx=np.zeros((len(lines),len(buses)))
 for k,r in enumerate(lines.itertuples()):
  i,j=bi[r.a],bi[r.b];q=1/r.x_pu;b[i,i]+=q;b[j,j]+=q;b[i,j]-=q;b[j,i]-=q;fx[k,i]=1000*q;fx[k,j]=-1000*q
 ptdf=fx[:,ids]@np.linalg.inv(b[np.ix_(ids,ids)])/1000
 base=json.loads((ROOT/'V5_reoptimized_grid_case.json').read_text())
 wind=np.column_stack([ptdf[:,ids.index(bi['W_'+x])] for x in base['wind_capacity_GW_by_site']])
 loc=ptdf[:,[ids.index(bi[n]) for n in bi if n.startswith('L_')]].mean(axis=1)
 v=np.column_stack([wind,loc]);q=v.T@(lines.r_pu.to_numpy()[:,None]*v)/1000
 return q,v,lines.rating_mva.to_numpy()

@njit(cache=True)
def dispatch_step(gen,load,soc,b100,hvo,cap,pmax,ic,ec,engine_cap,loss):
 ch=0.;dis=0.;im=0.;ex=0.;b=0.;h=0.;shed=0.;curt=0.
 d=gen-load-loss
 if d>=0:
  ch=min(d,pmax,max(0.,(cap-soc)/.94));ns=soc+.94*ch
  ex=min(d-ch,ec);curt=max(0.,d-ch-ex)
 else:
  d=-d;dis=min(d,pmax,max(0.,soc*.94));ns=soc-dis/.94;d-=dis
  im=min(d,ic);d-=im
  firm=min(d,engine_cap);b=min(firm,b100);h=min(firm-b,hvo);shed=max(0.,d-b-h)
 return ns,ch,dis,im,ex,b,h,shed,curt

@njit(cache=True)
def simulate(c,W,S,H,L,IP,EP,IC,EC,Q,engine_cap,wind_multiplier,record):
 ny=W.shape[0];nt=W.shape[2];annual=np.zeros((ny,18));hourly=np.zeros((ny*nt if record else 1,18))
 cap=c[6]*1000.;pmax=min(cap/8.,12000.);soc=0.
 max_balance=0.;max_loss=0.
 for y in range(ny):
  bleft=B100_MWh;hleft=HVO_CAP*1e6/HVO_L_PER_MWH
  for t in range(nt):
   wind=np.empty(5);ws=0.
   for i in range(5):wind[i]=c[i]*W[y,i,t]*wind_multiplier;ws+=wind[i]
   sol=c[5]*S[y,t];hyd=H[y,t];load=L[y,t];gen=ws+sol+hyd
   aq=0.;bq=0.
   for i in range(5):
    bq+=2*wind[i]*Q[i,5]
    for j in range(5):aq+=wind[i]*Q[i,j]*wind[j]
   loss=0.
   for it in range(30):
    ns,ch,dis,im,ex,b,h,shed,curt=dispatch_step(gen,load,soc,bleft,hleft,cap,pmax,IC[y,t],EC[y,t],engine_cap,loss)
    frac=max(0.,1.-curt/max(gen,1e-12));local=(sol+hyd)*frac+dis-ch+b+h-load+shed
    est=max(0.,aq*frac*frac+bq*frac*local+Q[5,5]*local*local)
    if abs(est-loss)<1e-7 or it==29:break
    loss=est
   residual=abs(est-loss)
   balance=abs(gen-curt+im+b+h+dis+shed-load-ch-ex-loss)
   soc=ns;bleft=max(0.,bleft-b);hleft=max(0.,hleft-h)
   annual[y,0]+=h*HVO_L_PER_MWH/1e6;annual[y,1]+=shed/1000
   annual[y,2]+=im/1e6;annual[y,3]+=ex/1e6;annual[y,4]+=curt/1e6
   annual[y,5]+=im*IP[y,t]/1e9;annual[y,6]+=ex*EP[y,t]/1e9
   annual[y,7]+=loss/1000;annual[y,8]+=b/1000
   annual[y,9]=max(annual[y,9],shed);annual[y,10]=max(annual[y,10],residual);annual[y,11]=max(annual[y,11],balance)
   annual[y,12]=max(annual[y,12],b+h);annual[y,13]+=load/1e6
   annual[y,14]+=ws/1e6;annual[y,15]+=sol/1e6;annual[y,16]+=hyd/1e6;annual[y,17]=soc
   if record:
    row=y*nt+t
    hourly[row,0]=ws;hourly[row,1]=sol;hourly[row,2]=hyd;hourly[row,3]=load;hourly[row,4]=loss
    hourly[row,5]=im;hourly[row,6]=ex;hourly[row,7]=b;hourly[row,8]=h;hourly[row,9]=shed
    hourly[row,10]=curt;hourly[row,11]=ch;hourly[row,12]=dis;hourly[row,13]=soc
    hourly[row,14]=IC[y,t];hourly[row,15]=EC[y,t];hourly[row,16]=residual;hourly[row,17]=balance
 return annual,hourly

def load_inputs():
 z=np.load(ROOT/'V5_model_inputs.npz');grid=np.load(ROOT/'V5_grid_access.npz')
 q,v,ratings=loss_quadratic()
 return dict(W=z['W'],S=z['S'],H=z['H'],L=z['L']+z['boost'],IP=z['ip'],EP=z['ep'],IC=2500*grid['import_factor'],EC=3000*grid['export_factor'],Q=q),z['years'],v,ratings

def run_case(c,inp,engine=5100.,wind=1.,record=False):
 return simulate(np.asarray(c,float),*(np.ascontiguousarray(inp[k]) for k in ['W','S','H','L','IP','EP','IC','EC','Q']),float(engine),float(wind),record)

