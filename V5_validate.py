"""Validate key invariants and historical numerical regression after the flat replay."""
from pathlib import Path
import pandas as pd,numpy as np,json
R=Path(__file__).resolve().parent
h=pd.read_csv(R/'V5_hourly_summary.csv'); a=pd.read_csv(R/'V5_historical_and_map_summary.csv'); c=pd.read_csv(R/'V5_capture_sensitivity.csv'); f=pd.read_csv(R/'V5_firming_cost_sensitivity.csv'); n=pd.read_csv(R/'V5_node_capacity.csv'); w=pd.read_csv(R/'V5_water_sensitivity.csv')
assert len(h)==8 and len(a)==30 and len(n)==17 and n.population_2021_archived.sum()==787934
assert np.isclose(n.IT_MW.sum(),3624.4964) and (h.loc[h.stress=='central','unserved_GWh_16yr']==0).all()
assert np.isclose(h.loc[(h.stress=='combined_adverse')&(h.portfolio=='Historical full service'),'unserved_GWh_16yr'].iloc[0],12291.118765676547,rtol=0,atol=1e-5)
assert h.max_balance_error_MW.max()<1e-6 and h.max_SOC_error_MWh.max()<1e-6
assert np.isclose(c.iloc[0].WV_100_net_Mt_y,1.24236239,atol=1e-9) and c.iloc[0].DBC_minus_WV_100_net_Mt_y>0
q=f[(f.scope=='historical IT commercial')&(f.portfolio=='Core heat-linked')&(f.peak_basis=='historical baseline peak')&(f.utilisation==.7)]
np.testing.assert_allclose(q.surcharge_CAD_per_paid_GPUh,[.04277306930004194,.0694170384154615,.10671859517704886],rtol=0,atol=1e-9)
assert (w.developer_stated_allocation_million_m3==6).all() and np.isclose(w.iloc[0].consumption_million_m3,.3011,atol=.0002)
for stress in ['central','combined_adverse']:
 for i in range(4):
  p=R/f'V5_hourly_{stress}_{i}.csv.gz'; count=sum(len(x) for x in pd.read_csv(p,usecols=['time_utc'],chunksize=40000)); assert count==140160,(p,count)
for p in R.glob('V5_Figure_*.tif'):
 from PIL import Image
 with Image.open(p) as im: assert min(im.size)>1000 and all(abs(x-600)<1 for x in im.info['dpi'])
print('PASS: 8 hourly cases, 30 additional scenarios, 1,121,280 detailed records, 17 nodes, emissions/water/firming sensitivities, balance, SOC and TIFF checks.')
