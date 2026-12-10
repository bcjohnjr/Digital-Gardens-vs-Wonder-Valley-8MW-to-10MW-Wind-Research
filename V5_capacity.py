from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parent
p=pd.read_csv(R/'V5_population_input.csv'); assert p.population_2021_archived.sum()==787934
p.insert(0,'phase',[1]*11+[2]*6);p['IT_MW']=p.population_2021_archived*.0046;p['annual_free_produce_t']=p.population_2021_archived*.146;p['annual_free_seafood_t']=p.population_2021_archived*.046;p.to_csv(R/'V5_node_capacity.csv',index=False)
