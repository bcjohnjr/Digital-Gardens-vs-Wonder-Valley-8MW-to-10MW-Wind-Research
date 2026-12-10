"""Annual BC commercial and selected cash-cost screen, not an hourly dispatch replay.
Run in a flat directory: python commercial_model.py. All CAD, kg, kWh; pre-income-tax.
Inputs are scenario assumptions except identified historical ledger quantities.
"""
import csv
from pathlib import Path
P=Path(__file__).resolve().parent
HOURS=2080; BURDEN=1.18; ELECTRIC=.12; HEAT=.05; COP=3.5; TRANS=.9
IT_KWH=32.861982e9; GPU_KW=1.5; MOBILITY=53.5e6; AUDIT=.5e6
ENERGY_BASE=502550025.68914983; FEED_BASE=46393600; OLD_PAYROLL=84375000
# Recovered CSV084 categories sum to 1125.2 due to rounding. Normalize to archived 1125 FTE.
ROLES=[('Horticulture',460.2,19),('Aquaculture',362.4,25),('Processing and logistics',302.6,19.70)]
FREE_PRODUCE=115038364; FREE_SEAFOOD=36244964

def write(name,rows):
    with (P/("V5_"+name)).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def payroll(wage_mult=1):
    return [dict(role=n,FTE=f*1125/sum(r[1] for r in ROLES),hourly_CAD=w*wage_mult,loaded_payroll_CAD=f*1125/sum(r[1] for r in ROLES)*HOURS*w*wage_mult*BURDEN) for n,f,w in ROLES]

def market(products,scale,price):
    # kg, direct fraction, producer price, retail price; exclude honey sold as retail already.
    assert all(0<=f*scale<=1 for _,q,f,w,r in products)
    t=sum(q*f*scale*r*price for _,q,f,w,r in products)
    d=sum(q*f*scale*w*price for _,q,f,w,r in products)
    return t,d,.12*t

def case(name, portfolio, price=1, cost=1, wage_mult=1, scale=1):
    rows=[]
    def add(activity,kg,revenue,materials,fte,wage,e,q,other,capital):
        loaded=fte*HOURS*wage*wage_mult*BURDEN
        total=materials*cost+loaded+e*ELECTRIC+q*HEAT+other*cost+capital
        rows.append(dict(scenario=name,portfolio=portfolio,activity=activity,saleable_kg=kg,revenue_CAD=revenue*price,materials_CAD=materials*cost,FTE=fte,hourly_wage_CAD=wage*wage_mult,loaded_payroll_CAD=loaded,electric_kWh=e,delivered_heat_kWh=q,utility_CAD=e*ELECTRIC+q*HEAT,other_CAD=other*cost,capital_allowance_CAD=capital,total_cost_CAD=total,net_CAD=revenue*price-total))
    add('Shiitake fresh and dried',820000,800000*8.5+20000*55,1e6*1.8,50,19.23,1.5e6,3e6,1e6,.7e6)
    add('Extra greenhouse produce',1e7,1e7*2.4,1e7*.75,100,19,5e6,20e6,1e7*.35,3e6)
    # A separate additional harvest, above the 36,244,964 kg resident seafood entitlement.
    farm=4e6 if portfolio!='Core heat-linked' else 0
    bought=1e6 if portfolio=='Farm plus purchased fish' else 0
    honey_total=1250; honey_use=600 if farm else 0; honey_jar=honey_total-honey_use
    add('Honey jars (internal honey not sold)',honey_jar,honey_jar*18,5500,250/HOURS,22,500/ELECTRIC,0,2*honey_jar,2500)
    add('Native habitat and drone seeding',0,0,0,0,22,0,0,35000,0)
    products=[('Fresh shiitake',800000,.10,8.5,14),('Dried shiitake',20000,.10,55,75),('Greenhouse produce',1e7,.10,2.4,3.5)]
    candy=10000 if farm else 0; raw_candy=candy/.55; farm_cold=(farm-raw_candy)*.65; buy_cold=bought*.65
    if farm:
        # Feed FCR 1.6 and RAS electricity 9.59 kWh/kg inherited proxies. Commercial species mix, costs, heat not verified.
        add('Additional farm salmon RAS (internal transfer)',0,0,farm*1.6*1.3,60,25,farm*9.59,farm*3,farm*1.5,farm*2)
        # Allocate processor cost with raw throughput, no internal fish or honey receipt.
        # 4 GWh electric and 4 GWh useful heat per 5,000 t raw is an allowance, not measured smoking heat.
        add('Farm-origin cold-smoked and honey-smoked salmon',farm_cold+candy,farm_cold*24+candy*32,0,110*farm/5e6,19.70,4e6*farm/5e6,4e6*farm/5e6,(farm_cold+candy)*4.5,5e6*farm/5e6)
        products += [('Farm cold-smoked',farm_cold,.02,24,45),('Honey-smoked candied salmon',candy,.2,32,60)]
    if bought:
        add('Purchased-fish cold-smoked salmon',buy_cold,buy_cold*24,bought*9,110*bought/5e6,19.70,4e6*bought/5e6,4e6*bought/5e6,buy_cold*4.5,5e6*bought/5e6)
        products += [('Purchased cold-smoked',buy_cold,.02,24,45)]
    t,d,var=market(products,scale,price)
    fixed_other=1e6-15*HOURS*21*BURDEN-250000*ELECTRIC-100000
    add('Farm markets (incremental)',0,(t-d)/price,0,15,19.70,250000,0,fixed_other,100000)
    r=rows[-1]; r['other_CAD']+=var; r['total_cost_CAD']+=var; r['net_CAD']-=var
    assert abs(honey_jar+honey_use-honey_total)<1e-8
    assert abs(raw_candy+farm_cold/.65-farm)<1e-8
    assert abs(buy_cold/.65-bought)<1e-8
    for r in rows: assert abs(r['revenue_CAD']-r['total_cost_CAD']-r['net_CAD'])<1e-5
    return rows,dict(scenario=name,portfolio=portfolio,additional_farm_raw_kg=farm,purchased_raw_kg=bought,resident_seafood_kg=FREE_SEAFOOD,resident_produce_kg=FREE_PRODUCE,candy_raw_kg=raw_candy,cold_smoked_farm_kg=farm_cold,cold_smoked_purchased_kg=buy_cold,candied_saleable_kg=candy,honey_harvest_kg=honey_total,honey_used_kg=honey_use,honey_jar_kg=honey_jar,retail_turnover_nonhoney_CAD=t,displaced_wholesale_CAD=d,retail_variable_CAD=var)

PORTFOLIOS=['Core heat-linked','Farm-origin seafood extension','Farm plus purchased fish']
SCENARIOS=[('Downside',.8,1.2,1.1),('Central',1,1,1),('Upside',1.15,.9,1)]
def main():
    allrows=[]; balances=[]; results=[]; surcharge=[]; markets=[]; wages=[]
    for name,p,c,w in SCENARIOS:
        wage_rows=payroll(w)
        for r in wage_rows: wages.append(dict(scenario=name,**r))
        pay=sum(r['loaded_payroll_CAD'] for r in wage_rows)
        cash=ENERGY_BASE+FEED_BASE+pay+MOBILITY+AUDIT
        for portfolio in PORTFOLIOS:
            rows,b=case(name,portfolio,p,c,w); allrows+=rows; balances.append(b)
            rev=sum(r['revenue_CAD'] for r in rows); costs=sum(r['total_cost_CAD'] for r in rows); net=rev-costs
            de=sum(r['electric_kWh'] for r in rows); q=sum(r['delivered_heat_kWh'] for r in rows); hp=q/TRANS/COP
            rs=dict(scenario=name,portfolio=portfolio,revenue_CAD=rev,cost_CAD=costs,net_CAD=net,FTE=sum(r['FTE'] for r in rows),community_payroll_CAD=pay,community_selected_cash_CAD=cash,remaining_selected_cash_CAD=max(0,cash-net),direct_electric_kWh=de,delivered_heat_kWh=q,heat_pump_electric_kWh=hp,total_added_electric_kWh=de+hp,source_heat_kWh=q/TRANS-hp)
            results.append(rs)
            for u in [.55,.7,.8,.9]:
                paid=IT_KWH/GPU_KW*u
                surcharge.append(dict(scenario=name,portfolio=portfolio,utilization=u,paid_gpu_equivalent_hours=paid,commercial_net_CAD=net,community_selected_cash_CAD=cash,remaining_CAD=max(0,cash-net),before_CAD_per_hour=cash/paid,surcharge_CAD_per_hour=max(0,cash-net)/paid))
            if name=='Central':
                for s in [.5,1,2]:
                    rr,bb=case(name,portfolio,p,c,w,s); mr=rr[-1]; markets.append(dict(portfolio=portfolio,scale=s,retail_turnover_CAD=bb['retail_turnover_nonhoney_CAD'],displaced_wholesale_CAD=bb['displaced_wholesale_CAD'],net_market_CAD=mr['net_CAD'],total_commercial_net_CAD=sum(r['net_CAD'] for r in rr)))
    for f,r in [('commercial_activity_results.csv',allrows),('food_mass_balance.csv',balances),('commercial_portfolio_results.csv',results),('gpu_surcharge_scenarios.csv',surcharge),('farm_market_sensitivity.csv',markets),('recovered_payroll_sensitivity.csv',wages)]:write(f,r)
    payrows=[]
    for label, hourly in [('statutory floor',[18.25]*3),('central occupational',[r[2] for r in ROLES]),('published median sensitivity',[20,30,19.7])]:
        gross=sum(f*1125/sum(r[1] for r in ROLES)*HOURS*w for (_,f,_),w in zip(ROLES,hourly))
        payrows.append(dict(case=label,annual_gross_wages_CAD=gross,annual_loaded_payroll_CAD=gross*BURDEN,savings_vs_archived_CAD=OLD_PAYROLL-gross*BURDEN,headcount_if_30000_gross_each=gross/30000,required_paid_hours=1125*HOURS))
    write('payroll_floor_and_headcount.csv',payrows)
    print('Archived payroll:',OLD_PAYROLL,'New central:',sum(r['loaded_payroll_CAD'] for r in payroll()))
    for r in results:
        if r['scenario']=='Central': print(r)
    for r in surcharge:
        if r['scenario']=='Central' and r['utilization']==.7: print(r)
    # Regulatory-economic comparator only: category mix of already packaged legal product sales.
    # Not a forecast, cultivation, extraction, manufacturing, product formulation or sales plan.
    # Receipts are normalized per $1m before sales taxes; gross margin based on published retailer aggregate.
    # Assumed category shares are accounting weights, not demand evidence. 5% GST; 7% PST except liquid vapes 20%.
    categories=[('Packaged dried flower',.45,.07),('Packaged infused pre-rolls',.25,.07),('Packaged liquid cannabis vapes',.20,.20),('Packaged cannabis edibles',.10,.07)]
    taxes=[]
    for n,share,pst in categories:
        r=1e6*share; taxes.append(dict(category=n,illustrative_net_sales_CAD=r,GST_CAD=r*.05,PST_CAD=r*pst,consumer_receipts_CAD=r*(1+.05+pst)))
    write('regulated_retail_tax_example.csv',taxes)
    comparison=[]
    for margin in [.20,.26,.30]:
        for operating in [.22,.24,.28]:
            comparison.append(dict(net_sales_CAD=1e6,gross_margin_fraction=margin,inventory_CAD=1e6*(1-margin),operating_and_capital_fraction=operating,operating_and_capital_CAD=1e6*operating,pretax_residual_CAD=1e6*(margin-operating),credited_to_community_CAD=0))
    write('regulated_retail_margin_sensitivity.csv',comparison)
if __name__=='__main__':main()
