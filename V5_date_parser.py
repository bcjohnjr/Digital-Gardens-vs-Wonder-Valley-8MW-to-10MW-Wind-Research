import re,datetime as dt
import numpy as np,pandas as pd
def chronological_dates(possible):
 # Select date interpretations from chronological continuity, including files
 # that change display convention mid-year. Do not cache ambiguous text across
 # nonadjacent blocks: 05/01 can mean Jan 5 early and May 1 later in one sheet.
 blocks=[];mapping=[]
 for r,h in possible:
  text=r[0].strip()
  if not blocks or text!=blocks[-1]:blocks.append(text)
  mapping.append(len(blocks)-1)
 candidates=[]
 for text in blocks:
  m=re.match(r'^(\d{1,2})/(\d{1,2})/(\d{4})(?:\s|$)',text)
  if m:
   a,b,y=map(int,m.groups());c=[]
   for mo,day in [(a,b),(b,a)]:
    try:
     d=pd.Timestamp(year=y,month=mo,day=day)
     if d not in c:c.append(d)
    except ValueError:pass
  else:
   try:c=[pd.to_datetime(text).normalize()]
   except (ValueError,TypeError):c=[]
  if not c:raise ValueError('Invalid data date: '+text)
  candidates.append(c)
 if not candidates:return [],0
 costs=[0.]*len(candidates[0]);paths=[]
 for i in range(1,len(candidates)):
  nc=[];back=[]
  for d in candidates[i]:
   options=[]
   for k,prev in enumerate(candidates[i-1]):
    delta=(d-prev).days
    penalty=abs(delta-1)+(100000 if delta<0 else 0)
    options.append(costs[k]+penalty)
   ix=int(np.argmin(options));nc.append(options[ix]);back.append(ix)
  costs=nc;paths.append(back)
 state=int(np.argmin(costs));penalty=costs[state];chosen=[candidates[-1][state]]
 for i in range(len(candidates)-2,-1,-1):
  state=paths[i][state];chosen.append(candidates[i][state])
 chosen.reverse()
 if penalty>=100000:raise ValueError('Chronology cannot resolve date display conventions')
 return [chosen[i] for i in mapping],penalty

