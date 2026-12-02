import math
N=300
TEXT=400; LABEL=6; OUT=30
def ctok(w,h): return math.ceil(w/28)*math.ceil(h/28)
RES={'512x288':(512,288),'768x432':(768,432),'1280x720':(1280,720)}
def claude_cost(model,frames,res,n=N,out=OUT,batch=True):
    if frames>600: return None,None
    inp=frames*(ctok(*RES[res])+LABEL)+TEXT
    if model=='haiku':
        pi,po=(0.10,0.50) if inp<=100_000 else (0.50,2.50)
    else: pi,po=2.0,10.0
    f=0.5 if batch else 1
    return inp, n*(inp*pi+out*po)/1e6*f
for r in RES: print(r, ctok(*RES[r]))
print('| Model | Res | Frames | L=1 tokens/q | L=1 $ | L=10 tokens/q | L=10 $ | L=30 tokens/q | L=30 $ |')
for m in ['haiku','sonnet']:
  for r in RES:
    for fr in ['1fps',8,32,64]:
      row=[]
      for L in [1,10,30]:
        n=60*L if fr=='1fps' else fr
        t,c=claude_cost(m,n,r)
        row += ['n/a (>600 img)','n/a'] if t is None else [f'{t:,}',f'${c:.2f}']
      print(f'| {m} | {r} | {fr} |'+'|'.join(row)+'|')
print()
# Gemini
def gem(L,per_frame,fps=1,audio=False,pin=0.125,pout=0.75,out=OUT,frac=1.0):
    s=60*L
    inp=(s*fps*per_frame+(25*s if audio else 0))*frac+TEXT
    return inp, N*(inp*pin+out*pout)/1e6
print('gemini')
for name,pf,au,pin,pout,frac,out in [
  ('3.1-flash-lite batch, low, frames only',70,False,0.125,0.75,1,OUT),
  ('3.1-flash-lite batch, low, frames+audio',70,True,0.125,0.75,1,OUT),
  ('3.1-flash-lite batch, high, frames only',280,False,0.125,0.75,1,OUT),
  ('3.1-flash-lite std, low, frames only',70,False,0.25,1.50,1,OUT),
  ('3.5-flash-lite std, agentic best (12%)',70,False,0.30,2.50,0.12,1500),
  ('3.5-flash-lite std, agentic pessimistic (50%)',70,False,0.30,2.50,0.5,1500),
  ('4-hydrogen batch, low, frames only',70,False,0.75,3.75,1,OUT),
  ('4-hydrogen std, agentic pessimistic (50%)',70,False,1.50,7.50,0.5,1500),
]:
  row=[]
  for L in [1,10,30]:
    t,c=gem(L,pf,audio=au,pin=pin,pout=pout,frac=frac,out=out); row+=[f'{t:,.0f}',f'${c:.2f}']
  print(f'| {name} |'+'|'.join(row)+'|')
print()
# scale run haiku 3000 q
for fr,r in [(32,'768x432'),(64,'768x432'),(64,'512x288'),(64,'1280x720'),(200,'512x288'),(600,'512x288')]:
  t,c=claude_cost('haiku',fr,r,n=3000); print('scale',fr,r,t,f'{c:.2f}')
# thinking sensitivity: low effort adaptive ~300 out tokens
for out in [30,300,1000]:
  t,c=claude_cost('haiku',64,'768x432',out=out); print('haiku out',out,f'{c:.3f}')
  t,c=claude_cost('sonnet',64,'768x432',out=out); print('sonnet out',out,f'{c:.3f}')
# budget-matched codec at token budgets
for B in [2000,8000,32000]:
  for m in ['haiku','sonnet']:
    inp=B+TEXT
    pi,po=((0.10,0.50) if inp<=100000 else (0.5,2.5)) if m=='haiku' else (2,10)
    print('budget',B,m,f'{300*(inp*pi+OUT*po)/1e6*0.5:.3f}')
# caching example 3q/video haiku 64 frames 768
