import os, sys
from pathlib import Path
_repo = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_repo))
os.chdir(str(_repo))
import csv,hashlib,json,tempfile
from pathlib import Path
import numpy as np,torch
from torch.nn.functional import cosine_similarity as cos
from MLR_src.mVAE import vae_builder
from MLR_src.BP_functions import BPTokens_storage,BPTokens_retrieveByToken
p=Path(__file__).resolve().parents[1]; meta=json.loads((p/'split_and_run.json').read_text()); path=Path(meta['dataset_path']); raw=np.load(str(path),mmap_mode='r',allow_pickle=False); rows=meta['rows']['test']; assert len(rows)==320
sha=hashlib.sha256()
with path.open('rb') as fp:
 for block in iter(lambda:fp.read(4194304),b''):sha.update(block)
assert sha.hexdigest()==meta['dataset_sha256'];assert hashlib.sha256(Path('MLR_src/mVAE.py').read_bytes()).hexdigest()==meta['model_file_sha256']; tr={r[2] for k in ('train','validation') for r in meta['rows'][k]};assert all(h not in tr and h==hashlib.sha256(raw[j,:-1].tobytes()).hexdigest() and raw[j,-1]==lab for j,lab,h in rows)
ck=torch.load(p/'checkpoint.pth',map_location='cpu',weights_only=True);torch.set_grad_enabled(False);torch.manual_seed(42);m,_=vae_builder(ck['dimensions'],True);m.load_state_dict(ck['state_dict']);m.cuda().eval()
x=torch.from_numpy(np.array(raw[[r[0] for r in rows],:-1])).float().div(255).reshape(-1,1,28,28).repeat(1,3,1,1).cuda(); z=torch.cat([m(b,'cropped')[3] for b in x.split(32)]);assert torch.isfinite(z).all()
by={lab:[i for i,r in enumerate(rows) if r[1]==lab] for lab in sorted(set(r[1] for r in rows))};assert all(len(v)==32 for v in by.values()); assert len(by)==10

from torch.nn.functional import normalize
loads=(1,2,4,8)
u=normalize(z,dim=1)
sim=(u@u.T).cpu().numpy()
assert np.isfinite(sim).all()
labels=[r[1] for r in rows]; categories=sorted(by)
scores=[]
for li,lab in enumerate(categories):
 ids=by[lab]
 for j,i in enumerate(ids):
  easy=ids[(j+1)%len(ids)]
  hard=max((k for k in ids if k!=i), key=lambda k:sim[i,k])
  others=[by[categories[(li+d)%len(categories)]][j] for d in range(1,8)]
  assert len(set([i]+others))==8 and hard not in others and easy not in others
  for n in (0,)+loads:
   if n==0: r=z[i:i+1]
   else:
    torch.manual_seed(7300+i)
    v=z[[i]+others[:n-1]]
    acts={'shape':[v,1]}
    bank,tokens=BPTokens_storage(2500,1000,acts,n,1)
    r=BPTokens_retrieveByToken(2500,1000,bank,tokens,acts,n,1)['shape'][:1]
   assert r.shape==z[i:i+1].shape and torch.isfinite(r).all()
   t=cos(r,z[i:i+1]).item()
   for rule,f in [('cyclic',easy),('nearest',hard)]:
    s=cos(r,z[f:f+1]).item()
    scores.append((n,rule,rows[i][0],rows[f][0],lab,':'.join(str(rows[k][0]) for k in others[:max(n-1,0)]),t,s,t-s))
report={}
for n in (0,)+loads:
 report[n]={}
 for rule in ('cyclic','nearest'):
  y=np.array([s[6:] for s in scores if s[:2]==(n,rule)])
  gap=y[:,2]; assert len(gap)==320 and np.isfinite(y).all()
  report[n][rule]={'correct':int((gap>1e-6).sum()),'total':len(gap),'ties':int((abs(gap)<=1e-6).sum()),'target':float(y[:,0].mean()),'foil':float(y[:,1].mean()),'margin':float(gap.mean())}
 print('LOAD',n,json.dumps(report[n]),flush=True)

old_dir=p/'load-1-2-4-8-a5o9xy6w'
old_meta=json.loads((old_dir/'summary.json').read_text()); assert old_meta['neurons_per_token']==375
with (old_dir/'trials.csv').open(newline='') as fp:
 base=list(csv.reader(fp))[1:]
assert len(base)==len(scores)==3200
assert all(tuple(row[:6])==tuple(map(str,trial[:6])) for row,trial in zip(base,scores))
assert all(abs(float(row[8])-trial[8])<1e-6 for row,trial in zip(base,scores) if trial[0]==0)
for n in loads:
 for rule in ('cyclic','nearest'):
  b=old_meta['results'][str(n)][rule]; c=report[n][rule]
  print('MATCHED',n,rule,'15%',b['correct'],round(b['margin'],4),'40%',c['correct'],round(c['margin'],4),'target',round(c['target'],4),'ties',c['ties'],flush=True)
out=Path(tempfile.mkdtemp(prefix='load-1-2-4-8-p40-',dir=str(p)))
with (out/'trials.csv').open('x',newline='') as fp:
 w=csv.writer(fp); w.writerow(['load','foil_rule','target_row','foil_row','class_id','other_rows','target_cosine','foil_cosine','margin']); w.writerows(scores)
(out/'summary.json').write_text(json.dumps({'results':report,'targets':320,'pool_size':2500,'neurons_per_token':1000,'design':'fixed target and foils across loads; nested distinct-category distractors; target retrieved from first token; nearest foil preselected by frozen shape cosine; load 0 is direct-code control; matched 40 percent rerun of archived 15 percent load experiment'},indent=2))
(out/'evaluate_load.py').write_text(globals().get('SOURCE') or Path(__file__).read_text())
assert len((out/'trials.csv').read_text().splitlines())==3201 and json.loads((out/'summary.json').read_text())['targets']==320
print('LOAD TEST SAVED',out,flush=True)
