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
scores=[]
for lab,ids in by.items():
 for j,i in enumerate(ids):
  foil=ids[(j+1)%len(ids)]; dist=by[(lab+1)%len(by)][j]; assert i!=foil and rows[i][1]==rows[foil][1]!=rows[dist][1]
  for n in (0,1,2):
   if n==0: r=z[i:i+1]
   else:
    torch.manual_seed(7300+i); v=z[i:i+1] if n==1 else torch.stack((z[i],z[dist])); d={'shape':[v,1]};bank,tok=BPTokens_storage(2500,375,d,n,1);r=BPTokens_retrieveByToken(2500,375,bank,tok,d,n,1)['shape'][0:1]
   assert torch.isfinite(r).all();t=cos(r,z[i:i+1]).item();f=cos(r,z[foil:foil+1]).item();scores.append((rows[i][0],rows[foil][0],rows[dist][0] if n==2 else -1,lab,n,t,f,t-f))
m={}
for n in (0,1,2):
 ar=np.array([s[5:] for s in scores if s[4]==n]);g=ar[:,2];m[n]={'correct':int((g>1e-6).sum()),'ties':int((abs(g)<=1e-6).sum()),'total':len(g),'mean_target_cosine':float(ar[:,0].mean()),'mean_foil_cosine':float(ar[:,1].mean()),'mean_margin':float(g.mean())};print('HELDOUT LOAD',n,m[n],flush=True)
d=Path(tempfile.mkdtemp(prefix='heldout-token-',dir=str(p)))
with (d/'trials.csv').open('w',newline='') as fp:
 w=csv.writer(fp);w.writerow(['target_row','foil_row','distractor_row','target_category','tokens','target_cosine','foil_cosine','margin']);w.writerows(scores)
(d/'summary.json').write_text(json.dumps({'counts_and_scores':m,'pool_size':2500,'neurons_per_token':375,'checkpoint':'../checkpoint.pth','split':'../split_and_run.json','code':'cropped shape posterior mean','foil_rule':'cyclic next drawing within category'},indent=2));(d/'evaluate.py').write_text(globals().get('SOURCE') or Path(__file__).read_text()); assert len((d/'trials.csv').read_text().splitlines())==961;print('HELDOUT SAVED',d,flush=True)