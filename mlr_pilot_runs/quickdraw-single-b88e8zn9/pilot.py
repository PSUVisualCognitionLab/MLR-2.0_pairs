import os, sys
from pathlib import Path
_repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_repo))
os.chdir(str(_repo))
import hashlib,json,subprocess,os,tempfile
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from MLR_src.mVAE import vae_builder
seed=20261219; rng=np.random.RandomState(seed); torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
path=Path('/home/bwyble/data/quickdraw_npy/full_numpy_bitmap_all_objs.npy'); raw=np.load(str(path),mmap_mode='r',allow_pickle=False); labels=raw[:,-1].copy(); names=Path('quickdraw_config/class_names.txt').read_text().split()
splits={k:[] for k in ('train','validation','test')}; caps=dict(train=256,validation=32,test=32); digests={k:set() for k in splits}
for lab,name in enumerate(names):
 counts=dict.fromkeys(splits,0)
 for j in rng.permutation(np.flatnonzero(labels==lab)):
  row=raw[j,:-1]; h=hashlib.sha256(row.tobytes()).hexdigest(); bucket=int(h[:8],16)%100; k='train' if bucket<80 else ('validation' if bucket<90 else 'test')
  if counts[k]>=caps[k] or h in digests[k] or not row.any(): continue
  splits[k].append((int(j),lab,h));digests[k].add(h);counts[k]+=1
  if counts==caps: break
 assert counts==caps,(name,counts)
assert sum(map(len,digests.values()))==len(set.union(*digests.values()))
print('SPLIT VERIFIED',{k:len(v) for k,v in splits.items()},'zero exact-image overlap',flush=True)
xs={k:torch.from_numpy(np.array(raw[[j for j,_,_ in v],:-1])).float().div(255).reshape(-1,1,28,28).repeat(1,3,1,1).cuda() for k,v in splits.items()}
dim=[12288,256,128,12]; m,_=vae_builder(dim,True);m.cuda();opt=torch.optim.Adam(m.parameters(),lr=0.0008)
def losses(x):
 out,mc,lc,ms,ls=m(x,'cropped',['shape','color']);out=out['recon'] if isinstance(out,dict) else out;out=out.reshape_as(x); reconstruction=(F.binary_cross_entropy(out,x,reduction='none')*(1+4*x)).mean();kl=-0.5*((1+lc-mc.square()-lc.exp()).mean()+(1+ls-ms.square()-ls.exp()).mean());return reconstruction+0.001*kl,reconstruction
@torch.no_grad()
def metric(k):
 m.eval()
 with torch.random.fork_rng(devices=[0]):
  torch.manual_seed(seed+2); return float(torch.stack([losses(b)[1] for b in xs[k].split(32)]).mean())
initial=metric('validation');print('VALIDATION BEFORE',initial,flush=True);m.train(); steps=96
for i in range(steps):
 idx=torch.from_numpy(rng.choice(len(xs['train']),32,replace=False)).cuda();opt.zero_grad(); loss,recon=losses(xs['train'][idx]); assert torch.isfinite(loss).item();loss.backward();opt.step()
 if (i+1)%32==0: print('STEP',i+1,'loss',round(float(loss.detach()),4),flush=True)
val=metric('validation');test=metric('test');assert np.isfinite([initial,val,test]).all()
sha=hashlib.sha256()
with path.open('rb') as f:
 for block in iter(lambda:f.read(4*1024*1024),b''): sha.update(block)
base=Path(__file__).resolve().parent.parent;base.mkdir(exist_ok=True);dest=Path(tempfile.mkdtemp(prefix='quickdraw-single-',dir=str(base)))
meta={'seed':seed,'dataset_path':str(path),'dataset_sha256':sha.hexdigest(),'classes':names,'split_rule':'SHA256 raw bitmap modulo 100, boundaries 80/90, per-class quotas, exact deduplication','rows':splits,'weights':'fresh random','steps':steps,'batch':32,'learning_rate':0.0008,'latent_dims':dim,'git_head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'model_file_sha256':hashlib.sha256(Path('MLR_src/mVAE.py').read_bytes()).hexdigest(),'torch_version':str(torch.__version__),'metrics':{'weighted_validation_bce_before':initial,'weighted_validation_bce_after':val,'weighted_test_bce':test}}
(dest/'split_and_run.json').write_text(json.dumps(meta,indent=2));(dest/'pilot.py').write_text(globals().get('SOURCE') or Path(__file__).read_text());torch.save({'state_dict':m.state_dict(),'dimensions':dim,'labels':None,'pilot_only':True},dest/'checkpoint.pth');assert (dest/'checkpoint.pth').stat().st_size>0 and len(json.loads((dest/'split_and_run.json').read_text())['rows']['test'])==320
print('PILOT COMPLETE',round(initial,4),round(val,4),round(test,4),str(dest),flush=True)