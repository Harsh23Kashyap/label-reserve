"""Additional saved-evidence checks without importing the training runner."""
from pathlib import Path
from decimal import Decimal,localcontext
import gzip,hashlib,json,struct
import numpy as np
R=Path(__file__).resolve().parent
truthraw=gzip.decompress((R/'data/train-labels-idx1-ubyte.gz').read_bytes());magic,count=struct.unpack('>II',truthraw[:8]);assert(magic,count)==(2049,60000)
traintruth=np.frombuffer(truthraw[8:],dtype=np.uint8)
testraw=gzip.decompress((R/'data/t10k-labels-idx1-ubyte.gz').read_bytes());assert struct.unpack('>II',testraw[:8])==(2049,10000);testtruth=np.frombuffer(testraw[8:],dtype=np.uint8)
a=json.loads((R/'analysis.json').read_text());lookup={};prunes=0
for row in a['runs']:
 seed,arm=row['seed'],row['arm'];folder=R/'results'/f'{seed}-{arm}';p=np.load(folder/'test-predictions.npz',allow_pickle=False);assert np.array_equal(p['truth'],testtruth)
 shirt=testtruth==6;correct=int((p['predictions'][shirt]==6).sum());lookup[seed,arm]=Decimal(correct)/Decimal(1000)
 if arm not in ('truncated','reserved'):continue
 for line in (folder/'pruning.jsonl').read_text().splitlines():
  event=json.loads(line);z=np.load(folder/f"prune-{event['epoch']}.npz",allow_pickle=False);idx=z['original_indices'];mask=z['keep'];labels=z['labels'];true=traintruth[idx]
  assert len(idx)==49140 and len(set(idx.tolist()))==49140
  assert int((true==6).sum())==540
  assert np.bincount(labels[mask],minlength=10).tolist()==event['by_observed']
  assert np.bincount(true[mask],minlength=10).tolist()==event['by_true']
  assert int((mask&(labels==true)).sum())==event['retained_clean']
  assert int((mask&(labels!=true)).sum())==event['retained_noisy']
  assert len(z['probabilities'])==len(idx) and np.isfinite(z['probabilities']).all()
  prunes+=1
with localcontext() as ctx:
 ctx.prec=40
 diffs=[lookup[s,'reserved']-lookup[s,'truncated'] for s in (20261215,20261216,20261217)];mean=sum(diffs)/3;variance=sum((x-mean)**2 for x in diffs)/2;half=Decimal('4.3026527299')*(variance/3).sqrt()
 assert abs(float(mean)-a['primary']['mean'])<1e-12
 assert all(abs(float(x)-y)<1e-12 for x,y in zip((mean-half,mean+half),a['primary']['t95']))
 out={'passed':True,'prediction_truth_arrays_matched_to_original_idx':15,'pruning_true_observed_clean_noisy_counts':prunes,'primary_decimal_differences':[str(v) for v in diffs],'mean':str(mean),'t95':[str(mean-half),str(mean+half)],'training_imported_or_executed':False,'analysis_sha256':hashlib.sha256((R/'analysis.json').read_bytes()).hexdigest()}
p=R/'qa/postrun-independent.json';assert not p.exists();p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
