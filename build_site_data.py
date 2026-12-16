"""Publish saved aggregate evidence, never checkpoint weights or a fitted browser model."""
from pathlib import Path
import hashlib,json,gzip
import numpy as np
R=Path(__file__).resolve().parent
seal=json.loads((R/'SCIENCE_SEALS.json').read_text())
for n,h in seal['files'].items():assert hashlib.sha256((R/n).read_bytes()).hexdigest()==h,n
a=json.loads((R/'analysis.json').read_text());runs=[]
for row in a['runs']:
 folder=R/'results'/f"{row['seed']}-{row['arm']}"
 curves=[json.loads(line) for line in (folder/'epochs.jsonl').read_text().splitlines()]
 assert len(curves)==120
 runs.append({**row,'epochs':curves})
traintruth=np.frombuffer(gzip.decompress((R/'data/train-labels-idx1-ubyte.gz').read_bytes())[8:],dtype=np.uint8)
for event in a['pruning_events']:
 folder=R/'results'/f"{event['seed']}-{event['arm']}"
 z=np.load(folder/f"prune-{event['epoch']}.npz",allow_pickle=False)
 event['total_by_observed']=np.bincount(z['labels'],minlength=10).tolist()
 event['total_by_true']=np.bincount(traintruth[z['original_indices']],minlength=10).tolist()
out={'name':'Label Reserve','classes':['T-shirt/top','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Ankle boot'],'arms':['ce','gce','truncated','reserved','clean_reference_ce'],'seeds':[20261215,20261216,20261217],'primary':a['primary'],'runs':runs,'pruning_events':a['pruning_events'],'evidence_sha256':hashlib.sha256((R/'analysis.json').read_bytes()).hexdigest(),'limits':['Three seeds; the primary interval includes zero.','Noisy full-data cross-entropy has higher Shirt recall in all three seeds.','Authored imbalance and synthetic corruption, not medical data or a paper-table reproduction.','Observed labels and true classes differ; true labels are used only for post-run audit.','Clean-reference CE uses clean labels and is an oracle reference.','Saved results only; changing a view does not retrain or predict a new accuracy.']}
s=R/'site';s.mkdir(exist_ok=True);p=s/'evidence.json';p.write_text(json.dumps(out,separators=(',',':'))+'\n');(s/'integrity.js').write_text('export const evidenceHash='+json.dumps(hashlib.sha256(p.read_bytes()).hexdigest())+';\n');print(json.dumps({'runs':len(runs),'epoch_records':sum(len(r['epochs']) for r in runs),'pruning_events':len(out['pruning_events']),'bytes':p.stat().st_size,'all119_science_seals_unchanged':True}))
