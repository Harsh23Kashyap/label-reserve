"""Terminal-only independent aggregation of saved predictions and mask receipts."""
import hashlib,json,math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
seeds=[20261215,20261216,20261217]
arms=['ce','gce','truncated','reserved','clean_reference_ce']
results=ROOT/'results'
assert json.loads((results/'terminal.json').read_text())['completed_runs']==15,'No partial study analysis'
assert not (results/'FIRST_FAILURE.txt').exists(),'Failure requires explicit review'
source=json.loads((ROOT/'DATA_FREEZE.json').read_text())
for name,entry in source['files'].items():assert hashlib.sha256((ROOT/'data'/name).read_bytes()).hexdigest()==entry['sha256']
rows=[];audits=[]
for seed in seeds:
 for arm in arms:
  p=results/f'{seed}-{arm}'
  epochs=[json.loads(s) for s in (p/'epochs.jsonl').read_text().splitlines()]
  assert [e['epoch'] for e in epochs]==list(range(1,121))
  raw=np.load(p/'test-predictions.npz',allow_pickle=False);truth=raw['truth'];pred=raw['predictions']
  assert truth.shape==pred.shape==(10000,) and np.bincount(truth,minlength=10).tolist()==[1000]*10
  assert ((pred>=0)&(pred<10)).all()
  matrix=[[0]*10 for _ in range(10)]
  for a,b in zip(truth,pred):matrix[int(a)][int(b)]+=1
  recall=[matrix[c][c]/sum(matrix[c]) for c in range(10)]
  summary=json.loads((p/'summary.json').read_text());assert matrix==summary['confusion'] and recall==summary['recall'];accuracy=sum(matrix[c][c] for c in range(10))/10000;assert accuracy==summary['test_accuracy']
  rows.append({'seed':seed,'arm':arm,'accuracy':accuracy,'macro_recall':sum(recall)/10,'shirt_recall':recall[6],'class_recall':recall,'confusion':matrix})
  if arm in ('truncated','reserved'):
   events=[json.loads(s) for s in (p/'pruning.jsonl').read_text().splitlines()]
   assert [e['epoch'] for e in events]==list(range(41,112,10))
   for event in events:
    n=np.load(p/f"prune-{event['epoch']}.npz",allow_pickle=False);scores=n['probabilities'];labels=n['labels'];idx=n['original_indices'];kept=n['keep']
    expected=[score>.5 for score in scores]
    if arm=='reserved':
     for label in range(10):
      group=[i for i in range(len(labels)) if labels[i]==label]
      ordered=sorted(group,key=lambda i:(-scores[i],idx[i]))
      for i in ordered[:math.ceil(.2*len(group))]:expected[i]=True
    assert np.array_equal(kept,expected)
    assert int(kept.sum())==event['retained']
    assert hashlib.sha256(kept.tobytes()).hexdigest()==event['mask_sha256']
    before=[e for e in epochs if e['epoch']<event['epoch']]
    best=max(before,key=lambda e:e['validation_accuracy_observed'])
    assert event['probe_epoch']==best['epoch']
    audits.append({'seed':seed,'arm':arm,**event})
lookup={(r['seed'],r['arm']):r for r in rows}
differences=[lookup[s,'reserved']['shirt_recall']-lookup[s,'truncated']['shirt_recall'] for s in seeds]
mean=sum(differences)/3;sd=math.sqrt(sum((x-mean)**2 for x in differences)/2);half=4.3026527299*sd/math.sqrt(3)
out={'runs':rows,'pruning_events':audits,'primary':{'paired_differences':differences,'mean':mean,'range':[min(differences),max(differences)],'t95':[mean-half,mean+half],'scope':'Three seeds, conditional benchmark and synthetic corruption; not population/clinical inference'}}
(ROOT/'analysis.json').write_text(json.dumps(out,indent=2)+'\n')
print('All15 terminal runs,48 pruning events, saved predictions and primary arithmetic independently checked.')
