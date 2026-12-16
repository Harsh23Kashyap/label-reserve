"""Bind every website run, curve and pruning count to the preserved study."""
from pathlib import Path
import hashlib,json
R=Path(__file__).resolve().parent
read=lambda p:json.loads((R/p).read_text())
for n,h in read('SCIENCE_SEALS.json')['files'].items():assert hashlib.sha256((R/n).read_bytes()).hexdigest()==h,n
a=read('analysis.json');d=read('site/evidence.json')
assert len(d['runs'])==15 and len(d['pruning_events'])==48
assert d['primary']==a['primary']
assert d['evidence_sha256']==hashlib.sha256((R/'analysis.json').read_bytes()).hexdigest()
for source,public in zip(a['runs'],d['runs']):
 assert {k:public[k] for k in source}==source
 curve=[json.loads(line) for line in (R/'results'/f"{source['seed']}-{source['arm']}"/'epochs.jsonl').read_text().splitlines()]
 assert public['epochs']==curve and len(curve)==120
for source,public in zip(a['pruning_events'],d['pruning_events']):
 assert {k:public[k] for k in source}==source
 for view in ('true','observed'):
  assert len(public['total_by_'+view])==10 and sum(public['total_by_'+view])==49140
  assert all(0<=kept<=total for kept,total in zip(public['by_'+view],public['total_by_'+view]))
 assert sum(public['by_true'])==sum(public['by_observed'])==public['retained']
 assert public['retained_clean']+public['retained_noisy']==public['retained']
assert len(d['classes'])==10 and set(d['arms'])=={r['arm'] for r in a['runs']}
expected=json.loads((R/'site/integrity.js').read_text().removeprefix('export const evidenceHash=').strip().removesuffix(';'))
assert expected==hashlib.sha256((R/'site/evidence.json').read_bytes()).hexdigest()
assert abs(d['primary']['mean']-.074)<1e-12 and d['primary']['t95'][0]<0<d['primary']['t95'][1]
print(json.dumps({'science_seals':119,'runs':15,'epoch_records':1800,'pruning_events':48,'class_retention_cells':960,'state':'passed','denominator_source':'Original IDX and saved-pruning verification in qa/postrun-independent.json; see seals'}))
