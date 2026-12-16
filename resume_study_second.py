"""Continue the second interruption at reserved epoch24; skip eight complete arms."""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import torch
import study as base

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'

def inventory():
    expected=json.loads((ROOT/'RECOVERY_PREFLIGHT.json').read_text())
    assert hashlib.sha256((ROOT/'study.py').read_bytes()).hexdigest()==expected['study_py_sha256']
    for package,version in expected['environment_versions_exact'].items():assert importlib.metadata.version(package)==version,(package,'environment drift')
    frozen=json.loads((ROOT/'DATA_FREEZE.json').read_text())
    for name,entry in frozen['files'].items():assert hashlib.sha256((ROOT/'data'/name).read_bytes()).hexdigest()==entry['sha256']
    second=json.loads((ROOT/'RECOVERY2_PREFLIGHT.json').read_text())
    assert hashlib.sha256((ROOT/second['checkpoint']).read_bytes()).hexdigest()==second['sha256'], 'Checkpoint changed after recovery preflight'
    assert not (OUT/'terminal.json').exists()
    runs=[]
    for seed in base.SEEDS:
        for arm in base.ARMS:
            folder=OUT/f'{seed}-{arm}'
            epochs=folder/'epochs.jsonl'
            records=epochs.read_text().splitlines() if epochs.exists() else []
            numbers=[json.loads(line)['epoch'] for line in records]
            assert numbers==list(range(1,len(numbers)+1)),folder
            prediction=(folder/'test-predictions.npz').exists();summary=(folder/'summary.json').exists()
            assert prediction==summary,(folder,'partial finalization requires separate review')
            complete=prediction and summary
            if complete:assert len(numbers)==120
            elif numbers:
                checkpoint=torch.load(ROOT/'checkpoints'/f'{seed}-{arm}.pt',map_location='cpu',weights_only=False)
                assert (checkpoint['seed'],checkpoint['arm'],checkpoint['epoch'])==(seed,arm,len(numbers))
                assert len(numbers)<120
            else:assert not folder.exists() and not (ROOT/'checkpoints'/f'{seed}-{arm}.pt').exists()
            runs.append({'seed':seed,'arm':arm,'epochs':len(numbers),'complete':complete})
    assert sum(r['complete'] for r in runs)==8
    assert [(r['seed'],r['arm'],r['epochs']) for r in runs if r['epochs'] and not r['complete']]==[(20261216,'reserved',23)]
    return runs

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check-only',action='store_true');args=parser.parse_args()
    runs=inventory()
    if args.check_only:
        print(json.dumps({'passed':True,'completed_arms_skipped':8,'resume_seed':20261216,'resume_arm':'reserved','next_epoch':24,'new_arms_after_resume':6,'inference_performed':False}));return
    assert not (OUT/'RECOVERY2_STARTED.json').exists(),'Existing recovery attempt: inspect before any continuation'
    assert json.loads((OUT/'started.json').read_text())['device']=='mps'
    assert torch.backends.mps.is_available(),'Original MPS device is unavailable; no fallback'
    torch.set_num_threads(4)
    assert base.preflight()==json.loads((ROOT/'DATA_FREEZE.json').read_text())['split_preflight']
    preserved=ROOT/'recovery2-before'
    preserved.mkdir(exist_ok=False)
    checkpoint_path=ROOT/'checkpoints/20261216-reserved.pt'
    shutil.copy2(checkpoint_path,preserved/'20261216-reserved.pt')
    shutil.copy2(OUT/'20261216-reserved/epochs.jsonl',preserved/'20261216-reserved-epochs.jsonl')
    before={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.rglob('*')) if p.is_file()}
    (preserved/'existing-output-hashes.json').write_text(json.dumps(before,indent=2)+'\n')
    started={'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'checkpoint_sha256':hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),'resume_seed':20261216,'resume_arm':'reserved','next_epoch':24,'completed_arms_skipped':8,'original_study_unchanged':True,'elapsed_note':'Active elapsed seconds continue from the previous epoch receipt; downtime and discarded partial-epoch work are not counted.'}
    (OUT/'RECOVERY2_STARTED.json').write_text(json.dumps(started,indent=2)+'\n')
    device='mps';raw,y,rawtest,ytest=base.data();xall=torch.from_numpy(raw);xtest=torch.from_numpy(rawtest)
    lookup={(r['seed'],r['arm']):r for r in runs}
    for seed in base.SEEDS:
        if all(lookup[(seed,arm)]['complete'] for arm in base.ARMS):continue
        train,val,noisy,noisyval=base.split_labels(y,seed);xtrain=xall[train];xval=xall[val]
        torch.manual_seed(seed);initial=base.cpu_state(base.model())
        for arm in base.ARMS:
            previous=lookup[(seed,arm)]
            if previous['complete']:continue
            torch.manual_seed(seed);net=base.model().to(device);net.load_state_dict(initial)
            probe=base.model().to(device);optimizer=torch.optim.SGD(net.parameters(),lr=.01,momentum=.9,weight_decay=1e-4)
            labels=y[train] if arm=='clean_reference_ce' else noisy;validation=y[val] if arm=='clean_reference_ce' else noisyval
            run=OUT/f'{seed}-{arm}';checkpoint=ROOT/'checkpoints'/f'{seed}-{arm}.pt'
            if previous['epochs']:
                state=torch.load(checkpoint,map_location='cpu',weights_only=False)
                net.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
                best_state=state['best_state'];best_epoch=state['best_epoch'];best=state['best_validation'];keep=state['keep'].copy()
                torch.set_rng_state(state['torch_rng'])
                restored_rng=np.random.default_rng();restored_rng.bit_generator.state=state['numpy_rng']
                last=json.loads((run/'epochs.jsonl').read_text().splitlines()[-1]);start=time.monotonic()-last['elapsed_seconds'];first_epoch=state['epoch']+1
                print(json.dumps({'event':'exact_checkpoint_loaded','seed':seed,'arm':arm,'next_epoch':first_epoch}),flush=True)
            else:
                run.mkdir(exist_ok=False);best=-1.;best_state=copy.deepcopy(initial);best_epoch=0;keep=np.ones(len(train),dtype=bool);start=time.monotonic();first_epoch=1
            for epoch in range(first_epoch,121):
                if epoch in (41,81):
                    for group in optimizer.param_groups:group['lr']*=.1
                if arm in ('truncated','reserved') and epoch>=41 and (epoch-41)%10==0:
                    probe.load_state_dict(best_state);prob,_,_=base.evaluate(probe,xtrain,labels,device,True)
                    keep=base.reserve(prob,labels,train,arm=='reserved')
                    audit={'epoch':epoch,'probe_epoch':best_epoch,'retained':int(keep.sum()),'by_observed':np.bincount(labels[keep],minlength=10).tolist(),'by_true':np.bincount(y[train][keep],minlength=10).tolist(),'retained_clean':int((keep&(labels==y[train])).sum()),'retained_noisy':int((keep&(labels!=y[train])).sum()),'mask_sha256':hashlib.sha256(keep.tobytes()).hexdigest()}
                    np.savez_compressed(run/f'prune-{epoch}.npz',probabilities=prob,keep=keep,labels=labels,original_indices=train)
                    with (run/'pruning.jsonl').open('a') as f:f.write(json.dumps(audit)+'\n')
                # The frozen runner derives each epoch's augmentation RNG from seed/epoch.
                rng=np.random.default_rng(seed*1000+epoch);order=rng.permutation(len(train));crop_y=rng.integers(0,9,len(train));crop_x=rng.integers(0,9,len(train));flips=rng.random(len(train))<.5
                net.train();running=0.;correct=0
                for startbatch in range(0,len(train),128):
                    stop=min(startbatch+128,len(train));ids=order[startbatch:stop];batch=base.inputs(xtrain,ids,device,(crop_y[startbatch:stop],crop_x[startbatch:stop],flips[startbatch:stop]))
                    target=torch.as_tensor(labels[ids],device=device);weight=torch.as_tensor(keep[ids],dtype=torch.float32,device=device)
                    optimizer.zero_grad(set_to_none=True);logits=net(batch);value=base.loss(logits,target,arm,weight)
                    if not torch.isfinite(value):raise RuntimeError(f'Nonfinite loss {seed} {arm} {epoch}')
                    value.backward();optimizer.step();running+=float(value.item())*len(ids);correct+=int((logits.argmax(1)==target).sum().item())
                _,va,vl=base.evaluate(net,xval,validation,device)
                if va>best:best=va;best_state=base.cpu_state(net);best_epoch=epoch
                record={'epoch':epoch,'train_loss':running/len(train),'train_accuracy_observed':correct/len(train),'validation_accuracy_observed':va,'validation_ce_observed':vl,'retained':int(keep.sum()),'lr':optimizer.param_groups[0]['lr'],'elapsed_seconds':time.monotonic()-start}
                with (run/'epochs.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
                state={'model':base.cpu_state(net),'optimizer':optimizer.state_dict(),'best_state':best_state,'best_epoch':best_epoch,'best_validation':best,'keep':keep,'epoch':epoch,'seed':seed,'arm':arm,'torch_rng':torch.get_rng_state(),'numpy_rng':rng.bit_generator.state}
                temp=checkpoint.with_suffix('.tmp');torch.save(state,temp);os.replace(temp,checkpoint)
                print(json.dumps({'seed':seed,'arm':arm,'epoch':epoch,'epochs':120,'elapsed_seconds':record['elapsed_seconds']}),flush=True)
            predictions,accuracy,ce=base.evaluate(net,xtest,ytest,device)
            np.savez_compressed(run/'test-predictions.npz',predictions=predictions,truth=ytest)
            confusion=np.zeros((10,10),dtype=np.int64);np.add.at(confusion,(ytest,predictions),1)
            summary={'seed':seed,'arm':arm,'epoch':120,'test_accuracy':accuracy,'test_ce':ce,'confusion':confusion.tolist(),'recall':(confusion.diagonal()/confusion.sum(1)).tolist(),'elapsed_seconds':time.monotonic()-start}
            (run/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
            del net,probe,optimizer,best_state,state
            torch.mps.empty_cache()
    (OUT/'terminal.json').write_text(json.dumps({'completed_runs':15,'epochs_per_run':120,'finished_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'continued_from_preserved_checkpoint':True},indent=2)+'\n')

if __name__=='__main__':
    try:main()
    except Exception:
        if '--check-only' not in os.sys.argv:
            with (OUT/'FIRST_RECOVERY2_FAILURE.txt').open('x') as failure:failure.write(traceback.format_exc())
        raise
