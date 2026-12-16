"""Independent matched training study. Selector never receives true labels."""
import copy, gzip, hashlib, json, math, os, random, struct, time, traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

ROOT=Path(__file__).resolve().parent
SEEDS=[20261215,20261216,20261217]
ARMS=['ce','gce','truncated','reserved','clean_reference_ce']
TRANSITION={9:7,7:5,2:6,4:3,3:4}

def data():
    def read(name):return gzip.decompress((ROOT/'data'/name).read_bytes())
    def image(name,n):
        b=read(name);assert struct.unpack('>4I',b[:16])==(2051,n,28,28)
        return np.frombuffer(b,dtype=np.uint8,offset=16).reshape(n,28,28).copy()
    def label(name,n):
        b=read(name);assert struct.unpack('>2I',b[:8])==(2049,n)
        y=np.frombuffer(b,dtype=np.uint8,offset=8).copy();assert len(y)==n;return y.astype(np.int64)
    return image('train-images-idx3-ubyte.gz',60000),label('train-labels-idx1-ubyte.gz',60000),image('t10k-images-idx3-ubyte.gz',10000),label('t10k-labels-idx1-ubyte.gz',10000)

def split_labels(y,seed):
    rng=np.random.default_rng(seed);train=[];val=[]
    for c in range(10):
        indices=rng.permutation(np.flatnonzero(y==c))[:600 if c==6 else 6000]
        boundary=int(.9*len(indices));train.extend(indices[:boundary]);val.extend(indices[boundary:])
    train=np.sort(train);val=np.sort(val)
    def corrupt(indices,offset):
        u=np.random.default_rng(seed+offset).random(len(indices));out=y[indices].copy()
        for src,dst in TRANSITION.items():out[(y[indices]==src)&(u<.4)]=dst
        return out
    return train,val,corrupt(train,1000),corrupt(val,2000)

def reserve(probabilities,labels,original_indices,enabled):
    keep=np.asarray(probabilities)>.5
    if enabled:
        for label in range(10):
            group=np.flatnonzero(labels==label)
            count=math.ceil(.2*len(group))
            order=group[np.lexsort((original_indices[group],-probabilities[group]))]
            keep[order[:count]]=True
    return keep

def model():
    m=resnet18(weights=None,num_classes=10)
    m.conv1=nn.Conv2d(1,64,3,stride=1,padding=1,bias=False)
    m.maxpool=nn.Identity()
    return m

def loss(logits,labels,arm,weights):
    logp=F.log_softmax(logits,dim=1).gather(1,labels[:,None]).squeeze(1)
    values=-logp if arm in ['ce','clean_reference_ce'] else -torch.expm1(.7*logp)/.7
    return (values*weights).mean()

def inputs(x,ids,device,aug=None):
    batch=x[ids].to(device=device,dtype=torch.float32)[:,None]/255
    if aug is not None:
        batch=F.pad(batch,(4,4,4,4))
        y,xoff,flips=aug
        yy=torch.as_tensor(y,device=device)[:,None,None]+torch.arange(28,device=device)[None,:,None]
        xx=torch.as_tensor(xoff,device=device)[:,None,None]+torch.arange(28,device=device)[None,None,:]
        ii=torch.arange(len(ids),device=device)[:,None,None]
        batch=batch[:,0][ii,yy,xx][:,None]
        flip=torch.as_tensor(flips,device=device)[:,None,None,None]
        batch=torch.where(flip,batch.flip(-1),batch)
    return (batch-.2860)/.3530

@torch.no_grad()
def evaluate(net,x,labels,device,probabilities=False):
    net.eval();out=[];total=0.;correct=0
    for start in range(0,len(x),256):
        ids=np.arange(start,min(start+256,len(x)))
        logits=net(inputs(x,ids,device));y=torch.as_tensor(labels[ids],device=device)
        correct+=int((logits.argmax(1)==y).sum().item());total+=float(F.cross_entropy(logits,y,reduction='sum').item())
        if probabilities:out.extend(logits.softmax(1).gather(1,y[:,None]).squeeze(1).cpu().tolist())
        else:out.extend(logits.argmax(1).cpu().tolist())
    return np.array(out),correct/len(x),total/len(x)

def cpu_state(net):return {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}

def preflight():
    x,y,xt,yt=data();report=[]
    for seed in SEEDS:
        train,val,yn,yv=split_labels(y,seed)
        assert len(train)==49140 and len(val)==5460 and not set(train)&set(val)
        assert np.bincount(y[train]).tolist()==[5400]*6+[540]+[5400]*3
        for ids,noisy in [(train,yn),(val,yv)]:
            for true,no in zip(y[ids],noisy):assert no==true or TRANSITION.get(int(true))==no
        report.append({'seed':seed,'train':len(train),'validation':len(val),'true_train_counts':np.bincount(y[train],minlength=10).tolist(),'observed_train_counts':np.bincount(yn,minlength=10).tolist(),'corrupted_train':int((yn!=y[train]).sum()),'train_indices_sha256':hashlib.sha256(train.tobytes()).hexdigest(),'val_indices_sha256':hashlib.sha256(val.tobytes()).hexdigest(),'noisy_train_sha256':hashlib.sha256(yn.tobytes()).hexdigest(),'noisy_val_sha256':hashlib.sha256(yv.tobytes()).hexdigest()})
    # Tie handling and per-label floor independently enumerated.
    labels=np.repeat(np.arange(10),11);idx=np.arange(110)[::-1];p=np.full(110,.1)
    kept=reserve(p,labels,idx,True)
    for label in range(10):assert sorted(idx[(labels==label)&kept])==sorted(idx[labels==label])[:3]
    assert not reserve(p,labels,idx,False).any()
    z=torch.tensor([[.2,-.5,1.1]],dtype=torch.float64,requires_grad=True);target=torch.tensor([1]);l=loss(z,target,'gce',torch.ones(1));l.backward()
    probabilities=z.detach().softmax(1);expected=probabilities.clone();expected[0,1]-=1;expected*=probabilities[0,1]**.7
    assert torch.allclose(z.grad,expected,atol=1e-12)
    assert abs(l.item()-(1-float(probabilities[0,1])**.7)/.7)<1e-12
    return report

def main():
    out=ROOT/'results';out.mkdir(exist_ok=True)
    if (out/'started.json').exists():raise RuntimeError('Existing run: inspect before resuming; no automatic restart')
    checks=preflight();device='mps' if torch.backends.mps.is_available() else 'cpu'
    torch.set_num_threads(4)
    # Zero-input platform smoke; not a benchmark prediction or data-derived result.
    smoke=model().to(device);value=smoke(torch.zeros(2,1,28,28,device=device)).sum();value.backward();del smoke,value
    if device=='mps':torch.mps.synchronize();torch.mps.empty_cache()
    (out/'preflight.json').write_text(json.dumps(checks,indent=2)+'\n')
    (out/'started.json').write_text(json.dumps({'device':device,'seeds':SEEDS,'arms':ARMS,'epochs':120,'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())},indent=2)+'\n')
    raw,y,rawtest,ytest=data();xall=torch.from_numpy(raw);xtest=torch.from_numpy(rawtest)
    for seed in SEEDS:
        train,val,noisy,noisyval=split_labels(y,seed);xtrain=xall[train];xval=xall[val]
        torch.manual_seed(seed);initial=cpu_state(model())
        for arm in ARMS:
            start=time.monotonic();torch.manual_seed(seed);net=model().to(device);net.load_state_dict(initial)
            probe=model().to(device);optimizer=torch.optim.SGD(net.parameters(),lr=.01,momentum=.9,weight_decay=1e-4)
            best=-1.;best_state=copy.deepcopy(initial);best_epoch=0;keep=np.ones(len(train),dtype=bool)
            labels=y[train] if arm=='clean_reference_ce' else noisy;validation=y[val] if arm=='clean_reference_ce' else noisyval
            run=out/f'{seed}-{arm}';run.mkdir();checkpoint=ROOT/'checkpoints'/f'{seed}-{arm}.pt';checkpoint.parent.mkdir(exist_ok=True)
            for epoch in range(1,121):
                if epoch in (41,81):
                    for group in optimizer.param_groups:group['lr']*=.1
                if arm in ('truncated','reserved') and epoch>=41 and (epoch-41)%10==0:
                    probe.load_state_dict(best_state);prob,_,_=evaluate(probe,xtrain,labels,device,True)
                    keep=reserve(prob,labels,train,arm=='reserved')
                    audit={'epoch':epoch,'probe_epoch':best_epoch,'retained':int(keep.sum()),'by_observed':np.bincount(labels[keep],minlength=10).tolist(),'by_true':np.bincount(y[train][keep],minlength=10).tolist(),'retained_clean':int((keep&(labels==y[train])).sum()),'retained_noisy':int((keep&(labels!=y[train])).sum()),'mask_sha256':hashlib.sha256(keep.tobytes()).hexdigest()}
                    np.savez_compressed(run/f'prune-{epoch}.npz',probabilities=prob,keep=keep,labels=labels,original_indices=train)
                    with (run/'pruning.jsonl').open('a') as f:f.write(json.dumps(audit)+'\n')
                rng=np.random.default_rng(seed*1000+epoch);order=rng.permutation(len(train));crop_y=rng.integers(0,9,len(train));crop_x=rng.integers(0,9,len(train));flips=rng.random(len(train))<.5
                net.train();running=0.;correct=0
                for startbatch in range(0,len(train),128):
                    stop=min(startbatch+128,len(train));ids=order[startbatch:stop];batch=inputs(xtrain,ids,device,(crop_y[startbatch:stop],crop_x[startbatch:stop],flips[startbatch:stop]))
                    target=torch.as_tensor(labels[ids],device=device);weight=torch.as_tensor(keep[ids],dtype=torch.float32,device=device)
                    optimizer.zero_grad(set_to_none=True);logits=net(batch);value=loss(logits,target,arm,weight)
                    if not torch.isfinite(value):raise RuntimeError(f'Nonfinite loss {seed} {arm} {epoch}')
                    value.backward();optimizer.step();running+=float(value.item())*len(ids);correct+=int((logits.argmax(1)==target).sum().item())
                _,va,vl=evaluate(net,xval,validation,device)
                if va>best:best=va;best_state=cpu_state(net);best_epoch=epoch
                record={'epoch':epoch,'train_loss':running/len(train),'train_accuracy_observed':correct/len(train),'validation_accuracy_observed':va,'validation_ce_observed':vl,'retained':int(keep.sum()),'lr':optimizer.param_groups[0]['lr'],'elapsed_seconds':time.monotonic()-start}
                with (run/'epochs.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
                state={'model':cpu_state(net),'optimizer':optimizer.state_dict(),'best_state':best_state,'best_epoch':best_epoch,'best_validation':best,'keep':keep,'epoch':epoch,'seed':seed,'arm':arm,'torch_rng':torch.get_rng_state(),'numpy_rng':rng.bit_generator.state}
                temp=checkpoint.with_suffix('.tmp');torch.save(state,temp);os.replace(temp,checkpoint)
                print(json.dumps({'seed':seed,'arm':arm,'epoch':epoch,'epochs':120,'elapsed_seconds':record['elapsed_seconds']}),flush=True)
            # Test first becomes visible after this run's fixed last epoch.
            predictions,accuracy,ce=evaluate(net,xtest,ytest,device)
            np.savez_compressed(run/'test-predictions.npz',predictions=predictions,truth=ytest)
            confusion=np.zeros((10,10),dtype=np.int64);np.add.at(confusion,(ytest,predictions),1)
            summary={'seed':seed,'arm':arm,'epoch':120,'test_accuracy':accuracy,'test_ce':ce,'confusion':confusion.tolist(),'recall':(confusion.diagonal()/confusion.sum(1)).tolist(),'elapsed_seconds':time.monotonic()-start}
            (run/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
            del net,probe,optimizer,best_state,state
            if device=='mps':torch.mps.empty_cache()
    (out/'terminal.json').write_text(json.dumps({'completed_runs':15,'epochs_per_run':120,'finished_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())},indent=2)+'\n')

if __name__=='__main__':
    try:main()
    except Exception:
        p=ROOT/'results';p.mkdir(exist_ok=True)
        with (p/'FIRST_FAILURE.txt').open('x') as f:f.write(traceback.format_exc())
        raise
