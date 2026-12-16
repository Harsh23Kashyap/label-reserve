"""Independent selector and loss oracles; no benchmark model predictions."""
import math,json
from pathlib import Path
import numpy as np
import torch
from study import reserve,loss

rng=np.random.default_rng(439221)
for trial in range(500):
    n=100+trial%37
    labels=rng.integers(0,10,n);prob=np.round(rng.random(n),2);ids=rng.permutation(n)+5000
    expected=prob>.5
    for c in range(10):
        members=[i for i in range(n) if labels[i]==c]
        ordered=sorted(members,key=lambda i:(-prob[i],ids[i]))
        for i in ordered[:math.ceil(len(members)/5)]:expected[i]=True
    actual=reserve(prob,labels,ids,True)
    assert np.array_equal(actual,expected)
    assert np.array_equal(reserve(prob,labels,ids,False),prob>.5)
for arm in ['ce','gce']:
    for target in range(3):
        z=torch.tensor([[-3.,.5,2.1]],dtype=torch.float64,requires_grad=True)
        value=loss(z,torch.tensor([target]),arm,torch.ones(1));value.backward()
        exp=[math.exp(x) for x in [-3.,.5,2.1]];p=[x/sum(exp) for x in exp]
        expected=[(a-int(i==target))*(p[target]**.7 if arm=='gce' else 1) for i,a in enumerate(p)]
        assert max(abs(a-b) for a,b in zip(z.grad[0].tolist(),expected))<1e-12
print('500 independently sorted selector fixtures; CE/GCE analytic values and gradients checked. No benchmark inference.')
