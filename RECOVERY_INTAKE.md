# Interrupted execution intake — 15 December 2026

After the tool environment interruption, no matching model process was found and no terminal receipt exists. Metadata only: six arms finished120epochs; secondseedGCE has1recordedepoch. Seven checkpoints exist. No model/prediction array or partial scientific outcome was inspected. No restart has been performed.

The original protocol requires exact checkpoint continuation. study.py saves learner,optimizer,bestvalidationprobe,mask,epoch,seed,arm,CPUtorchRNG andNumPyRNG atomically after each epoch. Per-epoch augmentation/permutation is independently seeded from seed/epoch. A separate recovery runner should preserve study.py and all old outputs, verify checkpoint/logepoch agreement and source/data hashes, skip six completed arms, restore current arm's exact state, and continue at epoch2. Confirm whether any device-side stochastic operation requires uncaptured state before loading a model. Do not silently restart a seed or repeat completed test evaluations.

Checkpoint hashes and existence receipt are recorded privately in ../yifan-peng/qa/mert-interruption-metadata.json. This receipt is not a completed experiment or a recovery execution. No outreach.
