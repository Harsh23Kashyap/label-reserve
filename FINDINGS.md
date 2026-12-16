# Label Reserve: what the completed study shows

All 15 planned runs finished: three seeds, five arms and 120 epochs per run. Two interrupted executions continued from preserved checkpoints; completed runs were not repeated. This is an extension on authored class imbalance and synthetic label corruption in Fashion-MNIST, not a reproduction of a paper table or a medical experiment.

The registered primary endpoint is final-epoch true Shirt recall, reserved truncation minus ordinary truncation. The three differences are +10.3, +3.1 and +8.8 percentage points. Their mean is +7.4 points, with a two-sided three-seed Student-t interval of −2.04 to +16.84 points. The interval includes zero. Three seeds are limited evidence, and this interval does not describe clinical or population uncertainty.

Full-data noisy cross-entropy achieved higher Shirt recall than either pruning arm in every seed. Reserved truncation’s overall accuracy was higher than ordinary truncation in two seeds and lower in one. Neither the primary endpoint nor the chosen comparison establishes superiority over all controls.

The implementation reserves at least 20% of each observed label during pruning. Observed Shirt labels can include mislabeled Pullovers. A reserve of observed labels is therefore not a guarantee of retaining true rare-class examples. The application should expose both observed-label and true-class retention, together with retained clean/noisy counts. True labels were unavailable to the pruning selector and are used only for post-run evaluation.

The first analyzer checked all saved prediction/confusion arrays, 48 pruning masks, tie ordering and the validation-only probe epochs. A separate post-run verifier matched all test truths to the original IDX data, recalculated true/observed/clean/noisy retained counts, and reproduced primary arithmetic using Decimal without importing or executing training code. Neither check is another training experiment. First outputs and interruptions remain preserved.

The source paper is Zhang and Sabuncu’s *Generalized Cross Entropy Loss for Training Deep Neural Networks with Noisy Labels* (NeurIPS 2018). The paper already discusses difficult-sample suppression and class-dependent noise; these are not discoveries claimed here. Our changed data imbalance, ResNet stem, validation selection and masked minibatch normalization are explicit in the frozen protocol.
