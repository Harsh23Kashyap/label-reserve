# Label Reserve

[Study website](https://harsh23kashyap.github.io/label-reserve/)

A saved-evidence review desk for a rare-class pruning experiment inspired by Zhang and Sabuncu’s [Generalized Cross Entropy Loss for Training Deep Neural Networks with Noisy Labels](https://proceedings.neurips.cc/paper_files/paper/2018/file/f2925f97bc13ad2852a7a551802feea0-Paper.pdf), NeurIPS 2018.

The extension reserves at least 20% of each observed label while pruning. It tests an explicit tradeoff: retaining more rare-class examples may also retain corrupted labels. This is an authored Fashion-MNIST imbalance/corruption benchmark, not a medical experiment or an exact reproduction of a paper table.

## Result

All 15 runs completed: three seeds, five arms, 120 epochs each. Compared with ordinary truncation, reserved truncation’s final true Shirt recall differences were +10.3, +3.1 and +8.8 percentage points. The mean is +7.4 points; the three-seed Student-t 95% interval is −2.04 to +16.84 points and includes zero.

Noisy full-data cross-entropy had higher Shirt recall in every seed. Overall accuracy improved over ordinary truncation in two seeds and declined in one. The result does not establish superiority over all controls or generalize beyond this setup.

## Use the desk

Choose a seed, pruning arm, epoch and class. Compare retention by true class or observed label; the distinction matters because corrupted Pullover labels can enter the observed Shirt group. Inspect all five final recall controls, the confusion matrix and all 120 training/observed-validation epochs. Record a local note and download a memo or JSON evidence record.

The garment’s fill height encodes retained percentage; its silhouette area is not proportional to count. It contains no dataset image. Changing a view does not retrain a model or forecast a different accuracy. Clean-reference CE is an oracle reference trained with clean labels.

## Inspect and verify

- `PROTOCOL.md`: frozen design, primary endpoint and controls.
- `study.py`: preserved original runner; the pruning selector receives no true labels.
- `results/`: all 15 saved prediction summaries, epoch logs and 48 pruning events, plus execution receipts.
- `analysis.json`: first terminal-only aggregation.
- `verify_postrun.py` and `qa/postrun-independent.json`: additional original-IDX label and retention checks, with Decimal primary arithmetic.
- `SCIENCE_SEALS.json`:119 scientific-file hashes preserved before the frontend.
- `RECOVERY*` and continuation runners: two interruptions continued from checkpoints without repeating finished runs. Private checkpoint binaries are not published.

Check the saved release using standard-library Python and Node:

```sh
python3 validate_release.py
node --check site/app.js
python3 scripts/build_site.py
python3 -m http.server 8000 --directory site
```

For research re-execution, obtain the four original Fashion-MNIST gzip IDX files from the pinned `zalandoresearch/fashion-mnist` source in `DATA_FREEZE.json`, place them in `data/`, and verify every listed SHA-256 before using `requirements.txt`, `preflight_check.py` and `study.py`. The saved results directory is intentionally preserved. Perform any new experiment in a separate checkout; do not overwrite first results or claim bitwise MPS training determinism. The original data is MIT-licensed; no source paper PDF or unofficial unlicensed implementation is redistributed here.

## Interface verification limits

Representative native browser checks cover selectors, note persistence and Clear/Undo, actual Markdown/JSON export readback, confusion matrices,120 epoch values and two curves, phone/tablet overflow, keyboard focus and real HTTP 404, checksum failure and Retry. Automated release checks bind all 15 runs, 1,800 epoch records, 48 pruning events and 960 class/view retention cells to saved evidence.

Spoken screen-reader output, actual 200% browser zoom, OS reduced-motion and denied-storage runtime behavior remain unverified. Reduced-motion/storage-error branches are present in source. No Lighthouse or field-performance score is claimed. Local font licenses and source records accompany the fonts.

Independent work by Harsh Kashyap. No affiliation or endorsement implied.
