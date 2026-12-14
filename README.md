# Spatial Understanding Across Film Cuts

I estimate the horizontal angle between two camera views and test how removing a shot changes the uncertainty of that estimate.

## Where the Bayesian update happens

[bayes.py](bayes.py) tracks nine spatial relations and 36 possible changes in horizontal viewing direction.

1. **Prior** — Combine the [frame-based estimates](model.py) of each spatial relation with its [learned angle distribution](train.py).
2. **Likelihood** — A reliable background match favors angles consistent with the observed shift. Without a match, all weights stay at one.
3. **Posterior** — Multiply the prior by the likelihood, normalize, then sum over relations to get the probability of each angle.

## Reproduce the analysis

Use Python 3.10+ with the [included features](data/README.md). This version omits the extra angle adjustment used in the report.

~~~sh
python3 -m pip install -r requirements.txt
python3 train.py
python3 evaluate.py
python3 -m unittest
~~~
