# Spatial Understanding Across Film Cuts

How can a viewer connect two shots that share no visible background? I model one part of that judgment, the change in horizontal viewing direction. I then delete a shot and measure how much the model's uncertainty changes.

## Run the four-shot example

Use Python 3.10+ from this folder. The [data](data/README.md) include the numerical features extracted from the films. No videos or API keys are needed.

~~~sh
python3 -m pip install -r requirements.txt
python3 demo.py
~~~

[The demo](demo.py) uses shots A–D from *The Pink Panther*. Take one hypothesis, that two views differ by at most 20°.

| Shots | Background matches | Before the match | After the match |
| --- | ---: | ---: | ---: |
| A and D | 0 | 4.9% | 4.9% |
| A and C | 9 | 5.2% | 25.4% |
| B and D | 64 | 5.3% | 35.8% |

## Where the Bayesian update happens

[bayes.py](bayes.py) keeps a joint distribution over nine spatial relations and 36 possible turns. Each row represents one relation and each column a turn.

1. **Prior.** [Two classifiers](model.py) read the frame cues. One predicts relations directly. The other predicts the cut type, which gives a second estimate of the relation. For adjacent shots I mix these estimates 90/10. Each relation has its own angle distribution learned from earlier clips. This gives a prior conditional on the frame cues, before background matching.
2. **Likelihood.** A reliable background match gives an estimated turn and its uncertainty. For the first four relations I mix a peak at that turn with 25% uniform noise. The likelihood is relative to uniform evidence. Without a match, every hypothesis gets weight one.
3. **Posterior.** Multiply each cell of the prior by its likelihood and normalize over all 324 cells. Sum over the nine relations to get the probability of each turn.

## Two checks

[sequence.py](sequence.py) first checks how often the independent estimates of AB + BC and AC agree within 20°. A uniform guess gives 5/36, or 13.89%. Agreement measures internal consistency.

For the deletion test I fix A at zero, enumerate the other headings and weight each configuration by the product of its pair scores. I sum over the intermediate headings to obtain the A–D distribution. After removing B, I recompute AC as an adjacent pair. The entropy of A–D rises from 4.831 to 4.941 bits in the example.

These are model predictions. The project uses visual angle ratings as references and does not measure viewer responses.

## Reproduce the analysis

~~~sh
python3 train.py          # Select settings using five folds grouped by movie
python3 evaluate.py       # Fit on 580 training pairs and run the held-out comparisons
python3 -m unittest       # Check the probability calculations against enumeration
~~~

This release omits the extra angle adjustment used in the report. In this version the entropy change averages −0.010 bits across 100 clips and +0.047 bits for windows where B has a reliable background match. These results differ from the report.

## Optional demonstrations

**Gen.jl.** [check.jl](gen/check.jl) draws 60,000 samples per triangle to check the exact Python calculation. Use Julia 1.10.

~~~sh
python3 demo.py --gen
julia --project=gen -e 'using Pkg; Pkg.instantiate()'
julia --project=gen gen/check.jl
~~~

**Character choices.** Run *python3 character/demo.py*. [This separate model](character/demo.py) updates beliefs about Truman Burbank's preferences from four early choices. For each of four later decisions it compares three actions, with and without the earlier evidence. All four top choices stay the same. The option ratings were informed by the full plot, so this example illustrates Bayesian updating without testing blind prediction.
