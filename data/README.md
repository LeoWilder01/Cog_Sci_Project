# Inputs

Each row describes a pair of shots. The files are compressed NumPy arrays. Use *model.load("train")* to inspect them. The reference data come from the project annotations and cached measurements.

| File | Pairs | Clips | Use |
| --- | ---: | ---: | --- |
| train.npz | 580 | 37 | Fit classifiers and priors. 528 pairs have an angle rating. |
| test.npz | 211 | 10 | Compare relation predictions with reference labels. |
| angles.npz | 1,353 | 13 | Score 428 adjacent angles with nearby shots available. Includes the 10 relation test clips. |
| sequences.npz | 9,987 | 100 | Check 3,329 triples and 3,229 four-shot windows on additional clips. |

## Reading one row

- **clip** identifies a clip within a split. The test and angles files share clip indices. **movie** groups training clips into folds. **i, j** index shots starting at zero in the sequence files, with j − i at most three.
- **visual** contains 56 features describing people, other objects, head cues and frame similarity. **extra** has 33 features for the cut classifier, including signed differences between the frames. The two vectors share some box and appearance features.
- **cut** and **relation** are binary vectors. A row may have multiple labels. See CUTS and RELATIONS in model.py for the order. The supplied cut is used only in training and the given-cut comparison.
- **angle** is the rated absolute turn in degrees. A value of −1 means unrated. **spread** gives the training uncertainty in degrees. Reference labels include model-assisted visual judgments. Angles are estimates, not measured camera poses.
- **points** counts consistent SIFT matches after masking people and filtering matches. A zero means the match failed the reliability checks. **yaw** is the median difference in horizontal bearings using GeoCalib focal estimates. **sd** gives its width in degrees. Both are ignored when there is no reliable match.
- **overlap** weights automatically linked objects by box coverage. **turn** encodes a preference for one turn direction and **repeat** measures evidence of a repeated view. The third prior favors common room axes. Links are estimates.

Model outputs use 36 circular bins in the order 0°, 10°, …, 350°. For comparison with unsigned ratings, 350° and 10° both count toward 10°.

## Sources

Shot intervals come from Argaw et al. (2022), *The Anatomy of Video Editing*. Cut labels come from Pardo et al. (2022), *MovieCuts*. The visual pipeline used Faster R-CNN boxes, facial landmarks, image similarities and SIFT correspondences. The files contain numerical summaries, with no video, audio or image crops.

The separate character example uses option and context ratings based on the CMU Movie Summary Corpus (Bamman et al., 2013), Wikipedia ID 232711. Its feature order is given by the axes in character/case.json. The three preference levels start with probabilities 0.25, 0.50 and 0.25 per axis.
