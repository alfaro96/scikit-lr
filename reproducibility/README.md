# Reproduction of the papers

This directory reproduces the experiments of the papers whose methods scikit-lr implements, and compares the results of scikit-lr with the published ones. It is not part of the package or its tests: the experiments download data and take hours, so they run for each release on GitHub Actions, which opens a pull request with the results, and anyone can run them again on their own machine.

## Papers

* `alfaro_learning_2021`: J. C. Alfaro, J. A. Aledo and J. A. Gámez, "Learning decision trees for the partial label ranking problem", International Journal of Intelligent Systems, vol. 36, no. 2, pp. 890-918, 2021.
  * Methods:
    * Zero-R, `DummyPartialLabelRanker()`, which predicts the consensus bucket order of all the training rankings for every sample (p. 906).
    * IBPLR (KNN-E-D in the tables), `KNeighborsPartialLabelRanker(weights="distance")`, with the Euclidean distance and the neighbors weighted by the inverse of their distance (p. 905).
    * PLRT-A, PLRT-D, PLRT-E and PLRT-G, `DecisionTreePartialLabelRanker()` with `criterion` set to `"disagreements"`, `"distance"`, `"entropy"` and `"gini"` (p. 906), with a fixed `random_state` and `min_samples_split` twice the number of labels, the rule of the label ranking trees that the paper keeps (pp. 897 and 901).
  * Datasets: authorship, blocks, breast, ecoli, glass, iris, letter, libras, pendigits, satimage, segment, vehicle, vowel, wine and yeast, with the `partial-label-ranking` tag, in Table 5 (p. 905). They match the table in their numbers of samples, features, labels and distinct bucket orders and in their mean number of buckets, except breast, with 106 samples in OpenML and 109 in the table, but the same 62 bucket orders and mean number of buckets.
  * Scenarios: complete training rankings, and 30% and 60% of the labels of each training ranking removed at random, as in `cheng_decision_2009` (p. 907).
  * Metrics: the $\tau_x$ coefficient.
  * Cross-validation: five repetitions of a ten-fold cross-validation (p. 906), and an inner five-fold cross-validation (p. 905).
  * Preprocessing: none, since the paper does not mention any.
  * Search: for IBPLR, the number of neighbors starts at five and is doubled while the mean inner $\tau_x$ improves, and a binary search then halves the range between the best number and the one that stopped the doubling, keeping the upper half if its midpoint improves the best score and the lower half otherwise (p. 905); none for PLRT, whose parameters the paper does not tune.
  * Published results: Tables 8, 9 and 10 (pp. 908-909).
  * Not specified: what the search does when the doubling exceeds the training samples of the inner folds, so that number of samples is tried instead; where the consensus of the training rankings, of the neighbors or of a node puts the labels that none of their rankings ranks together with another label, so they are tied in a last bucket; and how the inner cross-validation scores the incomplete validation rankings, as described in the protocol below.
  * Notes: PLRT differs from the paper by design in four points: the impurity of a node whose partial rankings are consistent is zero for every criterion, so it is a leaf, while the disagreements and the distance can be positive on incomplete consistent rankings; the pairs of labels that no ranking of a node ranks add nothing to the impurity; the Gini criterion averages the Gini index $G$ of each pair rather than $1 - G$, as equation (9) writes (p. 903), which would grow as the rankings agree; and, as in scikit-learn, a node becomes a leaf when its best split increases the impurity.
* `alfaro_pairwise_2023`: J. C. Alfaro, J. A. Aledo and J. A. Gámez, "Pairwise learning for the partial label ranking problem", Pattern Recognition, vol. 140, art. no. 109590, 2023.
  * Methods:
    * IBPLR, as in `alfaro_learning_2021`, which the paper refers to for it (p. 4).
    * RPC-SVM, `PairwisePartialLabelRanker()` with a support vector machine with an RBF kernel and its default parameters as the model of each pair of labels, as in the paper (p. 4), with its decisions calibrated into probabilities, `CalibratedClassifierCV(SVC())`, and `error_fallback="prior"`, since the inner cross-validation of the calibration fails on a pair whose relations all have fewer than five samples, or that shows two relations and one of them only once, which may happen with incomplete rankings; such a pair predicts the relative frequency of each relation instead. The paper takes the probabilities from libsvm, whose `SVC(probability=True)` is deprecated in scikit-learn.
    * RPC-DT, `PairwisePartialLabelRanker()` with a decision tree with its default parameters as the model of each pair of labels (p. 4), and a fixed `random_state`.
    * PLRT-A, PLRT-D, PLRT-E and PLRT-G, as in `alfaro_learning_2021`, which the paper refers to for them (p. 4).
  * Datasets: authorship, blocks, breast, ecoli, glass, iris, letter, libras, pendigits, satimage, segment, vehicle, vowel, wine and yeast, with the `partial-label-ranking` tag, in Table 3 (p. 4), the same as in `alfaro_learning_2021`, and the real-world datasets algae and movies (Top7movies in the text) of Section 5.6 (pp. 7-8), which the paper takes from a study on exceptional preference mining. In OpenML, algae is the partial label ranking version of that study, with 316 samples rather than the 340 of the paper, which are those of the original UCI data, and movies is Top7movies rebuilt from MovieLens 1M with the recipe of that study, with the 602 users of the paper.
  * Scenarios: complete training rankings, and 30% and 60% of the labels of each training ranking removed at random (p. 5).
  * Metrics: the $\tau_x$ coefficient.
  * Cross-validation: five repetitions of a ten-fold cross-validation (p. 5), and the inner five-fold cross-validation of IBPLR in `alfaro_learning_2021`.
  * Preprocessing: none, since the paper does not mention any.
  * Search: for IBPLR, that of `alfaro_learning_2021`; none for RPC and PLRT, whose parameters the paper does not tune.
  * Published results: Tables 5, 6 and 7 (p. 6) and Tables 14, 15 and 16 (pp. 8-9), except the columns of the DUMMY-SVM and DUMMY-DT baselines (DUMMY-TREE in Tables 14 to 16), which scikit-lr does not implement. The results with bagging (Appendix A) and the times are not reproduced.
  * Not specified: the protocol details that the paper takes from `alfaro_learning_2021`, which are those of that paper here.
  * Notes: the probabilities of RPC-SVM come from a calibration of scikit-learn instead of the Platt scaling of libsvm. The scores of IBPLR and PLRT on letter are much lower in this paper than in `alfaro_learning_2021`, with the same description of the dataset, so the letter dataset of this paper may differ from that of OpenML.
* `brinker_reduction_2019`: K. Brinker and E. Hüllermeier, "A reduction of label ranking to multiclass classification", in Machine Learning and Knowledge Discovery in Databases (ECML PKDD 2019), Lecture Notes in Computer Science, vol. 11908, pp. 204-219, 2019.
  * Methods:
    * RPC, `PairwiseLabelRanker()`, with a decision tree with a fixed `random_state` as the model of each pair of labels.
    * LR2MC-2 to LR2MC-7, `MulticlassLabelRanker()` with `subset_size` from 2 to 7 and a fixed `random_state`, each one only on the datasets with at least as many labels (p. 214).
  * Datasets: authorship, bodyfat, calhousing, cpu (cpu-small in the paper), fried, glass, housing, iris, segment, stock, vehicle and wine, the datasets of `cheng_label_2010` with at most seven labels, with the `label-ranking` tag, in Table 1 (p. 213).
  * Scenarios: complete training rankings, the only ones that the method accepts (p. 206).
  * Metrics: Kendall's $\tau$.
  * Cross-validation: five repetitions of a ten-fold cross-validation (p. 213).
  * Preprocessing: none, since the paper does not mention any.
  * Search: none, since the paper does not tune any parameter.
  * Published results: Table 2 (p. 214), with decision trees as base learners. The results with random forests and with other metrics, in the supplementary material of the authors, are not part of the published paper, and the second study, on synthetic data, in Tables 4 and 5 (p. 216), is not reproduced.
  * Not specified: the parameters of J48 and of the probabilities that RPC takes from it, so `DecisionTreeClassifier` of scikit-learn, with its default parameters, stands for it.
  * Notes: the base learner differs from the paper: `DecisionTreeClassifier` of scikit-learn, with its default parameters, grows each tree without pruning until its leaves are pure, while the paper uses J48 of Weka, a different implementation of decision trees, with parameters that it does not give. The scores of scikit-lr are higher than the published ones in 57 of the 59 results, by up to 0.47 on housing, with RPC as much as with LR2MC, so the differences may come from the trees rather than from the methods.
* `cheng_decision_2009`: W. Cheng, J. Hühn and E. Hüllermeier, "Decision tree and instance-based learning for label ranking", in Proceedings of the 26th International Conference on Machine Learning, Montreal, Canada, pp. 161-168, 2009.
  * Methods:
    * IBLR, `KNeighborsLabelRanker(model="mallows", weights="dudani")`.
    * LRT, `DecisionTreeLabelRanker()`, with a fixed `random_state` and `min_samples_split` twice the number of labels.
  * Datasets: authorship, bodyfat, calhousing, cpu (cpu-small in the paper), elevators, fried, glass, housing, iris, pendigits, segment, stock, vehicle, vowel, wine and wisconsin, with the `label-ranking` tag, in Table 1 (p. 6), whose numbers of samples are about 1.8 times those of OpenML and of `cheng_label_2010`, as the report shows.
  * Scenarios: complete training rankings, and 30% and 60% of the labels of each training ranking removed at random (p. 7).
  * Metrics: Kendall's $\tau$.
  * Cross-validation: five repetitions of a ten-fold cross-validation (p. 7), and an inner five-fold cross-validation, since the paper does not specify it.
  * Preprocessing: none, since the features are already normalized in OpenML, as the paper requires (p. 6).
  * Search: for IBLR, a grid of the number of neighbors among 5, 10, 15 and 20, with the Euclidean distance; none for LRT, whose parameters the paper does not tune.
  * Published results: Table 2 (p. 8).
  * Not specified: the grid of numbers of neighbors, so that of `cheng_label_2010` is used, the number of folds of the inner cross-validation, and how the inner cross-validation scores the incomplete validation rankings, as described in the protocol below. The second rule that stops growing the tree, on nodes with fewer than $2|\mathcal{Y}| = 2n$ labels (p. 5), where $\mathcal{Y}$ is the set of the $n$ labels, is ambiguous: it is read as nodes with fewer than $2n$ samples, so `min_samples_split` is set to $2n$ in each training fold, rather than as nodes whose rankings $\sigma_i$ rank fewer than $2n$ labels in total, $\sum_i |\mathcal{Y}(\sigma_i)| < 2n$, which with complete rankings would only stop at single samples.
  * Notes: LRT differs from the paper by design in three points, so its scores may differ from the published ones even with the same data: each split of a node $t$ into children $t_L$ and $t_R$ minimizes the weighted mean of the impurities $I_{t_L}$ and $I_{t_R}$ of the children, with $I_t = 1/(1 + \hat\theta_t)$ for the estimated spread $\hat\theta_t$ of node $t$, instead of maximizing the weighted mean of their spreads $\hat\theta_{t_L}$ and $\hat\theta_{t_R}$ (equation (6), p. 5), which is infinite whenever a child has a single sample; the rule of $2|\mathcal{Y}|$ labels is read as described above; and, as in scikit-learn, a node becomes a leaf when its best split increases the impurity. For IBLR, the grid of numbers of neighbors most likely explains the lower scores in the scenarios with missing labels, since the more labels are removed, the more often the inner cross-validation chooses the largest number of neighbors of the grid. With missing labels, the published scores seem to need more neighbors than this grid allows, such as up to the square root of the number of samples, which brings the results closer to them on the largest datasets.
* `cheng_label_2010`: W. Cheng, K. Dembczyński and E. Hüllermeier, "Label ranking methods based on the Plackett-Luce model", in Proceedings of the 27th International Conference on Machine Learning, Haifa, Israel, pp. 215-222, 2010.
  * Methods:
    * IB-PL, `KNeighborsLabelRanker(model="plackett_luce")`.
    * IB-Mal, `KNeighborsLabelRanker(model="mallows")`, without distance weights, as the paper does for a fair comparison with IB-PL.
  * Datasets: authorship, bodyfat, calhousing, cpu (cpu-small in the paper), elevators, fried, glass, housing, iris, pendigits, segment, stock, vehicle, vowel, wine and wisconsin, with the `label-ranking` tag, in Table 1 (p. 6).
  * Scenarios: complete training rankings, and 30% and 60% of the labels of each training ranking removed at random (p. 6).
  * Metrics: Kendall's $\tau$.
  * Cross-validation: five repetitions of a ten-fold cross-validation (p. 6), and an inner five-fold cross-validation, since the paper does not specify it.
  * Preprocessing: none, since the features are already normalized in OpenML, as the paper requires (p. 5).
  * Search: a grid of the number of neighbors among 5, 10, 15 and 20 (p. 5), with the Euclidean distance.
  * Published results: Table 2 (p. 7).
  * Not specified: the number of folds of the inner cross-validation, and how the inner cross-validation scores the incomplete validation rankings, as described in the protocol below.
  * Notes: IB-Mal on segment differs from the published score far more than the scores of the folds vary, while IB-PL in the same table and IBLR in `cheng_decision_2009`, with the same model, match theirs on the same data, so the difference does not seem to come from the method or the data.
* `cheng_labelwise_2013`: W. Cheng, S. Henzgen and E. Hüllermeier, "Labelwise versus pairwise decomposition in label ranking", in Proceedings of the Workshop on Lernen, Wissen & Adaptivität, pp. 129-136, 2013.
  * Methods:
    * LWD, `LabelwiseLabelRanker()`, with the ordinal logistic regression of the paper (p. 133) as the model of each label.
    * RPC, `PairwiseLabelRanker()`, with the logistic regression of the paper (p. 134) as the model of each pair of labels, which is the default logistic regression of Weka, as in `hullermeier_label_2008`.
  * Datasets: authorship, glass, iris, pendigits, segment, vehicle, vowel and wine, with the `label-ranking` tag, in Table 1 (p. 134). The real-world datasets of the paper, sushi and students, are not reproduced because they could not be obtained: the terms of the sushi data do not allow redistributing it, and the students data is not publicly available.
  * Scenarios: complete training rankings, and 30% and 60% of the labels of each training ranking removed at random (p. 134). The scenario of the paper that keeps the top labels of each ranking is not reproduced, since `LabelwiseLabelRanker` assumes that the unranked labels are removed at random.
  * Metrics: Kendall's $\tau$.
  * Cross-validation: five repetitions of a ten-fold cross-validation (p. 134).
  * Preprocessing: none, since the paper does not mention any.
  * Search: none, since the paper does not tune any parameter.
  * Published results: the LWD and RPC columns of the upper half of Table 2 (p. 135), but not the CC column, since scikit-lr does not implement CC.
  * Not specified: the loss whose expected value the predicted rankings minimize, so it is the absolute difference of the positions, the default; how the ordinal logistic regression is fitted, so it is fitted by maximum likelihood until it converges, with the ridge of the default logistic regression of Weka, $10^{-8}$, on its coefficients, as the logistic regression of `hullermeier_label_2008`; and the implementation and the parameters of the logistic regression of RPC, so it is the default logistic regression of Weka of `hullermeier_label_2008`, since the scores of RPC with complete rankings in Table 2 are those of Table 3 (p. 1909) of that paper on the five datasets that both papers share.
  * Notes: none.
* `hullermeier_label_2008`: E. Hüllermeier, J. Fürnkranz, W. Cheng and K. Brinker, "Label ranking by learning pairwise preferences", Artificial Intelligence, vol. 172, no. 16-17, pp. 1897-1916, 2008.
  * Methods:
    * RPC, `PairwiseLabelRanker()`, with the default logistic regression of Weka as the model of each pair of labels, as in the paper (p. 1908): the features are standardized and the coefficients have a ridge of $10^{-8}$, but not the intercept, which is `LogisticRegression` with an $L_2$ penalty of `alpha` $= 2 \cdot 10^{-8}$, fitted until it converges.
  * Datasets: cold, diau, dtt, glass, heat, iris, spo, vehicle, vowel and wine, with the `label-ranking` tag, in Table 2 (p. 1908).
  * Scenarios: complete training rankings, and from 10% to 70% of the labels of each training ranking removed at random (p. 1910).
  * Metrics: Kendall's $\tau$ and Spearman's $\rho$.
  * Cross-validation: five repetitions of a ten-fold cross-validation (p. 1909).
  * Preprocessing: none, since the paper does not mention any.
  * Search: none, since the paper does not tune any parameter.
  * Published results: the RPC column of Tables 3 and 4 (p. 1909), for the complete training rankings. Fig. 4 (p. 1911), with the scenarios that remove labels, only plots its scores, so they are not compared, and Table 5 (p. 1910), with the classification rate of the top label, is not reproduced, since it needs the original classes of the semi-synthetic datasets, which OpenML does not have.
  * Not specified: whether the yeast datasets of OpenML, whose ties were broken at random, are the same as those of the paper.
  * Notes: none.

Each directory holds the protocol of its paper (`experiment.py`), which declares its citation and title, its datasets, scenarios, metrics, cross-validation and methods, with their names in the paper, as the docstring of `workflow/experiments/__init__.py` describes, the published scores (`paper_results.csv`, with the metric of each one) and datasets (`paper_datasets.csv`), with the table and page they come from, and the results of each version of scikit-lr under `results/<version>/`. The workflow finds the papers by their `experiment.py`, so adding a paper only takes its directory. What the papers share is in `workflow/experiments/`: the datasets and the transformations of their rankings (`datasets.py`), the metrics (`metrics.py`), the searches of the parameters (`search.py`), such as a grid or the doubling and binary search of `alfaro_learning_2021`, and the methods and base learners that several papers configure in the same way (`methods.py`).

## Datasets

The datasets are downloaded from OpenML, where the authors of scikit-lr uploaded them with the `label-ranking` or the `partial-label-ranking` tag, and they are named as there. `OPENML_DATASETS` in `workflow/experiments/datasets.py` lists their identifiers under each tag, since a name may have several versions in OpenML. Each paper uses some of the datasets of a tag, and `paper_datasets.csv` gives the name of each one in the paper.

## Protocol

Each job runs one fold of one repetition of the outer cross-validation of a paper, so that the slowest methods on the largest datasets are split into jobs that fit in the time limit of the jobs of GitHub Actions. In the fold, the training rankings are transformed as the scenario says, for instance removing some of their labels, the parameters of the method that depend on the training data, if any, are set from them, the others are chosen by its search with the inner cross-validation of the paper, if it has one, and the method is scored with each metric of the paper on the test rankings. The same seeds are used for every method and scenario, so they all get the same splits and random transformations. `workflow/run_cell.py` implements it.

In the scenarios that remove labels, the inner cross-validation splits the incomplete training rankings of each outer fold, so its validation rankings are incomplete too, and the papers do not say how they score a prediction against them. The metrics of scikit-lr only compare complete rankings, and an incomplete ranking only says how it orders the labels that it ranks, so each prediction is scored with the first metric of the paper on those labels alone, after making the positions of the predicted ranking dense among them. Each pair of labels that the validation ranking ranks then counts as with complete rankings, and the pairs with a label that it does not rank do not count. The validation rankings with fewer than two ranked labels give no pair to compare and are left out. The test rankings of the outer cross-validation are always complete, so the scores compared with the published ones only use complete rankings. `observed_score` in `workflow/experiments/metrics.py` implements it.

The papers do not specify every detail of their protocol, as listed above, so the results are expected to be close to the published ones, not equal.

## Results

Each job writes `results/<version>/<dataset>/<method>/<scenario>/rep<repetition>/fold<fold>.json` with the score of each metric, the parameters set from the training data and those chosen by the inner cross-validation, the number of convergence warnings, the wall and CPU times, the parameters of the ranker, its search with its options, the cross-validation, the versions of the main packages and the machine where it ran (processor, cores, memory, system, Python, threading libraries and their threads), since the jobs of a run may run on different machines. Snakemake measures the time, memory and input and output of each job in the `.benchmark.tsv` file next to it. Each run also records the exact packages of the environment that writes the reports (`environment.txt`).

`results/<version>/report.md` compares the results with the published ones, and `results/<version>/results.csv` holds the aggregated results, with the mean and the standard deviation of the scores of all the folds of all the repetitions for each metric, which the example `examples/reproducibility/plot_paper_reproduction.py` of the documentation shows in interactive figures. The report lists the machines and the one of each result, since the times are only comparable between results of the same machine.

## Running the experiments

### On GitHub Actions

The "Reproducibility" workflow runs the experiments by hand from a branch: from the branch of a release, with the commit of its version, to keep its results, and from `master`, after merging a change to a method, so that the documentation of the development version shows its latest results:

```
gh workflow run reproducibility.yml --ref <branch>
```

It downloads the datasets once, splits the experiments into batches that run in parallel, with `snakemake cells --config batch=<i>/<n>`, and then writes the reports and opens a pull request with the results against that branch. For a release, the pull request adds all the results of its version. For a development version, it only adds the aggregated results, the reports and the environment of each paper, since the results of each cell would grow the history of `master` with every run, and it replaces the results of any earlier development version, so that `master` only keeps the latest ones; the pull request of a release drops them too. GitHub Actions must be allowed to create pull requests in the settings of the repository.

Adding the `reproducibility` label to a pull request runs the same experiments on its last commit, to check its changes, such as a new method, before a release. The reports are then stored as an artifact of the run instead of opening a pull request, and the label is removed, so that adding it again runs them again.

### On a machine of your own

The workflow and scikit-lr must come from the same commit, so check out the tag of the release to reproduce, or the commit of the development version, and from the root of the repository create the environment, which includes Snakemake, and install scikit-lr in it:

```
micromamba env create -f reproducibility/environment.yml
micromamba activate scikit-lr-reproducibility
pip install --no-build-isolation --no-deps .
```

The results computed on a machine of your own are only for checking the changes, and are not committed: those of the documentation come from the workflow.

Then run the workflow from this directory, with the number of cores to use:

```
cd reproducibility
snakemake --cores 8
```

Snakemake only runs the jobs whose results are missing, so an interrupted run continues where it stopped (add `--rerun-incomplete` to repeat the jobs that were running), and the results of another version of scikit-lr go to their own directory. The experiments can be restricted with `--config` to some `papers`, `datasets` and `scenarios`, all of them by default, for instance `snakemake --cores 8 --config 'datasets=["iris","wine"]' 'papers=["cheng_label_2010"]'`. The other options are `batch` (the batch of the cells to run, such as `3/20`, with `snakemake cells`), `n_jobs` (the threads of each ranker, `1` by default) and `data_home` (the directory where the datasets are downloaded, `~/scikit_learn_data` by default).
