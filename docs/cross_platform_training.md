# Cross-platform training revision

The historical reference is commit e5c26c7e69a9678299507add3ce1947387d71521.
In [run 50552028598](https://github.com/ReviveCoding/cold-start-product-search-reliability/actions/runs/50552028598)
the Ubuntu candidate failed the original release rules. The Windows result
did not qualify the Ubuntu model.

Two sources of variation were identified in the archived runs.

- Identical sorted training inputs and seed 42 gave different first-tree
  statistics with the XGBoost 3.2.0 CPU builds. Reconstructing the row
  samplers gives 3,856 rows on Linux and 3,852 on Windows out of 4,320.
  Membership differs for 770 rows. The masks reproduce each first tree's
  node statistics. Column sampling is another possible source of drift.
- The balanced relation classifier could stop at different coefficients on
  identical inputs. The new fit tightens the L-BFGS tolerance from 1e-4 to
  1e-8 and raises the iteration limit from 1,200 to 2,400 without changing
  the objective. A test checks the gradient of that objective.

New training uses the full-v2 LambdaMART profile on every platform. It uses
all rows and features at each tree. This changes the fitted model and must
be evaluated as a new candidate. Model metadata records the profile and
both rates. Set ranking.xgb_sampling_profile to legacy-v1 to recover the
former 0.9 row and column sampling rates. To reconstruct the prior pipeline
including solver settings, use the reference commit and its pinned environment.
Existing models without profile metadata retain the legacy interpretation.

Keep the smoke data, seed, promotion policy, evaluation procedure and all
29 release gates fixed. A HOLD remains a HOLD and blocks serving. Compare
fresh results across runners, including the decisions and ranked outputs.
No result from this smoke fixture constitutes independent confirmation,
production approval or a change to frozen V5 evidence.

## Temporal alignment

The first full-sampling run at 5ea03a7d held the release on all three smoke
runners. It failed the lower confidence bound for overall NDCG and the
dynamic irrelevant-exposure limit. Those failures stay in the record.

The subsequent fit fixes two mismatches in the input data.

- A logged list starts over at each query and time block. In the fixture,
  the 4,320 training rows represent 240 lists of 18. Combining them into
  48 groups of 90 repeated 1,828 query-product pairs and compared different
  availability windows. Full sampling now groups by query and block when
  block identifiers are present. The legacy profile retains query grouping.
- At the same cutoff, 352 of the 414 common query-product pairs had
  different behavior velocity in the logged and candidate paths. Both the
  catalog reference and the serving snapshot now use the established
  training recurrence, 0.75 times the previous velocity plus the click,
  for every earlier impression in the original order. No event in the
  current block contributes. The behavior model and its calibrator use
  the same tighter optimizer tolerance as the relation model.

The training rows, temporal partitions, target labels, promotion rule,
simulation and release limits are unchanged. The training group columns
are recorded with the fitted ranker. For exact historical code, use its
Git revision, including for feature reconstruction.

## Query and catalog context

At f74423cb the corrected histories matched across all 414 common candidate
and logged rows. The fixed ranker still held the release. Even allowing the
best possible single entry in each eligible query under the boost cap gave
at most 0.002143 cold NDCG gain, below the required 0.005. This upper bound
uses judgments for diagnosis only.

The semantic model now receives eight binary indicators. For each of
category, attribute, brand and model, one indicates agreement with the
block-local retrieval anchor and one indicates whether the query contains
the field tokens. Empty fields never count as matches. Row IDs are used
only for catalog lookup. The transform ignores judgments, clicks, target
products and intent labels. The behavior model retains its 21 input fields.

An exploratory check used the five successive pre-test blocks as forward
validation windows. Two fixed histogram regressors predicted graded gain
using the original inputs or the augmented inputs. The augmented version
improved validation NDCG@10 in all five windows. This diagnostic is separate
from the LambdaMART trial and provides no release approval. The same smoke
fixture has informed debugging, so it cannot serve as new independent
confirmation.
