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
