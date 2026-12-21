# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## [0.1.0-alpha.14] - 2026-12-21

This **minor release** includes 18 commits.


### Features
- Add matched_step alignment to weight each reduction step by its own target time  ([#304](https://github.com/stateful-y/yohou/pull/304)) by @gtauzin
- Rename LinearDecayWeighter's max_steps parameter to window_size  ([#306](https://github.com/stateful-y/yohou/pull/306)) by @gtauzin
- Add calendar segmenters, SegmentWeighter and segment-aware outlier handlers  ([#305](https://github.com/stateful-y/yohou/pull/305)) by @gtauzin
- Remove the max_steps alias, so passing it to LinearDecayWeighter raises TypeError  ([#309](https://github.com/stateful-y/yohou/pull/309)) by @gtauzin

### Bug Fixes
- Align training_stride with the series' last row for any forecasting horizon  ([#241](https://github.com/stateful-y/yohou/pull/241)) by @gtauzin
- Support polars 2 and joblib 1.6, and require scikit-learn 1.9 or later  ([#269](https://github.com/stateful-y/yohou/pull/269)) by @gtauzin
- Add a security report link to the issue chooser and harden CI workflows (template v0.44.1)  ([#270](https://github.com/stateful-y/yohou/pull/270)) by @gtauzin
- Stop Renovate auto-merge when main requires no status checks (template v0.45.1)  ([#279](https://github.com/stateful-y/yohou/pull/279)) by @gtauzin
- Enable Renovate auto-merge as the GitHub App so follow-up workflows run (template v0.45.2)  ([#284](https://github.com/stateful-y/yohou/pull/284)) by @gtauzin
- Pin ty and silence its new attribute-override check on BaseForecaster  ([#290](https://github.com/stateful-y/yohou/pull/290)) by @gtauzin
- Pin the Python version of every nox session (template v0.45.4)  ([#297](https://github.com/stateful-y/yohou/pull/297)) by @gtauzin
- Pin the lint tools exactly so lockfile refreshes cannot change them (template v0.45.5)  ([#345](https://github.com/stateful-y/yohou/pull/345)) by @gtauzin

### Documentation
- Correct the contributing guide's account of the max_steps deprecation  ([#310](https://github.com/stateful-y/yohou/pull/310)) by @gtauzin

### Miscellaneous Tasks
- Enable the stateful-y skills plugin and use the template's new name, stateful-y-devkit  ([#390](https://github.com/stateful-y/yohou/pull/390)) by @gtauzin

### Security
- Update urllib3 to 2.8.0 in the lockfile to patch security advisories  ([#248](https://github.com/stateful-y/yohou/pull/248)) by @gtauzin
- Sign GitHub Release files with Sigstore (template v0.45.0)  ([#273](https://github.com/stateful-y/yohou/pull/273)) by @gtauzin
- Stop CI checkout steps leaving the job token in .git/config (template v0.47.0)  ([#391](https://github.com/stateful-y/yohou/pull/391)) by @gtauzin

### Build
- Let SETUPTOOLS_SCM_PRETEND_VERSION_FOR_YOHOU set the version of builds without git history  ([#242](https://github.com/stateful-y/yohou/pull/242)) by @gtauzin

### Contributors

Thanks to all contributors for this release:
- @gtauzin

## [0.1.0-alpha.13] - 2026-09-22

This **minor release** includes 17 commits.


### Features
- Emit the point forecast from predict_interval  ([#180](https://github.com/stateful-y/yohou/pull/180)) by @gtauzin
- Add training and calibration strides and rename strategy= to recursion_strategy=  ([#182](https://github.com/stateful-y/yohou/pull/182)) by @gtauzin
- Calibrate conformal intervals per entity and column, making pooling opt-in  ([#157](https://github.com/stateful-y/yohou/pull/157)) by @gtauzin
- Add per-step seasonal rolling statistics and remove MeanLagTransformer  ([#217](https://github.com/stateful-y/yohou/pull/217)) by @gtauzin
- Compute train scores on rows the model trained on, before any held-back rows  ([#221](https://github.com/stateful-y/yohou/pull/221)) by @gtauzin
- Add early stopping on a validation holdout and in validation="cv" searches  ([#198](https://github.com/stateful-y/yohou/pull/198)) by @gtauzin

### Bug Fixes
- Stop ColumnTransformer and FeatureUnion printing on every fit by default  ([#159](https://github.com/stateful-y/yohou/pull/159)) by @gtauzin
- Fix docs deploys failing when several merges land at once  ([#170](https://github.com/stateful-y/yohou/pull/170)) by @gtauzin
- Score in Float64 so a bad forecast cannot overflow to inf  ([#230](https://github.com/stateful-y/yohou/pull/230)) by @gtauzin

### Documentation
- Link the security page from the section index  ([#155](https://github.com/stateful-y/yohou/pull/155)) by @gtauzin
- Regenerate the stale interval API page  ([#156](https://github.com/stateful-y/yohou/pull/156)) by @gtauzin
- Tell users how to cite yohou  ([#158](https://github.com/stateful-y/yohou/pull/158)) by @gtauzin
- Document ForecastCoverageWarning and two diagnostics now logged at INFO  ([#167](https://github.com/stateful-y/yohou/pull/167)) by @gtauzin

### Refactoring
- Rename internal variables so each names its feature type  ([#231](https://github.com/stateful-y/yohou/pull/231)) by @gtauzin
- Score only fully held-out rows in the validation holdout  ([#232](https://github.com/stateful-y/yohou/pull/232)) by @gtauzin

### Miscellaneous Tasks
- Verify tag signatures, allow publish retries, and automerge dep updates  ([#154](https://github.com/stateful-y/yohou/pull/154)) by @gtauzin
- Merge automated dependency updates one at a time so they stop stalling  ([#168](https://github.com/stateful-y/yohou/pull/168)) by @gtauzin

### Contributors

Thanks to all contributors for this release:
- @gtauzin

## [0.1.0-alpha.12] - 2026-08-12

This **minor release** includes 22 commits.


### Features
- Add CombiningForecaster, which sums or multiplies per-term forecasts  ([#114](https://github.com/stateful-y/yohou/pull/114)) by @gtauzin
- Add an optional adapter that keeps interval coverage on target under drift  ([#119](https://github.com/stateful-y/yohou/pull/119)) by @gtauzin
- Add panel support to the per-vintage and heatmap score views  ([#150](https://github.com/stateful-y/yohou/pull/150)) by @gtauzin

### Bug Fixes
- Pin ossf/scorecard-action to the existing v2.4.4 tag by @gtauzin
- Drop the workflow token to read-only except in the jobs that write  ([#139](https://github.com/stateful-y/yohou/pull/139)) by @gtauzin
- Fix a shell injection in the release publish job (template v0.40.1)  ([#140](https://github.com/stateful-y/yohou/pull/140)) by @gtauzin
- Stop the nightly coverage upload from silently uploading the wrong report  ([#145](https://github.com/stateful-y/yohou/pull/145)) by @gtauzin
- Fix plot_score_per_vintage raising on metrics with no per-step axis  ([#148](https://github.com/stateful-y/yohou/pull/148)) by @gtauzin
- Unblock PyPI publishing by bumping gh-action-pypi-publish to v1.14.2  ([#152](https://github.com/stateful-y/yohou/pull/152)) by @gtauzin

### Documentation
- Add the missing check_mixed_cadence_X_forecast_resolves to the API reference  ([#127](https://github.com/stateful-y/yohou/pull/127)) by @gtauzin

### Performance
- Speed up parallel direct prediction by not serializing the whole forecaster  ([#136](https://github.com/stateful-y/yohou/pull/136)) by @gtauzin

### Refactoring
- Move build output to .artifacts/ and CODEOWNERS to .github/  ([#142](https://github.com/stateful-y/yohou/pull/142)) by @gtauzin

### Miscellaneous Tasks
- Replace Dependabot with Renovate for dependency updates (template v0.31.1)  ([#122](https://github.com/stateful-y/yohou/pull/122)) by @gtauzin
- Add pre-push gates and a single CI roll-up check (template v0.32.1)  ([#124](https://github.com/stateful-y/yohou/pull/124)) by @gtauzin
- Restrict workflow permissions and add secret scanning (template v0.35.0)  ([#125](https://github.com/stateful-y/yohou/pull/125)) by @gtauzin
- Switch Codecov to OIDC and pin the Scorecard action (template v0.36.0)  ([#126](https://github.com/stateful-y/yohou/pull/126)) by @gtauzin
- Document signing release tags with gitsign (template v0.37.0)  ([#128](https://github.com/stateful-y/yohou/pull/128)) by @gtauzin
- Add a CLAUDE.md project-instructions file for AI assistants (template v0.38.0)  ([#129](https://github.com/stateful-y/yohou/pull/129)) by @gtauzin
- Fix three release-pipeline defects (template v0.39.0)  ([#130](https://github.com/stateful-y/yohou/pull/130)) by @gtauzin
- Let Renovate see the SBOM tool's version pin (template v0.39.1)  ([#131](https://github.com/stateful-y/yohou/pull/131)) by @gtauzin
- Add a nightly job that exercises the release path (template v0.40.0)  ([#132](https://github.com/stateful-y/yohou/pull/132)) by @gtauzin
- Make the nightly run survive dataset-host outages and test every Python  ([#137](https://github.com/stateful-y/yohou/pull/137)) by @gtauzin

### Contributors

Thanks to all contributors for this release:
- @gtauzin

## [0.1.0-alpha.11] - 2026-07-20

This **minor release** includes 5 commits.


### Breaking
- `BaseTransformer` is removed; use `BaseActualTransformer`  ([#94](https://github.com/stateful-y/yohou/pull/94))
- The transformer base is split into `_BaseTransformer` (private), `BaseActualTransformer`, and `BaseForecastTransformer`  ([#94](https://github.com/stateful-y/yohou/pull/94))
- Mixed-kind compositions are rejected at fit  ([#94](https://github.com/stateful-y/yohou/pull/94))
- `feature_transformer` is renamed to `actual_transformer`, with no deprecation alias  ([#98](https://github.com/stateful-y/yohou/pull/98))
- The fitted attribute is now `actual_transformer_` and the tag `uses_actual_transformer`  ([#98](https://github.com/stateful-y/yohou/pull/98))
- Nested paths become `actual_transformer__*`, so `cv_results_` keys become `param_actual_transformer__*`  ([#98](https://github.com/stateful-y/yohou/pull/98))
- Constructor parameters after `estimator` are keyword-only on the seven slot-declaring classes  ([#98](https://github.com/stateful-y/yohou/pull/98))

### Features
- Add `BaseForecastTransformer`, a base for transformers over `X_forecast` frames (`vintage_time` and `time` axes)  ([#94](https://github.com/stateful-y/yohou/pull/94))
- Add `PerVintageActualTransformer`, lifting an actual transformer onto the vintage axis  ([#94](https://github.com/stateful-y/yohou/pull/94))
- Add a `kind` tag (`"actual"` | `"forecast"`) to `TransformerTags`  ([#94](https://github.com/stateful-y/yohou/pull/94))
- `FeatureUnion`, `FeaturePipeline`, and `ColumnTransformer` accept either kind and derive theirs from their children  ([#94](https://github.com/stateful-y/yohou/pull/94))
- `ColumnTransformer` treats `vintage_time` as a protected index column  ([#94](https://github.com/stateful-y/yohou/pull/94))
- Add an `accepts_irregular_grid` tag and `representative_interval`; `Downsampler` opts in  ([#94](https://github.com/stateful-y/yohou/pull/94))
- Warn at fit when an `X_future` step expansion is rank-deficient  ([#96](https://github.com/stateful-y/yohou/pull/96))
- Add a `forecast_transformer` slot, applied to `X_forecast` before step columns are derived  ([#98](https://github.com/stateful-y/yohou/pull/98))
- Split `X_forecast` per group under `panel_strategy="global"`, so `forecast_transformer_` is a dict keyed by group  ([#98](https://github.com/stateful-y/yohou/pull/98))
- Cache the transformed `X_forecast` frame; the raw schema stays the input contract  ([#98](https://github.com/stateful-y/yohou/pull/98))
- Add `min_vintage_rows` to `BaseForecastTransformer`, aggregated by forecast-kind compositions  ([#98](https://github.com/stateful-y/yohou/pull/98))
- Raise at fit unless `forecasting_horizon >= min_vintage_rows`  ([#98](https://github.com/stateful-y/yohou/pull/98))
- Warn at fit when a stateful inner empties the nearest-term step columns  ([#98](https://github.com/stateful-y/yohou/pull/98))
- Add a `uses_forecast_transformer` tag and metadata routing for the slot  ([#98](https://github.com/stateful-y/yohou/pull/98))
- `DecompositionPipeline` exposes both transformer slots  ([#98](https://github.com/stateful-y/yohou/pull/98))

### Documentation
- Add a transformer-kinds explanation page and correct the exogenous-channel routing docs  ([#96](https://github.com/stateful-y/yohou/pull/96))

### Miscellaneous Tasks
- Update from template v0.26.1  ([#95](https://github.com/stateful-y/yohou/pull/95))
- Update from template v0.27.0  ([#99](https://github.com/stateful-y/yohou/pull/99))

### Contributors

Thanks to all contributors for this release:
- @gtauzin

## [Unreleased]

## [0.1.0-alpha.10] - 2026-07-02

This **minor release** includes 22 commits.


### Features
- Replace exact vintage matching with as-of selection  ([#74](https://github.com/stateful-y/yohou/pull/74)) by @gtauzin
- Make y_test optional in plot_forecast and fix weighted_quantile normalization  ([#76](https://github.com/stateful-y/yohou/pull/76)) by @gtauzin
- Add cross_validate, cross_val_score, cross_val_predict  ([#68](https://github.com/stateful-y/yohou/pull/68)) by @gtauzin
- Make time-axis weighting estimator-based and tunable  ([#81](https://github.com/stateful-y/yohou/pull/81)) by @gtauzin
- Make CompositeSimilarity a real composition; rename TemporalSimilarity  ([#82](https://github.com/stateful-y/yohou/pull/82)) by @gtauzin
- Add weighter, similarity, and composition check harnesses  ([#83](https://github.com/stateful-y/yohou/pull/83)) by @gtauzin
- Add quantile calibration mode with square [0,1] axes  ([#89](https://github.com/stateful-y/yohou/pull/89)) by @gtauzin
- Add plot_nested_splits for nested CV visualization  ([#90](https://github.com/stateful-y/yohou/pull/90)) by @gtauzin
- Add configurable line_shape for all line plots  ([#92](https://github.com/stateful-y/yohou/pull/92)) by @gtauzin

### Bug Fixes
- Remap vintage_time in _predict_with_step_override  ([#67](https://github.com/stateful-y/yohou/pull/67)) by @gtauzin
- Clip forecast step columns to forecasting horizon window  ([#69](https://github.com/stateful-y/yohou/pull/69)) by @gtauzin
- Override observe_predict_interval in SplitConformalForecaster  ([#73](https://github.com/stateful-y/yohou/pull/73)) by @gtauzin
- Handle NaN features at predict time when nan_handling='drop'  ([#77](https://github.com/stateful-y/yohou/pull/77)) by @gtauzin
- Handle Pipeline steps that lack set_fit_request for sample_weight  ([#78](https://github.com/stateful-y/yohou/pull/78)) by @gtauzin
- Support scikit-learn 1.9.0 callback context and empty FeatureUnion by @gtauzin
- Route forecasted features through X_forecast  ([#80](https://github.com/stateful-y/yohou/pull/80)) by @gtauzin
- Correct CalibrationError to empirical-coverage deviation  ([#84](https://github.com/stateful-y/yohou/pull/84)) by @gtauzin
- Remediate issues across codebase  ([#85](https://github.com/stateful-y/yohou/pull/85)) by @gtauzin
- Remediate correctness findings  ([#86](https://github.com/stateful-y/yohou/pull/86)) by @gtauzin
- Remediate remaining code quality issues  ([#87](https://github.com/stateful-y/yohou/pull/87)) by @gtauzin
- Remediate more QA findings  ([#91](https://github.com/stateful-y/yohou/pull/91)) by @gtauzin

### Refactoring
- Remove pivot_forecasts (no longer used internally)  ([#75](https://github.com/stateful-y/yohou/pull/75)) by @gtauzin

### Contributors

Thanks to all contributors for this release:
- @gtauzin

## [0.1.0-alpha.9] - 2026-05-19

This **minor release** includes 2 commits.


### Bug Fixes
- Use Polars binary serialization for WASM loading  ([#65](https://github.com/stateful-y/yohou/pull/65)) by @gtauzin

### Miscellaneous Tasks
- Add workflow to regenerate dataset parquets  ([#64](https://github.com/stateful-y/yohou/pull/64)) by @gtauzin

### Contributors

Thanks to all contributors for this release:
- @gtauzin

## [0.1.0-alpha.8] - 2026-05-19

This **minor release** includes 3 commits.


### Features
- Add WASM/Pyodide support for dataset fetchers  ([#62](https://github.com/stateful-y/yohou/pull/62)) by @gtauzin
- Add `nan_handling` parameter to reduction forecasters  ([#60](https://github.com/stateful-y/yohou/pull/60)) by @gtauzin

### Bug Fixes
- Extend See Also numpydoc patch to handle MkDocs link syntax  ([#61](https://github.com/stateful-y/yohou/pull/61)) by @gtauzin

### Contributors

Thanks to all contributors for this release:
- @gtauzin

## [0.1.0-alpha.7] - 2026-05-18

This **minor release** includes 1 commit.


### Documentation
- Restructure documentation with Diataxis framework and update template  ([#34](https://github.com/stateful-y/yohou/pull/34)) by @gtauzin

### Contributors

Thanks to all contributors for this release:
- @gtauzin

## [0.1.0-alpha.6] - 2026-05-08

This **minor release** includes 9 commits.


### Features
- Allow coverage_rate=0 for point forecasts  ([#50](https://github.com/stateful-y/yohou/pull/50)) by @gtauzin
- Support global-only exogenous features with panel data  ([#52](https://github.com/stateful-y/yohou/pull/52)) by @gtauzin
- Add similarity extensions and API hardening  ([#53](https://github.com/stateful-y/yohou/pull/53)) by @gtauzin
- Add 9 forecasting metrics and 2 base scorer classes  ([#54](https://github.com/stateful-y/yohou/pull/54)) by @gtauzin
- Add X_actual, X_future, X_forecast API with step-indexed columns  ([#56](https://github.com/stateful-y/yohou/pull/56)) by @gtauzin

### Bug Fixes
- Detect LightGBM quantile alpha parameter  ([#48](https://github.com/stateful-y/yohou/pull/48)) by @gtauzin
- Pass Polars DataFrames to estimators instead of numpy arrays  ([#49](https://github.com/stateful-y/yohou/pull/49)) by @gtauzin
- Sync observed_time_ in SplitConformalForecaster observe and rewind  ([#51](https://github.com/stateful-y/yohou/pull/51)) by @gtauzin

### Refactoring
- Remove gap parameter from splitters  ([#47](https://github.com/stateful-y/yohou/pull/47)) by @gtauzin

### Contributors

Thanks to all contributors for this release:
- @gtauzin

## [0.1.0-alpha.5] - 2026-04-22

This **minor release** includes 2 commits.

### Refactoring
- Add `_fit()`, `_transform()`, and `_inverse_transform()` hooks to `BaseTransformer`, eliminating boilerplate validation and `check_is_fitted` calls from every subclass ([#45](https://github.com/stateful-y/yohou/pull/45)) by @gtauzin
- Auto-merge `_parameter_constraints` across the MRO via `__init_subclass__`, removing manual `**BaseTransformer._parameter_constraints` spreads ([#45](https://github.com/stateful-y/yohou/pull/45)) by @gtauzin
- Replace `__sklearn_tags__` overrides with declarative `_tags` dicts, merged automatically by the base class ([#45](https://github.com/stateful-y/yohou/pull/45)) by @gtauzin
- Deduplicate transformer subclasses in `preprocessing/` and `stationarity/` (net 870 lines removed) ([#45](https://github.com/stateful-y/yohou/pull/45)) by @gtauzin
- Add LaTeX equations and literature references to `BoxCoxTransformer`, `LogTransformer`, and `SeasonalDifferencing` docstrings ([#45](https://github.com/stateful-y/yohou/pull/45)) by @gtauzin

### Testing
- Add `test_compat` nox session for pinned-dependency compatibility testing ([#45](https://github.com/stateful-y/yohou/pull/45)) by @gtauzin

### Contributors

Thanks to all contributors for this release:
- @gtauzin

## [0.1.0-alpha.4] - 2026-04-22

This **minor release** includes 13 commits.


### Features
- Enable interval forecaster support in SearchCV  ([#25](https://github.com/stateful-y/yohou/pull/25)) by @gtauzin
- Add direct and dir-rec reduction strategies with example notebooks  ([#27](https://github.com/stateful-y/yohou/pull/27)) by @gtauzin
- Add categorical class-probability forecasting  ([#30](https://github.com/stateful-y/yohou/pull/30)) by @gtauzin
- Add calendar, holiday, Fourier, and time index transformers  ([#39](https://github.com/stateful-y/yohou/pull/39)) by @gtauzin
- Add VotingForecaster and VotingClassProbaForecaster  ([#40](https://github.com/stateful-y/yohou/pull/40)) by @gtauzin
- Add vintage weighting to reduction forecasters  ([#42](https://github.com/stateful-y/yohou/pull/42)) by @gtauzin
- Add MeanSeasonalNaive and MeanLagTransformer  ([#43](https://github.com/stateful-y/yohou/pull/43)) by @gtauzin

### Bug Fixes
- Skip plotting extras in test_docstrings on Python 3.14  ([#38](https://github.com/stateful-y/yohou/pull/38)) by @gtauzin

### Refactoring
- Centralize private sklearn imports into utils/_compat.py  ([#26](https://github.com/stateful-y/yohou/pull/26)) by @gtauzin
- Codebase quality overhaul  ([#28](https://github.com/stateful-y/yohou/pull/28)) by @gtauzin
- Standardize arguments, panel layout, and plotting defaults  ([#33](https://github.com/stateful-y/yohou/pull/33)) by @gtauzin
- Unify scorer API with fit(forecaster) and scoring dimensions  ([#41](https://github.com/stateful-y/yohou/pull/41)) by @gtauzin

### Contributors

Thanks to all contributors for this release:
- @gtauzin

## [0.1.0-alpha.3] - 2026-03-01

This **minor release** includes 5 commits.


### Features
- Replace bundled datasets with remote fetchers and migrate examples to PEP 723  ([#17](https://github.com/stateful-y/yohou/pull/17)) by @gtauzin
- Add `fetch_kdd_cup()` dataset (KDD Cup 2018 air quality, 270 hourly series) ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Add panel-aware naming utilities (`panel_aware_rename`, `panel_aware_prefix`, `panel_aware_suffix`) ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Add `"groupwise"` aggregation mode for scorers ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Add STL mode in `plot_components` via `components` list and `stl_kwargs` ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Add auto-detection of panel data in plotting functions ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Add multivariate panel faceting with per-member colours across all panel-enabled plots ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Add explicit `__init__` on all sklearn wrapper classes ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Add `check_panel_group_preservation()` transformer check ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Add new examples: `kdd_cup.py`, `nixtla_forecasters.py`, `nixtla_panel.py` ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin

### Bug Fixes
- Fix `ColumnTransformer` sample count check (relax to `output_samples > n_samples`) ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Fix `_detect_multiquantile_loss()` to search with `deep=True` for nested parameters ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin

### Refactoring
- Rename `inspect_locality()` to `inspect_panel()` (alias retained) ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Change `FeatureUnion`/`ColumnTransformer` prefix separator from `__` to `_` to avoid panel separator collisions ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Rewrite `_hstack()` to join on `"time"` column instead of index-based slicing ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Change `FourierSeasonalityForecaster` default `harmonics` from `[1, 2, 3]` to `[1]` ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Rename `plot_residual_time_series` to `plot_residuals`; use z-scored residuals in Q-Q plot ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Simplify `plot_rolling_statistics` (remove `fill_between`/`band_opacity`) ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Adjust `palette_yohou()` colour ordering ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Rename internal `reset` variables to `rewind` for consistency ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Remove `plot_stl_components` (merged into `plot_components`) ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Move `validate_plotting_params` from `plotting/_utils.py` to `utils/validate_data.py` ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin

### Documentation
- Add extensions page and auto-generated API reference ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Add MathJax support and `mkdocs-autorefs` plugin ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Add gallery CSS for example notebooks ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Replace Sphinx-style cross-references with plain backtick style in docstrings ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Add comprehensive `See Also` sections across base classes and utilities ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin

### Testing
- Add property-based tests (Hypothesis) with strategies module ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Add serialization, thread-safety, and contract test suites ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Add feature pipeline/union, scorer aggregation, search CV, and signal plotting tests ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Refactor integration tests (~14 files, ~3400 lines) ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin

### Miscellaneous Tasks
- Add `hypothesis` as test dependency ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Add `rumdl` markdown linter to pre-commit and nox ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Add Justfile commands: `build-fast`, `serve-fast`, `link` ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Cleanup docs hooks, conformity docstrings, pre-commit config, and logos  ([#18](https://github.com/stateful-y/yohou/pull/18)) by @gtauzin
- Update copier template to v0.15.0  ([#19](https://github.com/stateful-y/yohou/pull/19)) by @gtauzin

### Contributors

Thanks to all contributors for this release:
- @gtauzin

## [0.1.0-alpha.2] - 2026-02-23

This **minor release** includes 2 commits.


### Features
- Polish forecasting plots and overhaul quickstart  ([#14](https://github.com/stateful-y/yohou/pull/14)) by @gtauzin

### Miscellaneous Tasks
- Apply copier template update (fdb4552)  ([#15](https://github.com/stateful-y/yohou/pull/15)) by @gtauzin

### Contributors

Thanks to all contributors for this release:
- @gtauzin

## [0.1.0-alpha.1] - 2026-02-20

This **minor release** includes 1 commit.

- Initial commit

### Contributors

Thanks to all contributors for this release:
- @gtauzin

## [Unreleased]

### Added
- Initial project setup
