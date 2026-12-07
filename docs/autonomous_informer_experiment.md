# Autonomous and Reflective Informer Hyperparameter Search

## 1. Research objective

This experiment investigates whether a large language model (LLM) can contribute modeling hypotheses to influenza forecasting beyond simply invoking a hyperparameter optimizer. The workflow separates three roles: the LLM proposes a numerical search space and explains its choices; Optuna samples and evaluates configurations; the LLM subsequently interprets validation feedback and proposes a revised search space.

The primary comparison is between a manually specified Informer, Optuna operating within human-defined ranges, and Optuna operating within independently generated LLM ranges. A second experiment extends both tuning approaches to 16 attempted trials to investigate reflective refinement.

The results are exploratory, national-level retrospective results, not evidence of general superiority across seasons or jurisdictions.

## 2. Data and forecasting protocol

The target is the weekly US influenza hospitalization rate. The exogenous feature is the influenza emergency department (ED) visit proportion lagged by four weeks. If $e_t$ is the ED visit proportion in week $t$, the feature for target week $t$ is $x_t=e_{t-4}$. For a forecast issued at cutoff $c$ and horizon $h$ between 1 and 4, the feature is $x_{c+h}=e_{c+h-4}$, whose source week is no later than the cutoff. This assumes ED observations are available without additional reporting delay or revision; operational data vintages have not been verified. The feature is passed through Informer's future-exogenous interface because the lag makes its target-week values available in principle at the forecast origin.

| Setting | Value |
|---|---|
| Location | US |
| Frequency | Weekly |
| First merged observation | October 29, 2022 |
| Final training observation | September 27, 2025 |
| Training-profile observations | 153 |
| Validation target period specified | January 11–March 29, 2025 |
| Validation window | 12 weeks |
| Retrospective evaluation season | October 4, 2025–May 30, 2026 |
| Forecast horizons | 1–4 weeks |
| Training loss | MAE |
| Selection objective | Mean validation RMSE across four horizons |
| Model seed | 4 |
| Optuna seed | 2 |
| Scaling | Standard |
| NeuralForecast version | 3.2.1 on Windows and UVA |

The comparison runner checks weekly continuity. Validation uses the training-data subset ending March 29, 2025, with its final 12 weeks reserved for validation. The available subset comprises 127 observations, leaving 115 observations before the validation segment. Final evaluation uses a model fitted on the pre-evaluation history, with rolling forecast origins and no weight refitting between origins. Newly observed history may enter subsequent forecast windows.

The dates above describe the configured windows. The exported evaluation trajectories contain 32 forecasts per horizon (128 per method); horizon-specific target coverage can differ at the boundaries. The peak analysis compares methods on common target dates within each horizon.

For horizon $h$, let $C_h$ be the evaluated forecast cutoffs, $n_h$ their number, and $\hat{y}_{c+h\mid c}$ the forecast for target week $c+h$ issued at cutoff $c$.

$$
\mathrm{RMSE}_h=\sqrt{\frac{1}{n_h}\sum_{c\in\mathcal{C}_h}(y_{c+h}-\hat y_{c+h\mid c})^2}
$$

$$
\mathrm{MAE}_h=\frac{1}{n_h}\sum_{c\in\mathcal{C}_h}|y_{c+h}-\hat y_{c+h\mid c}|
$$

$$
J=\frac{1}{4}\sum_{h=1}^{4}\mathrm{RMSE}_h
$$

The reported mean RMSE is the arithmetic mean of the four horizon-specific RMSEs, not the square root of pooled mean squared error. Configuration selection uses validation $J$, not evaluation-season scores.

## 3. Initial autonomous configuration agent

The initial agent (`informer_autonomous_config_agent.py`) uses `gpt-5.4-mini`. It receives the searchable parameter names, fixed experiment controls, dataset summary statistics, and curated literature context. Unlike the earlier agentic workflow, it is not given human-defined candidate ranges to copy. It proposes its own numerical ranges, parameter-level rationales, and overall modeling strategy. The returned configuration is checked against validity and resource constraints before executable Optuna configuration code is generated.

The literature context was supplied to the model in the prompt; the agent did not independently retrieve papers during this experiment. See the archived prompt and generated experiment JSON for the precise references and summaries supplied. The proposed numerical ranges are modeling hypotheses, not numerical recommendations established by those papers.

### 3.1 Dataset characteristics supplied to the agent

| Statistic | Value |
|---|---:|
| Observations | 153 |
| Mean target | 2.003687 |
| Standard deviation | 3.205983 |
| Median | 0.446619 |
| Minimum | 0.065567 |
| Maximum | 16.382299 |
| First quartile | 0.246390 |
| Third quartile | 2.200752 |
| Weekly change standard deviation | 0.860347 |
| Largest weekly increase | 3.687620 |
| Largest weekly decrease | -2.508887 |
| Correlation of lagged ED feature with target | 0.712191 |

| Autocorrelation lag (weeks) | Correlation |
|---:|---:|
| 1 | 0.964189 |
| 2 | 0.885764 |
| 4 | 0.697685 |
| 8 | 0.243404 |
| 12 | -0.075102 |
| 26 | -0.323734 |
| 52 | 0.616357 |

| Season | Observations in profile | Observed maximum date | Maximum rate |
|---|---:|---|---:|
| 2022–2023 | 35 | 2022-12-03 | 7.890071 |
| 2023–2024 | 53 | 2023-12-30 | 6.386151 |
| 2024–2025 | 52 | 2025-02-08 | 16.382299 |
| 2025–2026 (partial preseason) | 13 | 2025-09-27 | 0.301372 |

The profile suggests a small, strongly autocorrelated series with substantial seasonal variation and a positively correlated lagged ED feature. These are descriptive observations, not evidence of causal relationships or guarantees that particular architectural choices will work.

**Information boundary:** the profile ends before the evaluation season but includes the validation interval and subsequent pre-evaluation observations. Thus the initial search-space generation is not strictly blind to validation-period characteristics. A future confirmatory design should construct the profile exclusively from the pre-validation fitting segment.

## 4. Initial search spaces

| Hyperparameter | Human-defined | LLM-generated |
|---|---|---|
| Input window (weeks) | 8, 12, 16, 24 | 12, 16, 24, 32 |
| Hidden size | 32, 64, 128 | 16, 32, 64 |
| `conv_hidden_size` | 32, 64, 128 | 32, 64, 128 |
| Attention heads | 2, 4, 8 | 1, 2, 4 |
| Encoder layers | 1–3 | 2, 3 |
| Decoder layers | 1–2 | 1, 2 |
| Dropout | 0–0.20 | 0–0.25 |
| Learning rate (log scale) | 0.00005–0.005 | 0.00005–0.001 |
| Maximum training steps | 500, 1000 | 600, 1000, 1500 |
| Batch size | 16, 32 | 8, 16, 32 |

The agent favored longer input windows, smaller hidden representations, fewer attention heads, and a more conservative learning-rate range. These are independent hypotheses grounded in the supplied data context.

Implementation details matter when interpreting the rationale. In NeuralForecast Informer, `conv_hidden_size` controls the feed-forward hidden width in the Transformer layers, rather than the width of convolutional distillation. Also, `batch_size` controls the number of series per batch, not the number of sampled time windows; the separate `windows_batch_size` setting controls window sampling. For a single national series, changes in `batch_size` should not be interpreted as established changes in effective window minibatch size. Some of the LLM's original explanations do not fully account for these distinctions and are retained unmodified in the archived response.

Both initial searches use Optuna's default TPE sampler with seed 2 and eight attempted trials. With the default ten startup trials, these searches are in the sampler's initial random-sampling phase. The initial experiment therefore primarily evaluates the LLM's contribution to search-space design, rather than adaptive TPE optimization.

## 5. Initial comparison and failed trials

The original experiment (SLURM job 7044512, Tesla P100 12 GB) used the installed, unmodified Informer implementation.

| Method | Validation mean RMSE | Evaluation mean RMSE | Evaluation mean MAE | Successful trials |
|---|---:|---:|---:|---:|
| Manual Informer | 11.3183 | 5.5911 | 2.5579 | — |
| Standard Optuna | 5.3975 | 3.7252 | 2.2414 | 8/8 |
| Autonomous Optuna | 10.2832 | 4.5674 | 2.3620 | 4/8 |

All four failed autonomous trials (zero-based indices 0, 2, 6 and 7) used one attention head and encountered CUDA out-of-memory errors. All four multi-head autonomous trials completed. The human search space excluded one-head configurations.

Because the two methods had unequal numbers of successful trials, this original comparison cannot establish whether the LLM-generated search space is inferior to the human-defined one. The failure pattern motivated investigation of Informer's attention implementation.

## 6. Attention tensor broadcasting defect

The installed NeuralForecast 3.2.1 implementation of `ProbAttention._prob_QK` in `neuralforecast/models/informer.py` contains the following operation (line 104 in the UVA installation inspected):

```python
Q_K_sample = torch.matmul(
    Q.unsqueeze(-2), K_sample.transpose(-2, -1)
).squeeze()
```

The matrix multiplication produces a tensor with shape `[B, H, L_Q, 1, sample_k]`, where B is the attention tensor's batch dimension, H is the number of heads, L_Q is the number of query positions, and `sample_k` is the number of sampled keys. The batch dimension here should not be confused with the configurable number of series per training batch.

The unrestricted `.squeeze()` removes every singleton dimension. When H=1, it removes the attention-head dimension in addition to the temporary matrix multiplication dimension. After computing the sparsity statistic and selecting top queries, the subsequent advanced indexing can broadcast the batch axis against itself.

For example, an independent CPU reproduction used B=32, H=1, L_Q=L_K=24, embedding dimension per head D=16, 12 sampled keys and 12 selected queries.

| Tensor | Original | Corrected |
|---|---|---|
| Raw multiplication | (32, 1, 24, 1, 12) | (32, 1, 24, 1, 12) |
| Sampled scores | (32, 24, 12) | (32, 1, 24, 12) |
| Top-query indices | (32, 12) | (32, 1, 12) |
| Reduced queries | (32, 32, 12, 16) | (32, 1, 12, 16) |
| Query-key scores | (32, 32, 12, 24) | (32, 1, 12, 24) |
| Query-key score elements | 294,912 | 9,216 |

In this example, the original score tensor contains 32 times as many elements as intended. This is a directly reproduced shape defect, not a measured 32-fold increase in whole-model GPU memory. Singleton batch dimensions are another reason to preserve axes explicitly.

### 6.1 Isolated correction

```python
Q_K_sample = torch.matmul(
    Q.unsqueeze(-2), K_sample.transpose(-2, -1)
).squeeze(-2)
```

This removes only the temporary matrix multiplication dimension. The correction is implemented in `informer_attention_patch.py` and applied at runtime by the experimental runners. The installed NeuralForecast package is not modified globally.

Both tuning methods and the manual baseline are rerun under the same corrected attention implementation. The original experiment and its results are preserved separately.

The corrected experiment completes all eight autonomous trials, including the four previously failing configurations. This supports the proposed explanation for the CUDA failures. However, the corrected run uses a different GPU (RTX 2080 Ti, 11 GB), so the rerun does not isolate the patch's effect on all numerical results. A controlled same-hardware before-and-after test would strengthen the causal attribution. No claim is made that the correction has been accepted upstream or exhaustively tested for all Informer configurations.

## 7. Corrected eight-trial experiment

SLURM job 7045722 completed successfully in 27 minutes and 11 seconds on `affogato11` (RTX 2080 Ti). Both tuning approaches completed eight trials.

| Method | Validation mean RMSE | Evaluation mean RMSE | Evaluation mean MAE | Improvement vs manual (RMSE) |
|---|---:|---:|---:|---:|
| Manual Informer | 11.2205 | 5.5038 | 2.5059 | — |
| Standard Optuna | 6.7460 | 3.1958 | 2.0896 | 41.93% |
| Autonomous Optuna | 4.2224 | 2.5933 | 1.5390 | 52.88% |

Autonomous Optuna reduces evaluation mean RMSE by 18.85% relative to standard Optuna. Relative improvement is calculated as $(J_{\mathrm{baseline}}-J_{\mathrm{method}})/J_{\mathrm{baseline}}\times100\%$.

![Corrected experiment: aggregate RMSE](../plots/autonomous_comparison_corrected/20261203_123650/overall_rmse.png)

### 7.1 Horizon-specific errors

| Horizon | Manual RMSE | Standard RMSE | Autonomous RMSE | Manual MAE | Standard MAE | Autonomous MAE |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.1008 | 1.4844 | 1.3576 | 1.0461 | 1.1087 | 0.7968 |
| 2 | 4.7409 | 2.9968 | 2.3196 | 2.0463 | 1.9176 | 1.3097 |
| 3 | 7.4285 | 3.8040 | 3.0655 | 3.2952 | 2.4683 | 1.8317 |
| 4 | 7.7449 | 4.4980 | 3.6305 | 3.6361 | 2.8638 | 2.2178 |

![RMSE by horizon](../plots/autonomous_comparison_corrected/20261203_123650/rmse_by_horizon.png)

### 7.2 Selected configurations

| Parameter | Manual | Standard winner | Autonomous winner |
|---|---:|---:|---:|
| Input size | 12 | 16 | 32 |
| Hidden size | 64 | 32 | 16 |
| `conv_hidden_size` | Library default | 32 | 64 |
| Attention heads | 4 | 2 | 1 |
| Encoder layers | 2 | 2 | 3 |
| Decoder layers | 1 | 1 | 1 |
| Dropout | 0.05 | 0.157067 | 0.011420 |
| Learning rate | 0.0001 | 0.00255223 | 0.00095078 |
| Maximum steps | 1000 | 1000 | 1000 |
| Batch size | 32 | 32 | 32 |
| Seed | 4 | 4 | 4 |

The standard winner is trial 0; the autonomous winner is trial 2 (zero-based). The latter failed in the unmodified experiment. Its input size of 32, hidden size of 16 and single attention head were outside the original human-defined search space. Thus the LLM expanded the set of candidate modeling hypotheses rather than merely selecting from the human ranges.

### 7.3 Validation trial history

| Trial (zero-based) | Standard RMSE | Autonomous RMSE |
|---:|---:|---:|
| 0 | 6.7460 | 15.2623 |
| 1 | 15.1449 | 12.4578 |
| 2 | 14.9073 | 4.2224 |
| 3 | 10.2115 | 9.8494 |
| 4 | 9.7426 | 8.5954 |
| 5 | 10.2336 | 14.1617 |
| 6 | 15.8973 | 5.3675 |
| 7 | 9.5042 | 7.5988 |

The three best autonomous configurations use one attention head and the four best use three encoder layers and one decoder layer. The two best use a 32-week input window. These observations are associations across jointly varied parameters, not isolated hyperparameter effects.

## 8. Forecast trajectory analysis

![Observed and predicted hospitalization rates at horizons 1–4](../plots/autonomous_comparison_corrected/20261203_123650/forecast_trajectories.png)

Each panel joins forecasts with the same horizon across successive origins, plotted against target date. The black line represents observed rates; the gray, blue and green lines represent manual, standard and autonomous Informer respectively. The dotted vertical line identifies the observed peak week.

The manual model increasingly overshoots the epidemic peak at longer horizons. The autonomous configuration reduces this overshooting and generally reduces peak delay. At three- and four-week horizons, both tuned models still underestimate the rapid rise around the observed peak and overestimate parts of the decline. All three methods exhibit some negative forecasts during low-incidence periods.

These curves illustrate the observed error patterns but do not constitute a formal decomposition of RMSE or a single-origin prediction of an entire epidemic.

## 9. Epidemic peak accuracy

For each horizon, use common available target dates across methods.
Let $t_{\mathrm{obs}}$ denote the observed peak date and
$t_{\mathrm{pred},h}$ denote the predicted peak date at horizon $h$.
If maxima are tied, the implemented procedure chooses the earliest
date after sorting by target date.

$$
t_{\mathrm{obs}} = \mathop{\mathrm{argmax}}_{t} y_t
$$

$$
t_{\mathrm{pred},h} =
\mathop{\mathrm{argmax}}_{t} \hat{y}_{t \mid t-h}
$$

The absolute peak timing error is:

$$
E_{\mathrm{timing},h} =
|t_{\mathrm{pred},h}-t_{\mathrm{obs}}|
$$

The absolute peak magnitude error is:

$$
E_{\mathrm{magnitude},h} =
|\hat{y}_{t_{\mathrm{pred},h}}-y_{t_{\mathrm{obs}}}|
$$

The absolute forecast error on the observed peak date is:

$$
E_{\mathrm{peak},h} =
|\hat{y}_{t_{\mathrm{obs}}\mid t_{\mathrm{obs}}-h}
-y_{t_{\mathrm{obs}}}|
$$

The signed timing error is positive for a late predicted peak and negative for an early peak. The signed magnitude error is positive for overestimation. The reported averages give equal weight to horizons.

These are maxima of fixed-horizon rolling forecast trajectories, **not** predictions of peak date issued from a single forecast origin. The third metric directly evaluates the forecast for the observed peak week, rather than comparing two maxima that may occur on different dates.

The observed evaluation-season maximum within the analyzed target coverage is January 3, 2026, at a rate of approximately 12.533.

| Horizon | Manual peak date | Manual peak rate | Standard peak date | Standard peak rate | Autonomous peak date | Autonomous peak rate |
|---:|---|---:|---|---:|---|---:|
| 1 | Jan 10 | 18.8061 | Jan 3 | 13.8507 | Jan 3 | 13.7999 |
| 2 | Jan 17 | 27.9298 | Jan 10 | 18.8800 | Jan 3 | 15.7107 |
| 3 | Jan 24 | 37.6090 | Jan 24 | 16.9352 | Jan 10 | 14.5343 |
| 4 | Jan 31 | 37.6707 | Jan 31 | 19.4473 | Jan 24 | 14.8225 |

All dates in this table are in 2026.

| Mean peak metric across horizons | Manual | Standard | Autonomous |
|---|---:|---:|---:|
| Absolute timing error (weeks) | 2.5 | 2.0 | 1.0 |
| Absolute magnitude error | 17.9710 | 4.7453 | 2.1839 |
| Absolute magnitude percentage error | 143.3894% | 37.8628% | 17.4251% |
| Absolute error on observed peak date | 3.7048 | 2.5912 | 3.8091 |

![Peak timing and magnitude errors](../plots/autonomous_comparison_corrected/20261203_123650/epidemic_peak_errors.png)

Relative to standard Optuna, autonomous Optuna reduces mean absolute peak timing error by 50% and mean absolute peak magnitude error by approximately 54%. It matches the actual peak date at horizons one and two but remains delayed at horizons three and four.

**Counterfinding:** the autonomous model has a higher mean absolute error on the actual peak date (3.8091 versus 2.5912, approximately 47% higher). Better peak magnitude and timing statistics therefore do not imply better forecasts on the observed peak week itself. The improvement is meaningful but does not resolve long-horizon anticipation of epidemic turning points.

## 10. Nonnegative forecast sensitivity analysis

Hospitalization rates are nonnegative, but the fitted models do not enforce a nonnegative final forecast. A post-hoc sensitivity analysis applies $\hat y_{\mathrm{clip}}=\max(0,\hat y)$ to each saved prediction. No retraining or configuration reselection occurs. Primary results remain the original unclipped forecasts.

| Method | Negative forecasts (of 128) | Negative fraction | Minimum prediction | Original mean RMSE | Clipped mean RMSE |
|---|---:|---:|---:|---:|---:|
| Manual | 22 | 17.19% | -2.0294 | 5.5038 | 5.4787 |
| Standard | 34 | 26.56% | -3.1315 | 3.1958 | 3.0470 |
| Autonomous | 16 | 12.50% | -0.8482 | 2.5933 | 2.5708 |

For a nonnegative observation, clipping a negative prediction to zero cannot increase its squared error. Thus an improvement from clipping is expected mathematically and is not itself evidence of improved learning. The relevant result is whether the comparative advantage survives consistent postprocessing.

The autonomous mean RMSE advantage relative to standard Optuna decreases from 18.85% to approximately 15.63% after clipping, but remains present. Clipped one-week RMSE is marginally better for standard Optuna (1.3225 versus 1.3231); the autonomous model remains better at horizons two through four.

The 128 predictions per method include overlapping forecast targets across horizons and are not 128 independent observations. The saved negative-forecast analysis is in the plots directory. A future evaluation should specify nonnegative outputs or postprocessing before tuning and test scoring.

## 11. Reflective LLM refinement

The refinement agent (`informer_autonomous_refinement_agent.py`) receives the initial data profile, literature context, initial search space and rationales, all eight corrected autonomous validation trial configurations, and aggregate and horizon-specific validation RMSEs. It is asked to interpret strong and weak configurations, revise hypotheses, and propose a focused search space for eight additional trials. Evaluation-season RMSE and trajectory results are not supplied to this prompt.

The agent independently emphasizes longer windows, smaller hidden dimensions, lower dropout, three encoder layers and one decoder layer. It retains alternative head counts rather than simply copying the best configuration. The previous winner remains eligible for final selection.

| Parameter | Round 1 | LLM-refined Round 2 |
|---|---|---|
| Input window | 12, 16, 24, 32 | 24, 32 |
| Hidden size | 16, 32, 64 | 16, 32 |
| `conv_hidden_size` | 32, 64, 128 | 64, 128 |
| Attention heads | 1, 2, 4 | 1, 2, 4 |
| Encoder layers | 2, 3 | 3 |
| Decoder layers | 1, 2 | 1 |
| Dropout | 0–0.25 | 0–0.12 |
| Learning rate (log) | 0.00005–0.001 | 0.00012–0.0012 |
| Maximum steps | 600, 1000, 1500 | 1000, 1500, 2000 |
| Batch size | 8, 16, 32 | 16, 32 |

### 11.1 Response schema recovery

The API returned valid JSON, but nested `data_interpretation`, `overall_strategy`, `limitations`, and `literature_used` inside `parameter_rationale`. The strict validator rejected this structure. The four fields were moved to the intended top level and the recovered configuration passed validation. No numerical recommendations or rationale text were changed; no additional API request was needed. The original raw response and recovered configuration are preserved. The recovery was performed manually through a separate script; it is not yet an automatic repair feature of the original refinement agent.

### 11.2 Interpretation and limitations of the reasoning

The agent demonstrates the ability to use empirical feedback to alter search ranges. Whether those revisions improve prediction requires the second experiment. Several generated explanations are more confident than the evidence warrants: only one trial used 600 steps, only one used two decoder layers, and the successful use of feed-forward widths and batch settings does not establish their individual effects. The agent's rationale also uses imprecise terminology for `conv_hidden_size` and window batching. These statements are retained in the raw response for auditability rather than treated as validated scientific findings.

## 12. Extended 16-trial comparison

SLURM job 7090368 completed successfully on December 6, 2026,
in 26 minutes and 15 seconds. The experiment used the same
affogato11 node and RTX 2080 Ti GPU architecture as the
corrected initial experiment.

Both approaches retained their original eight validation
trials and evaluated eight additional configurations.
All 32 configurations across the two extended searches
completed successfully.

| Method | Retained trials | Additional trials | Successful trials |
|---|---:|---:|---:|
| Extended standard Optuna | 8 | 8 | 16/16 |
| Autonomous Optuna with LLM refinement | 8 | 8 | 16/16 |

The conventional Optuna study successfully replayed all
eight original configurations before continuing sampling.
With ten startup trials, trials 11 through 16 used the
adaptive TPE phase.

The autonomous refinement used a new eight-trial Optuna
study within the LLM-revised search space. These additional
trials remained in the random startup phase. Adaptation
therefore occurred through LLM-based search-space revision.

Both approaches selected their final configurations using
the minimum validation RMSE across all 16 trials.

### 12.1 Final aggregate results

| Method | Validation RMSE | Evaluation RMSE | Evaluation MAE |
|---|---:|---:|---:|
| Manual Informer | 11.2205 | 5.5038 | 2.5059 |
| Standard Optuna, 8 trials | 6.7460 | 3.1958 | 2.0896 |
| Autonomous Optuna, 8 trials | 4.2224 | 2.5933 | 1.5390 |
| Extended standard, 16 trials | 5.5411 | 3.6308 | 2.1713 |
| Refined autonomous, 16 trials | 4.1987 | 3.5570 | 2.1652 |

![Validation versus evaluation performance](../plots/autonomous_final_comparison/validation_vs_evaluation.png)

At the equal 16-trial budget, the autonomous approach
achieves approximately 24.23% lower validation RMSE and
2.03% lower evaluation RMSE than conventional Optuna.

However, both approaches exhibit worse retrospective
evaluation performance after additional tuning.

| Approach | Validation RMSE reduction | Evaluation RMSE increase |
|---|---:|---:|
| Conventional Optuna | 17.86% | 13.61% |
| Autonomous refinement | 0.56% | 37.16% |

The original autonomous configuration achieves the lowest
retrospective evaluation RMSE among all five reported
methods. Nevertheless, it is not retrospectively selected
as the final 16-trial winner, because the predefined
selection objective is validation RMSE.

These results are consistent with possible validation-period
overfitting or seasonal distribution differences, but do
not establish either explanation causally.

### 12.2 Search efficiency and trial distributions

![Best-so-far validation RMSE](../plots/autonomous_final_comparison/best_so_far_validation.png)

The autonomous search finds its initial strongest
configuration on its third trial. It improves only
marginally upon that score on its sixteenth trial.

Conventional Optuna improves upon its original winner on
its fourteenth trial, during adaptive TPE sampling.

| Method | Round | Mean validation RMSE | Median | Standard deviation | Best |
|---|---:|---:|---:|---:|---:|
| Standard | 1 | 11.5484 | 10.2225 | 3.3198 | 6.7460 |
| Standard | 2 | 8.2222 | 7.8429 | 1.8899 | 5.5411 |
| Autonomous | 1 | 9.6894 | 9.2224 | 4.0157 | 4.2224 |
| Autonomous | 2 | 7.0434 | 6.3103 | 2.6488 | 4.1987 |

![Validation trial score distributions](../plots/autonomous_final_comparison/validation_trial_distribution.png)

The mean autonomous validation trial score decreases by
approximately 27.31% following reflective refinement.
The median and standard deviation also decrease.

This suggests that the revised search space concentrates
sampling around configurations that perform well on the
specified validation interval.

These descriptive results are based on eight trials per
round and do not establish statistical significance or
generalization of the entire search-space distribution.

### 12.3 Selected configurations

| Parameter | Extended standard | Refined autonomous |
|---|---:|---:|
| Input size | 16 | 32 |
| Hidden size | 128 | 32 |
| conv_hidden_size | 64 | 64 |
| Attention heads | 2 | 1 |
| Encoder layers | 2 | 3 |
| Decoder layers | 2 | 1 |
| Dropout | 0.199032 | 0.083942 |
| Learning rate | 0.00043761 | 0.00021135 |
| Maximum steps | 500 | 2000 |
| Batch size | 16 | 32 |
| Model seed | 4 | 4 |
| Winning trial (zero-based) | 13 | 15 |

The refined autonomous winner retains the original
winner's 32-week input window, single attention head,
three encoder layers and one decoder layer.

It doubles the hidden dimension and training steps,
increases dropout and reduces the learning rate.

Because these parameters vary jointly, no individual
change can be identified as the cause of the poorer
retrospective evaluation performance.

### 12.4 Horizon-specific performance

| Horizon | Standard RMSE | Autonomous RMSE | Standard MAE | Autonomous MAE |
|---|---:|---:|---:|---:|
| 1 | 1.5989 | 2.3918 | 1.0906 | 1.3853 |
| 2 | 2.9467 | 3.4359 | 1.8715 | 1.9406 |
| 3 | 4.5755 | 3.9392 | 2.5944 | 2.4789 |
| 4 | 5.4022 | 4.4611 | 3.1288 | 2.8561 |

![Extended horizon-specific RMSE](../plots/autonomous_refined_comparison/20261206_190520/rmse_by_horizon.png)

The refined autonomous configuration performs better at
horizons three and four, but worse at horizons one and two.

The initial eight-trial autonomous configuration achieves
lower retrospective RMSE than either extended winner
at every horizon.

### 12.5 Extended epidemic peak analysis

![Extended forecast trajectories](../plots/autonomous_refined_comparison/20261206_190520/forecast_trajectories.png)

The observed peak remains January 3, 2026, with a
hospitalization rate of approximately 12.533.

| Horizon | Standard peak date | Standard peak rate | Autonomous peak date | Autonomous peak rate |
|---|---|---:|---|---:|
| 1 | Jan 3 | 14.0540 | Jan 3 | 15.4546 |
| 2 | Jan 10 | 16.8638 | Jan 24 | 16.5227 |
| 3 | Jan 17 | 20.7587 | Jan 31 | 16.4677 |
| 4 | Jan 31 | 23.2587 | Feb 7 | 17.7115 |

All dates are in 2026.

| Method | Mean absolute timing error (weeks) | Mean absolute magnitude error | Mean absolute error on actual peak date |
|---|---:|---:|---:|
| Manual Informer | 2.50 | 17.9710 | 3.7048 |
| Standard, 8 trials | 2.00 | 4.7453 | 2.5912 |
| Autonomous, 8 trials | 1.00 | 2.1839 | 3.8091 |
| Standard, 16 trials | 1.75 | 6.2009 | 2.0241 |
| Autonomous, 16 trials | 3.00 | 4.0062 | 3.6748 |

![Extended epidemic peak errors](../plots/autonomous_refined_comparison/20261206_190520/epidemic_peak_errors.png)

At the equal 16-trial budget, autonomous refinement
reduces peak magnitude error by approximately 35.39%
relative to conventional Optuna.

However, it increases peak timing error by approximately
71.43%, and produces larger errors on the observed
peak date.

These results demonstrate that aggregate RMSE, peak
magnitude accuracy and peak timing accuracy measure
different aspects of forecasting performance.

### 12.6 Interpretation of reflective refinement

The LLM demonstrated the ability to interpret empirical
validation feedback and independently revise numerical
search ranges.

The refined search improved the typical validation trial
score and marginally improved the best validation score.

Nevertheless, reflective refinement did not improve
retrospective evaluation performance relative to its
initial autonomous configuration.

Conventional Optuna also exhibited worse retrospective
evaluation performance following additional tuning.

A key next step is therefore to investigate validation
strategies that better reflect generalization across
epidemic seasons and jurisdictions, rather than simply
increasing the optimization budget.

Equal trial counts do not imply equal computational
budgets. The refined autonomous space permits up to
2000 training steps, whereas conventional Optuna permits
up to 1000. LLM inference costs are also not included
in the trial-count comparison.

## 13. Limitations and research interpretation

- **Scope:** one national series, one validation interval, one retrospective evaluation season and one model seed. No statistical significance or cross-season generalization is established.
- **Information boundaries:** the initial summary includes validation-period observations; repeated refinement reuses validation feedback. The retrospective evaluation season has already been examined by the researchers before designing the extended comparison, even though its scores are excluded from the LLM prompt. It is no longer a pristine confirmatory holdout.
- **Optimization budget:** matching trial counts does not match training steps, wall-clock time, parameter counts, LLM costs or total computational effort. Initial Optuna studies are in random startup sampling.
- **Causality:** jointly varied hyperparameters cannot identify individual causal effects. The attention defect is reproduced directly, but original and corrected GPU experiments differ in hardware and other nondeterministic effects.
- **Data availability:** lagging ED covariates by four weeks prevents use of later source weeks in the defined horizon, but actual reporting lags and revisions have not been audited.
- **Forecast assessment:** rolling peak metrics do not measure the ability to announce a future epidemic peak from a fixed origin. Negative point forecasts remain an issue. Uncertainty intervals, calibration and probabilistic scores have not been evaluated.
- **Comparators:** a human-defined search space is one baseline, not all conventional tuning strategies. A broad non-LLM search space with the same parameter support and a matched-compute comparison would help isolate the value of LLM-generated ranges.

The primary evidence is that the LLM proposed a configuration outside the human-defined ranges, that exploring those configurations exposed a reproducible attention tensor defect, and that the best corrected LLM-space configuration outperformed the best corrected human-space configuration in this particular experiment. Reflective refinement improved validation scores but did not improve retrospective evaluation performance relative to the initial autonomous configuration.

## 14. Future work

1. Repeat paired searches across model and sampler seeds and multiple seasonal validation windows; compare variability, trial success, wall-clock time and training budgets.
2. Freeze the complete protocol before evaluating on a genuinely unseen season or independent geographic holdout. Generate data profiles using only information available at the corresponding tuning origin.
3. Compare against broader non-LLM search spaces, random search, and conventional adaptive optimization under matched compute budgets. Test selected architectural hypotheses with controlled ablations.
4. Evaluate across states, explicitly separating jurisdictions used for tuning from held-out jurisdictions when assessing geographic transfer. Investigate heterogeneity in ED usefulness and forecasting trajectories.
5. Explore ensembles of strong but diverse configurations and probabilistic forecasts, including weighted interval score (WIS), calibration and coverage.
6. Investigate nonnegative output constraints and fixed-origin epidemic peak forecasting. Reproduce the attention defect and correction on matched hardware and consider reporting a minimal reproducer upstream.

## 15. Reproducibility and repository artifacts

### Code and configuration

- [Initial autonomous agent](../informer_autonomous_config_agent.py)
- [Initial generated search space and rationale](../configs/generated_autonomous_informer_experiment.json)
- [Initial executable configuration](../configs/generated_autonomous_informer_config.py)
- [Data profile](../configs/autonomous_informer_data_profile.json)
- [Initial prompt](../configs/autonomous_informer_prompt.txt)
- [Initial raw response](../configs/autonomous_informer_raw_response.json)
- [Initial comparison runner](../run_autonomous_informer_comparison.py)
- [Isolated attention patch](../informer_attention_patch.py)
- [Corrected runner](../run_autonomous_informer_corrected.py)
- [Corrected SLURM script](../run_autonomous_corrected.slurm)
- [Reflective refinement agent](../informer_autonomous_refinement_agent.py)
- [Refinement prompt](../configs/autonomous_refinement_prompt.txt)
- [Refinement raw response](../configs/autonomous_refinement_raw_response.json)
- [Recovered refined experiment](../configs/generated_autonomous_refined_experiment.json)
- [Refined executable configuration](../configs/generated_autonomous_refined_config.py)
- [Extended comparison runner](../run_autonomous_refined_comparison.py)
- [Extended SLURM script](../run_autonomous_refined.slurm)
- [Visualization script](../plot_autonomous_informer_comparison.py)
- [Attention methodology document](informer_attention_analysis.md)

### Result directories

Original comparison: `forecast_results/autonomous_comparison/20261202_223114/`.

Corrected comparison: `forecast_results/autonomous_comparison_corrected/20261203_123650/`.

Extended comparison: `forecast_results/autonomous_refined_comparison/20261206_190520/`.

Each completed comparison directory contains its settings, trial records, selected configurations, aggregate metrics, horizon-specific metrics, and forecast trajectories. These directories are currently available on UVA and Windows for all three completed runs; they may require an explicit transfer or commit to be available to other repository users.

### Commands

From the UVA repository root in the existing Python environment:

```bash
source .venv/bin/activate
sbatch run_autonomous_comparison.slurm
sbatch run_autonomous_corrected.slurm
sbatch --nodelist=affogato11 run_autonomous_refined.slurm
```

The extended runner reads the specific corrected result directory listed above. Reproducing it from a newly generated corrected run requires updating that input path and ensuring the refinement configuration was generated from the corresponding validation history. The refinement agent's original raw response required the documented schema recovery; a direct rerun may produce a different response or fail schema validation. The committed recovered configuration permits evaluation without a new API call.

From the local repository root, after transferring results:

```powershell
python plot_autonomous_informer_comparison.py --results-dir forecast_results/autonomous_comparison_corrected/20261203_123650
```

The visualization script produces aggregate and horizon RMSE plots, trajectory plots, peak error plots, and detailed and aggregate peak metrics. The negative-forecast sensitivity analysis was run separately on the saved trajectories.

### Existing analysis outputs

- [Detailed peak metrics](../plots/autonomous_comparison_corrected/20261203_123650/peak_metrics.csv)
- [Aggregate peak metrics](../plots/autonomous_comparison_corrected/20261203_123650/peak_summary.csv)
- [Negative forecast analysis](../plots/autonomous_comparison_corrected/20261203_123650/negative_forecast_analysis.csv)
