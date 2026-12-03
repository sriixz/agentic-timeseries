

\# Informer Temporal Attention Analysis



\## 1. Objective



The objective of this experiment is to investigate the

temporal attention patterns learned by Informer during

influenza hospitalization forecasting.



The analysis addresses three research questions:



1\. How does temporal attention change throughout an

&#x20;  influenza season?

2\. How does including emergency department (ED) visit

&#x20;  information affect the temporal attention distribution?

3\. Are temporal attention patterns associated with

&#x20;  forecasting performance across states?



This analysis observes learned attention distributions.

Attention is not manually assigned or enforced at

particular historical positions.



\## 2. Experimental Setup



Two Informer configurations are examined:



\- Informer with hospitalization history and lagged ED visits.

\- Informer with hospitalization history only.



Both experiments use the same nominal architecture

and training settings.



| Parameter | Value |

|---|---|

| Input window | 12 weeks |

| Forecast horizon | 4 weeks |

| Hidden size | 64 |

| Convolution hidden size | 64 |

| Attention heads | 4 |

| Encoder layers | 2 |

| Decoder layers | 1 |

| Dropout | 0.05 |

| Learning rate | 0.0001 |

| Training steps | 1000 |

| Batch size | 32 |

| Random seed | 2 |

| Scaler | Standard |

| Training loss | MAE |

| Training cutoff | September 30, 2025 |

| Attention analysis period | November 1, 2025 - February 28, 2026 |

| Weekly forecast origins | 18 |

| Jurisdictions | 51 |



A separate model is trained for each jurisdiction and

each feature configuration.



Each model is fitted once using data through September

2025\. Model parameters remain frozen throughout the

weekly attention analysis.



At each weekly forecast origin, the observed historical

window is updated and a new four-week forecast is

generated.



The hospitalization-only model may have a longer

historical training series because its data availability

is not restricted by the ED series.



Consequently, the ED comparison is not a strictly

matched-training-history ablation.



\## 3. Input Data and Temporal Alignment



Let y(t) denote the observed influenza hospitalization

rate at week t.



Let e(t) denote the ED visit proportion at week t.



The ED feature supplied to Informer is constructed as:



$$

e\_{\\mathrm{lag4}}(t)=e(t-4)

$$



The intention is to ensure that ED feature values are

available at the forecast origin for forecast horizons

of one through four weeks.



The existing implementation applies a four-row shift

within each jurisdiction after merging the data.



Its interpretation as exactly four calendar weeks

requires consecutive weekly observations.



The 12-week historical input window is indexed as:



$$

\[t-11,t-10,\\ldots,t-1,t]

$$



Here, t represents the most recent observed week at

the forecast origin.



Lag 0 represents the most recent historical position.

Lag 11 represents the oldest historical position.



The temporal lag refers to the position in the input

representation, not a future forecast horizon.



\## 4. Where Attention Is Computed



\### 4.1 Input embedding



Inspection of the local NeuralForecast Informer

implementation confirms that encoder attention operates

on embedded temporal representations rather than

individual raw input variables.



The relevant operations in Informer.forward are:



```python

enc\_out = self.enc\_embedding(

&#x20;   insample\_y,

&#x20;   x\_mark\_enc,

)



enc\_out, \_ = self.encoder(

&#x20;   enc\_out,

&#x20;   attn\_mask=None,

)

```



For the ED-enabled model, x\_mark\_enc contains the

historical portion of the four-week-lagged ED feature.



The DataEmbedding implementation combines:



1\. A convolutional value embedding of hospitalizations.

2\. A sinusoidal positional embedding.

3\. A linear projection of the exogenous ED feature.



The relevant DataEmbedding.forward operations are:



```python

x = self.value\_embedding(x)



if self.position\_embedding is not None:

&#x20;   x = x + self.position\_embedding(x)



if self.temporal\_embedding is not None:

&#x20;   x = x + self.temporal\_embedding(x\_mark)



return self.dropout(x)

```



For temporal position i, the combined representation

can be expressed as:



$$

z\_i=V\_i+P\_i+E\_i

$$



where:



\- V\_i is the hospitalization value embedding.

\- P\_i is the positional embedding.

\- E\_i is the lagged ED embedding.



For the hospitalization-only model:



$$

z\_i=V\_i+P\_i

$$



The value embedding uses a one-dimensional convolution

with kernel size 3. Therefore, an embedded position

can also incorporate information from neighboring

hospitalization observations.



\### 4.2 Interpretation



The model architecture can be summarized as:



```text

Hospitalization history -> Value embedding --------+

&#x20;                                                  |

Temporal position -------> Positional embedding ---+--> Sum

&#x20;                                                  |     |

Lagged ED visits --------> Exogenous embedding -----+     |

&#x20;                                                        v

&#x20;                                             Combined representation

&#x20;                                                        |

&#x20;                                                        v

&#x20;                                             Encoder self-attention

&#x20;                                                        |

&#x20;                                                        v

&#x20;                                             Encoder representations

&#x20;                                                        |

&#x20;                                                        v

&#x20;                                             Decoder and forecasts

```



Each historical temporal position is represented by

a 64-dimensional embedding.



The attention matrices describe interactions between

these embedded temporal positions.



They do not provide independent attention weights

for hospitalization and ED variables.



Therefore, the ED-enabled model's attention cannot

be interpreted as hospitalization-specific or

ED-specific feature attribution.



For example, high attention at position t-6 indicates

attention to the combined embedded representation at

that historical position.



It does not establish that either the hospitalization

value or the ED value alone caused the attention weight

or forecast prediction.



\## 5. Attention Extraction



\### 5.1 Instrumented Informer



The AttentionInformer subclass enables attention

output in the encoder's ProbAttention modules:



```python

for module in self.encoder.modules():

&#x20;   if isinstance(module, ProbAttention):

&#x20;       module.output\_attention = True

```



The instrumented forward pass preserves the original

embedding, encoder, decoder, and forecasting operations.



However, it retains the returned encoder attention

matrices during inference:



```python

enc\_out, attns = self.encoder(

&#x20;   enc\_out,

&#x20;   attn\_mask=None,

)

```



Only the first encoder layer is used for the analysis:



```python

layer1 = attns\[0]

```



This avoids interpreting the temporally compressed

positions in subsequent distilled encoder layers as

the original 12-week input positions.



\### 5.2 Attention matrix dimensions



The first-layer attention tensor has dimensions:



$$

A \\in \\mathbb{R}^{B \\times H \\times Q \\times K}

$$



where:



\- B is the batch dimension.

\- H = 4 is the number of attention heads.

\- Q = 12 is the number of query positions.

\- K = 12 is the number of key positions.



The tensor is averaged across the batch, attention

head, and query dimensions:



```python

importance = (

&#x20;   layer1

&#x20;   .mean(dim=(0, 1, 2))

&#x20;   .numpy()

)

```



This produces a vector of 12 aggregated key-position

attention values.



For key position k:



$$

\\widetilde{a}\_k =

\\frac{1}{BHQ}

\\sum\_{b=1}^{B}

\\sum\_{h=1}^{H}

\\sum\_{q=1}^{Q}

A\_{b,h,q,k}

$$



The resulting vector is explicitly normalized:



$$

a\_k =

\\frac{\\widetilde{a}\_k}

{\\sum\_j \\widetilde{a}\_j}

$$



This produces a normalized temporal attention

distribution over the 12 historical positions.



\### 5.3 ProbSparse attention implementation



The local Informer constructor uses a default

attention factor of 3.



The number of selected queries is calculated as:



$$

u=\\min(L,c\\lceil\\ln L\\rceil)

$$



For the first encoder layer, L = 12 and c = 3.



Therefore, u = 9.



For each attention head, nine queries receive

explicitly computed softmax attention over the keys.



The returned attention tensor is initially populated

with uniform values of 1/12. Rows corresponding to

the selected queries are replaced by their computed

softmax attention weights.



Consequently, the aggregated temporal distribution

includes both explicitly computed attention and

uniform attention for non-selected queries.



The implementation uses torch.randint to sample key

positions during query selection.



This sampling can occur during inference.



Therefore, frozen model weights do not necessarily

guarantee deterministic attention measurements.



Repeated inference with identical inputs and controlled

random seeds would help quantify this variability.



The installed local implementation has been inspected.

The exact NeuralForecast version used for the original

UVA cluster experiments should also be verified.



\## 6. Attention Metric Definitions



Let a(s,t,k) denote the normalized attention weight

for jurisdiction s, forecast origin t, and historical

lag k.



For every exported attention row:



$$

\\sum\_{k=0}^{11}a\_{s,t,k}=1

$$



\### 6.1 Recent four-week attention



Recent four-week attention is defined as the sum of

attention weights at lags 0, 1, 2, and 3.



$$

R\_{s,t}=\\sum\_{k=0}^{3}a\_{s,t,k}

$$



These positions correspond to:



```text

t-3, t-2, t-1, t

```



The metric measures the fraction of total temporal

attention allocated to the four most recent embedded

historical positions.



For example:



| Historical position | Attention weight |

|---|---:|

| t-3 | 0.08 |

| t-2 | 0.09 |

| t-1 | 0.12 |

| t | 0.15 |

| Total | 0.44 |



In this example, 44% of the temporal attention is

allocated to the four most recent positions.



These numbers are illustrative rather than measured

experimental values.



If attention were uniformly distributed across the

12 historical positions, the recent-four-week

attention would be:



$$

\\frac{4}{12}=0.3333

$$



Values above 0.3333 indicate more attention on the

recent four positions than the uniform reference.



Values below 0.3333 indicate less attention on those

positions than the uniform reference.



\### 6.2 Older eight-week attention



Older eight-week attention is defined as:



$$

O\_{s,t}=\\sum\_{k=4}^{11}a\_{s,t,k}

$$



It represents the attention allocated to positions

t-11 through t-4.



Because the attention distribution is normalized:



$$

O\_{s,t}=1-R\_{s,t}

$$



Recent and older attention are complementary metrics,

not independent quantities.



\### 6.3 State-level mean recent attention



For each state, recent-four-week attention is averaged

across its weekly forecast origins.



$$

\\overline{R}\_s=

\\frac{1}{T\_s}

\\sum\_{t=1}^{T\_s}R\_{s,t}

$$



For the reported experiment, T\_s = 18.



This produces one mean recent-attention value per

jurisdiction.



The overall mean is subsequently calculated across

the 51 jurisdictions, giving each equal weight.



\### 6.4 Maximum-attention lag



For each jurisdiction and forecast origin, the

maximum-attention lag is the historical lag receiving

the largest aggregated attention weight:



$$

L\_{s,t}=\\arg\\max\_{k\\in\\{0,\\ldots,11\\}}a\_{s,t,k}

$$



For example, if the largest attention weight occurs

at lag 7, the maximum-attention lag is 7.



The implementation breaks exact ties in favor of the

smaller lag.



The median maximum-attention lag is first calculated

across weekly forecast origins within each state:



$$

M\_s=\\operatorname{median}\_t(L\_{s,t})

$$



The median of these state-level medians is then

calculated across jurisdictions:



$$

M=\\operatorname{median}\_s(M\_s)

$$



This is the procedure underlying the reported

values of 6.5 and 2.5 weeks.



Fractional values arise from the median calculation.



There are no fractional-week positions in the actual

12-week input window.



This metric identifies the location of the peak

attention weight. It does not measure the number of

historical weeks used by the model.



It is distinct from recent-four-week attention.



\## 7. ED versus Hospitalization-Only Results



\### 7.1 Aggregate results



| Metric | With ED | Without ED |

|---|---:|---:|

| Mean recent-four-week attention | 0.3447 | 0.3710 |

| Mean recent-four-week attention (%) | 34.47 | 37.10 |

| Mean older-eight-week attention (%) | 65.53 | 62.90 |

| Median state-level maximum-attention lag | 6.5 | 2.5 |

| Maximum exported row-sum error | 1.30e-7 | 1.38e-7 |



The hospitalization-only models allocate approximately

2.63 percentage points more attention to the four

most recent temporal positions.



The median peak-attention lag also shifts toward

more recent history in the hospitalization-only

configuration.



These findings indicate a difference in the temporal

attention distributions learned by the two model

configurations.



\### 7.2 Interpretation



The ED-enabled model tends to allocate relatively more

attention to older embedded temporal positions.



The hospitalization-only model tends to allocate

relatively more attention to recent positions.



However, this effect is not universal across states.



Missouri, Colorado, Maryland, and Virginia exhibit

relatively large reductions in recent attention when

ED is included.



Washington and Wyoming exhibit the opposite pattern.



The results do not establish that older observations

are inherently more informative when ED is present.



They also do not establish which input feature is

responsible for the observed attention distribution.



The two configurations are trained separately and

can have different historical training coverage.



\### 7.3 Normalization verification



All exported attention rows were checked by summing

the 12 stored attention values and calculating the

absolute deviation from one.



$$

\\epsilon\_{s,t}=

\\left|\\sum\_{k=0}^{11}a\_{s,t,k}-1\\right|

$$



The maximum observed deviation was approximately

1.4e-7 across the two experiments.



This verifies normalization of the exported attention

distributions to floating-point precision.



Because the aggregation procedure explicitly normalizes

the vectors, this check does not independently verify

every raw attention matrix.



The underlying implementation also uses softmax for

selected queries and uniform attention for the

remaining queries.



\## 8. Attention versus Absolute Forecast Performance



\### 8.1 Objective



This experiment investigates whether jurisdictions

with lower forecasting errors exhibit different

temporal attention patterns from jurisdictions with

higher forecasting errors.



The experiment does not manually alter or enforce

the attention distribution.



It is an observational comparison of learned

attention and forecast performance.



\### 8.2 Data matching



The Informer+ED attention summaries are joined with

existing state-level Informer+ED forecast metrics.



There are 47 overlapping jurisdictions.



For each jurisdiction, the forecast RMSE is averaged

across forecast horizons one through four:



$$

\\overline{\\mathrm{RMSE}}\_s=

\\frac{1}{4}

\\sum\_{h=1}^{4}\\mathrm{RMSE}\_{s,h}

$$



The forecasting performance metrics come from the

existing all-state forecasting experiment.



The exact correspondence between fitted models,

forecast origins, and evaluation periods has not

yet been established.



The comparison is therefore exploratory.



\### 8.3 Scatter plot definition



Each point represents one jurisdiction.



The horizontal axis is:



$$

x\_s=\\overline{R}\_s

$$



This is the mean fraction of temporal attention

allocated to the four most recent historical

positions, averaged across 18 weekly forecast origins.



The vertical axis is:



$$

y\_s=\\overline{\\mathrm{RMSE}}\_s

$$



This is the jurisdiction's mean Informer+ED forecasting

RMSE across horizons one through four.



The horizontal axis is not RMSE, maximum-attention

lag, or feature-specific attention.



The vertical axis is absolute forecast RMSE, not

improvement relative to another model.



A lower vertical-axis value indicates lower absolute

forecasting error.



\### 8.4 Results



Spearman rank correlations between the attention

statistics and mean forecast RMSE were calculated.



| Attention statistic | Spearman correlation with RMSE |

|---|---:|

| Mean recent-four-week attention | -0.273 |

| Mean older-eight-week attention | +0.273 |

| Median maximum-attention lag | +0.044 |

| Mean maximum attention weight | -0.087 |

| Mean attention entropy | +0.170 |



The recent-four-week attention statistic exhibits

a weak negative association with RMSE.



Jurisdictions that allocate more temporal attention

to recent observations tend to exhibit somewhat

lower absolute forecasting error.



However, this association is weak and contains

substantial variation across jurisdictions.



For example, California allocates approximately 44%

of its attention to recent positions and has relatively

low RMSE.



South Dakota allocates approximately 41% of its

attention to recent positions but has relatively

high RMSE.



The median maximum-attention lag exhibits almost no

monotonic relationship with RMSE in the current

comparison.



\### 8.5 Best versus worst forecasting jurisdictions



The 12 jurisdictions with the lowest mean RMSE and

the 12 jurisdictions with the highest mean RMSE were

compared.



| Metric | Lowest-RMSE group | Highest-RMSE group |

|---|---:|---:|

| Mean recent-four-week attention | 0.3529 | 0.3353 |

| Mean older-eight-week attention | 0.6471 | 0.6647 |

| Mean maximum attention weight | 0.1835 | 0.1793 |

| Mean attention entropy | 2.3584 | 2.3732 |



The lower-RMSE group allocates slightly more attention

to recent positions.



The differences in attention concentration and entropy

are small.



There is currently insufficient evidence to conclude

that poor forecasting performance is primarily

associated with diffuse attention.



\### 8.6 Attention entropy



Attention entropy measures the dispersion of the

normalized temporal attention distribution:



$$

H\_{s,t}=-\\sum\_{k=0}^{11}

a\_{s,t,k}\\ln(a\_{s,t,k})

$$



Using the natural logarithm, the maximum entropy for

a uniform 12-position distribution is:



$$

\\ln(12)\\approx2.485

$$



Higher entropy indicates a more uniform distribution.

Lower entropy indicates greater concentration on

particular temporal positions.



Entropy is descriptive and does not directly measure

forecast reliability or model confusion.



\## 9. Limitations



1\. Encoder attention is measured over combined

&#x20;  embedded representations rather than individual

&#x20;  input variables.



2\. Attention weights do not establish causal

&#x20;  feature importance.



3\. The ED and hospitalization-only configurations

&#x20;  are trained separately and may have different

&#x20;  historical training coverage.



4\. ProbSparse attention involves random sampling,

&#x20;  including during inference.



5\. Returned attention matrices include uniform rows

&#x20;  for queries not selected by ProbSparse attention.



6\. Attention is aggregated across heads and queries,

&#x20;  which can obscure individual attention patterns.



7\. Only the first encoder layer is analyzed.

&#x20;  Decoder attention and later encoder layers are

&#x20;  not included.



8\. Absolute RMSE depends partly on epidemic magnitude

&#x20;  and is not necessarily comparable across states

&#x20;  without additional normalization.



9\. The attention and performance summaries have not

&#x20;  yet been verified against identical fitted models

&#x20;  and forecast origins.



10\. The local and UVA NeuralForecast implementations

&#x20;   should be checked for version consistency.



11\. Four-row ED shifting must be checked against

&#x20;   calendar-week continuity for every jurisdiction.



\## 10. Future Experiments



\### 10.1 Matched training coverage



Train both ED and hospitalization-only models on

identical historical dates to better isolate the

effect of including ED.



\### 10.2 Feature perturbation



Hold hospitalization history fixed and systematically

perturb the ED feature while keeping model parameters

fixed.



Compare changes in both attention distributions and

forecast predictions.



\### 10.3 Attention reproducibility



Repeat predictions with identical input windows to

quantify the variability introduced by ProbSparse

query selection.



\### 10.4 Forecast-origin-level analysis



Extract attention and forecast errors from the same

prediction call.



Analyze the relationship between temporal attention

and forecast error at individual forecast origins

and forecast horizons.



\### 10.5 Maximum-attention lag versus RMSE



Create an additional visualization with median

maximum-attention lag on the horizontal axis and

forecast RMSE on the vertical axis.



This directly tests whether attention to more distant

historical positions is associated with forecast error.



\### 10.6 Alternative input windows



Repeat the attention analysis using the shorter

eight-week input window selected in the original

agentic Informer experiment.



This will help determine how the available historical

context influences the observed attention distribution.



\## 11. Repository References



\### Experiment scripts



\- \[Informer with ED](../run\_allstate\_weekly\_informer\_attention.py)

\- \[Informer without ED](../run\_allstate\_weekly\_informer\_attention\_noed.py)

\- \[Meeting summary plots](../make\_meeting\_summary\_plots.py)



\### Attention outputs



\- forecast\_results/weekly\_attention/

\- forecast\_results/weekly\_attention\_noed/

\- forecast\_results/weekly\_attention\_ed\_vs\_noed\_summary.csv

\- forecast\_results/informer\_ed\_attention\_vs\_absolute\_performance.csv



\### Visualizations



\- plots/weekly\_attention/

\- plots/weekly\_attention\_noed/

\- plots/meeting\_ed\_vs\_noed\_attention.png

\- plots/meeting\_attention\_vs\_performance.png



\### Implementation references



The following classes and functions were inspected

from the locally installed NeuralForecast package:



\- Informer.\_\_init\_\_

\- Informer.forward

\- DataEmbedding

\- ProbAttention



\### Summary figures



!\[ED versus no-ED attention](../plots/meeting\_ed\_vs\_noed\_attention.png)



!\[Attention versus absolute forecast performance](../plots/meeting\_attention\_vs\_performance.png)



\## 12. Conclusions



The Informer attention mechanism operates on embedded

temporal representations combining hospitalization

history, positional information, and, when enabled,

lagged ED information.



The hospitalization-only model exhibits relatively

more recent temporal attention than the ED-enabled

model in the current experiment.



Recent temporal attention also exhibits a weak

negative association with absolute forecasting RMSE.



These results provide a descriptive view of learned

Informer attention behavior.



Further controlled experiments are necessary to

establish feature-specific contributions and determine

whether temporal attention patterns provide reliable

information about forecasting accuracy.



