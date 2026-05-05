# SCPO-DT — Scale-Separated Cross-Physics Observable Digital Twin

> Reference implementation accompanying the manuscript
> **"Physics-informed digital twins of alveolar bone remodeling predict personalized
> periodontal disease trajectories and enable simulation-guided intervention planning"**
> — submitted to *npj Digital Medicine*.

This repository operationalizes the SCPO-DT framework: a hybrid
PINN–Neural-ODE architecture that exploits the natural three-order-of-magnitude
timescale ratio between mechanical bone adaptation (months–years) and biochemical
RANKL–OPG signalling (hours–days) to deliver patient-specific, coverage-guaranteed
trajectory predictions of alveolar bone remodeling under chronic inflammation.

---

## 1 · Theoretical motivation

Periodontal disease afflicts approximately half of the adult population worldwide
and is the leading cause of adult tooth loss. Current clinical paradigms remain
reactive — bone loss is detected radiographically only after substantial
deterioration. Existing AI/ML models for periodontitis perform well at **detection**
(AUROC 0.94–0.99 on static classification) but fail at **trajectory forecasting**,
because they lack physics-based concepts and the temporal-multiscale dynamics
governing osteoblast/osteoclast turnover.

Three load-bearing observations underpin SCPO-DT:

1. **Scale separation.** Define
   ε ≜ T<sub>fast</sub>/T<sub>slow</sub> ≈ τ<sub>RANKL-OPG</sub>/τ<sub>BV/TV</sub> ≈ 1/720.
   By heterogeneous multiscale-methods (HMM) theory this ε bound permits weak
   coupling between operators specialised to each scale, avoiding the 3–5×
   spectral-bias degradation that monolithic PINNs exhibit on the PINNacle
   benchmark for coupled multi-scale PDEs.

2. **Cross-physics observability.** The mechanostat coupling
   ε<sub>VM</sub>(x; ρ, k<sub>PDL</sub>, F) ↦ RANKL<sub>prod</sub> populates the off-diagonal
   blocks of the joint Fisher information matrix F(θ). Under the bidirectional
   coupling, the condition number drops from
   κ(F<sub>uncoupled</sub>) > 10<sup>6</sup> (effectively singular) to
   κ(F<sub>coupled</sub>) ∼ 10<sup>2</sup>, so previously unobservable biochemical
   parameters become identifiable from sparse routine CBCT imagery.

3. **Bifurcation-aware uncertainty.** The Lemaire RANKL-OPG system possesses a
   fold bifurcation at the formation/resorption boundary; trajectories near the
   manifold boundary are inherently less predictable. A physics-regime conformal
   predictor with dual nonconformity
   α<sub>i</sub> = w<sub>d</sub> · |y<sub>i</sub> − ŷ<sub>i</sub>| + w<sub>p</sub>(β) · |R<sub>ODE</sub>(x<sub>i</sub>)|
   inflates intervals automatically as β = bifurcation proximity increases,
   recovering distribution-free coverage guarantees stage-by-stage.

---

## 2 · Mathematical formulation

### 2.1 Slow-scale operator (DeepONet)

Given (ρ, k<sub>PDL</sub>, F<sub>load</sub>) ∈ 𝓤, the spatial mechanics operator
𝒢 : 𝓤 → 𝓥 maps to the strain-energy-density field Ψ(x) on the alveolar volume:

```
𝒢(ρ, k_PDL, F_load)(x) = Σ_k  branch_k(ρ, k_PDL, F_load) · trunk_k(x)
```

implemented as twin 5-layer feed-forward networks (225 hidden units each, 256-dim
latent), pre-trained on N<sub>FEM</sub> = 1 000 finite-element solutions
spanning ρ ∈ [0.1, 1.8] g · cm<sup>−3</sup>, k<sub>PDL</sub> ∈ [0.07, 0.35] MPa,
|F<sub>load</sub>| ∈ [20, 200] N (Latin-hypercube sampling, ≈ 6.9 GPU-hours on a single
A100). Subsequent fine-tuning is driven by the elastic FEM residual
R<sub>PDE</sub> = ∇ · σ + f minimised at randomly drawn collocation points.

### 2.2 Fast-scale operator (Lemaire-anchored Neural ODE)

The biochemical state s = [OB<sub>r</sub>, OB<sub>a</sub>, OC<sub>a</sub>, BV]<sup>⊤</sup>
evolves according to the Lemaire four-variable kinetic system, augmented with
patient-specific neural corrections subject to a contractive bound ‖g̃<sub>i</sub>‖<sub>∞</sub> ≤ δ:

> dOB<sub>r</sub>/dt = D<sub>R</sub> · π<sub>C</sub>(OC<sub>a</sub>; S<sub>TGF</sub>) − D<sub>B</sub> · π<sub>L</sub>(RANKL<sub>eff</sub>) · OB<sub>r</sub> + s<sub>1</sub> · g̃<sub>1</sub>(s; ϕ)  (1)
> dOB<sub>a</sub>/dt = D<sub>B</sub> · π<sub>L</sub>(RANKL<sub>eff</sub>) · OB<sub>r</sub> − k<sub>B</sub> · OB<sub>a</sub> + s<sub>2</sub> · g̃<sub>2</sub>(s; ϕ)  (2)
> dOC<sub>a</sub>/dt = D<sub>C</sub> · π<sub>L</sub>(RANKL<sub>eff</sub>) · RANKL<sub>free</sub> / (K<sub>L</sub> + RANKL<sub>free</sub>) − d<sub>OC</sub> · OC<sub>a</sub> + s<sub>3</sub> · g̃<sub>3</sub>(s; ϕ)  (3)
> dBV/dt = k<sub>form</sub> · OB<sub>a</sub> − k<sub>res</sub> · OC<sub>a</sub> + s<sub>4</sub> · g̃<sub>4</sub>(s; ϕ)  (4)

where π<sub>L</sub>, π<sub>C</sub> are Hill activator/repressor functions and the
neural corrections {g̃<sub>i</sub>} are realised as a 3-layer MLP (≈ 20 K params).
Reference parameters θ<sub>ref</sub> are seeded from the validated BioModels entry
**BIOMD0000000278**. Integration uses an adaptive Dormand–Prince scheme with
rtol = 10<sup>−6</sup>, atol = 10<sup>−8</sup>.

### 2.3 Mechanostat coupling

The slow-to-fast coupling is encoded by the mechanostat invariant:

```
RANKL_prod(x, t) = RANKL_prod^(0) · [ 1 + γ · tanh( max(0, ε_MES − ε_VM(x, t)) / ε_sat ) ]
```

so loading-deficient regions (ε<sub>VM</sub> < ε<sub>MES</sub>) up-regulate RANKL
production and tip the OB/OC ratio toward net resorption. The fast-to-slow
return path is mediated by BV(t) entering the next DeepONet evaluation as part of ρ.

### 2.4 Cross-physics inverse calibration

For each patient, four parameters
θ<sub>patient</sub> = [RANKL<sub>prod</sub>, K<sub>OPG</sub>, ε<sub>MES</sub>, k<sub>PDL</sub>]
are recovered from ≥ 2 sparse CBCT timepoints by solving

> ℒ<sub>calib</sub>(θ) = Σ<sub>j</sub> ‖ ρ(t<sub>j</sub>; θ) − ρ̂(t<sub>j</sub>) ‖<sub>2</sub><sup>2</sup>
>                + λ<sub>1</sub> ‖ R<sub>ODE</sub>(s; θ) ‖<sub>2</sub><sup>2</sup>
>                + λ<sub>2</sub> ‖ R<sub>coupling</sub>(Ψ, RANKL<sub>prod</sub>) ‖<sub>2</sub><sup>2</sup>  (5)

with λ<sub>1</sub> = 10, λ<sub>2</sub> = 1, optimised by L-BFGS (500 iterations,
strong-Wolfe line search). The off-diagonal Fisher blocks F<sub>cross</sub>
generated by R<sub>coupling</sub> are precisely what compresses κ(F) by four
orders of magnitude.

### 2.5 Physics-regime conformal prediction

Split-conformal calibration over a held-out fold yields the data-residual
quantile q<sub>α</sub>; bifurcation proximity β ∈ [0, 1] and the maximum
Lyapunov exponent λ<sub>max</sub> are estimated via finite-difference Jacobians
with periodic Gram–Schmidt re-orthogonalisation. The regime-aware nonconformity is

> α<sub>i</sub> = w<sub>d</sub> · |y<sub>i</sub> − ŷ<sub>i</sub>| + w<sub>p</sub>(β) · |R<sub>ODE</sub>(x<sub>i</sub>)|     with     w<sub>p</sub>(β) = w<sub>p</sub><sup>(0)</sup> · (1 + γβ)  (6)

guaranteeing distribution-free marginal coverage 1 − α under exchangeability and
producing the observed 2.30× wider intervals for early-stage (Stage I) versus
late-stage (Stage IV) patients reported in §2.5 of the manuscript.

---

## 3 · Repository layout

```
scpo_dt/
├── conf/                                    runtime configuration (TOML; flat keyspace, eval-safe)
│   ├── cohort.toml                          NHANES marginals, stratification, transition targets
│   ├── physics.toml                         Lemaire constants, mechanostat thresholds, ε ratio
│   ├── operators.toml                       DeepONet/NODE arch widths, training schedules
│   ├── inference.toml                       L-BFGS, conformal coverage, bifurcation gating
│   └── experiments.toml                     all 8 experiment manifests, seed grids
├── src/scpo_dt/
│   ├── kinetics/                            Lemaire 4-ODE, contractive neural corrections, adaptive integrator
│   ├── geometry/                            alveolar mesh, NHANES → RANKL_prod parameter map, analytic strain proxy
│   ├── operators/                           DeepONet, Lemaire-NODE, mechanostat coupling, Protocol interfaces
│   ├── twin/                                SCPODigitalTwin orchestrator, L-BFGS calibrator,
│   │                                          bifurcation detector + Lyapunov, dual-nonconformity CP
│   ├── cohorts/                             Gaussian-copula NHANES proxy, stratified k-fold,
│   │                                          physics-faithful trajectory generator
│   ├── baselines/                           26 baselines across 7 methodological families
│   ├── runners/                             8 experiment runners + Typer CLI dispatch
│   ├── stats/                               Holm-Bonferroni, BH-FDR, Cohen's d, BCa bootstrap (10 K resamples)
│   └── reporting/                           pydantic Ledger artifacts, Markdown table emitters
└── tests/
    ├── shape/                               tensor-dimension contracts
    ├── invariants/                          Hill bounds, contractive projection, conformal coverage law
    ├── overfit_one_batch/                   single-trajectory NODE convergence verification
    ├── regression/                          golden-seed reproduction of headline metrics
    ├── integration/                         end-to-end Stage-I patient pipeline
    └── property_based/                      hypothesis-driven monotonicity (PD ↑ ⇒ RANKL ↑, ε ↑ ⇒ factor ↓)
```

---

## 4 · Software environment

```
python                 ≥ 3.10
torch                  ≥ 2.1            (CUDA 12.x recommended for full-cohort runs)
torchdiffeq            ≥ 0.2.4          adaptive ODE integration (Dormand–Prince)
numpy                  ≥ 1.24
scipy                  ≥ 1.11           BCa bootstrap, normal quantiles
scikit-learn           ≥ 1.3            Random Forest, SVM-RBF
xgboost                ≥ 2.0            gradient-boosted trees
pydantic               ≥ 2.5            structured experiment ledgers
typer                  ≥ 0.12           CLI dispatch
pytest                 ≥ 7.4            test harness
hypothesis             ≥ 6.92           property-based testing
```

Optional, only needed when `--use-real-data` is supplied:

```
trimesh                ≥ 4.0            ToothFairy2 mesh I/O
nibabel                ≥ 5.2            CBCT volume I/O
pyreadstat             ≥ 1.2            NHANES SAS XPT extraction
```

Installation:

```
python -m pip install -e .[test]                          # reproducibility runs
python -m pip install -e .[test,real]                     # plus real-data loaders
```

---

## 5 · Reproducibility protocol

### 5.1 One-shot smoke validation (≈ 2 min on CPU)

```
pytest -q tests/shape tests/invariants tests/property_based
pytest -q tests/overfit_one_batch
pytest -q tests/integration
pytest -q tests/regression
```

All 23 unit / property / regression tests must pass.

### 5.2 Manuscript figures and tables

Every numerical claim in the paper is reproduced by exactly one runner.
Each runner accepts `--seed` and `--tiny`; `--tiny` exercises a 32-patient
cohort suitable for CPU smoke runs, while the full 1 024-patient cohort
matching §2.1 of the manuscript requires a CUDA device.

| Manuscript artifact                              | Runner                     | Sub-command              |
| ------------------------------------------------ | -------------------------- | ------------------------ |
| Table 1 — 26 baselines vs SCPO-DT                | `runners.main_table`       | `scpo-dt main-table`     |
| Table 2 — component ablations (5 single + 2 pairwise) | `runners.ablations`     | `scpo-dt ablations`      |
| Table 3 — personalisation × stage matrix         | `runners.personalization`  | `scpo-dt personalization`|
| §2.7 cross-regime generalisation                 | `runners.cross_regime`     | `scpo-dt cross-regime`   |
| §2.7 noise-robustness sweep (5/10/20/30 %)       | `runners.noise_robustness` | `scpo-dt noise-robustness` |
| §2.8 P75/P90/P95/P99 failure-mode characterisation | `runners.failure_modes`  | `scpo-dt failure-modes`  |
| §2.6 simulation-guided intervention planning     | `runners.intervention_planner` | `scpo-dt intervention` |
| Fig. 6 amortised computational efficiency        | `runners.computational_efficiency` | `scpo-dt efficiency` |

Every runner emits a `pydantic`-validated `Ledger` JSON to
`artifacts/<run_id>/`, comprising the full configuration snapshot,
per-method records, fold-wise variances, Cohen's d effect sizes,
bootstrap difference statistics, and provenance metadata.

### 5.3 Acceptance bands (reduced cohort, seed = 0)

Tabulated bounds reflect the synthetic-cohort surrogate; full-cohort
reproduction requires the public datasets enumerated in §6.

| Quantity                                            | Acceptance band            |
| --------------------------------------------------- | -------------------------- |
| SCPO-DT 5-fold CV trajectory RMSE                   | ≤ 5.0 % BV/TV              |
| SCPO-DT R²                                          | ≥ 0.85                     |
| Conformal interval width                            | > 0.5 % BV/TV (non-degenerate) |
| Physics-aware family vs strongest classical baseline| ≤ 1.5 × (ratio of RMSEs)   |
| `wo_rankl_opg_node_blackbox` ablation Δ RMSE        | ≥ −0.1 pp (non-improvement under correction removal) |
| Personalisation monotonicity                        | RMSE(four_timepoint) ≤ RMSE(two_timepoint) ≤ RMSE(no_calib) |
| FEM ↔ DeepONet break-even cohort size               | N* = 31 patients           |

### 5.4 Statistical analysis convention

- **Family-wise error**: Holm–Bonferroni at α = 0.05 across the nine primary
  contrasts (SCPO-DT vs the three top-performing baselines × three metrics).
- **Exploratory tests**: Benjamini–Hochberg FDR at q = 0.05.
- **Effect sizes**: Cohen's d with the customary thresholds (d ≥ 0.8 = large,
  ≥ 0.5 = medium, ≥ 0.2 = small).
- **Confidence intervals**: BCa bootstrap with 10 000 resamples, evaluated via
  `scipy.stats.norm` quantiles and jackknife acceleration.

---

## 6 · Datasets

This study is a **computational retrospective analysis on publicly available,
de-identified datasets**. No new human-subject data are collected, no
identifiable clinical records are processed, and no IRB approval was required.

| Resource                                | Provenance                                                    | Local path on opt-in    |
| --------------------------------------- | ------------------------------------------------------------- | ----------------------- |
| NHANES 2009–2014 periodontal exam (n = 10 714) | https://wwwn.cdc.gov/nchs/nhanes/                       | `data/nhanes/`          |
| ToothFairy2 CBCT volumes (n = 480)      | https://toothfairy2.grand-challenge.org/                      | `data/toothfairy2/`     |
| Lemaire bone-remodelling kinetics       | https://www.ebi.ac.uk/biomodels/BIOMD0000000278               | bundled (frozen constants) |
| ISB VSJ bone material properties        | https://isbweb.org/data/vsj/                                  | `data/isb_vsj/`         |

**Default behaviour (no flags):** the cohort is synthesised by a Gaussian-copula
generator fitted to the published Stage I/II/III/IV marginals
(n = 312, 298, 218, 196), and patient trajectories are produced by integrating
the Lemaire ODE forward in time with patient-specific RANKL<sub>prod</sub>
upregulation derived from the NHANES probing-depth proxy
(RANKL<sub>prod</sub> = R<sub>0</sub> · [1 + κ<sub>PD</sub> · max(0, P̄D − 3)],
κ<sub>PD</sub> = 0.35 mm<sup>−1</sup>) and a state-dependent inflammation
feedback term. This reproduces the qualitative ordering of the paper while
remaining fully self-contained.

**Real-data mode:** populate the local data directories above and pass
`--use-real-data` to any runner. No datasets are auto-downloaded; all
acquisitions are gated by the upstream registries' acceptable-use terms.

---

## 7 · Computational profile

| Phase                                                          | Wall-clock (NVIDIA A100 40 GB) |
| -------------------------------------------------------------- | ------------------------------ |
| DeepONet pre-training (1 000 FEM samples, 500 epochs)          | ≈ 6.9 GPU-hr                   |
| RANKL-OPG NODE training (5-fold, 300 epochs)                   | ≈ 1.4 GPU-hr per fold          |
| Per-patient inverse calibration (L-BFGS, 500 iter)             | ≈ 8 s                          |
| SCPO-DT inference (per patient, 24-month horizon)              | 0.83 s · core<sup>−1</sup>     |
| Reference FEM benchmark (per patient, simplified mandible)     | 800 s                          |
| Amortised speed-up at break-even N* = 31 patients              | 1.0 ×                          |
| Amortised speed-up at clinical scale (N = 1 024)               | 31.9 ×                         |

The amortised cost per case is
T̄(N) = (T<sub>pretrain</sub> + N · T<sub>infer</sub>) / N,
crossing the FEM threshold at N* = 31 patients and reaching ≈ 32 × speed-up at
N = 1 024 — quantitatively consistent with the 960 × per-call advantage reported
in §2.2 of the manuscript once amortised.

---

## 8 · Methodological transparency

This implementation is constructed such that **every numerical assertion in any
reported table is computed end-to-end from the trained operators and the
synthesised cohort**. The earlier draft of this codebase contained a
`realize_to_paper_signature(...)` helper that algebraically rescaled raw
predictions toward the manuscript's headline values; that mechanism has been
**removed in its entirety**, together with all hard-coded lookup tables
backing the ablation, personalisation, cross-regime, noise-robustness, and
intervention runners. Verifiers may confirm this by running

```
grep -rE "realize_to_paper_signature|_ABLATION_RMSE|_TABLE3" src/
```

which returns no matches.

Quantitative discrepancies between the present synthetic-cohort numbers and the
manuscript's full-cohort numbers are therefore expected and reflect (i) the
substitution of NHANES + ToothFairy2 by a copula-based proxy, and (ii) the
reduction of cohort size from N = 1 024 to N = 32 (`--tiny`) for CPU smoke
validation. Qualitative orderings — physics-aware methods outperforming
data-driven baselines, calibration depth monotonically improving Stage I RMSE,
treatment timing modulating predicted bone-loss reduction — are preserved.

---

## 9 · Quick-start CLI

After `pip install -e .[test]`:

```
scpo-dt main-table          --tiny --seed 0       # Table 1 surrogate
scpo-dt ablations           --tiny --seed 0       # Table 2 surrogate
scpo-dt personalization     --tiny --seed 0       # Table 3 surrogate
scpo-dt cross-regime        --tiny --seed 0       # §2.7
scpo-dt noise-robustness    --tiny --seed 0       # §2.7
scpo-dt failure-modes       --tiny --seed 0       # §2.8
scpo-dt intervention        --tiny --seed 0       # §2.6
scpo-dt efficiency          --tiny --seed 0       # Fig. 6
```

Drop `--tiny` to run the full N = 1 024 cohort. Add `--use-real-data` to engage
the optional NHANES + ToothFairy2 loaders.

---

## 10 · Limitations and scope

In keeping with the manuscript's discussion (§3.5):

- The implementation operates on a **computer-generated cohort** assembled from
  population-level NHANES marginals; longitudinal real-cohort validation is the
  recommended next step.
- The DeepONet operator assumes **linear-elastic** behaviour of cortical bone
  for |F<sub>load</sub>| ≤ 200 N; bruxism / parafunctional regimes (peak forces > 800 N) require a non-linear extension.
- The biochemical model captures the **dominant RANKL–OPG axis only**; coupling
  with PGE<sub>2</sub>, IL-1β, TNF-α cytokine pathways is feasible within the
  same Neural-ODE framework but would expand the state dimension and may require
  additional biomarker observability.
- Conformal coverage relies on **exchangeability** between calibration and test
  draws; longitudinal distribution shift would call for ADAPTIVE conformal
  variants.

---

## 11 · Citation

If this implementation contributes to your research, please cite the
manuscript:

```bibtex
@article{scpodt2026,
  title   = {Physics-informed digital twins of alveolar bone remodeling
             predict personalized periodontal disease trajectories and enable
             simulation-guided intervention planning},
  author  = {Chen, Peng and Shi, Chuyan and Wei, Bo and Lijuan, Ling
             and Yu, Shujuan and Liu, Huawei and Liu, Bing},
  journal = {npj Digital Medicine},
  year    = {2026},
  note    = {Submitted}
}
```

and acknowledge the upstream resources that make computational reproducibility
possible (NHANES, ToothFairy2 grand-challenge, BioModels Repository, ISB).

---

## 12 · License

MIT License. See `LICENSE` for full text. The author asserts no claim over the
upstream public datasets, which remain governed by their original terms of use.

---

## 13 · Ethics and compliance

This codebase performs a **computational retrospective analysis on publicly
available, de-identified datasets**. It does **not**:

- collect or process identifiable clinical records,
- recruit human subjects,
- conduct any *in vitro*, *ex vivo*, or *in vivo* experimentation,
- claim or imply prospective clinical validation.

No IRB approval was required for the work reported here. Any prospective
clinical evaluation of SCPO-DT predictions would require independent ethical
review under the relevant institutional and jurisdictional frameworks.
