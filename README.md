# Sequential archive queries in Cascadia predict match eligibility rather than tremor-contrast direction

This repository reproduces a retrospective archive study of how a sequential policy chooses supporting evidence and decides whether a slow-slip/tremor relationship can be assessed. Decisions are scored against data withheld during replay. Query counts, the ability to identify evaluable cases, conditional directional accuracy, and the admission of a new relationship are distinct outcomes.

## Refit and score the policies

Use Python 3.12 and run the commands from the repository root. Checks were run with CPython 3.12.16 and one BLAS thread.

```sh
python -m venv .venv
# Activate with .venv\Scripts\Activate.ps1 in PowerShell or source .venv/bin/activate in bash.
python -m pip install -r requirements.txt
python reproduce.py
```

The default command runs offline from the frozen per-task evidence and adjudication tables. It verifies [file checksums](SHA256SUMS.json), fits each history snapshot, signs the decisions, then joins the outcomes for scoring. It also repeats the three-target, three-source-menu comparison and reconstructs the version register. Runs use a temporary copy so reference tables remain available after scoring. [Reference tables](reference) and [paired replay code](双稿大修07/P2/paired_replay.py) give the results and comparison units.

Four histories starting in 2010 end in 2016, 2018, 2020 and 2022. A recent-history model uses 2019–2022. Each is tested on the same 90 tasks across nine synchronized epochs in 2023–2025. A calendar extension contributes 30 tasks across three epochs in 2026. Tasks from the same epoch share observations. The historical evaluation therefore has nine synchronized epochs for uncertainty analysis. In the conditional direction check, only 30 tasks in five historical epochs and eight tasks in one 2026 epoch had valid outcomes. Historical conditional Brier scores were 0.273413 for the learned policy and 0.272295 for its fixed comparator (lower is better). The registered expressions remained candidates. Query costs are defined archive operations. The replay has no measured analyst time.

## Rebuild evidence before fitting

```sh
python -m pip install -r requirements-raw.txt
python fetch_inputs.py
python reproduce.py --rebuild-evidence
```

The [four full historical downloads](sources/downloads.json) total 296,724,473 bytes. Each record contains the URL, byte size, SHA-256 and the provider MD5. The command preprocesses daily GNSS, constructs historical and 2026 evidence and adjudications, checks eight tables against the archive, and runs the policy comparisons above. For 2026 it starts from the included [derived daily band summaries](互补与取证03/新年份/archive_2026.csv). These preserve the studied version of the extension. A raw-observation reconstruction of the historical portion and a band-summary reconstruction of the extension were verified in a clean copy.

| Data | Public source | Use and version handling |
|---|---|---|
| Historical geodetic displacements and tremor events | [CRESCENT transient-detection benchmark v1.0.7](https://doi.org/10.5281/zenodo.24205435), Bachelot and contributing data centres | 2010–2025. Three NetCDFs cover UNR, PANGA and SOPAC processing. Solutions sharing GNSS receivers are dependent. The accompanying tremor catalogue supplies events. The original record gives the attribution and CC BY 4.0 terms. |
| Tremor detection and catalogue changes | Pacific Northwest Seismic Network [tremor archive](https://pnsn.org/tremor), [Wech, 2021](https://doi.org/10.1029/2021JB022523) | Detection changes at the start of 2017 affect count comparisons. Half-hour occupancy and matched windows are defined in the preparation scripts. |
| Calendar extension | [Nevada Geodetic Laboratory time series](https://geodesy.unr.edu/PlugNPlayPortal.php), IGS20 tenv3, and the [PNSN events service](https://tremorapi.pnsn.org/api/v3.0/events) | Cutoff 6 December 2026. [Request receipts](sources/extension_receipts.csv) record 198 GNSS requests and 12 monthly tremor queries, retrieval times and raw/extract checksums. [Extraction code](互补与取证03/新年份/extend.py) documents conversion to daily summaries. The live services can revise past observations. |
| Auxiliary geophysical checks | EarthScope Consortium / GAGE Level 2 borehole shear at B003 and B004, [strain product documentation](https://earthscopestraintools.readthedocs.io/en/latest/pages/DataAvailability.html). [Ducellier and Creager LFE study](https://doi.org/10.1029/2021JB022986) | [Shear analysis](互补与取证03/独立形变) and [LFE catalogue checks](双稿大修07/P2/lfe_check) are ancillary analyses. LFE request URLs and response digests are in the accompanying sources.csv. Provider waveforms, catalogue responses and annual strain files would be needed for independent raw-level reconstruction of these checks. |

## Code and scope of verification

- [Preprocessing](实测重构02/P2) and [sequential models](互补与取证03/P2) retain the original study directory names for relative imports. The phase problem, a predefined anchor and an expression selected in earlier discovery work are separate replay targets.
- [Evaluability check](双稿大修07/P2/evaluability), [matched action sequences](双稿大修07/P2), and [knowledge registration](互补与取证03/命题登记) implement the three main endpoints. The default test compares every reported reference cell for its specified outputs, including the methods' native action sequences. It does not rerun an unconstrained scientific-discovery search.
- [Figure source and input digests](科学图版05/图件/P2) document the original plots. Full plate regeneration also requires ancillary geographical files, strain records, preprocessed GNSS and the published event index. These supplements are separate from the main replay.
- Data rights and attribution remain with the original providers. Please cite the benchmark and the original instrument and catalogue publications. No additional software licence has been selected for this code.


## Supplementary Diagnostics and Publication Figures

Additional training-history, stratification, detrending and figure scripts are provided under [extensions](extensions):

- **Training histories, eligibility failure breakdown and 7 May 2023 pulse** ([history_and_seasonality_diagnostics.py](extensions/history_and_seasonality_diagnostics.py), [diagnostics/](extensions/diagnostics)): adds the uniformly reprocessed 2017–2022 training window (0.08737 overall, 0.15857 match eligibility), multinomial logistic-regression estimator checks (0.0968 vs 0.1107), task-level 2023–2026 eligibility failure breakdowns (54/60 historical ineligibility from positive-velocity phase imbalance rather than missing records), exact 2026 epoch values and 7 May 2023 ten-band velocity/tremor records.
- **Additive stratification, Epoch I–III decomposition and zero-query seasonal prior** ([epoch_stratification_and_baselines.py](extensions/epoch_stratification_and_baselines.py)): decomposes the shared-source three-class Brier difference (+0.165 × 10⁻³ in 2023–2025; +0.143 × 10⁻³ in 2026) into ineligible (+0.476 × 10⁻³; +0.612 × 10⁻³) versus eligible tasks (−0.459 × 10⁻³; −1.146 × 10⁻³), shows Epoch II contributes 0.00000 directly to the binary match-eligibility difference while all direct gain arises in Epochs I and III, and benchmarks against a zero-query seasonal-epoch prior (0.14901 vs 0.18271 learned and 0.22535 fixed).
- **Harmonic detrending sensitivity, direction-only RL and neighbour sweep** ([sensitivity_experiments.py](extensions/sensitivity_experiments.py)): shows retrospective 2010–2022 harmonic detrending flips binary match-eligibility ranking from +0.04264 to −0.08968 (2023–2025) and +0.03318 to −0.01202 (2026), and confirms that neither direction-only retraining (0.27190 vs 0.32266 fixed) nor varying $k \in \{10, 18, 30\}$ beats training class frequencies (0.25102).
- **Publication figures** ([figures_code/](extensions/figures_code), [editable_ppt/](extensions/editable_ppt)): reproduces Figs. 1–5 using Matplotlib, GMT 6 / PyGMT (SRTM15+ bathymetry and topography), SRTM15+-draped 3D subduction cutaways and editable PowerPoint vector primitives.
- **Offline check**:

```sh
python reproduce.py
python extensions/verify_manuscript_numbers.py
python extensions/epoch_stratification_and_baselines.py
```
