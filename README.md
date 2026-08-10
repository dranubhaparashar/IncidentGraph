# IncidentGraph

**Provenance-Preserving Heterogeneous Evidence Fusion for Uncertainty-Aware Multi-Camera Incident Reconstruction**

[![Project](https://img.shields.io/badge/project-IncidentGraph-2f6feb)](https://github.com/dranubhaparashar/IncidentGraph)
[![Language](https://img.shields.io/badge/language-Python-3776AB)](https://www.python.org/)
[![Documentation](https://img.shields.io/badge/docs-GitHub%20Wiki-8250df)](https://github.com/dranubhaparashar/IncidentGraph/wiki)
[![Status](https://img.shields.io/badge/status-research%20prototype-orange)](#research-status-and-claim-boundaries)

IncidentGraph is a research framework for reconstructing multi-camera incidents from heterogeneous evidence while preserving **where evidence came from, what remains uncertain, which claims conflict, and which observations are missing**.

Rather than collapsing all sources into one irreversible decision, the system represents observations, cross-camera associations, event proposals, contradictions, alternatives, and sensor gaps in a typed incident graph. Local recognizers can be replaced independently while the graph contract continues to preserve provenance and uncertainty.

> [!IMPORTANT]
> The current real-data evaluation validates the **local MEVA activity-evidence component**. The complete cross-camera graph pipeline is additionally exercised on a **controlled synthetic diagnostic**. The synthetic graph results are not presented as real-world end-to-end performance or state-of-the-art superiority.

## Table of contents

- [Why IncidentGraph](#why-incidentgraph)
- [Core capabilities](#core-capabilities)
- [System architecture](#system-architecture)
- [Research status and claim boundaries](#research-status-and-claim-boundaries)
- [Real MEVA results](#real-meva-results)
- [Controlled graph diagnostic](#controlled-graph-diagnostic)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Datasets](#datasets)
- [Testing](#testing)
- [Documentation](#documentation)
- [Responsible use](#responsible-use)
- [Known limitations](#known-limitations)
- [Roadmap](#roadmap)
- [Citation](#citation)
- [License](#license)

---

## Why IncidentGraph

Multi-camera reconstruction is not only a classification problem. Evidence can differ in:

- camera and sensor modality;
- local clock and temporal support;
- world-space position;
- appearance representation;
- observation quality;
- semantic granularity;
- confidence calibration;
- availability and missingness.

A conventional fusion system may compress this evidence into a single identity or event decision. IncidentGraph instead keeps an auditable representation of the evidence that supports a conclusion and the evidence that does **not** resolve it.

The guiding rule is simple:

> **Not observed is not the same as did not occur.**

## Core capabilities

| Capability | What IncidentGraph preserves |
|---|---|
| Heterogeneous evidence records | camera, modality, track, time support, location, appearance, quality, evidence reference |
| Actor-centric activity evidence | 16-frame MEVA clips with R3D-18-based recognition |
| Cross-camera association | appearance, time, space, modality and observation quality |
| Provenance | non-empty evidence references on accepted event edges |
| Contradictions | competing hypotheses remain visible rather than being erased |
| Missing evidence | explicit sensor-gap objects instead of negative evidence |
| Calibration | ECE and multiclass Brier reporting; temperature scaling for classifier confidence |
| Benchmarking | time-only, appearance-only, naive-fusion and IncidentGraph comparison under a shared interface |
| Reproducibility | configs, scripts, tests, Docker assets and documented experiment boundaries |

## System architecture

```mermaid
flowchart LR
    A[Multi-camera evidence<br/>RGB / thermal / depth] --> B[Evidence layer<br/>tracks · actor tubes · time · space · quality]
    B --> C[Recognition layer<br/>activity model · appearance descriptor · calibration]
    C --> D[Fusion layer<br/>modality/clock correction · association · event scoring]
    D --> E[Reasoning layer<br/>entity clusters · event edges · contradictions · missing evidence]
    E --> F[IncidentGraph<br/>timeline · confidence · provenance · alternatives]

    P[Immutable provenance plane\nsource · modality · time · evidence reference · quality · confidence]
    P -. carried through .-> B
    P -. carried through .-> C
    P -. carried through .-> D
    P -. carried through .-> E
```

The workflow has three logical phases:

1. **Evidence preparation** — convert source-specific inputs into neutral observation and event-proposal records.
2. **Heterogeneous fusion** — correct source-dependent effects and associate observations across cameras.
3. **Graph reconstruction** — create typed nodes and event edges, retain alternatives, attach provenance, represent sensor gaps, and return an auditable timeline.

## Research status and claim boundaries

IncidentGraph currently has two deliberately separated evaluation scopes.

### 1. Real MEVA component study

The local activity-evidence component is evaluated on a bounded, video-disjoint MEVA subset:

| Property | Value |
|---|---:|
| Downloaded annotated videos | 88 |
| Activity clips | 2,453 |
| Activity classes | 28 |
| Train / validation / test | 1,635 / 379 / 439 |
| Unique test source videos | 12 |
| Frames per clip | 16 |
| Spatial resolution | 112 × 112 |
| Backbone | R3D-18 |
| Random seeds | 1, 21, 42 |
| Model selection | validation macro-F1 |

The actor-centric crop uses annotation-derived actor tubes. It is therefore an **oracle-localization condition**, not a detector-plus-recognizer end-to-end result.

### 2. Controlled IncidentGraph system diagnostic

The full graph software is exercised on 60 generated incidents with heterogeneous modalities, explicit missing evidence and contradictions. This benchmark verifies software semantics under known ground truth; it does **not** establish generalization to an unseen real camera network.

## Real MEVA results

Three-seed mean ± sample standard deviation:

| Method | Accuracy | Macro-F1 | Weighted-F1 | Macro-mAP | Raw ECE | Cal. ECE |
|---|---:|---:|---:|---:|---:|---:|
| **Unweighted actor + full FT** | **0.2134 ± 0.0399** | **0.0718 ± 0.0127** | **0.1414 ± 0.0290** | **0.1517 ± 0.0203** | 0.0982 ± 0.0352 | 0.0852 ± 0.0374 |
| Sampler actor + full FT | 0.1731 ± 0.0461 | 0.0668 ± 0.0348 | 0.1240 ± 0.0531 | 0.1214 ± 0.0184 | 0.1380 ± 0.0451 | **0.0699 ± 0.0294** |
| Loss + sampler actor + full FT | 0.1610 ± 0.0580 | 0.0624 ± 0.0373 | 0.1050 ± 0.0428 | 0.1201 ± 0.0314 | **0.0910 ± 0.0293** | 0.0804 ± 0.0428 |
| Weighted-loss actor + full FT | 0.1974 ± 0.0448 | 0.0576 ± 0.0092 | 0.1279 ± 0.0377 | 0.1277 ± 0.0192 | 0.1128 ± 0.0841 | 0.1120 ± 0.0696 |

Additional observations:

- actor cropping improves macro-F1 by **71.5%** over full-frame input in the controlled seed-42 full-fine-tuning ablation;
- the best single combined-balancing run reaches macro-F1 **0.1055**, but that family is highly seed-sensitive;
- nine classes remain unrecognized on average across the principal methods;
- **155/439 (35.3%)** test clips are never classified correctly across the twelve principal runs;
- the test split is concentrated in only 12 source videos, so source-video-aware sensitivity analysis is required rather than treating all 439 clips as independent incidents.

## Controlled graph diagnostic

Mean ± sample standard deviation across 60 controlled incidents:

| Method | Entity F1 | Event F1 | Conflict F1 | Missing F1 | ECE | Brier | Diagnostic graph score |
|---|---:|---:|---:|---:|---:|---:|---:|
| **IncidentGraph** | 0.943 ± 0.121 | **0.886 ± 0.149** | **0.933 ± 0.252** | **1.000 ± 0.000** | 0.302 ± 0.054 | 0.147 ± 0.066 | **0.923 ± 0.069** |
| Appearance only | **0.961 ± 0.103** | 0.868 ± 0.138 | 0.600 ± 0.494 | 0.400 ± 0.494 | 0.265 ± 0.082 | **0.137 ± 0.084** | 0.795 ± 0.122 |
| Naive fusion | 0.912 ± 0.154 | 0.822 ± 0.178 | 0.600 ± 0.494 | 0.400 ± 0.494 | 0.300 ± 0.056 | 0.147 ± 0.065 | 0.776 ± 0.132 |
| Time only | 0.677 ± 0.145 | 0.656 ± 0.113 | 0.600 ± 0.494 | 0.400 ± 0.494 | **0.254 ± 0.035** | 0.174 ± 0.025 | 0.726 ± 0.110 |

IncidentGraph obtains the highest diagnostic graph score on **45/60 incidents**; appearance-only is highest on 15/60. The result illustrates the distinction between optimizing pairwise identity and preserving the broader evidentiary graph semantics.

> [!WARNING]
> These values are a **controlled software diagnostic**. They must not be cited as real multi-camera end-to-end performance.

## Repository structure

```text
IncidentGraph/
├── adapters/                    # Dataset/source adapters
├── app/                         # API and dashboard entry points
├── configs/                     # Benchmark and real-MEVA configuration
├── docs/                        # Technical project notes
├── incidentgraph/               # Core package
│   ├── deep/                    # Activity / re-ID data and model utilities
│   ├── baselines.py
│   ├── benchmark.py
│   ├── calibration.py
│   ├── evidence.py
│   ├── fusion.py
│   ├── io.py
│   ├── metrics.py
│   ├── synthetic.py
│   └── types.py
├── scripts/                     # Download, preparation, training and evaluation scripts
├── tests/                       # Automated tests
├── wiki/                        # Source copy of the GitHub Wiki pages
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── requirements-deep.txt
```

Model checkpoints, raw datasets, videos and generated experiment outputs are intentionally excluded from the public source repository.

## Installation

### Windows / PowerShell

```powershell
git clone https://github.com/dranubhaparashar/IncidentGraph.git
cd IncidentGraph

python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

For deep-learning dependencies, use the additional dependency file or review the Windows helper script:

```powershell
pip install -r requirements-deep.txt
# or inspect:
.\scripts\install_deep_windows.ps1
```

### Docker

The repository includes a `Dockerfile` and `docker-compose.yml` for containerized execution:

```bash
docker compose up --build
```

Review environment/configuration values before using the container setup with non-demo data.

## Quick start

### Run tests

```powershell
python -m pytest -q
```

### Inspect available experiment commands

```powershell
python .\scripts\benchmark.py --help
python .\scripts\train_meva_activity.py --help
python .\scripts\train_meva_activity_resumable.py --help
python .\scripts\evaluate_meva_activity.py --help
```

### Real-MEVA workflow

The repository includes scripts for annotation download, subset preparation, manifest construction, training, resumable training and evaluation. Start with:

```text
scripts/download_meva_annotations.py
scripts/download_meva_annotated_subset.py
scripts/build_meva_activity_manifest.py
scripts/run_real_meva_pipeline.ps1
scripts/train_meva_activity_resumable.py
scripts/evaluate_meva_activity.py
scripts/evaluate_meva_activity_extended.py
```

Use `docs/REAL_MEVA_AND_DEEP_TRAINING.md` and the Wiki before running a long experiment.

### Synthetic / system diagnostic

The controlled benchmark is implemented through the synthetic-data and benchmark modules/scripts:

```text
configs/synthetic.yaml
scripts/generate_synthetic.py
scripts/benchmark.py
incidentgraph/synthetic.py
incidentgraph/benchmark.py
```

## Datasets

The public repository intentionally does not contain the full datasets.

Supported/adapted sources represented in the codebase include:

- MEVA;
- MEVID;
- MTMMC;
- WILDTRACK;
- CUVA adapter utilities where present in the repository.

See [`docs/DATASETS.md`](docs/DATASETS.md) and the [Datasets Wiki page](https://github.com/dranubhaparashar/IncidentGraph/wiki/Datasets) for dataset-specific preparation notes and redistribution boundaries.

> [!CAUTION]
> Do not commit raw surveillance video, private camera feeds, personal identifiers, credentials, restricted annotations, or dataset material whose license does not permit redistribution.

## Testing

Automated tests are provided under `tests/` for the API, benchmark, MEVA KPF handling and synthetic pipeline.

```powershell
python -m pytest -q
```

For research reporting, automated software tests are not a substitute for experiment-level validation. Keep real-data component results and synthetic system diagnostics separated in reports.

## Documentation

### GitHub Wiki

The full documentation is organized similarly to the project workflow:

1. [Getting Started](https://github.com/dranubhaparashar/IncidentGraph/wiki/Getting-Started)
2. [Architecture](https://github.com/dranubhaparashar/IncidentGraph/wiki/Architecture)
3. [Evidence Model](https://github.com/dranubhaparashar/IncidentGraph/wiki/Evidence-Model)
4. [Activity Recognition](https://github.com/dranubhaparashar/IncidentGraph/wiki/Activity-Recognition)
5. [Cross-Camera Association](https://github.com/dranubhaparashar/IncidentGraph/wiki/Cross-Camera-Association)
6. [Graph Reconstruction](https://github.com/dranubhaparashar/IncidentGraph/wiki/Graph-Reconstruction)
7. [Provenance and Uncertainty](https://github.com/dranubhaparashar/IncidentGraph/wiki/Provenance-and-Uncertainty)
8. [Real MEVA Experiments](https://github.com/dranubhaparashar/IncidentGraph/wiki/Real-MEVA-Experiments)
9. [Synthetic Diagnostic](https://github.com/dranubhaparashar/IncidentGraph/wiki/Synthetic-Diagnostic)
10. [Testing and Quality](https://github.com/dranubhaparashar/IncidentGraph/wiki/Testing-and-Quality)
11. [Responsible Use](https://github.com/dranubhaparashar/IncidentGraph/wiki/Responsible-Use)
12. [Roadmap](https://github.com/dranubhaparashar/IncidentGraph/wiki/Roadmap)

## Responsible use

Multi-camera fusion can affect privacy and civil liberties. IncidentGraph is intended for lawfully acquired data with appropriate access controls, retention policies and human review.

- A graph edge is an **evidentiary hypothesis**, not a declaration of guilt, intention or protected identity.
- Missing observations must not be transformed into negative claims.
- Low-confidence or contradictory hypotheses should be routed to review rather than converted into automated adverse decisions.
- Do not infer sensitive attributes that were not legitimately collected for the authorized task.

See the [Responsible Use](https://github.com/dranubhaparashar/IncidentGraph/wiki/Responsible-Use) page for the project-level guidance.

## Known limitations

The current research package intentionally discloses the following limitations:

1. the real MEVA experiment validates local activity evidence rather than the complete end-to-end IncidentGraph pipeline;
2. the actor-centric MEVA condition uses annotation-derived actor tubes (oracle localization);
3. the real test split contains only 12 independent source videos and is highly concentrated;
4. several fusion constants are reference values exercised in the controlled diagnostic rather than optimized on a real camera network;
5. a real learned cross-camera end-to-end baseline is still required for strong system-level comparative claims;
6. rare and difficult MEVA classes remain poorly recognized.

## Roadmap

Priority research directions:

- real cross-camera identity association on an independent dataset;
- real temporal event linking and graph node/edge evaluation;
- detector/tracker-derived actor tubes instead of oracle localization;
- controlled real-evidence contradiction and missing-camera experiments;
- graph-level calibration under camera/sensor shift;
- scaling analysis with increasing camera and track counts;
- learned fusion modules that preserve the same provenance-aware graph contract.

## Citation

The research manuscript is under preparation. Until a stable publication identifier is available, cite the repository as software and include the exact commit used for an experiment.

```bibtex
@software{parashar_incidentgraph_2026,
  author = {Parashar, Apoorva},
  title = {IncidentGraph: Provenance-Preserving Heterogeneous Evidence Fusion for Uncertainty-Aware Multi-Camera Incident Reconstruction},
  year = {2026},
  url = {https://github.com/dranubhaparashar/IncidentGraph}
}
```

## License

See [`LICENSE`](LICENSE) for the repository's licensing terms. Dataset licenses and third-party model/data licenses remain separate and must be respected independently.

---

**IncidentGraph** · provenance preserved · uncertainty explicit · missing evidence stays unknown · human review for consequential use
