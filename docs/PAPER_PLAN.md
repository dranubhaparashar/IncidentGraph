# Transactions paper plan

## Title

**IncidentGraph: Provenance-Preserving Heterogeneous Fusion for Uncertainty-Aware Multi-Camera Incident Reconstruction**

## Central question

Can a surveillance system reconstruct a defensible incident graph from incomplete and contradictory multi-camera evidence while preserving the provenance and uncertainty of every conclusion?

## Required contributions

1. Formal incident reconstruction task and graph schema.
2. Heterogeneous evidence fusion with variable sources.
3. Provenance faithfulness constraint.
4. Contradiction and alternative-hypothesis modelling.
5. Missing-evidence reasoning.
6. New evaluation protocol and benchmark annotations.
7. Real deployment prototype in GaitAI SecureVision.

## Experimental minimum

- MEVA main benchmark subset
- MTMMC tracking and RGB–thermal robustness
- WILDTRACK geometry validation
- CUVA causal-language transfer experiment
- IncidentGraph-Synth stress tests
- component ablations
- human evaluator study for evidentiary correctness

## Real-data experimental ladder

1. **MEVA actor-tube activity recognition:** R3D-18, real public activity annotations, held-out video split.
2. **MEVA temporal detection:** sliding-window inference and temporal mAP on full five-minute clips.
3. **MEVID/MTMMC entity association:** cross-camera identity linking and retrieval metrics.
4. **Curated MEVA-IG graph benchmark:** global entities, event edges, provenance, conflicts and missing evidence.
5. **End-to-end ablation:** detector, tracker/ReID, activity model, graph fusion and calibration.

Do not present Stage 1 alone as complete multi-camera incident reconstruction.
