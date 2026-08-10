# Benchmark protocol

## Task

Given heterogeneous observations and event proposals from multiple cameras, reconstruct a graph containing entities, actions, objects, locations, timestamps, provenance, conflicts, and sensor gaps.

## Splits

For a real benchmark, split by scenario and recording day—not random frames—to reduce leakage.

## Baselines

1. Time-only association
2. Appearance-only association
3. Fixed weighted fusion
4. Learned multi-camera tracker
5. Graph neural fusion
6. Video-language incident captioning
7. Proposed provenance-preserving fusion

## Required metrics

### Entity level

- IDF1
- HOTA
- AssA
- pairwise association F1

### Event level

- subject–relation–object precision/recall/F1
- temporal IoU
- temporal-order accuracy
- event graph edit distance

### Trustworthiness

- evidence provenance precision and recall
- unsupported-edge rate
- contradiction detection F1
- missing-evidence detection F1
- expected calibration error
- Brier score
- selective risk versus coverage

### Robustness

- camera dropout
- modality dropout
- clock offset
- frame loss
- false event proposals
- contradictory tracks
- map/GPS corruption

## Publication rule

Synthetic benchmark scores must never be presented as real-world performance. Run frozen protocols on literature datasets and report all failed cases.
