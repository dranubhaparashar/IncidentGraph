# Dataset plan

## IncidentGraph-Synth

Included and generated locally. It provides a complete runnable benchmark with RGB, thermal, depth, clock offsets, missing evidence, contradictions, event proposals, and ground-truth graphs.

## MEVA

Primary real-world incident reconstruction source. Public through AWS Open Data. It includes multi-view ground cameras, RGB/thermal coverage, UAV data, GPS, camera models, site information, and activity annotations. The repository includes a bounded downloader because the public release is very large.

## MTMMC

Primary RGB–thermal multi-camera tracking validation source. Access requires a signed agreement and author approval. No dataset files are redistributed.

## WILDTRACK

Multi-camera geometry and cross-view entity-association validation. Use the official local dataset with the included converter.

## CUVA

Causal anomaly understanding and what/why/how language supervision. It is not a multi-camera tracking dataset. Use it only for causal-description and consequence evaluation.

## Recommended research sequence

1. Validate all software and metrics on IncidentGraph-Synth.
2. Validate geometry and entity association on WILDTRACK.
3. Validate RGB–thermal tracking on MTMMC after access approval.
4. Build the main event-reconstruction benchmark on a focused MEVA subset.
5. Add CUVA only for causal-language evaluation.
