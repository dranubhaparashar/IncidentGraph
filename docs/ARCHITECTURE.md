# Architecture

```text
Evidence sources
RGB | Thermal | Depth | GPS | Camera clocks | Site map | Access logs
                                  |
                                  v
                    Dataset-specific adapters
                                  |
                                  v
                        Neutral evidence records
                                  |
             +--------------------+--------------------+
             |                    |                    |
             v                    v                    v
       Entity association   Event proposals     Gap/conflict signals
             |                    |                    |
             +--------------------+--------------------+
                                  |
                                  v
                  Provenance-preserving graph fusion
                                  |
             +--------------------+--------------------+
             |                    |                    |
             v                    v                    v
        Incident graph       Timeline/report     Alternatives/gaps
             |                    |                    |
             +--------------------+--------------------+
                                  |
                                  v
                        FastAPI + Streamlit UI
```

## Core contracts

`Observation` is the evidence-level entity track contract.

`EventProposal` is a local claim produced by an activity detector, rule, access log, or human annotation.

`IncidentGraph` is the fused output. Every edge stores provenance and confidence.

## Plug-in points

- Person/vehicle/object detector
- Single-camera tracker
- Cross-camera ReID model
- RGB–thermal fusion model
- GPS/map alignment
- Activity detector
- Video-language event proposer
- Uncertainty calibrator
- Contradiction resolver
