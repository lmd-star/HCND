# Hypergraph-Constrained Neural Dynamics (HCND)

HCND is a framework for irregular multivariate time-series forecasting. It converts domain-knowledge-defined variable groups into hypergraph structural constraints on continuous state evolution between asynchronous observation events.

Project repository: <https://github.com/lmd-star/HCND>

## Framework

![Overview of Hypergraph-Constrained Neural Dynamics](fig/hcnd-framework.png)

[Download the framework figure as a vector PDF](fig/fig2.pdf).

## Method at a glance

- Asynchronous observations trigger variable-level boundary-state updates.
- A domain-informed hypergraph Laplacian encodes high-order relations among variables.
- A conditional neural solution represents the continuous trajectory from each event boundary.
- Automatic differentiation evaluates the dynamics residual at inter-event collocation points.
- Variable-specific decoders produce the multivariate state at an arbitrary query time.

## Manuscript

**Hypergraph-Constrained Neural Dynamics for Irregular Multivariate Time-Series Forecasting**

This repository currently provides the HCND framework figure. Additional implementation and reproducibility materials will be added when they are ready for release.
