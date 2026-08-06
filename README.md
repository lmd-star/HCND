# Hypergraph-Constrained Neural Dynamics (HCND)

Project repository: <https://github.com/lmd-star/HCND>

## Abstract

Irregular multivariate time-series forecasting aims to infer the future joint state of continuously evolving variables from sparse and asynchronous observations. The problem is inherently underdetermined: the same discrete observations may be consistent with multiple continuous trajectories, while purely data-driven models provide no explicit mechanism for enforcing known high-order relations among variables. Differential equations can narrow this solution space by constraining state evolution, but explicit governing equations are unavailable for many complex systems. We introduce *Hypergraph-Constrained Neural Dynamics* (HCND), a general framework that transforms domain-knowledge-defined variable groups into structural constraints on continuous state evolution. HCND represents high-order relations with a variable hypergraph and uses its Laplacian as a cross-variable coupling operator. Combining this operator with node-local dynamics yields a knowledge-defined state equation. Asynchronous observation events trigger variable-level boundary-state updates, and a conditional neural solution uses each updated state as an exact boundary to represent the continuous trajectory between events. Through automatic differentiation, HCND minimizes the state-equation residual at inter-event collocation points, thereby using high-order variable relations to constrain unobserved continuous trajectories. This design enables prediction along constrained trajectories without numerical ordinary differential equation integration. Experiments on four real-world datasets spanning healthcare, biomechanics, and climate science demonstrate competitive performance in irregular multivariate time-series forecasting.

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
