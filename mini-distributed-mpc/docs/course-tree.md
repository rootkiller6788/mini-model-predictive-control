# Course Tree — Prerequisite Dependency Graph

## DMPC Knowledge Dependencies

```
                          ┌─────────────────────┐
                          │  mini-distributed-mpc│
                          └──────────┬──────────┘
                                     │
            ┌────────────────────────┼────────────────────────┐
            │                        │                        │
    ┌───────▼────────┐   ┌──────────▼──────────┐   ┌─────────▼────────┐
    │ mini-linear-mpc│   │mini-decentralized-ls │   │multi-agent-coord │
    └───────┬────────┘   └──────────┬──────────┘   └─────────┬────────┘
            │                       │                         │
    ┌───────▼────────┐   ┌──────────▼──────────┐   ┌─────────▼────────┐
    │ optimal-control│   │linear-system-theory │   │  graph-theory     │
    └───────┬────────┘   └──────────┬──────────┘   └─────────┬────────┘
            │                       │                         │
            └───────────────────────┼─────────────────────────┘
                                    │
                         ┌──────────▼──────────┐
                         │   linear-algebra    │
                         └─────────────────────┘
```

## Module Internal Dependency Tree

```
DMPC Applications (L7)
    ├── DMPC Decomposition (L5)
    │   ├── Primal Decomposition
    │   ├── Dual Decomposition + ADMM
    │   └── ALADIN (L8)
    ├── DMPC Optimizer (L5)
    │   ├── Active-Set QP
    │   ├── Interior-Point QP
    │   ├── Projected Gradient
    │   ├── Cholesky Factorization
    │   └── KKT System Solver
    ├── DMPC Consensus (L5)
    │   ├── Average Consensus
    │   ├── Max/Min Consensus
    │   ├── Push-Sum
    │   └── Dynamic Consensus
    ├── DMPC Stability (L4)
    │   ├── DARE Solver
    │   ├── LQR Gain
    │   ├── Invariant Set
    │   ├── Lyapunov Analysis
    │   ├── Small-Gain Theorem
    │   └── Tube-Based DMPC (L8)
    ├── DMPC Communication (L3)
    │   ├── Message Passing
    │   ├── Topology Management
    │   └── Delay Modeling
    └── DMPC Core (L1-L3)
        ├── Matrix Operations
        ├── Agent Management
        ├── Prediction/Rollout
        └── Graph Operations
```

## Research Frontier Dependencies (L9)

```
Learning-Based DMPC
    ├── Reinforcement Learning (RL)
    ├── Gaussian Processes
    └── Neural Network Function Approximation

Resilient DMPC
    ├── Byzantine Fault Tolerance
    ├── Attack Detection
    └── Secure Multi-Party Computation

Data-Driven DMPC
    ├── Willems' Fundamental Lemma
    ├── Behavioral System Theory
    └── Hankel Matrix Methods

Quantum DMPC
    ├── Quantum Optimization (QAOA)
    ├── Quantum Annealing
    └── NISQ-era Algorithms
```
