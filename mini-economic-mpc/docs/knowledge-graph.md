# Knowledge Graph: mini-economic-mpc

## L1: Definitions
- Economic Stage Cost l(x,u): maps state/input to economic value
- Optimal Steady-State (xs,us): minimizer of l subject to f(x,u)=x
- Storage Function lambda(x): dissipativity certificate
- Rotated Cost L(x,u)=l+lambda(x)-lambda(f(x,u))
- Turnpike Property: trajectories stay near steady-state
- Asymptotic Average Performance: limsup(1/T)*sum(l(xk,uk))
- EMPCProblem, EMPCState, EMPCInput, EMPCOutput

## L2: Core Concepts
- Receding Horizon Principle
- Dissipativity (Angeli et al. 2012)
- Strict Dissipativity, Rotated Cost (Diehl et al. 2011)
- Self-tuning EMPC, Distributed EMPC
- Transient Optimality, Average Constraints

## L3: Mathematical Structures
- LTI (A,B), LTV (Ak,Bk), Bilinear systems
- CSTR Model, Building Thermal Model, Production/Inventory
- Matrix ops (Gaussian elim, Cholesky, Lyapunov)
- Vector ops on state/input spaces

## L4: Fundamental Theorems
- Dissipativity=>Stability (Angeli et al. 2012)
- Rotated Cost Equivalence (Diehl et al. 2011)
- Turnpike Theorem (Grune 2013)
- Asymptotic Average>=Steady-State
- Transient Optimality, Lyapunov for Rotated System
- Quasi-Infinite Horizon MPC (Chen & Allgower 1998)

## L5: Algorithms
- Direct Search, Projected Gradient, SQP
- Riccati Backward/Forward, Finite-Diff Gradient
- Multiple Shooting, Warm-start Strategies
- Optimal Steady-State Search
- Storage Function Design for LTI

## L6: Canonical Problems
- CSTR Economic Optimization (yield vs energy)
- Building Energy Management (cost vs comfort)
- Production/Inventory Planning
- Batch Crystallization, Wind Farm

## L7: Applications
- Smart Grid Demand Response
- Chemical Process Optimization
- Energy-Efficient Building HVAC
- Supply Chain Management
- Tesla Gigafactory, NASA Mars habitat LSS

## L8: Advanced Topics
- Time-Varying Economic Costs
- Stochastic EMPC, Tube-Based Robust EMPC
- Distributed EMPC, Lyapunov-based EMPC
- Incremental Dissipativity, ISS, Pareto analysis

## L9: Research Frontiers
- Meta-Economic MPC, RL+EMPC Integration
- Economic Coalitional MPC, Data-Driven EMPC
- Quantum optimization for EMPC
