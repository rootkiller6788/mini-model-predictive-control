# Gap Report -- Linear MPC

## Current Gaps

### L8: Advanced Topics (Partial -> needs implementation)
1. Tube-based robust MPC: documented in Lean, not implemented in C -- Priority: MEDIUM
2. Explicit MPC (multi-parametric QP): not implemented -- Priority: LOW
3. Stochastic MPC with chance constraints: not implemented -- Priority: LOW

### L9: Research Frontiers (Partial -- documentation only)
1. Data-driven MPC (DeePC): documented, no implementation -- Priority: LOW
2. Learning-based MPC (GP-MPC): documented, no implementation -- Priority: LOW
3. Event-triggered MPC: documented, no implementation -- Priority: LOW

## Completed Items
- L1-L7: All complete per SKILL.md requirements
- L4: DARE solver, Lyapunov check, recursive feasibility theorem (C + Lean)
- L5: 4 QP solver types, DARE iteration, eigenvalue QR, matrix exponential
- L6: 5 canonical problems with examples
- L7: 4 real-world applications with system parameters from literature
