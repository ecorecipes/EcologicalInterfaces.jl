# EcologicalInterfaces.jl

Zero-dependency shared interface vocabulary for the `ecorecipes` Julia ecosystem.

## What it provides

- **Model-to-decision adapter verbs:** `with_parameters`, `apply_action`, `simulate`, `outcome`, `parameter_draws`, and `draw_weights`. Model packages can extend these verbs directly (with zero transitive dependency cost) and work immediately with `DecisionAnalysis.outcomes`.
- **Unified utility hierarchy:** `AbstractUtility` and `FunctionUtility`, imported and re-exported by both `DecisionAnalysis.jl` and `InfluenceDiagrams.jl` to eliminate export clashes.
- **Intervention & spatial traits:** `AbstractEcologicalAction`, `NoIntervention` / `no_intervention`, `AbstractSpatialDomain`, `spatial_crs`, `spatial_extent`, `spatial_resolution`, and `spatial_orientation`.
- **Shared trajectory & abundance accessors:** `species_trajectory` and `final_abundance`.

## Design

Strictly Catlab-free, JuMP-free, and zero-dependency (following ADR 0009).
