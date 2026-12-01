# EcologicalInterfaces.jl

`EcologicalInterfaces.jl` is the zero-dependency shared interface vocabulary for the
`github.com/ecorecipes` ecological modelling, statistical inference, conservation planning,
and decision-analysis ecosystem.

## What it defines

1. **Model-to-decision adapter verbs:**
   [`with_parameters`](@ref), [`apply_action`](@ref), [`simulate`](@ref),
   [`outcome`](@ref), [`parameter_draws`](@ref), and [`draw_weights`](@ref). Any ecological
   model package can implement these verbs without depending on `DecisionAnalysis.jl` or
   `JuMP.jl`.
2. **Unified utility hierarchy:**
   [`AbstractUtility`](@ref) and [`FunctionUtility`](@ref), imported and re-exported
   identically by both `DecisionAnalysis.jl` and `InfluenceDiagrams.jl` with zero export
   clashes or method ambiguities.
3. **Intervention and spatial-domain traits:**
   [`AbstractEcologicalAction`](@ref), [`NoIntervention`](@ref), [`no_intervention`](@ref),
   [`AbstractSpatialDomain`](@ref), [`spatial_crs`](@ref), [`spatial_extent`](@ref),
   [`spatial_resolution`](@ref), and [`spatial_orientation`](@ref).
4. **Shared trajectory and abundance accessors:**
   [`species_trajectory`](@ref) and [`final_abundance`](@ref), giving ecological model
   packages a clash-free vocabulary for extracting species time series and terminal
   abundances.
5. **Pluggable effective population size definitions:**
   [`AbstractEffectiveSizeDefinition`](@ref), [`EffectiveSizeEstimate`](@ref),
   [`effective_size`](@ref), [`adaptive_variance`](@ref), and
   [`cumulative_effective_size`](@ref) covering variance (`N_{e,V}`), inbreeding
   (`N_{e,I}`), additive-variance (`N_{e,AV}`), proposed directional adaptive
   (`N_{e,adapt}(E)`), coalescent, eigenvalue, mutation, proportional closure, and
   exact multi-generation retention effective sizes.
6. **Pluggable resilience definitions:**
   [`AbstractResilienceDefinition`](@ref), [`ResilienceEstimate`](@ref), and
   [`evaluate_resilience`](@ref) covering asymptotic return rate, reactivity, attenuation,
   inertia, recovery debt, stochastic invariability, persistence probability, evolutionary
   rescue (paired with a non-evolving counterfactual), moving-optimum critical speed, and
   structural stability.

## Installation

```julia
using Pkg
Pkg.Registry.add(RegistrySpec(url = "https://github.com/ecorecipes/EcorecipesRegistry"))
Pkg.add("EcologicalInterfaces")
```
