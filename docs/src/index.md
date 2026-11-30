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
   [`AbstractSpatialDomain`](@ref), [`spatial_crs`](@ref), [`spatial_extent`](@ref), and
   [`spatial_resolution`](@ref).

## Installation

```julia
using Pkg
Pkg.Registry.add(RegistrySpec(url = "https://github.com/ecorecipes/EcorecipesRegistry"))
Pkg.add("EcologicalInterfaces")
```
