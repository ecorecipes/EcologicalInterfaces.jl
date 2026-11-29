"""
    EcologicalInterfaces

Zero-dependency shared interface vocabulary for the `ecorecipes` Julia ecosystem.

Defines:
- The six settled model-to-decision adapter verbs ([`with_parameters`](@ref),
  [`apply_action`](@ref), [`simulate`](@ref), [`outcome`](@ref),
  [`parameter_draws`](@ref), [`draw_weights`](@ref)), so ecological model packages can
  implement decision-analysis compatibility without depending on `DecisionAnalysis.jl` or
  `JuMP.jl`.
- The unified utility supertype [`AbstractUtility`](@ref) and [`FunctionUtility`](@ref)
  shared between `DecisionAnalysis.jl` and `InfluenceDiagrams.jl` with zero export clashes.
- Base intervention ([`AbstractEcologicalAction`](@ref), [`NoIntervention`](@ref),
  [`no_intervention`](@ref)) and spatial-metadata traits ([`AbstractSpatialDomain`](@ref),
  [`spatial_crs`](@ref), [`spatial_extent`](@ref), [`spatial_resolution`](@ref)).

Strictly Catlab-free and zero-dependency (ADR 0009).
"""
module EcologicalInterfaces

export with_parameters, apply_action, simulate, outcome, parameter_draws, draw_weights
export AbstractUtility, FunctionUtility
export AbstractEcologicalAction, NoIntervention, no_intervention
export AbstractSpatialDomain, spatial_crs, spatial_extent, spatial_resolution

# ==============================================================================
# Model-to-decision adapter verbs (Q16)
# ==============================================================================

"""
    with_parameters(prob, θ)

Adapter verb: return a new problem matching `prob` with its uncertain parameters updated
from the draw `θ` (typically a `NamedTuple` holding one row of parameter draws). Must not
mutate `prob`.

In `DecisionAnalysis.outcomes`, the four simulation verbs run in order:
`p = apply_action(with_parameters(prob, θ), action)` followed by
`outcome(p, simulate(p; rng))`.
"""
function with_parameters end

"""
    apply_action(prob, action)

Adapter verb: return a new problem matching `prob` under management intervention `action`
(e.g., a changed rate, a scheduled pulse, culling, vaccination, or [`no_intervention`](@ref)).
Must not mutate `prob`.
"""
function apply_action end

"""
    simulate(prob; rng)

Adapter verb: execute one run of `prob`, drawing any stochasticity exclusively from `rng`
so common random numbers (CRN) remain aligned across actions at a given draw and replicate.
Deterministic models may ignore `rng`.
"""
function simulate end

"""
    outcome(solution) -> NamedTuple
    outcome(prob, solution) -> NamedTuple

Adapter verb: extract a `NamedTuple` of finite real ecological outcomes (counts, biomasses,
persistence indicators, etc.) from one simulation run. The two-argument form defaults to
`outcome(solution)` and should be specialized on `prob` when outcomes depend on problem
metadata or when `solution` is a foreign type.
"""
function outcome end

outcome(prob, solution) = outcome(solution)

"""
    parameter_draws(source)

Adapter verb: return the parameter draws of `source` as a column table (typically a
`NamedTuple` of equal-length vectors, one per named parameter).
"""
function parameter_draws end

"""
    draw_weights(source)

Adapter verb: return normalized nonnegative importance/posterior weights corresponding to
[`parameter_draws`](@ref)`(source)`.
"""
function draw_weights end

# ==============================================================================
# Shared utility hierarchy (Q17)
# ==============================================================================

"""
    AbstractUtility

Shared abstract supertype for ecological and graphical-model utilities across
`DecisionAnalysis.jl` and `InfluenceDiagrams.jl`.
"""
abstract type AbstractUtility end

"""
    FunctionUtility(f; name = :utility)
    FunctionUtility(f, name::Symbol)
    FunctionUtility(scope::AbstractVector{Symbol}, f)

A utility backed by a Julia callable `f`, unified across both:

- **Outcome-table semantics** (`DecisionAnalysis.jl`): `FunctionUtility(f; name = :utility)`
  wraps `f(o::NamedTuple) -> Real` and is callable directly as `u(o)`.
- **Scoped influence-diagram semantics** (`InfluenceDiagrams.jl`):
  `FunctionUtility(scope, f)` wraps `f(labels::Symbol...) -> Real` over `scope::Vector{Symbol}`.
"""
struct FunctionUtility{F} <: AbstractUtility
    f::F
    name::Symbol
    scope::Union{Nothing,Vector{Symbol}}
    function FunctionUtility{F}(f::F, name::Symbol,
                                scope::Union{Nothing,Vector{Symbol}}) where {F}
        return new{F}(f, name, scope)
    end
end

function FunctionUtility(f::F, name::Symbol) where {F}
    return FunctionUtility{F}(f, name, nothing)
end

function FunctionUtility(f::F; name::Union{Symbol,AbstractString}=:utility) where {F}
    return FunctionUtility{F}(f, Symbol(name), nothing)
end

function FunctionUtility(scope::AbstractVector{Symbol}, f::F) where {F}
    return FunctionUtility{F}(f, :utility, collect(Symbol, scope))
end

# Disambiguate `(::AbstractVector{Symbol}, ::Symbol)` so zero method ambiguities exist.
function FunctionUtility(::AbstractVector{Symbol}, ::Symbol)
    throw(ArgumentError("FunctionUtility(scope, f) requires a callable `f`, not a Symbol"))
end

(u::FunctionUtility)(o::NamedTuple) = u.f(o)

function Base.:(==)(a::FunctionUtility, b::FunctionUtility)
    return a.f == b.f && a.name == b.name && a.scope == b.scope
end

function Base.hash(u::FunctionUtility, h::UInt)
    return hash(u.scope, hash(u.name, hash(u.f, hash(:FunctionUtility, h))))
end

# ==============================================================================
# Intervention & spatial-metadata traits
# ==============================================================================

"""
    AbstractEcologicalAction

Optional abstract supertype for typed management interventions across `ecorecipes`.
"""
abstract type AbstractEcologicalAction end

"""
    NoIntervention()

Sentinel baseline action representing business-as-usual / no management intervention.
[`apply_action`](@ref)`(prob, no_intervention)` returns `prob` unchanged by default.
"""
struct NoIntervention <: AbstractEcologicalAction end

"""
    no_intervention

Singleton instance of [`NoIntervention`](@ref).
"""
const no_intervention = NoIntervention()

apply_action(prob, ::NoIntervention) = prob

"""
    AbstractSpatialDomain

Optional abstract supertype for spatial domains carrying coordinate-reference, extent, and
resolution metadata.
"""
abstract type AbstractSpatialDomain end

"""
    spatial_crs(domain)

Return the coordinate reference system (CRS) of `domain`, or `nothing` if unprojected/unset.
"""
spatial_crs(::Any) = nothing

"""
    spatial_extent(domain)

Return the spatial bounding extent of `domain`, or `nothing` if unset.
"""
spatial_extent(::Any) = nothing

"""
    spatial_resolution(domain)

Return the spatial cell/grid resolution of `domain`, or `nothing` if irregular or unset.
"""
spatial_resolution(::Any) = nothing

end # module EcologicalInterfaces
