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
  [`spatial_crs`](@ref), [`spatial_extent`](@ref), [`spatial_resolution`](@ref),
  [`spatial_orientation`](@ref)).
- Shared simulation trajectory and terminal-abundance accessors
  ([`species_trajectory`](@ref), [`final_abundance`](@ref)) so ecological model packages can
  re-export a common extraction vocabulary without export clashes.
- Pluggable effective population size definitions ([`AbstractEffectiveSizeDefinition`](@ref),
  [`EffectiveSizeEstimate`](@ref), [`effective_size`](@ref), [`adaptive_variance`](@ref),
  [`cumulative_effective_size`](@ref)) and pluggable resilience definitions
  ([`AbstractResilienceDefinition`](@ref), [`ResilienceEstimate`](@ref),
  [`evaluate_resilience`](@ref)) so demographic, genetic, community, and eco-evolutionary
  models can dispatch cleanly on alternative operational definitions without circular
  dependencies or licence coupling.
"""
module EcologicalInterfaces

using LinearAlgebra

export with_parameters, apply_action, simulate, outcome, parameter_draws, draw_weights
export AbstractUtility, FunctionUtility
export AbstractEcologicalAction, NoIntervention, no_intervention
export AbstractSpatialDomain,
    spatial_crs, spatial_extent, spatial_resolution, spatial_orientation
export species_trajectory, final_abundance
export AbstractEffectiveSizeDefinition, EffectiveSizeEstimate
export VarianceEffectiveSize, InbreedingEffectiveSize, AdditiveVarianceEffectiveSize
export DirectionalAdaptiveEffectiveSize, CoalescentEffectiveSize, EigenvalueEffectiveSize
export MutationEffectiveSize, ProportionalEffectiveSize, TemporalHarmonicEffectiveSize
export effective_size, adaptive_variance, cumulative_effective_size
export AbstractResilienceDefinition, ResilienceEstimate
export AsymptoticResilience, TransientReactivity, TransientAttenuation, TransientInertia
export RecoveryDebtResilience, StochasticInvariability, PersistenceResilience
export EvolutionaryRescueResilience, CriticalSpeedResilience, StructuralStabilityResilience
export evaluate_resilience
export dominant_eigenvalue, perron_eigenvectors
export NextGenerationResult, next_generation, validate_dfe_subsystem

public marginal, evaluate, infer, posterior, sensitivity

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

@noinline outcome(solution) = throw(MethodError(outcome, (solution,)))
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
    scope::Union{Nothing, Vector{Symbol}}
    function FunctionUtility{F}(
            f::F,
            name::Symbol,
            scope::Union{Nothing, Vector{Symbol}}
        ) where {F}
        return new{F}(f, name, scope)
    end
end

function FunctionUtility(f::F, name::Symbol) where {F}
    return FunctionUtility{F}(f, name, nothing)
end

function FunctionUtility(f::F; name::Union{Symbol, AbstractString} = :utility) where {F}
    return FunctionUtility{F}(f, Symbol(name), nothing)
end

function FunctionUtility(scope::AbstractVector{Symbol}, f::F) where {F}
    return FunctionUtility{F}(f, :utility, collect(Symbol, scope))
end

# Disambiguate `(::AbstractVector{Symbol}, ::Symbol)` so zero method ambiguities exist.
function FunctionUtility(::AbstractVector{Symbol}, ::Symbol)
    return throw(ArgumentError("FunctionUtility(scope, f) requires a callable `f`, not a Symbol"))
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

Optional abstract supertype for spatial domains carrying coordinate-reference, extent,
resolution, and orientation metadata.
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

"""
    spatial_orientation(domain)

Return the grid/axis orientation convention of `domain`, or `nothing` if irregular or unset.

Canonical return conventions across `ecorecipes`:

- `:north_up`: row 1 is the northernmost row (`y` decreases with row index, standard
  GeoTIFF/raster image convention).
- `:south_up`: row 1 is the southernmost row (`y` increases with row index).
- `:xy_ascending`: axis 1 is ascending `x` (longitude/easting) and axis 2 is ascending `y`
  (latitude/northing), standard Cartesian `(x, y)` grid indexing.
- `nothing`: orientation is unspecified or not applicable (e.g. irregular meshes or graphs).
"""
spatial_orientation(::Any) = nothing

# ==============================================================================
# Shared trajectory & terminal-abundance verbs
# ==============================================================================

"""
    species_trajectory(sim, species::Union{Integer,Symbol}) -> AbstractVector

Shared trajectory-extraction verb returning the time-series abundance or biomass vector for
`species` (identified by integer index or `Symbol` name) from simulation result `sim`.

Model packages extend this verb on their simulation or solution types and re-export it so
packages can be loaded together without export clashes.
"""
function species_trajectory end

"""
    final_abundance(sim)
    final_abundance(sim, species::Union{Integer,Symbol})

Shared terminal-abundance verb returning abundance or biomass at the final simulated time
point of `sim`:

- `final_abundance(sim)`: terminal abundance across all species or populations in `sim`
  (e.g. a keyed dictionary, vector, or scalar total depending on `sim`).
- `final_abundance(sim, species)`: terminal abundance for a single `species` (identified by
  integer index or `Symbol` name).

Model packages extend this verb on their simulation or solution types and re-export it so
packages can be loaded together without export clashes.
"""
function final_abundance end

# ==============================================================================
# Pluggable effective population size definitions
# ==============================================================================

"""
    AbstractEffectiveSizeDefinition

Abstract supertype for pluggable definitions of effective population size (`N_e`).

Because variance, inbreeding, coalescent, eigenvalue, mutation, and additive-variance
effective sizes coincide only in an idealised Wright-Fisher population, models dispatch on
an explicit `AbstractEffectiveSizeDefinition` via [`effective_size`](@ref) rather than
assuming a single universal `N_e`.
"""
abstract type AbstractEffectiveSizeDefinition end

"""
    VarianceEffectiveSize()

Variance effective population size (`N_{e,V}`), matching the conditional variance of
neutral allele-frequency increments: `Var(Delta p | p) = p(1 - p) / (ploidy * N_{e,V})`.
"""
struct VarianceEffectiveSize <: AbstractEffectiveSizeDefinition end

"""
    InbreedingEffectiveSize()

Inbreeding effective population size (`N_{e,I}`), matching the per-generation increase in
identity by descent: `Delta F_t = (F_{t+1} - F_t) / (1 - F_t)` and
`N_{e,I}(t) = 1 / (ploidy * Delta F_t)`.
"""
struct InbreedingEffectiveSize <: AbstractEffectiveSizeDefinition end

"""
    AdditiveVarianceEffectiveSize()

Additive genetic variance effective population size (`N_{e,AV}`), matching one-generation
retention of additive genetic variance under drift:
`N_{e,AV}(t) = V_A(t) / (ploidy * (V_A(t) - E[V_A(t+1) | X_t]))`.
"""
struct AdditiveVarianceEffectiveSize <: AbstractEffectiveSizeDefinition end

"""
    DirectionalAdaptiveEffectiveSize(selection_gradient)

Proposed directional adaptive-variance retention effective size (`N_{e,adapt}(E)`),
measuring neutral drift loss of environment-specific adaptive variance
`A(E) = beta(E)' G(E) beta(E)` along `selection_gradient::Vector{Float64}`.

Note: this is an exploratory proposed extension, not an established population-genetics
standard. When `A(E) == 0` or expected variance increases (`retention_rate > 1`),
`EffectiveSizeEstimate.value` is `NaN` while `retention_rate` records the signed ratio
rather than forcing a positive effective size.
"""
struct DirectionalAdaptiveEffectiveSize <: AbstractEffectiveSizeDefinition
    selection_gradient::Vector{Float64}
    function DirectionalAdaptiveEffectiveSize(beta::AbstractVector{<:Real})
        v = Float64.(collect(beta))
        isempty(v) && throw(ArgumentError("selection_gradient must be non-empty"))
        return new(v)
    end
end

function Base.:(==)(
        a::DirectionalAdaptiveEffectiveSize,
        b::DirectionalAdaptiveEffectiveSize
    )
    return a.selection_gradient == b.selection_gradient
end

function Base.hash(a::DirectionalAdaptiveEffectiveSize, h::UInt)
    return hash(a.selection_gradient, hash(:DirectionalAdaptiveEffectiveSize, h))
end

"""
    CoalescentEffectiveSize(; mutation_rate = nothing)

Coalescent effective population size (`N_{e,C}`), matching pairwise lineage coalescence rate
`1 / (ploidy * N_{e,C})` or neutral pairwise diversity `pi = 2 * ploidy * N_{e,C} * mu`
when `mutation_rate` (`mu`) is supplied.
"""
struct CoalescentEffectiveSize <: AbstractEffectiveSizeDefinition
    mutation_rate::Union{Nothing, Float64}
    function CoalescentEffectiveSize(; mutation_rate::Union{Nothing, Real} = nothing)
        mu = isnothing(mutation_rate) ? nothing : Float64(mutation_rate)
        if !isnothing(mu) && !(mu > 0.0 && isfinite(mu))
            throw(ArgumentError("mutation_rate must be positive and finite"))
        end
        return new(mu)
    end
end

"""
    EigenvalueEffectiveSize()

Eigenvalue effective population size (`N_{e,lambda}`), matching the asymptotic decay rate
`lambda` of genetic variation in a specified transition system via
`N_{e,lambda} = 1 / (ploidy * (1 - lambda))`.
"""
struct EigenvalueEffectiveSize <: AbstractEffectiveSizeDefinition end

"""
    MutationEffectiveSize(; mutation_rate = nothing)

Mutation-drift equilibrium effective population size (`N_{e,mu}`).
"""
struct MutationEffectiveSize <: AbstractEffectiveSizeDefinition
    mutation_rate::Union{Nothing, Float64}
    function MutationEffectiveSize(; mutation_rate::Union{Nothing, Real} = nothing)
        mu = isnothing(mutation_rate) ? nothing : Float64(mutation_rate)
        if !isnothing(mu) && !(mu > 0.0 && isfinite(mu))
            throw(ArgumentError("mutation_rate must be positive and finite"))
        end
        return new(mu)
    end
end

"""
    ProportionalEffectiveSize(rho::Real)

Provisional exploratory closure `N_e(t) = rho * N(t)` relating effective size to census
abundance `N(t)`. Always records `source = :imposed` in [`EffectiveSizeEstimate`](@ref)
to distinguish an assumed ratio from a mechanistic genetic estimate.
"""
struct ProportionalEffectiveSize <: AbstractEffectiveSizeDefinition
    rho::Float64
    function ProportionalEffectiveSize(rho::Real)
        r = Float64(rho)
        (r > 0.0 && isfinite(r)) || throw(ArgumentError("rho must be positive and finite"))
        return new(r)
    end
end

"""
    TemporalHarmonicEffectiveSize(inner = InbreedingEffectiveSize(); exact = true)

Multi-generation equivalent constant effective size wrapping a per-generation definition
`inner`. When `exact = true`, uses the exact neutral variance-retention recurrence
`Q_T = prod_t (1 - 1 / (ploidy * N_e(t)))` and `N_e^(T) = 1 / (ploidy * (1 - Q_T^(1/T)))`;
when `exact = false`, uses the classical harmonic-mean approximation.
"""
struct TemporalHarmonicEffectiveSize{D <: AbstractEffectiveSizeDefinition} <:
    AbstractEffectiveSizeDefinition
    inner::D
    exact::Bool
    function TemporalHarmonicEffectiveSize(
            inner::D = InbreedingEffectiveSize();
            exact::Bool = true
        ) where {D <: AbstractEffectiveSizeDefinition}
        return new{D}(inner, exact)
    end
end

"""
    EffectiveSizeEstimate

Structured result returned by [`effective_size`](@ref) carrying both the numeric estimate
and explicit biological/statistical provenance:

- `value::Float64`: estimated effective size (`Inf` when drift loss is zero; `NaN` when
  the definition is undefined, e.g. zero adaptive variance or net variance increase).
- `retention_rate::Float64`: signed per-generation fractional retention (`1 - 1/(ploidy*N_e)`
  or empirical `V_{t+1}/V_t`), preserved even when `value` is `NaN`.
- `definition::AbstractEffectiveSizeDefinition`: the exact definition evaluated.
- `scope::Symbol`: `:local`, `:deme`, `:global`, or `:metapopulation`.
- `timescale::Symbol`: `:contemporary`, `:historical`, `:prospective`, or `:multi_generation`.
- `source::Symbol`: `:estimated`, `:imposed`, or `:analytical`.
- `ploidy::Int`: ploidy convention (default `2` for diploid autosomal loci).
- `notes::String`: optional assumptions or edge-case notes.
"""
struct EffectiveSizeEstimate{D <: AbstractEffectiveSizeDefinition}
    value::Float64
    retention_rate::Float64
    definition::D
    scope::Symbol
    timescale::Symbol
    source::Symbol
    ploidy::Int
    notes::String
    function EffectiveSizeEstimate(
            value::Real,
            retention_rate::Real,
            definition::D;
            scope::Symbol = :local,
            timescale::Symbol = :contemporary,
            source::Symbol = :estimated,
            ploidy::Int = 2,
            notes::AbstractString = ""
        ) where {D <: AbstractEffectiveSizeDefinition}
        ploidy >= 1 || throw(ArgumentError("ploidy must be at least 1"))
        return new{D}(
            Float64(value),
            Float64(retention_rate),
            definition,
            scope,
            timescale,
            source,
            ploidy,
            String(notes)
        )
    end
end

"""
    adaptive_variance(G::AbstractMatrix, beta::AbstractVector) -> Float64

Compute environment-specific directional adaptive genetic variance `A(E) = beta' * G * beta`,
where `G` is a symmetric positive-semidefinite additive genetic covariance matrix and `beta`
is the phenotypic selection gradient.
"""
function adaptive_variance(G::AbstractMatrix{<:Real}, beta::AbstractVector{<:Real})
    n, m = size(G)
    n == m || throw(DimensionMismatch("G must be square, got ($n, $m)"))
    length(beta) == n ||
        throw(DimensionMismatch("length(beta) ($(length(beta))) must match size(G, 1) ($n)"))
    acc = 0.0
    @inbounds for j in 1:n
        bj = Float64(beta[j])
        for i in 1:n
            acc += Float64(beta[i]) * Float64(G[i, j]) * bj
        end
    end
    return acc
end

function _retention_to_ne(v_t::Float64, v_next::Float64, ploidy::Int)
    if !(v_t > 0.0 && isfinite(v_t)) || !isfinite(v_next)
        return (
            NaN,
            NaN,
            "initial variance is zero or non-finite; retention ratio undefined",
        )
    end
    rho = v_next / v_t
    if v_next == v_t
        return (Inf, 1.0, "zero drift loss; effective size is infinite")
    elseif v_next > v_t
        return (
            NaN,
            rho,
            "expected variance increased (retention_rate > 1); positive drift effective size is undefined",
        )
    else
        loss = (v_t - v_next) / v_t
        return (1.0 / (ploidy * loss), rho, "")
    end
end

"""
    effective_size(def::AbstractEffectiveSizeDefinition, target...; kwargs...) -> EffectiveSizeEstimate

Evaluate effective population size under pluggable definition `def`.

Model packages (`QTLSim.jl`, `PopulationViability.jl`, `MatrixProjectionModels.jl`,
`IntegralProjectionModels.jl`, etc.) extend this verb for their model and population types.
`EcologicalInterfaces.jl` provides exact baseline methods for direct summary inputs:

- `effective_size(VarianceEffectiveSize(), p, var_dp; ploidy = 2)`
- `effective_size(InbreedingEffectiveSize(), F_t, F_next; ploidy = 2)`
- `effective_size(AdditiveVarianceEffectiveSize(), VA_t, VA_next; ploidy = 2)`
- `effective_size(DirectionalAdaptiveEffectiveSize(beta), G_t, G_next; ploidy = 2)`
- `effective_size(CoalescentEffectiveSize(; mutation_rate), pi_diversity; ploidy = 2)`
- `effective_size(EigenvalueEffectiveSize(), lambda_decay; ploidy = 2)`
- `effective_size(ProportionalEffectiveSize(rho), N; ploidy = 2)`
- `effective_size(TemporalHarmonicEffectiveSize(inner; exact), ne_series; ploidy = 2)`
"""
function effective_size end

function effective_size(
        def::VarianceEffectiveSize,
        p::Real,
        var_dp::Real;
        scope::Symbol = :local,
        timescale::Symbol = :contemporary,
        source::Symbol = :estimated,
        ploidy::Int = 2,
        notes::AbstractString = ""
    )
    pf = Float64(p)
    vf = Float64(var_dp)
    (0.0 <= pf <= 1.0) || throw(ArgumentError("allele frequency p must lie in [0, 1]"))
    vf >= 0.0 || throw(ArgumentError("var_dp must be nonnegative"))
    het = pf * (1.0 - pf)
    if het == 0.0
        return EffectiveSizeEstimate(
            NaN,
            NaN,
            def;
            scope,
            timescale,
            source,
            ploidy,
            notes = isempty(notes) ?
                "monomorphic locus (p*(1-p) == 0)" : notes
        )
    elseif vf == 0.0
        return EffectiveSizeEstimate(
            Inf,
            1.0,
            def;
            scope,
            timescale,
            source,
            ploidy,
            notes = isempty(notes) ?
                "zero allele-frequency variance" : notes
        )
    end
    ne = het / (ploidy * vf)
    ret = 1.0 - 1.0 / (ploidy * ne)
    return EffectiveSizeEstimate(ne, ret, def; scope, timescale, source, ploidy, notes)
end

function effective_size(
        def::InbreedingEffectiveSize,
        F_t::Real,
        F_next::Real;
        scope::Symbol = :local,
        timescale::Symbol = :contemporary,
        source::Symbol = :estimated,
        ploidy::Int = 2,
        notes::AbstractString = ""
    )
    ft = Float64(F_t)
    fn = Float64(F_next)
    (0.0 <= ft <= 1.0 && 0.0 <= fn <= 1.0) ||
        throw(ArgumentError("inbreeding coefficients must lie in [0, 1]"))
    if ft >= 1.0
        return EffectiveSizeEstimate(
            NaN,
            NaN,
            def;
            scope,
            timescale,
            source,
            ploidy,
            notes = isempty(notes) ?
                "population already completely inbred (F_t == 1)" :
                notes
        )
    end
    delta_F = (fn - ft) / (1.0 - ft)
    ret = 1.0 - delta_F
    if delta_F == 0.0
        return EffectiveSizeEstimate(
            Inf,
            1.0,
            def;
            scope,
            timescale,
            source,
            ploidy,
            notes = isempty(notes) ? "zero inbreeding increment" :
                notes
        )
    elseif delta_F < 0.0
        return EffectiveSizeEstimate(
            NaN,
            ret,
            def;
            scope,
            timescale,
            source,
            ploidy,
            notes = isempty(notes) ?
                "inbreeding decreased (Delta F < 0); positive N_{e,I} undefined" :
                notes
        )
    end
    return EffectiveSizeEstimate(
        1.0 / (ploidy * delta_F),
        ret,
        def;
        scope,
        timescale,
        source,
        ploidy,
        notes
    )
end

function effective_size(
        def::AdditiveVarianceEffectiveSize,
        VA_t::Real,
        VA_next::Real;
        scope::Symbol = :local,
        timescale::Symbol = :contemporary,
        source::Symbol = :estimated,
        ploidy::Int = 2,
        notes::AbstractString = ""
    )
    ne, ret, edge = _retention_to_ne(Float64(VA_t), Float64(VA_next), ploidy)
    note = isempty(notes) ? edge : String(notes)
    return EffectiveSizeEstimate(
        ne,
        ret,
        def;
        scope,
        timescale,
        source,
        ploidy,
        notes = note
    )
end

function effective_size(
        def::DirectionalAdaptiveEffectiveSize,
        G_t::AbstractMatrix{<:Real},
        G_next::AbstractMatrix{<:Real};
        scope::Symbol = :local,
        timescale::Symbol = :contemporary,
        source::Symbol = :estimated,
        ploidy::Int = 2,
        notes::AbstractString = ""
    )
    a_t = adaptive_variance(G_t, def.selection_gradient)
    a_next = adaptive_variance(G_next, def.selection_gradient)
    ne, ret, edge = _retention_to_ne(a_t, a_next, ploidy)
    note = isempty(notes) ? edge : String(notes)
    return EffectiveSizeEstimate(
        ne,
        ret,
        def;
        scope,
        timescale,
        source,
        ploidy,
        notes = note
    )
end

function effective_size(
        def::CoalescentEffectiveSize,
        value::Real;
        scope::Symbol = :global,
        timescale::Symbol = :historical,
        source::Symbol = :estimated,
        ploidy::Int = 2,
        notes::AbstractString = ""
    )
    vf = Float64(value)
    vf >= 0.0 || throw(ArgumentError("input rate or diversity must be nonnegative"))
    if isnothing(def.mutation_rate)
        # Interpret `value` as per-generation pairwise coalescence probability c = 1 / (ploidy * N_e)
        if vf == 0.0
            return EffectiveSizeEstimate(
                Inf,
                1.0,
                def;
                scope,
                timescale,
                source,
                ploidy,
                notes = isempty(notes) ? "zero coalescence rate" :
                    notes
            )
        end
        ne = 1.0 / (ploidy * vf)
        return EffectiveSizeEstimate(
            ne,
            1.0 - vf,
            def;
            scope,
            timescale,
            source,
            ploidy,
            notes
        )
    else
        # Interpret `value` as neutral pairwise diversity pi = 2 * ploidy * N_e * mu
        ne = vf / (2.0 * ploidy * def.mutation_rate)
        ret = ne > 0.0 ? 1.0 - 1.0 / (ploidy * ne) : NaN
        return EffectiveSizeEstimate(ne, ret, def; scope, timescale, source, ploidy, notes)
    end
end

function effective_size(
        def::EigenvalueEffectiveSize,
        lambda_decay::Real;
        scope::Symbol = :local,
        timescale::Symbol = :multi_generation,
        source::Symbol = :analytical,
        ploidy::Int = 2,
        notes::AbstractString = ""
    )
    lam = Float64(lambda_decay)
    (0.0 <= lam <= 1.0) || throw(ArgumentError("lambda_decay must lie in [0, 1]"))
    if lam == 1.0
        return EffectiveSizeEstimate(Inf, 1.0, def; scope, timescale, source, ploidy, notes)
    end
    ne = 1.0 / (ploidy * (1.0 - lam))
    return EffectiveSizeEstimate(ne, lam, def; scope, timescale, source, ploidy, notes)
end

function effective_size(
        def::ProportionalEffectiveSize,
        N::Real;
        scope::Symbol = :local,
        timescale::Symbol = :contemporary,
        source::Symbol = :imposed,
        ploidy::Int = 2,
        notes::AbstractString = "provisional closure N_e = rho * N"
    )
    nf = Float64(N)
    nf >= 0.0 || throw(ArgumentError("census size N must be nonnegative"))
    ne = def.rho * nf
    ret = ne > 0.0 ? 1.0 - 1.0 / (ploidy * ne) : NaN
    return EffectiveSizeEstimate(ne, ret, def; scope, timescale, source, ploidy, notes)
end

"""
    cumulative_effective_size(ne_series::AbstractVector{<:Real}; exact = true, ploidy = 2,
                              definition = TemporalHarmonicEffectiveSize(),
                              scope = :local, source = :estimated) -> EffectiveSizeEstimate

Combine a per-generation effective size trajectory `ne_series` over `T` generations into an
equivalent constant effective size `N_e^(T)`.

- When `exact = true`, computes `Q_T = prod_t (1 - 1 / (ploidy * N_e(t)))` and
  `N_e^(T) = 1 / (ploidy * (1 - Q_T^(1 / T)))`.
- When `exact = false`, computes the harmonic-mean approximation
  `(mean(1 ./ ne_series))^-1`.
"""
function cumulative_effective_size(
        ne_series::AbstractVector{<:Real};
        exact::Bool = true,
        ploidy::Int = 2,
        definition::AbstractEffectiveSizeDefinition = TemporalHarmonicEffectiveSize(;
            exact = exact
        ),
        scope::Symbol = :local,
        source::Symbol = :estimated,
        notes::AbstractString = ""
    )
    isempty(ne_series) && throw(ArgumentError("ne_series must be non-empty"))
    ploidy >= 1 || throw(ArgumentError("ploidy must be at least 1"))
    T = length(ne_series)
    if exact
        q = 1.0
        for ne_raw in ne_series
            ne = Float64(ne_raw)
            ne > 0.0 || throw(ArgumentError("all effective sizes must be positive"))
            step_ret = isinf(ne) ? 1.0 : 1.0 - 1.0 / (ploidy * ne)
            step_ret >= 0.0 ||
                throw(ArgumentError("1 - 1/(ploidy*N_e) became negative for N_e = $ne"))
            q *= step_ret
        end
        per_gen_ret = q^(1.0 / T)
        val = per_gen_ret == 1.0 ? Inf : 1.0 / (ploidy * (1.0 - per_gen_ret))
        return EffectiveSizeEstimate(
            val,
            per_gen_ret,
            definition;
            scope,
            timescale = :multi_generation,
            source,
            ploidy,
            notes
        )
    else
        inv_sum = 0.0
        for ne_raw in ne_series
            ne = Float64(ne_raw)
            ne > 0.0 || throw(ArgumentError("all effective sizes must be positive"))
            inv_sum += isinf(ne) ? 0.0 : 1.0 / ne
        end
        val = inv_sum == 0.0 ? Inf : T / inv_sum
        ret = isinf(val) ? 1.0 : 1.0 - 1.0 / (ploidy * val)
        return EffectiveSizeEstimate(
            val,
            ret,
            definition;
            scope,
            timescale = :multi_generation,
            source,
            ploidy,
            notes
        )
    end
end

function effective_size(
        def::TemporalHarmonicEffectiveSize,
        ne_series::AbstractVector{<:Real};
        scope::Symbol = :local,
        source::Symbol = :estimated,
        ploidy::Int = 2,
        notes::AbstractString = ""
    )
    return cumulative_effective_size(
        ne_series;
        exact = def.exact,
        ploidy = ploidy,
        definition = def,
        scope = scope,
        source = source,
        notes = notes
    )
end

# ==============================================================================
# Pluggable resilience definitions
# ==============================================================================

"""
    AbstractResilienceDefinition

Abstract supertype for pluggable operational definitions of ecological and eco-evolutionary
resilience, evaluated uniformly across models via [`evaluate_resilience`](@ref).
"""
abstract type AbstractResilienceDefinition end

"""
    AsymptoticResilience()

Asymptotic (engineering) return rate to equilibrium (`-Re(lambda_1)` in continuous time or
`-log(rho(A))` in discrete time).
"""
struct AsymptoticResilience <: AbstractResilienceDefinition end

"""
    TransientReactivity()

Worst-case initial amplification / reactivity following a small perturbation.
"""
struct TransientReactivity <: AbstractResilienceDefinition end

"""
    TransientAttenuation()

Worst-case initial attenuation / dip (`rho_bar_1` lower envelope) following a perturbation.
"""
struct TransientAttenuation <: AbstractResilienceDefinition end

"""
    TransientInertia(; mode = :upper)

Asymptotic transient amplification or attenuation envelope (`mode` in `(:upper, :lower, :case)`).
"""
struct TransientInertia <: AbstractResilienceDefinition
    mode::Symbol
    function TransientInertia(; mode::Symbol = :upper)
        mode in (:upper, :lower, :case) ||
            throw(ArgumentError("mode must be :upper, :lower, or :case; got $mode"))
        return new(mode)
    end
end

"""
    RecoveryDebtResilience(; horizon = nothing, normalized = false)

Integrated deficit relative to baseline over a recovery trajectory or horizon.
"""
struct RecoveryDebtResilience <: AbstractResilienceDefinition
    horizon::Union{Nothing, Float64}
    normalized::Bool
    function RecoveryDebtResilience(;
            horizon::Union{Nothing, Real} = nothing,
            normalized::Bool = false
        )
        h = isnothing(horizon) ? nothing : Float64(horizon)
        if !isnothing(h) && !(h > 0.0 && isfinite(h))
            throw(ArgumentError("horizon must be positive and finite"))
        end
        return new(h, normalized)
    end
end

"""
    StochasticInvariability()

Inverse stochastic variability / noise-attenuation resilience under environmental forcing.
"""
struct StochasticInvariability <: AbstractResilienceDefinition end

"""
    PersistenceResilience(; horizon = 100.0, threshold = 1.0)

Probability that a population or community persists above `threshold` up to `horizon`.
"""
struct PersistenceResilience <: AbstractResilienceDefinition
    horizon::Float64
    threshold::Float64
    function PersistenceResilience(; horizon::Real = 100.0, threshold::Real = 1.0)
        h = Float64(horizon)
        th = Float64(threshold)
        (h > 0.0 && isfinite(h)) ||
            throw(ArgumentError("horizon must be positive and finite"))
        (th >= 0.0 && isfinite(th)) ||
            throw(ArgumentError("threshold must be nonnegative and finite"))
        return new(h, th)
    end
end

"""
    EvolutionaryRescueResilience(; horizon = 100.0, threshold = 1.0)

Probability of persistence and adaptive recovery under environmental change evaluated
against a matched non-evolving counterfactual (`ResilienceEstimate.counterfactual`).
"""
struct EvolutionaryRescueResilience <: AbstractResilienceDefinition
    horizon::Float64
    threshold::Float64
    function EvolutionaryRescueResilience(; horizon::Real = 100.0, threshold::Real = 1.0)
        h = Float64(horizon)
        th = Float64(threshold)
        (h > 0.0 && isfinite(h)) ||
            throw(ArgumentError("horizon must be positive and finite"))
        (th >= 0.0 && isfinite(th)) ||
            throw(ArgumentError("threshold must be nonnegative and finite"))
        return new(h, th)
    end
end

"""
    CriticalSpeedResilience()

Critical tolerable speed of environmental optimum shift `|c_crit|` under a moving-optimum
eco-evolutionary model (e.g. Burger-Lynch / Gomulkiewicz-Holt).
"""
struct CriticalSpeedResilience <: AbstractResilienceDefinition end

"""
    StructuralStabilityResilience()

Feasibility-domain volume or structural stability margin of a multispecies community or
mutualistic network.
"""
struct StructuralStabilityResilience <: AbstractResilienceDefinition end

"""
    ResilienceEstimate

Structured result returned by [`evaluate_resilience`](@ref):

- `value::Float64`: primary resilience quantity for `definition`.
- `definition::AbstractResilienceDefinition`: the exact operational definition evaluated.
- `endpoint::Symbol`: named endpoint (e.g. `:asymptotic_return_rate`, `:recovery_debt`,
  `:persistence_probability`, `:evolutionary_rescue_probability`, `:critical_speed`,
  `:structural_feasibility`).
- `horizon::Union{Nothing,Float64}`: evaluation time horizon when applicable.
- `counterfactual::Union{Nothing,Float64}`: matched baseline/non-evolving counterfactual
  value when applicable (e.g. non-evolving persistence probability for evolutionary rescue).
- `metadata::NamedTuple`: definition-specific auxiliary diagnostics.
"""
struct ResilienceEstimate{T <: Real, D <: AbstractResilienceDefinition, M <: NamedTuple}
    value::T
    definition::D
    endpoint::Symbol
    horizon::Union{Nothing, Float64}
    counterfactual::Union{Nothing, T}
    metadata::M
    function ResilienceEstimate(
            value::Real,
            definition::D,
            endpoint::Symbol;
            horizon::Union{Nothing, Real} = nothing,
            counterfactual::Union{Nothing, Real} = nothing,
            metadata::M = (;)
        ) where {
            D <: AbstractResilienceDefinition,
            M <: NamedTuple,
        }
        T = isnothing(counterfactual) ? float(typeof(value)) :
            float(promote_type(typeof(value), typeof(counterfactual)))
        h = isnothing(horizon) ? nothing : Float64(horizon)
        cf = isnothing(counterfactual) ? nothing : convert(T, counterfactual)
        return new{T, D, M}(convert(T, value), definition, endpoint, h, cf, metadata)
    end
end

"""
    evaluate_resilience(def::AbstractResilienceDefinition, target; kwargs...) -> ResilienceEstimate

Evaluate ecological or eco-evolutionary resilience of `target` under pluggable operational
definition `def`.

Model packages (`ResilienceCore.jl`, `PopulationViability.jl`, `MatrixProjectionModels.jl`,
`IntegralProjectionModels.jl`, `BipartiteEcologicalNetworks.jl`, `QTLSim.jl`, etc.) extend
this verb for their model types.

Includes a baseline analytical method for `CriticalSpeedResilience` on a moving-optimum
parameter `NamedTuple` `(; r_max, omega2, V_P, V_A)` computing
`|c_crit| = (V_A / (omega2 + V_P)) * sqrt(max(0, 2 * r_max * omega2 - V_P))`
(consistent with the Gaussian-selection evolutionary response `V_A / (omega2 + V_P)`).
"""
function evaluate_resilience end

function evaluate_resilience(
        def::CriticalSpeedResilience,
        params::NamedTuple{(:r_max, :omega2, :V_P, :V_A)}
    )
    T = float(
        promote_type(
            typeof(params.r_max), typeof(params.omega2),
            typeof(params.V_P), typeof(params.V_A)
        )
    )
    r_max = convert(T, params.r_max)
    omega2 = convert(T, params.omega2)
    V_P = convert(T, params.V_P)
    V_A = convert(T, params.V_A)
    omega2 > zero(T) || throw(ArgumentError("omega2 must be positive"))
    V_P >= zero(T) || throw(ArgumentError("V_P must be nonnegative"))
    V_A >= zero(T) || throw(ArgumentError("V_A must be nonnegative"))
    disc = 2 * r_max * omega2 - V_P
    c_crit = disc > zero(T) ? (V_A / (omega2 + V_P)) * sqrt(disc) : zero(T)
    herit = V_P > zero(T) ? V_A / V_P : T(NaN)
    return ResilienceEstimate(
        c_crit,
        def,
        :critical_speed;
        metadata = (;
            feasible = disc > zero(T),
            discriminant = disc,
            heritability = herit,
        )
    )
end

# ==============================================================================
# Shared verb stubs (single owner across ecorecipes packages)
# ==============================================================================

"""
    marginal(args...; kwargs...)

Shared verb stub for marginal distributions / projections across `ecorecipes` packages.
Packages extend this verb via `import EcologicalInterfaces: marginal`.
"""
function marginal end

"""
    evaluate(args...; kwargs...)

Shared verb stub for model/query evaluation across `ecorecipes` packages.
Packages extend this verb via `import EcologicalInterfaces: evaluate`.
"""
function evaluate end

"""
    infer(args...; kwargs...)

Shared verb stub for probabilistic/logical inference across `ecorecipes` packages.
Packages extend this verb via `import EcologicalInterfaces: infer`.
"""
function infer end

"""
    posterior(args...; kwargs...)

Shared verb stub for posterior distributions/queries across `ecorecipes` packages.
Packages extend this verb via `import EcologicalInterfaces: posterior`.
"""
function posterior end

"""
    sensitivity(args...; kwargs...)
    sensitivity(A::AbstractMatrix{<:Real})

Shared verb for eigenvalue, parameter, or query sensitivity across `ecorecipes` packages.
For a square projection matrix `A`, returns the Caswell eigenvalue sensitivity matrix
`S[i, j] = v[i] * w[j]` where `v` and `w` are the bi-orthogonal left and right Perron
eigenvectors (`dot(v, w) == 1`). Packages extend this verb via
`import EcologicalInterfaces: sensitivity`.
"""
function sensitivity end

function sensitivity(A::AbstractMatrix{<:Real})
    _, w, v = perron_eigenvectors(A)
    return v * transpose(w)
end

# ==============================================================================
# Shared AD-ready spectral & Next-Generation Matrix (R0) numerics
# ==============================================================================

function _scale_shift(A::AbstractMatrix{T}) where {T <: Real}
    m = zero(T)
    for x in A
        ax = abs(x)
        if ax > m
            m = ax
        end
    end
    return m > zero(T) ? m * T(0.5) : one(T)
end

function _shifted_power_eigenvector(
        B::AbstractMatrix{T},
        maxiter::Int,
        tol::Real
    ) where {T <: Real}
    n = size(B, 1)
    v = fill(one(T) / T(n), n)
    w = similar(v)
    for _ in 1:maxiter
        mul!(w, B, v)
        s = zero(T)
        for x in w
            s += abs(x)
        end
        if s == zero(T)
            return v
        end
        inv_s = inv(s)
        diff = zero(T)
        for i in 1:n
            wi = w[i] * inv_s
            d = abs(wi - v[i])
            if d > diff
                diff = d
            end
            w[i] = wi
        end
        v, w = w, v
        if diff <= tol
            break
        end
    end
    return v
end

function _extract_perron_blas(A::AbstractMatrix{T}) where {T <: LinearAlgebra.BlasFloat}
    n = size(A, 1)
    F = eigen(A)
    vals = F.values
    # Prefer the largest nonnegative-real eigenvalue on the spectral circle (Perron root)
    rmax = maximum(abs, vals)
    if rmax == zero(T)
        w0 = fill(one(T) / T(n), n)
        v0 = fill(one(T), n)
        return zero(T), w0, v0
    end
    best_idx = 1
    best_score = -T(Inf)
    tol_im = max(T(1.0e-10) * rmax, eps(T) * T(100))
    for i in eachindex(vals)
        λ = vals[i]
        if abs(imag(λ)) <= tol_im
            re = real(λ)
            if re > best_score
                best_score = re
                best_idx = i
            end
        end
    end
    if !isfinite(best_score)
        best_idx = argmax(abs.(vals))
        r0 = T(abs(vals[best_idx]))
    else
        r0 = max(zero(T), best_score)
    end

    w = real.(Vector{Complex{T}}(F.vectors[:, best_idx]))
    # Make w predominantly nonnegative
    if sum(w) < zero(T) || (sum(w) == zero(T) && w[argmax(abs.(w))] < zero(T))
        w = -w
    end
    w = [abs(x) < T(1.0e-14) * max(one(T), maximum(abs, w)) && x < zero(T) ? zero(T) : x for x in w]
    sw = sum(w)
    if abs(sw) > T(1.0e-15)
        w ./= sw
    else
        nw = norm(w)
        nw > zero(T) && (w ./= nw)
    end

    # Left eigenvector via transpose eigen
    Ft = eigen(Matrix{T}(transpose(A)))
    tvals = Ft.values
    t_idx = argmin(abs.(tvals .- vals[best_idx]))
    v = real.(Vector{Complex{T}}(Ft.vectors[:, t_idx]))
    vw = dot(v, w)
    if vw < zero(T)
        v = -v
        vw = -vw
    end
    if abs(vw) > T(1.0e-15)
        v ./= vw
    else
        nv = norm(v)
        nv > zero(T) && (v ./= nv)
    end
    return r0, w, v
end

"""
    perron_eigenvectors(A::AbstractMatrix; maxiter = 5000, tol = 1e-13) -> (r0, w, v)

Compute the dominant real (Perron) eigenvalue `r0`, normalized right eigenvector `w`
(`sum(w) ≈ 1`), and bi-orthogonal left eigenvector `v` (`dot(v, w) ≈ 1`) of a square
nonnegative matrix `A`.

Works generically for `LinearAlgebra.BlasFloat` (via LAPACK `eigen`) and arbitrary `Real`
element types including `ForwardDiff.Dual` and `BigFloat` (via deterministic shifted power
iteration and the stationary bi-orthogonal Rayleigh quotient `v' * (A + αI) * w / (v' * w) - α`).
"""
function perron_eigenvectors(
        A::AbstractMatrix{T};
        maxiter::Int = 5000,
        tol::Real = 1.0e-13
    ) where {T <: Real}
    n, m = size(A)
    n == m || throw(DimensionMismatch("perron_eigenvectors requires a square matrix, got size $(size(A))"))
    n > 0 || throw(ArgumentError("perron_eigenvectors requires a non-empty matrix"))
    if T <: LinearAlgebra.BlasFloat
        return _extract_perron_blas(A)
    elseif T <: Union{Integer, Rational}
        return _extract_perron_blas(Matrix{Float64}(A))
    else
        Te = float(T)
        if n == 1
            return Te(A[1, 1]), Te[one(Te)], Te[one(Te)]
        end
        if all(iszero, A)
            return zero(Te), fill(one(Te) / Te(n), n), fill(one(Te), n)
        end
        Am = Matrix{Te}(A)
        α = _scale_shift(Am)
        B = copy(Am)
        for i in 1:n
            B[i, i] += α
        end
        w = _shifted_power_eigenvector(B, maxiter, tol)
        v = _shifted_power_eigenvector(Matrix{Te}(transpose(B)), maxiter, tol)
        sw = sum(w)
        if abs(sw) > 1.0e-15
            w = w ./ sw
        end
        vw = dot(v, w)
        if abs(vw) > 1.0e-15
            v = v ./ vw
            λ = dot(v, B * w) - α
        else
            ww = dot(w, w)
            λ = ww > zero(Te) ? dot(w, B * w) / ww - α : zero(Te)
        end
        return λ, w, v
    end
end

"""
    dominant_eigenvalue(A::AbstractMatrix; maxiter = 5000, tol = 1e-13)

Compute the dominant real eigenvalue of square matrix `A`.

Supports `BlasFloat`, `Integer`/`Rational`, and generic `Real` types such as
`ForwardDiff.Dual` and `BigFloat` via deterministic shifted power iteration and the
stationary bi-orthogonal Rayleigh quotient (agreeing with exact Caswell sensitivities under
forward-mode AD).
"""
function dominant_eigenvalue(
        A::AbstractMatrix{T};
        maxiter::Int = 5000,
        tol::Real = 1.0e-13
    ) where {T <: Real}
    n, m = size(A)
    n == m || throw(DimensionMismatch("dominant_eigenvalue requires a square matrix, got size $(size(A))"))
    n > 0 || throw(ArgumentError("dominant_eigenvalue requires a non-empty matrix"))
    if T <: LinearAlgebra.BlasFloat
        return maximum(real, eigvals(A))
    elseif T <: Union{Integer, Rational}
        return maximum(real, eigvals(Matrix{Float64}(A)))
    else
        λ, _, _ = perron_eigenvectors(A; maxiter = maxiter, tol = tol)
        return λ
    end
end

"""
    NextGenerationResult{T <: Real}

Generic result of a Next-Generation Matrix decomposition `J_inf = F - V`
(Diekmann, Heesterbeek & Roberts 2010; van den Driessche & Watmough 2002).

# Fields
- `F::Matrix{T}`: nonnegative new-infection / recruitment matrix (`F >= 0`).
- `V::Matrix{T}`: nonsingular M-matrix of transitions and removals (`V⁻¹ >= 0`).
- `K::Matrix{T}`: next-generation matrix `K = F * V⁻¹`.
- `r0::T`: basic reproduction number `R_0 = ρ(K)`.
- `dominant_eigenvector::Vector{T}`: normalized nonnegative right Perron eigenvector `w`.
- `left_eigenvector::Vector{T}`: bi-orthogonal left Perron eigenvector `v` (`dot(v, w) ≈ 1`).
- `elasticity::Matrix{T}`: NGM elasticity matrix `E[i, j] = (K[i, j] / R_0) * v[i] * w[j]`.
- `names::Vector{Symbol}`: compartment / stage labels.
"""
struct NextGenerationResult{T <: Real}
    F::Matrix{T}
    V::Matrix{T}
    K::Matrix{T}
    r0::T
    dominant_eigenvector::Vector{T}
    left_eigenvector::Vector{T}
    elasticity::Matrix{T}
    names::Vector{Symbol}
end

"""
    next_generation(F::AbstractMatrix{<:Real}, V::AbstractMatrix{<:Real};
                    check = true, names = nothing, tol = 1e-12) -> NextGenerationResult

Shared generic Next-Generation Matrix routine for `ecorecipes` packages.

Computes `K = F * V⁻¹`, `R_0 = ρ(K)`, Perron eigenvectors `(w, v)`, and NGM elasticities
generically over `T = float(promote_type(eltype(F), eltype(V)))`, supporting `ForwardDiff.Dual`
and `BigFloat` without `Float64` casts.

When `check = true`, enforces the van den Driessche & Watmough (2002) positive-cone
conditions:
- `F` and `V` are square, non-empty, same size, and finite;
- `F >= 0` entrywise (within `-tol`);
- `V` is nonsingular (`issuccess(lu(V; check = false))`) and inverse-positive (`V⁻¹ >= 0`
  within `-100 * tol`).
"""
function next_generation(
        F::AbstractMatrix{<:Real},
        V::AbstractMatrix{<:Real};
        check::Bool = true,
        names::Union{Nothing, AbstractVector} = nothing,
        tol::Real = 1.0e-12
    )
    n, m = size(F)
    (n == m && n >= 1) ||
        throw(ArgumentError("F must be a non-empty square matrix, got $(size(F))"))
    size(V) == (n, n) ||
        throw(DimensionMismatch("V size $(size(V)) does not match F size $(size(F))"))

    T = float(promote_type(eltype(F), eltype(V)))
    Fm = Matrix{T}(F)
    Vm = Matrix{T}(V)
    all(isfinite, Fm) || throw(ArgumentError("F must contain only finite entries"))
    all(isfinite, Vm) || throw(ArgumentError("V must contain only finite entries"))

    if check
        min_F = minimum(Fm)
        min_F >= -tol || throw(
            ArgumentError("F must be entrywise nonnegative, got minimum $min_F")
        )
    end
    if T <: LinearAlgebra.BlasFloat
        for i in eachindex(Fm)
            if Fm[i] < zero(T) && abs(Fm[i]) <= tol
                Fm[i] = zero(T)
            end
        end
    end

    fac = lu(Vm; check = false)
    issuccess(fac) || throw(ArgumentError("transition/removal matrix V is singular"))
    Vinv = Matrix{T}(inv(fac))
    all(isfinite, Vinv) || throw(ArgumentError("V⁻¹ contains non-finite entries"))

    if check
        min_Vinv = minimum(Vinv)
        min_Vinv >= -100 * tol || throw(
            ArgumentError("V is not inverse-positive (min(V⁻¹) = $min_Vinv < 0)")
        )
    end
    if T <: LinearAlgebra.BlasFloat
        for i in eachindex(Vinv)
            if Vinv[i] < zero(T) && abs(Vinv[i]) <= 100 * tol
                Vinv[i] = zero(T)
            end
        end
    end

    K = Fm * Vinv
    if T <: LinearAlgebra.BlasFloat
        for i in eachindex(K)
            if K[i] < zero(T) && abs(K[i]) <= 100 * tol
                K[i] = zero(T)
            end
        end
    end

    r0, w, v = perron_eigenvectors(K)
    elast = zeros(T, n, n)
    if r0 > zero(T)
        inv_r0 = inv(r0)
        for j in 1:n, i in 1:n
            elast[i, j] = (K[i, j] * inv_r0) * v[i] * w[j]
        end
    end

    nms = if names === nothing
        Symbol[Symbol("inf_", i) for i in 1:n]
    else
        length(names) == n ||
            throw(DimensionMismatch("names length $(length(names)) does not match NGM dimension $n"))
        Symbol[Symbol(x) for x in names]
    end
    return NextGenerationResult{T}(Fm, Vm, K, r0, w, v, elast, nms)
end

"""
    validate_dfe_subsystem(J_full::AbstractMatrix{<:Real}, infected::AbstractVector{<:Integer};
                           tol = 1e-9) -> Bool

Validate the fourth van den Driessche & Watmough (2002) condition: the Jacobian block of the
uninfected (disease-free) subsystem at the disease-free equilibrium has all eigenvalues with
real part strictly less than `tol` (or returns `true` if there are no uninfected states).

Throws `ArgumentError` if the disease-free subsystem is linearly unstable.
"""
function validate_dfe_subsystem(
        J_full::AbstractMatrix{<:Real},
        infected::AbstractVector{<:Integer};
        tol::Real = 1.0e-9
    )
    n, m = size(J_full)
    n == m || throw(DimensionMismatch("J_full must be square, got $(size(J_full))"))
    inf_set = Set{Int}(infected)
    uninf = [i for i in 1:n if !(i in inf_set)]
    isempty(uninf) && return true
    J_uu = Matrix{Float64}(@view J_full[uninf, uninf])
    max_re = maximum(real, eigvals(J_uu))
    max_re < tol || throw(
        ArgumentError(
            "Disease-free subsystem is unstable at DFE (max Re(λ) = $max_re >= $tol)"
        )
    )
    return true
end

end # module EcologicalInterfaces
