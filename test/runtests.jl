using Test
using Random
using ForwardDiff
using LinearAlgebra
using EcologicalInterfaces

struct _DummyProb
    r::Float64
end
struct _DummySol
    n::Float64
end
struct _DummyDomain <: AbstractSpatialDomain
    orientation::Union{Nothing, Symbol}
end
struct _DummyTrajSol
    names::Vector{Symbol}
    series::Matrix{Float64} # n_species x n_times
end

EcologicalInterfaces.with_parameters(p::_DummyProb, θ) = _DummyProb(Float64(θ.r))
function EcologicalInterfaces.apply_action(p::_DummyProb, a::NamedTuple)
    return _DummyProb(p.r - get(a, :h, 0.0))
end
function EcologicalInterfaces.simulate(p::_DummyProb; rng::AbstractRNG)
    return _DummySol(p.r + 0.0 * rand(rng))
end
EcologicalInterfaces.outcome(s::_DummySol) = (; count = s.n)
EcologicalInterfaces.spatial_orientation(d::_DummyDomain) = d.orientation
function EcologicalInterfaces.species_trajectory(s::_DummyTrajSol, i::Integer)
    return vec(s.series[i, :])
end
function EcologicalInterfaces.species_trajectory(s::_DummyTrajSol, sp::Symbol)
    idx = findfirst(==(sp), s.names)
    idx === nothing && throw(KeyError(sp))
    return species_trajectory(s, idx)
end
EcologicalInterfaces.final_abundance(s::_DummyTrajSol) = vec(s.series[:, end])
function EcologicalInterfaces.final_abundance(s::_DummyTrajSol, sp::Union{Integer, Symbol})
    return species_trajectory(s, sp)[end]
end

@testset "EcologicalInterfaces.jl" begin
    include("test_aqua.jl")
    include("test_jet.jl")

    @testset "Adapter verbs & NoIntervention" begin
        p = _DummyProb(1.2)
        p_θ = with_parameters(p, (; r = 1.5))
        @test p_θ.r == 1.5
        @test apply_action(p_θ, no_intervention) === p_θ
        @test NoIntervention() isa AbstractEcologicalAction
        p_a = apply_action(p_θ, (; h = 0.3))
        sol = simulate(p_a; rng = Xoshiro(1))
        @test outcome(sol) == (; count = 1.2)
        @test outcome(p_a, sol) == (; count = 1.2)
        @test_throws MethodError outcome(nothing)
        @test_throws MethodError outcome(p_a, nothing)
        @test isempty(methods(parameter_draws))
        @test isempty(methods(draw_weights))
    end

    @testset "Unified AbstractUtility & FunctionUtility" begin
        f = o -> o.uninfected - 2 * o.infected
        u1 = FunctionUtility(f)
        u2 = FunctionUtility(f; name = :frogs)
        u3 = FunctionUtility(f, :frogs)
        @test u1 isa AbstractUtility && u1 isa FunctionUtility
        @test u1.name === :utility && u1.scope === nothing
        @test u2 == u3 && hash(u2) == hash(u3)
        @test u2((; uninfected = 10, infected = 2)) == 6

        g = (a, b) -> (a === :wet ? 1.0 : 0.0) + (b === :act ? 2.0 : 0.0)
        us = FunctionUtility([:Rain, :Action], g)
        @test us isa AbstractUtility && us isa FunctionUtility
        @test us.scope == [:Rain, :Action]
        @test us.f === g
        @test us == FunctionUtility([:Rain, :Action], g)
        @test_throws ArgumentError FunctionUtility([:Rain], :not_callable)
    end

    @testset "Spatial metadata traits" begin
        @test spatial_crs(nothing) === nothing
        @test spatial_extent(nothing) === nothing
        @test spatial_resolution(nothing) === nothing
        @test spatial_orientation(nothing) === nothing
        for orient in (:north_up, :south_up, :xy_ascending, nothing)
            dom = _DummyDomain(orient)
            @test dom isa AbstractSpatialDomain
            @test spatial_orientation(dom) === orient
            @test spatial_crs(dom) === nothing
        end
    end

    @testset "Trajectory and terminal-abundance verbs" begin
        @test species_trajectory isa Function
        @test final_abundance isa Function
        @test all(m -> m.module !== EcologicalInterfaces, methods(species_trajectory))
        @test all(m -> m.module !== EcologicalInterfaces, methods(final_abundance))

        sol = _DummyTrajSol([:plant, :pest], [10.0 12.0 15.0; 2.0 3.0 1.5])
        @test species_trajectory(sol, 1) == [10.0, 12.0, 15.0]
        @test species_trajectory(sol, :plant) == [10.0, 12.0, 15.0]
        @test species_trajectory(sol, 2) == [2.0, 3.0, 1.5]
        @test species_trajectory(sol, :pest) == [2.0, 3.0, 1.5]
        @test_throws KeyError species_trajectory(sol, :missing)

        @test final_abundance(sol) == [15.0, 1.5]
        @test final_abundance(sol, 1) == 15.0
        @test final_abundance(sol, :plant) == 15.0
        @test final_abundance(sol, 2) == 1.5
        @test final_abundance(sol, :pest) == 1.5
        @test_throws KeyError final_abundance(sol, :missing)
    end

    @testset "Pluggable effective population size definitions" begin
        # Variance Ne: Var(dp|p) = p(1-p) / (2 Ne)
        est_v = effective_size(VarianceEffectiveSize(), 0.5, 0.25 / 200.0)
        @test est_v isa EffectiveSizeEstimate
        @test isapprox(est_v.value, 100.0; atol = 1.0e-12)
        @test isapprox(est_v.retention_rate, 1.0 - 1.0 / 200.0; atol = 1.0e-12)
        @test est_v.ploidy == 2
        @test isnan(effective_size(VarianceEffectiveSize(), 0.0, 0.01).value)
        @test isinf(effective_size(VarianceEffectiveSize(), 0.5, 0.0).value)

        # Inbreeding Ne: dF = (F_{t+1} - F_t)/(1 - F_t), Ne = 1/(2 dF)
        est_i = effective_size(InbreedingEffectiveSize(), 0.2, 0.2 + 0.8 * 0.01)
        @test isapprox(est_i.value, 50.0; atol = 1.0e-12)
        @test isapprox(est_i.retention_rate, 0.99; atol = 1.0e-12)
        est_idec = effective_size(InbreedingEffectiveSize(), 0.2, 0.1)
        @test isnan(est_idec.value) && est_idec.retention_rate > 1.0

        # Additive variance Ne and directional adaptive Ne edge cases
        est_av = effective_size(
            AdditiveVarianceEffectiveSize(), 2.0,
            2.0 * (1.0 - 1.0 / 160.0)
        )
        @test isapprox(est_av.value, 80.0; atol = 1.0e-12)
        est_av_inc = effective_size(AdditiveVarianceEffectiveSize(), 1.0, 1.1)
        @test isnan(est_av_inc.value) &&
            isapprox(est_av_inc.retention_rate, 1.1; atol = 1.0e-12)

        G0 = [1.0 0.2; 0.2 0.5]
        G1 = [0.98 0.196; 0.196 0.495]
        beta = [1.0, 0.0]
        @test isapprox(adaptive_variance(G0, beta), 1.0; atol = 1.0e-12)
        ddef = DirectionalAdaptiveEffectiveSize(beta)
        @test ddef == DirectionalAdaptiveEffectiveSize([1.0, 0.0])
        est_dir = effective_size(ddef, G0, G1)
        @test isapprox(est_dir.value, 25.0; atol = 1.0e-12)
        # Zero adaptive variance along beta -> NaN value
        G_zero = [0.0 0.0; 0.0 1.0]
        @test isnan(effective_size(ddef, G_zero, G_zero).value)

        # Coalescent, Eigenvalue, Proportional closures
        @test isapprox(
            effective_size(CoalescentEffectiveSize(), 1.0 / 200.0).value,
            100.0;
            atol = 1.0e-12
        )
        @test isapprox(
            effective_size(CoalescentEffectiveSize(; mutation_rate = 1.0e-6), 4.0e-4).value,
            100.0;
            atol = 1.0e-12
        )
        @test isapprox(
            effective_size(EigenvalueEffectiveSize(), 0.995).value,
            100.0;
            atol = 1.0e-12
        )
        est_p = effective_size(ProportionalEffectiveSize(0.25), 400)
        @test isapprox(est_p.value, 100.0; atol = 1.0e-12)
        @test est_p.source === :imposed

        # Multi-generation exact Q_T recurrence vs harmonic mean
        ne_traj = [100.0, 10.0, 100.0, 100.0]
        est_exact = cumulative_effective_size(ne_traj; exact = true)
        est_harm = effective_size(
            TemporalHarmonicEffectiveSize(
                InbreedingEffectiveSize();
                exact = false
            ),
            ne_traj
        )
        q_expected = prod(1.0 - 1.0 / (2.0 * n) for n in ne_traj)
        @test isapprox(
            est_exact.value,
            1.0 / (2.0 * (1.0 - q_expected^(1 / 4)));
            atol = 1.0e-12
        )
        @test isapprox(est_harm.value, 4.0 / sum(1.0 ./ ne_traj); atol = 1.0e-12)
        @test est_exact.value < est_harm.value
        @test est_exact.timescale === :multi_generation
    end

    @testset "Pluggable resilience definitions" begin
        @test AsymptoticResilience() isa AbstractResilienceDefinition
        @test TransientReactivity() isa AbstractResilienceDefinition
        @test TransientAttenuation() isa AbstractResilienceDefinition
        @test TransientInertia(; mode = :lower).mode === :lower
        @test_throws ArgumentError TransientInertia(; mode = :invalid)
        @test RecoveryDebtResilience(; horizon = 20.0, normalized = true).normalized
        @test StochasticInvariability() isa AbstractResilienceDefinition
        @test PersistenceResilience(; horizon = 50.0, threshold = 10.0).threshold == 10.0
        @test EvolutionaryRescueResilience(; horizon = 50.0, threshold = 5.0).horizon ==
            50.0
        @test StructuralStabilityResilience() isa AbstractResilienceDefinition

        est_c = evaluate_resilience(
            CriticalSpeedResilience(),
            (; r_max = 0.2, omega2 = 2.0, V_P = 0.5, V_A = 0.25)
        )
        @test est_c isa ResilienceEstimate
        @test est_c.endpoint === :critical_speed
        @test isapprox(est_c.value, (0.25 / (2.0 + 0.5)) * sqrt(2 * 0.2 * 2.0 - 0.5); atol = 1.0e-12)
        @test est_c.metadata.feasible
        est_infeas = evaluate_resilience(
            CriticalSpeedResilience(),
            (; r_max = 0.1, omega2 = 1.0, V_P = 0.5, V_A = 0.25)
        )
        @test est_infeas.value == 0.0 && !est_infeas.metadata.feasible

        # Generic AD through CriticalSpeedResilience & ResilienceEstimate (ORG-102)
        d_va = ForwardDiff.derivative(
            va -> evaluate_resilience(
                CriticalSpeedResilience(),
                (; r_max = 0.2, omega2 = 2.0, V_P = 0.5, V_A = va)
            ).value,
            0.25
        )
        @test isapprox(d_va, sqrt(2 * 0.2 * 2.0 - 0.5) / (2.0 + 0.5); atol = 1.0e-12)
    end

    @testset "Shared verb stubs (ORG-047)" begin
        for f in (
                EcologicalInterfaces.marginal,
                EcologicalInterfaces.evaluate,
                EcologicalInterfaces.infer,
                EcologicalInterfaces.posterior,
            )
            @test f isa Function
            @test isempty(methods(f))
        end
        @test EcologicalInterfaces.sensitivity isa Function
        S_mat = EcologicalInterfaces.sensitivity([0.0 1.8; 0.5 0.6])
        @test size(S_mat) == (2, 2)
        @test isapprox(S_mat[1, 2], 0.5 / sqrt(0.36 + 4 * 0.9); rtol = 1.0e-10)
    end

    @testset "Shared AD-ready dominant_eigenvalue and next_generation (ORG-014, 060, 064, 109)" begin
        # Leslie / primitive matrix + ForwardDiff sensitivity parity
        A(f) = [0.0 f; 0.5 0.6]
        r0_val = dominant_eigenvalue(A(1.8))
        @test isapprox(r0_val, (0.6 + sqrt(0.36 + 4 * 0.9)) / 2; atol = 1.0e-12)
        d_ad = ForwardDiff.derivative(f -> dominant_eigenvalue(A(f)), 1.8)
        d_exact = 0.5 / sqrt(0.36 + 4 * 0.9)
        @test isapprox(d_ad, d_exact; rtol = 1.0e-10)

        # Imprimitive (periodic) Leslie matrix under Dual
        P(f) = [0.0 0.0 f; 0.5 0.0 0.0; 0.0 0.8 0.0]
        @test isapprox(dominant_eigenvalue(P(2.5)), (2.5 * 0.5 * 0.8)^(1 / 3); atol = 1.0e-12)
        dp_ad = ForwardDiff.derivative(f -> dominant_eigenvalue(P(f)), 2.5)
        dp_exact = (1 / 3) * (0.5 * 0.8)^(1 / 3) * 2.5^(-2 / 3)
        @test isapprox(dp_ad, dp_exact; rtol = 1.0e-9)

        # SEIR with births: R0 = beta * sigma / ((sigma + mu) * (gamma + mu))
        beta, sigma, gamma, mu = 0.8, 0.2, 0.15, 0.02
        F_seir(b) = [0.0 b; 0.0 0.0]
        V_seir = [sigma + mu 0.0; -sigma gamma + mu]
        ngm = next_generation(F_seir(beta), V_seir; names = [:E, :I])
        r0_exact = beta * sigma / ((sigma + mu) * (gamma + mu))
        @test isapprox(ngm.r0, r0_exact; atol = 1.0e-12)
        @test ngm.names == [:E, :I]
        @test isapprox(sum(ngm.elasticity), 1.0; atol = 1.0e-12)

        # ForwardDiff derivative of NGM R0 w.r.t. beta
        dr0_db = ForwardDiff.derivative(b -> next_generation(F_seir(b), V_seir).r0, beta)
        @test isapprox(dr0_db, sigma / ((sigma + mu) * (gamma + mu)); rtol = 1.0e-10)

        # Invalid splits rejected: recovery put into F as negative entry
        F_bad = [0.0 beta; 0.0 -gamma]
        @test_throws ArgumentError next_generation(F_bad, V_seir)

        # Singular V rejected
        @test_throws ArgumentError next_generation([0.5 0.0; 0.0 0.0], [0.0 0.0; 0.0 1.0])

        # Non-M-matrix V (Vinv has negative entry) rejected
        @test_throws ArgumentError next_generation([1.0 0.0; 0.0 1.0], [1.0 2.0; 0.0 1.0])

        # DFE uninfected subsystem stability check
        J_stable = [-0.02 -0.8 0.0; 0.0 -0.22 0.8; 0.0 0.2 -0.17]
        @test validate_dfe_subsystem(J_stable, [2, 3])
        J_unstable = [0.05 -0.8 0.0; 0.0 -0.22 0.8; 0.0 0.2 -0.17]
        @test_throws ArgumentError validate_dfe_subsystem(J_unstable, [2, 3])
    end
end
