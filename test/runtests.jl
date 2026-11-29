using Test
using Aqua
using Random
using EcologicalInterfaces

struct _DummyProb
    r::Float64
end
struct _DummySol
    n::Float64
end

EcologicalInterfaces.with_parameters(p::_DummyProb, θ) = _DummyProb(Float64(θ.r))
EcologicalInterfaces.apply_action(p::_DummyProb, a::NamedTuple) = _DummyProb(p.r - get(a, :h, 0.0))
EcologicalInterfaces.simulate(p::_DummyProb; rng::AbstractRNG) = _DummySol(p.r + 0.0 * rand(rng))
EcologicalInterfaces.outcome(s::_DummySol) = (; count = s.n)

@testset "EcologicalInterfaces.jl" begin
    @testset "Aqua quality checks" begin
        Aqua.test_all(EcologicalInterfaces)
    end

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
    end
end
