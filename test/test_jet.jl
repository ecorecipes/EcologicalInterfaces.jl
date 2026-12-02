using JET
using EcologicalInterfaces
using Test

@testset "JET static analysis" begin
    JET.test_package(EcologicalInterfaces; target_modules = (EcologicalInterfaces,), toplevel_logger = nothing)
end
