using Aqua
using EcologicalInterfaces
using Test

@testset "Aqua quality checks" begin
    Aqua.test_all(EcologicalInterfaces)
end
