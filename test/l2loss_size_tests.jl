using DiffEqParamEstim, OrdinaryDiffEq, Test
using SciMLBase: DiscreteCallback, terminate!

@testset "L2Loss size checks" begin
    function f(du, u, p, t)
        du[1] = p[1] * u[1] - u[1] * u[2]
        du[2] = -3 * u[2] + u[1] * u[2]
    end
    prob = ODEProblem(f, [1.0, 1.0], (0.0, 10.0), [1.5])
    t = collect(range(0, 10, length = 200))
    sol = solve(prob, Tsit5(), saveat = t)
    data = Array(sol)

    @test L2Loss(t, data)(sol) == 0.0
    @test L2Loss(t, data; data_weight = ones(size(data)))(sol) == 0.0

    for bad in (hcat(data, data), vcat(data, data[1:1, :]), permutedims(data), data[:, 1:100])
        @test_throws DimensionMismatch L2Loss(t, bad)(sol)
    end
    @test_throws DimensionMismatch L2Loss(t, data; data_weight = ones(2, 100))(sol)
    @test_throws DimensionMismatch L2Loss(t, data; differ_weight = ones(2, 100))(sol)

    # more saved points than timepoints
    dense = solve(prob, Tsit5(), saveat = 0.01)
    @test_throws DimensionMismatch L2Loss(t, data)(dense)

    # early termination is still allowed
    cb = DiscreteCallback((u, t, integrator) -> t > 5, terminate!)
    short = solve(prob, Tsit5(), saveat = t, callback = cb)
    @test length(short.u) < length(t)
    @test isfinite(L2Loss(t, data)(short))
end
