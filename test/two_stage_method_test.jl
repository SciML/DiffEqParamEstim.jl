using DiffEqParamEstim, OrdinaryDiffEq
using Optimization, OptimizationNLopt, Optim, NLopt, OptimizationOptimJL
using OptimizationBase: OptimizationProblem
using ForwardDiff: derivative
using LinearAlgebra: SingularException
include(joinpath(@__DIR__, "shared", "test_problems.jl"))

println("Use Two Stage Method to fit the parameter")

cost_function = two_stage_objective(prob1, t, data)
result = Optim.optimize(cost_function, 0.0, 10.0)
@test result.minimizer[1] ≈ 1.5 atol = 3.0e-1
cost_function = two_stage_objective(prob2, t, data)
result = Optim.optimize(cost_function, [1.0, 2.5], Optim.BFGS())
@test result.minimizer ≈ [1.5; 3.0] atol = 3.0e-1
cost_function = two_stage_objective(prob3, t, data)
result = Optim.optimize(cost_function, [1.3, 0.8, 2.8, 1.2], Optim.BFGS())
@test result.minimizer ≈ [1.5; 1.0; 3.0; 1.0] atol = 5.0e-1
# test differentiation
obj = two_stage_objective(prob2, t, data, Optimization.AutoForwardDiff())
optprob = OptimizationProblem(obj, [1.3, 0.8])
result = solve(optprob, Optim.ConjugateGradient())
@test result.u ≈ [1.5; 3.0] atol = 3.0e-1

obj = two_stage_objective(prob2, t, data, Optimization.AutoForwardDiff())
opt = Opt(:LD_LBFGS, 2)
optprob = OptimizationProblem(obj, [1.0, 2.5])
res = solve(optprob, opt)
@test res.u ≈ [1.5; 3.0] atol = 3.0e-1
obj = two_stage_objective(prob3, t, data, Optimization.AutoForwardDiff())
opt = Opt(:LD_LBFGS, 4)
optprob = OptimizationProblem(obj, [1.3, 0.8, 2.8, 1.2])
res = solve(optprob, opt)
@test res.u ≈ [1.5; 1.0; 3.0; 1.0] atol = 5.0e-1

# Verify the documented developer interface with a package-independent kernel.
struct ContractKernel <: DiffEqParamEstim.CollocationKernel end
DiffEqParamEstim.calckernel(::ContractKernel, t) = one(t)

contract_objective = two_stage_objective(prob1, t, data; kernel = ContractKernel())
@test contract_objective([1.5]) isa Number
@test isfinite(contract_objective([1.5]))

struct OffsetKernel <: DiffEqParamEstim.CollocationKernel end
DiffEqParamEstim.calckernel(::OffsetKernel, t) = iszero(t) ? oftype(t, 1.0e-40) : one(t)

@testset "Collocation moments" begin
    estimate = DiffEqParamEstim.construct_estimated_solution_and_derivative!
    kernels = (DiffEqParamEstim.EpanechnikovKernel(), DiffEqParamEstim.GaussianKernel(), ContractKernel())
    for T in (Float32, Float64), nstates in (1, 3), kernel in kernels
        times = collect(range(zero(T), one(T); length = 41))
        slopes = T.(1:nstates)
        observations = [slopes[r] * t + T(r) for r in 1:nstates, t in times]
        rates, states = @inferred estimate(observations, kernel, times)
        @test eltype(rates) === eltype(states) === T
        @test rates ≈ repeat(slopes; outer = (1, length(times)))
        @test states ≈ observations
    end

    mixed_times = Float32.(100 .* range(0.0, 1.0; length = 17) .^ 4)
    mixed_data = reshape(1 .+ 2.0 .* mixed_times, 1, :)
    rates, states = @inferred estimate(mixed_data, ContractKernel(), mixed_times)
    @test rates ≈ fill(2.0, 1, length(mixed_times))
    @test states ≈ mixed_data

    times = collect(range(0.0, 1.0; length = 41))
    observations = reshape(1 .+ 2 .* times, 1, :)
    @test derivative(0.0) do scale
        rates, _ = estimate(scale .* observations, ContractKernel(), times)
        sum(rates)
    end ≈ 2 * length(times)

    clustered_times = [0.0, 1.0e-9, 2.0e-9, 1.0, 1.0 + 1.0e-9, 1.0 + 2.0e-9]
    clustered_data = reshape(1 .+ 2 .* clustered_times, 1, :)
    rates, states = estimate(clustered_data, DiffEqParamEstim.EpanechnikovKernel(), clustered_times)
    @test rates ≈ fill(2.0, 1, 6) rtol = 1.0e-6
    @test states ≈ clustered_data

    large_data = reshape([-1.0e308, 0.0, 1.0e308], 1, :)
    rates, states = estimate(large_data, ContractKernel(), [0.0, 2.0, 4.0])
    @test rates ./ 1.0e308 ≈ fill(0.5, 1, 3)
    @test states ./ 1.0e308 ≈ large_data ./ 1.0e308

    outlier_times = collect(range(0.0, 1.0; length = 11))
    outlier_data = reshape(1 .+ 2 .* outlier_times, 1, :)
    outlier_data[1, 6] = 1.0e22
    rates, states = estimate(outlier_data, OffsetKernel(), outlier_times)
    @test rates[1, 6] ≈ 2.0
    @test states[1, 6] ≈ 2.0

    @test_throws BoundsError estimate(zeros(1, 0), ContractKernel(), Float64[])
    @test_throws DimensionMismatch estimate(ones(1, 3), ContractKernel(), [0.0, 1.0])
    @test_throws SingularException estimate(ones(1, 3), ContractKernel(), zeros(3))
end
