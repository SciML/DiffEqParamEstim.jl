using DiffEqParamEstim, OrdinaryDiffEq
using Optimization, OptimizationNLopt, Optim, NLopt, OptimizationOptimJL
using OptimizationBase: OptimizationProblem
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

struct NarrowKernel <: DiffEqParamEstim.CollocationKernel end
DiffEqParamEstim.calckernel(::NarrowKernel, t) = abs(t) < 0.01 ? 1.0 : 0.0

@testset "Two-stage bandwidth recovery" begin
    linear!(du, u, p, t) = (du[1] = p[1])
    linear_prob = ODEProblem(linear!, [1.0], (0.0, 4000.0), [2.0])
    for ts in ([0.0, 1, 2, 3, 4], [0.0, 1000, 2000])
        observations = reshape(1 .+ 2 .* ts, 1, :)
        for kernel in (:Epanechnikov, :Logistic)
            objective = two_stage_objective(linear_prob, ts, observations; kernel)
            @test objective.f.estimated_solution ≈ observations atol = 1.0e-12
            @test objective.f.estimated_derivative ≈ fill(2.0, 1, length(ts)) atol = 1.0e-12
        end
        objective = two_stage_objective(linear_prob, ts, observations; kernel = NarrowKernel())
        @test objective.f.estimated_solution ≈ observations atol = 1.0e-12
        @test objective.f.estimated_derivative ≈ fill(2.0, 1, length(ts)) atol = 1.0e-12
        objective = two_stage_objective(linear_prob, ts, observations)
        @test objective.f.estimated_solution ≈ observations atol = 1.0e-12
        @test objective.f.estimated_derivative ≈ fill(2.0, 1, length(ts)) atol = 1.0e-12
    end
    @test_throws ArgumentError two_stage_objective(
        linear_prob, [0.0, 0, 1, 1], reshape([1.0, 1, 3, 3], 1, :)
    )

    exponential!(du, u, p, t) = (du[1] = p[1] * u[1])
    exponential_prob = ODEProblem(exponential!, [1.0], (0.0, 2.0), [0.5])
    ts = collect(range(0.0, 2.0; length = 101))
    observations = reshape(exp.(0.5 .* ts), 1, :)
    objective = two_stage_objective(exponential_prob, ts, observations)
    states = objective.f.estimated_solution
    derivatives = objective.f.estimated_derivative
    estimated_parameter = sum(states .* derivatives) / sum(abs2, states)
    @test abs(estimated_parameter - 0.5) < 1.0e-3
end
