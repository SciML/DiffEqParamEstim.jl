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

@testset "Sparse linear observations" begin
    times = [0, 1000, 2000]
    data = [1.0 2001.0 4001.0]
    prob = ODEProblem((u, p, t) -> p, [1.0], (0, 2000), [2.0])
    fit = two_stage_objective(prob, times, data).f
    @test maximum(abs, fit.estimated_derivative .- 2) < 1.0e-12
end

@testset "Dense exponential observations" begin
    times = range(0.0, 2.0; length = 101)
    data = reshape(exp.(0.5 .* times), 1, :)
    prob = ODEProblem((u, p, t) -> p[1] .* u, [1.0], (0.0, 2.0), [0.5])
    fit = two_stage_objective(prob, times, data).f
    p = sum(fit.estimated_solution .* fit.estimated_derivative) / sum(abs2, fit.estimated_solution)
    @test abs(p - 0.5) < 1.0e-3
end

@testset "ComplexF32 state dispatch" begin
    rhs(u::AbstractVector{ComplexF32}, p, t) = p[1] .* u
    times = Float32[0, 0.1, 0.2]
    data = ComplexF32[1 2 3]
    prob = ODEProblem(rhs, ComplexF32[1], (0.0f0, 0.2f0), Float32[2])
    @test isfinite(two_stage_objective(prob, times, data)(Float32[2]))
end

struct NearZeroCenterWeight <: DiffEqParamEstim.CollocationKernel end
DiffEqParamEstim.calckernel(::NearZeroCenterWeight, t) = iszero(t) ? 1.0e-130 : one(t)

@testset "Near-weightless observation" begin
    times = [0.0, 0.1, 0.2, 0.3]
    data = [1.0e100 1.2 1.4 1.6]
    prob = ODEProblem((u, p, t) -> p, [1.0], (0.0, 0.3), [2.0])
    fit = two_stage_objective(prob, times, data; kernel = NearZeroCenterWeight()).f
    @test fit.estimated_solution[1, 1] ≈ 1.0
    @test fit.estimated_derivative[1, 1] ≈ 2.0
end

mutable struct CenterOnlyKernel <: DiffEqParamEstim.CollocationKernel
    calls::Int
end
function DiffEqParamEstim.calckernel(kernel::CenterOnlyKernel, t)
    kernel.calls += 1
    return iszero(t) ? one(t) : zero(t)
end

@testset "Bandwidth recovery limits" begin
    @testset "Signed-zero timestamps" begin
        times = [-0.0, 0.0, 0.5, 10.0]
        data = reshape(1 .+ 2 .* times, 1, :)
        prob = ODEProblem((u, p, t) -> p, [1.0], (0.0, 10.0), [2.0])
        fit = two_stage_objective(prob, times, data).f
        @test maximum(abs, fit.estimated_derivative .- 2) < 1.0e-12
    end

    @testset "Center-only kernel" begin
        times = [0.0, 1.0, 2.0]
        data = [1.0 3.0 5.0]
        prob = ODEProblem((u, p, t) -> p, [1.0], (0.0, 2.0), [2.0])
        kernel = CenterOnlyKernel(0)
        @test_throws ArgumentError two_stage_objective(prob, times, data; kernel)
        @test kernel.calls <= 12
    end
end
