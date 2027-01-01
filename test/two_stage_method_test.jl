using DiffEqParamEstim, OrdinaryDiffEq
using Optimization, OptimizationNLopt, Optim, NLopt, OptimizationOptimJL
using OptimizationBase: OptimizationProblem
using ForwardDiff: derivative
using LinearAlgebra: SingularException
using SparseArrays: SparseMatrixCSC, sparse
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

struct ThreePointUnitKernel <: DiffEqParamEstim.CollocationKernel end
DiffEqParamEstim.calckernel(::ThreePointUnitKernel, t) = 0.7263180936731388

const SHIFTED_KERNEL_CALLS = Ref(0)
struct CountedShiftedKernel <: DiffEqParamEstim.CollocationKernel end
function DiffEqParamEstim.calckernel(::CountedShiftedKernel, t)
    SHIFTED_KERNEL_CALLS[] += 1
    return exp(-(t - 0.25)^2)
end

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

    peak_times = Float32[0, 0.25, 0.5]
    peak_data = reshape(Float32[0, 1.0e8, 2], 1, :)
    peak_problem = ODEProblem((u, p, t) -> p, Float32[0], (0.0f0, 0.5f0), Float32[4])
    peak_objective = two_stage_objective(peak_problem, peak_times, peak_data)
    @test peak_objective.f.estimated_derivative[1, 2] ≈ 4

    unit_times = [0.0, 1.0, 2.0]
    unit_data = reshape(Int16[-30000, 0, 30000], 1, :)
    unit_problem = ODEProblem((u, p, t) -> p, [0.0], (0.0, 2.0), [30000.0])
    unit_objective = two_stage_objective(
        unit_problem, unit_times, unit_data; kernel = ThreePointUnitKernel()
    )
    @test vec(unit_objective.f.estimated_derivative) ≈ fill(30000.0, 3) atol = 1.0e-8
    @test unit_objective([30000.0]) < 1.0e-12

    counted_times = collect(range(0.0, 1.0; length = 41))
    counted_data = [r + 2time for r in 1:3, time in counted_times]
    counted_problem = ODEProblem((u, p, t) -> zero(u), zeros(3), (0.0, 1.0), [1.0])
    SHIFTED_KERNEL_CALLS[] = 0
    counted_objective = two_stage_objective(
        counted_problem, counted_times, counted_data; kernel = CountedShiftedKernel()
    )
    @test SHIFTED_KERNEL_CALLS[] == length(counted_times)^2
    @test counted_objective.f.estimated_derivative ≈ fill(2.0, 3, length(counted_times))

    sparse_states, sparse_samples = 128, 401
    sparse_times = collect(range(0.0, 1.0; length = sparse_samples))
    dense_data = zeros(Float64, sparse_states, sparse_samples)
    for r in 1:sparse_states
        dense_data[r, mod(17r, sparse_samples) + 1] = 1.0
    end
    sparse_data = sparse(dense_data)
    sparse_data16 = SparseMatrixCSC{Float64, Int16}(
        sparse_states, sparse_samples, Vector{Int16}(sparse_data.colptr),
        Vector{Int16}(sparse_data.rowval), sparse_data.nzval
    )
    sparse_problem = ODEProblem(
        (u, p, t) -> zero(u), zeros(sparse_states), (0.0, 1.0), [1.0]
    )
    sparse_objective = two_stage_objective(
        sparse_problem, sparse_times, sparse_data16; kernel = DiffEqParamEstim.GaussianKernel()
    )
    dense_objective = two_stage_objective(
        sparse_problem, sparse_times, dense_data; kernel = DiffEqParamEstim.GaussianKernel()
    )
    @test sparse_objective.f.estimated_solution isa Matrix
    @test sparse_objective.f.estimated_derivative isa Matrix
    @test sparse_objective.f.estimated_solution == dense_objective.f.estimated_solution
    @test sparse_objective.f.estimated_derivative == dense_objective.f.estimated_derivative
    @test sparse_objective([1.0]) ≈ dense_objective([1.0])

    @test_throws BoundsError estimate(zeros(1, 0), ContractKernel(), Float64[])
    @test_throws DimensionMismatch estimate(ones(1, 3), ContractKernel(), [0.0, 1.0])
    @test_throws SingularException estimate(ones(1, 3), ContractKernel(), zeros(3))
end
