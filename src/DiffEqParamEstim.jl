module DiffEqParamEstim
import DiffEqBase
import SciMLBase
import Dierckx
using PenaltyFunctions: L2Penalty, value
using RecursiveArrayTools: VectorOfArray
using Distributions: UnivariateDistribution, logpdf
using Base: transpose
using LinearAlgebra: Diagonal, mul!, rank
using SciMLBase: EnsembleProblem, OptimizationFunction, ReturnCode, isinplace, remake
using Statistics: mean
using StatsAPI: loglikelihood
using CommonSolve: solve

import PreallocationTools
using PrecompileTools: @compile_workload, @setup_workload
STANDARD_PROB_GENERATOR(prob, p) = remake(prob; u0 = eltype(p).(prob.u0), p = p)
function STANDARD_PROB_GENERATOR(prob::EnsembleProblem, p)
    return EnsembleProblem(
        remake(prob.prob; u0 = eltype(p).(prob.prob.u0), p = p),
        output_func = prob.output_func,
        prob_func = prob.prob_func,
        reduction = prob.reduction,
        u_init = prob.u_init
    )
end
STANDARD_MS_PROB_GENERATOR = function (prob, p, k)
    t0, tf = prob.tspan
    P, N = length(prob.p), length(prob.u0)
    K = Int((length(p) - P) / N)
    τ = range(t0, tf, length = K + 1)
    return remake(
        prob; u0 = p[(1 + (k - 1) * N):(k * N)], p = p[(end - P + 1):end],
        tspan = (τ[k], τ[k + 1])
    )
end

include("cost_functions.jl")
include("build_loss_objective.jl")
include("kernels.jl")
include("two_stage_method.jl")
include("multiple_shooting_objective.jl")
include("precompile.jl")

end # module
