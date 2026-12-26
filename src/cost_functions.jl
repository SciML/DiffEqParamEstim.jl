export L2Loss, Regularization, LogLikeLoss, prior_loss, l2lossgradient!,
    colloc_grad

"""
    Regularization(λ, penalty = L2Penalty()) -> Regularization

A callable regularization term for use with an objective builder such as
[`build_loss_objective`](@ref). Calling it with a parameter vector `p` returns
`λ * value(penalty, p)`. The default penalty is `L2Penalty()`.

`penalty` can be any penalty function supported by
[PenaltyFunctions.jl](https://github.com/JuliaML/PenaltyFunctions.jl).

# Fields

- `λ::L`: the scalar weight applied to the penalty term.
- `penalty::P`: the penalty function evaluated on the parameter vector.

# Examples

```julia
regularization = Regularization(0.1)
penalty = regularization([1.0, 2.0])
```
"""
struct Regularization{L, P} <: DiffEqBase.DECostFunction
    λ::L
    penalty::P
end
Regularization(λ) = Regularization{typeof(λ), typeof(L2Penalty())}(λ, L2Penalty())

function (f::Regularization)(p)
    return f.λ * value(f.penalty, p)
end

"""
    prior_loss(prior, p) -> Real

Return the negative log prior of the parameter vector `p` under `prior`.

If `eltype(prior) <: UnivariateDistribution`, `prior` is treated as a
collection of univariate distributions and the result is
`-sum(logpdf(prior[i], p[i]))`. Otherwise `prior` is treated as a single
multivariate distribution and the result is `-logpdf(prior, p)`. Adding this
term to a loss turns maximum likelihood estimation into a maximum a posteriori
(MAP) objective. It is used by [`build_loss_objective`](@ref) and
[`multiple_shooting_objective`](@ref) when `priors` is supplied.

# Arguments

- `prior`: a collection of univariate distributions or one multivariate
  distribution.
- `p`: the parameter vector at which to evaluate the prior.

# Examples

```julia
using Distributions

priors = [Normal(1.0, 0.2), Normal(2.0, 0.5)]
map_penalty = prior_loss(priors, [1.1, 1.8])
```
"""
function prior_loss(prior, p)
    ll = 0.0
    if eltype(prior) <: UnivariateDistribution
        for i in 1:length(prior)
            ll -= logpdf(prior[i], p[i])
        end
    else
        ll -= logpdf(prior, p)
    end
    return ll
end

"""
    L2Loss(t, data; differ_weight = nothing, data_weight = nothing,
        colloc_grad = nothing, dudt = nothing) -> L2Loss

An optimized L2-distance loss for fitting a differential equation solution to
data. Calling the loss with a solution `sol` returns the weighted sum of
squared residuals between `sol` and `data` at `t`. Residuals at missing
observations and first differences that use a missing observation are skipped.
It returns `Inf` when the solution has an unsuccessful return code.

# Arguments

- `t`: the timepoints at which the data are given.
- `data`: the measured values. Column `i` holds the state at `t[i]`; a vector
  is reshaped to a `1 x N` matrix.

# Keywords

- `data_weight`: a scalar or an array matching `data` that weights each
  squared residual. The default `nothing` gives unit weights.
- `differ_weight`: a scalar or an array weighting the first-difference
  residuals between consecutive solution and data values. The default
  `nothing` disables this term.
- `colloc_grad`: a matrix of collocation gradients for `data`, usually created
  by [`colloc_grad`](@ref). When supplied, a derivative-residual term is added.
- `dudt`: a derivative buffer used with `colloc_grad`. The default `nothing`
  allocates a buffer automatically.

# Fields

- `t::T`: the loss timepoints.
- `data::D`: the observed values, stored as a matrix.
- `differ_weight::U`: the first-difference weight or `nothing`.
- `data_weight::W`: the data weight or `nothing`.
- `colloc_grad::G`: the collocation derivative matrix or `nothing`.
- `dudt::G`: the derivative buffer used during evaluation.
- `du_buf::B`: an internal buffer used for derivative evaluation.

# Examples

```julia
t = range(0, 1; length = 11)
data = reshape(sin.(t), 1, :)
loss = L2Loss(t, data; data_weight = 2.0)
```
"""
struct L2Loss{T, D, U, W, G, B} <: DiffEqBase.DECostFunction
    t::T
    data::D
    differ_weight::U
    data_weight::W
    colloc_grad::G
    dudt::G
    du_buf::B
end

@inline _l2_residual(observed, predicted) = ismissing(observed) ? zero(predicted) : observed - predicted

@inline function _l2_weighted_square(observed, predicted, weight)
    return ismissing(observed) ? zero(predicted) : (observed - predicted)^2 * weight
end

@inline function _l2_weighted_difference(observed, previous_observed, predicted, previous_predicted, weight)
    if ismissing(observed) || ismissing(previous_observed)
        return zero(predicted)
    end
    return weight * (observed - previous_observed - predicted + previous_predicted)^2
end

function _check_l2_sizes(f::L2Loss, sol)
    nstates = length(sol.u[1])
    ntimes = length(f.t)
    if size(f.data, 1) != nstates || size(f.data, 2) != ntimes
        throw(DimensionMismatch("L2Loss data must have size ($nstates, $ntimes), got $(size(f.data))"))
    end
    # A shorter solution (early termination) is still allowed
    if length(sol.u) > ntimes
        throw(DimensionMismatch("solution has $(length(sol.u)) saved points but L2Loss has $ntimes timepoints"))
    end
    for (name, w) in (("data_weight", f.data_weight), ("differ_weight", f.differ_weight))
        if w isa AbstractArray && size(w) != size(f.data)
            throw(DimensionMismatch("$name must have size $(size(f.data)), got $(size(w))"))
        end
    end
    return nothing
end

function (f::L2Loss)(sol::SciMLBase.AbstractNoTimeSolution)
    data = f.data
    weight = f.data_weight
    diff_weight = f.differ_weight
    colloc_grad = f.colloc_grad
    dudt = f.dudt

    if sol isa SciMLBase.AbstractEnsembleSolution
        failure = any(!SciMLBase.successful_retcode(s.retcode) for s in sol.u)
    else
        failure = !SciMLBase.successful_retcode(sol.retcode)
    end
    failure && return Inf

    sumsq = 0.0

    solu = sol.u
    if weight === nothing
        @inbounds for i in 1:length(solu)
            sumsq += _l2_residual(data[i], solu[i])^2
        end
    else
        @inbounds for i in 1:length(solu)
            if weight isa Real
                sumsq += _l2_weighted_square(data[i], solu[i], weight)
            else
                sumsq += _l2_weighted_square(data[i], solu[i], weight[i])
            end
        end
    end
    return sumsq
end

function (f::L2Loss)(sol::SciMLBase.AbstractSciMLSolution)
    data = f.data
    weight = f.data_weight
    diff_weight = f.differ_weight
    colloc_grad = f.colloc_grad
    dudt = f.dudt

    if sol isa SciMLBase.AbstractEnsembleSolution
        failure = any(!SciMLBase.successful_retcode(s.retcode) for s in sol.u)
    else
        failure = !SciMLBase.successful_retcode(sol.retcode)
    end
    failure && return Inf

    _check_l2_sizes(f, sol)

    sumsq = 0.0

    nsteps = length(sol.u)
    if weight === nothing
        @inbounds for i in 1:nsteps
            for j in 1:length(sol.u[i])
                sumsq += _l2_residual(data[j, i], sol[j, i])^2
            end
            if diff_weight !== nothing && i != 1
                for j in 1:length(sol.u[i])
                    if diff_weight isa Real
                        sumsq += _l2_weighted_difference(
                            data[j, i], data[j, i - 1], sol[j, i], sol[j, i - 1], diff_weight
                        )
                    else
                        sumsq += _l2_weighted_difference(
                            data[j, i], data[j, i - 1], sol[j, i], sol[j, i - 1], diff_weight[j, i]
                        )
                    end
                end
            end
        end
    else
        @inbounds for i in 1:nsteps
            if weight isa Real
                for j in 1:length(sol.u[i])
                    sumsq += _l2_weighted_square(data[j, i], sol[j, i], weight)
                end
            else
                for j in 1:length(sol.u[i])
                    sumsq += _l2_weighted_square(data[j, i], sol[j, i], weight[j, i])
                end
            end
            if diff_weight !== nothing && i != 1
                for j in 1:length(sol.u[i])
                    if diff_weight isa Real
                        sumsq += _l2_weighted_difference(
                            data[j, i], data[j, i - 1], sol[j, i], sol[j, i - 1], diff_weight
                        )
                    else
                        sumsq += _l2_weighted_difference(
                            data[j, i], data[j, i - 1], sol[j, i], sol[j, i - 1], diff_weight[j, i]
                        )
                    end
                end
            end
        end
    end
    if colloc_grad !== nothing
        du_buf = f.du_buf
        for i in 1:size(colloc_grad)[2]
            sol.prob.f.f(du_buf, sol.u[i], sol.prob.p, sol.t[i])
            dudt[:, i] .= du_buf
        end
        sumsq += sum(abs2, x - y for (x, y) in zip(dudt, colloc_grad))
    end
    return sumsq
end

# Cost functions are written assuming a data matrix
# Turn vectors into a 1xN matrix
matrixize(x) = x isa Vector ? reshape(x, 1, length(x)) : x

function L2Loss(
        t, data; differ_weight = nothing, data_weight = nothing,
        colloc_grad = nothing,
        dudt = nothing
    )
    return L2Loss(
        t, matrixize(data), matrixize(differ_weight),
        matrixize(data_weight), matrixize(colloc_grad),
        colloc_grad === nothing ? nothing : zeros(size(colloc_grad)),
        colloc_grad === nothing ? nothing : zeros(size(colloc_grad, 1))
    )
end

function (f::L2Loss)(sol::SciMLBase.AbstractEnsembleSolution)
    return mean(f.(sol.u))
end

"""
    colloc_grad(t, data) -> AbstractMatrix

Estimate the time-derivative of `data` by spline collocation, for use as the
`colloc_grad` argument of [`L2Loss`](@ref).

For each state (row of `data`), a cubic (third-order) `Dierckx.Spline1D` is fit
to `data` against `t` and differentiated at the timepoints in `t`. The
derivatives are returned in a matrix with the same shape as `data`, where
column `i` is the estimate at `t[i]`.

# Arguments

- `t`: a length-`N` vector of strictly ordered timepoints.
- `data`: an `m x N` matrix of measured state values.

# Returns

An `m x N` matrix of collocation-estimated derivatives.

# Examples

```julia
t = range(0, 1; length = 11)
data = reshape(sin.(t), 1, :)
grad = colloc_grad(t, data)
```
"""
function colloc_grad(t::T, data::D) where {T, D}
    splines = [Dierckx.Spline1D(t, data[i, :]) for i in 1:size(data)[1]]
    grad = [Dierckx.derivative(spline, t[1:end]) for spline in splines]
    grad = [[grad[1][i], grad[2][i]] for i in 1:length(grad[1])]
    grad = convert(Array, VectorOfArray(grad))
    return grad
end

"""
    LogLikeLoss(t, data_distributions)
    LogLikeLoss(t, data_distributions, diff_distributions)
    LogLikeLoss(t, data_distributions, diff_distributions, weight)

A negative log-likelihood loss for fitting a differential equation solution to a
field of distributions. Calling a `LogLikeLoss` on a solution `sol` returns the
negative total log-likelihood of `sol` under `data_distributions` at the
timepoints `t` (so minimizing it performs maximum likelihood estimation),
returning `Inf` if the solve was unsuccessful.

There are two forms for `data_distributions`:

  - If `data_distributions[i, j]` is a `UnivariateDistribution`, it gives the
    likelihood at `t[i]` for component `j`.
  - If `data_distributions[i]` is a `MultivariateDistribution`, it gives the
    likelihood at `t[i]` over the full state vector.

These distributions can be produced with `fit_mle` on a dataset against a chosen
distribution type.

# Arguments

- `t`: the timepoints at which the distributions apply.
- `data_distributions`: the likelihood distributions. A vector is reshaped to
  a `1 x N` matrix.
- `diff_distributions`: an optional field of distributions for the
  first-difference terms `sol[i] - sol[i - 1]`. The three-argument constructor
  uses `weight = 1` for this term.
- `weight`: the scalar multiplier for the first-difference likelihood term.
  Use `nothing` when `diff_distributions` is not supplied.

# Fields

- `t::T`: the loss timepoints.
- `data_distributions::D`: the distributions for the observed state values.
- `diff_distributions`: the optional first-difference distributions.
- `weight`: the first-difference likelihood weight.

# Examples

```julia
using Distributions

t = 0:2
data_distributions = [Normal(0, 1) for _ in t]
loss = LogLikeLoss(t, data_distributions)
```
"""
struct LogLikeLoss{T, D} <: DiffEqBase.DECostFunction
    t::T
    data_distributions::D
    diff_distributions::L where {L <: Union{Nothing, D}}
    weight::Any
end
function LogLikeLoss(t, data_distributions)
    return LogLikeLoss(t, matrixize(data_distributions), nothing, nothing)
end
function LogLikeLoss(t, data_distributions, diff_distributions)
    return LogLikeLoss(t, matrixize(data_distributions), matrixize(diff_distributions), 1)
end

function (f::LogLikeLoss)(sol::SciMLBase.AbstractSciMLSolution)
    distributions = f.data_distributions
    if sol isa SciMLBase.AbstractEnsembleSolution
        failure = any(!SciMLBase.successful_retcode(s.retcode) for s in sol.u)
    else
        failure = !SciMLBase.successful_retcode(sol.retcode)
    end
    failure && return Inf
    ll = 0.0

    if eltype(distributions) <: UnivariateDistribution
        for j in 1:length(f.t), i in 1:length(sol.u[1])
            # i is the number of time points
            # j is the size of the system
            # corresponds to distributions[i,j]
            ll -= logpdf(distributions[i, j], sol[i, j])
        end
    else # MultivariateDistribution
        for j in 1:length(f.t), i in 1:length(sol.u[1])
            # i is the number of time points
            # j is the size of the system
            # corresponds to distributions[i,j]
            ll -= logpdf(distributions[i], sol.u[i])
        end
    end

    if f.diff_distributions !== nothing
        distributions = f.diff_distributions
        diff_data = sol.u[2:end] - sol.u[1:(end - 1)]
        fill_length = length(f.t) - length(diff_data)
        for i in 1:fill_length
            push!(diff_data, fill(Inf, size(sol.u[1])))
        end
        fdll = 0
        if eltype(distributions) <: UnivariateDistribution
            for j in 1:(length(f.t) - 1), i in 1:length(diff_data[1])

                fdll -= logpdf(distributions[j, i], diff_data[j][i])
            end
        else
            for j in 1:(length(f.t) - 1)
                fdll -= logpdf(distributions[j], diff_data[j])
            end
        end
        ll += f.weight * fdll
    end

    return ll
end

function (f::LogLikeLoss)(sol::SciMLBase.AbstractEnsembleSolution)
    distributions = f.data_distributions
    failure = any(!SciMLBase.successful_retcode(s.retcode) for s in sol.u)
    failure && return Inf
    ll = 0.0
    if eltype(distributions) <: UnivariateDistribution
        for j in 1:length(f.t), i in 1:length(sol.u[1].u[1])
            # i is the number of time points
            # j is the size of the system
            # corresponds to distributions[i,j]
            vals = [s[i, j] for s in sol.u]
            ll -= loglikelihood(distributions[i, j], vals)
        end
    else
        for j in 1:length(f.t)
            # i is the number of time points
            # j is the size of the system
            # corresponds to distributions[i,j]
            vals = [s[i, j] for i in 1:length(sol.u[1].u[1]), s in sol.u]
            ll -= loglikelihood(distributions[j], vals)
        end
    end

    if f.diff_distributions !== nothing
        distributions = f.diff_distributions
        fdll = 0
        if eltype(distributions) <: UnivariateDistribution
            for j in 2:length(f.t), i in 1:length(sol.u[1].u[1])

                vals = [s[i, j] - s[i, j - 1] for s in sol.u]
                fdll -= logpdf(distributions[j - 1, i], vals)[1]
            end
        else
            for j in 2:length(f.t)
                vals = [s[i, j] - s[i, j - 1] for i in 1:length(sol.u[1].u[1]), s in sol.u]
                fdll -= logpdf(distributions[j - 1], vals)[1]
            end
        end
        ll += f.weight * fdll
    end

    return ll
end

"""
    l2lossgradient!(grad, sol, data, sensitivities, num_p) -> nothing

Compute, in place, the gradient of an L2 loss with respect to `num_p`
parameters and write it into `grad`.

Given a solution `sol`, the target `data`, and the parameter `sensitivities`
(where `sensitivities[i]` is the derivative of the solution with respect to
parameter `i`), this accumulates
`grad[i] -= sum(2 * (data - sol) .* sensitivities[i])` over state components
and timepoints with observed data. `grad` is zeroed before accumulation.
Returns `nothing`.

# Arguments

- `grad`: a length-`num_p` vector, overwritten with the loss gradient.
- `sol`: the solution values, shaped like `data`.
- `data`: the target data.
- `sensitivities`: a collection of length `num_p` of parameter sensitivities,
  each shaped like `data`.
- `num_p`: the number of parameters.

# Examples

```julia
grad = zeros(1)
sensitivities = [ones(1, 2)]
l2lossgradient!(grad, zeros(1, 2), ones(1, 2), sensitivities, 1)
```
"""
function l2lossgradient!(grad, sol, data, sensitivities, num_p)
    fill!(grad, 0.0)
    data_x_size = size(data, 1)
    my_grad = @. 2 * _l2_residual(data, sol)
    K = size(my_grad, 2)
    for k in 1:K, i in 1:num_p, j in 1:data_x_size
        ismissing(data[j, k]) && continue
        grad[i] -= my_grad[j, k] * sensitivities[i][j, k]
    end
    return
end
