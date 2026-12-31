export TwoStageCost, two_stage_objective

"""
    TwoStageCost(cost_function, estimated_solution, estimated_derivative) -> TwoStageCost

The callable cost object produced by [`two_stage_objective`](@ref).

Calling a `TwoStageCost` on a parameter vector `p` forwards to
`cost_function(p, _p)`, which measures how well the differential equation's
right-hand side evaluated at the collocation-smoothed solution matches the
collocation-smoothed derivative. The smoothed trajectory and its derivative are
stored so they can be inspected after construction.

# Fields

- `cost_function::F`: the underlying cost closure with signature
  `(p, _p = nothing)`.
- `estimated_solution::D`: the kernel-smoothed state trajectory at the
  collocation points.
- `estimated_derivative::D`: the kernel-smoothed state derivative at the
  collocation points.

# Examples

```julia
cost = TwoStageCost((p, _) -> sum(abs2, p), [1.0], [0.0])
value = cost([1.0])
```
"""
struct TwoStageCost{F, D} <: Function
    cost_function::F
    estimated_solution::D
    estimated_derivative::D
end

(f::TwoStageCost)(p, _p = nothing) = f.cost_function(p, _p)

decide_kernel(kernel::CollocationKernel) = kernel
function decide_kernel(kernel::Symbol)
    if kernel == :Epanechnikov
        return EpanechnikovKernel()
    elseif kernel == :Uniform
        return UniformKernel()
    elseif kernel == :Triangular
        return TriangularKernel()
    elseif kernel == :Quartic
        return QuarticKernel()
    elseif kernel == :Triweight
        return TriweightKernel()
    elseif kernel == :Tricube
        return TricubeKernel()
    elseif kernel == :Gaussian
        return GaussianKernel()
    elseif kernel == :Cosine
        return CosineKernel()
    elseif kernel == :Logistic
        return LogisticKernel()
    elseif kernel == :Sigmoid
        return SigmoidKernel()
    else
        return SilvermanKernel()
    end
end

replace_tuple_entry(values, value, i) = ntuple(j -> j == i ? value : values[j], Val(length(values)))

function collocation_weights(rows)
    n = length(rows)
    m = length(first(rows))
    for j in 1:n
        pivot = j
        for i in (j + 1):n
            if abs(rows[i][j]) > abs(rows[pivot][j])
                pivot = i
            end
        end
        iszero(rows[pivot][j]) && throw(SingularException(j))
        row = rows[pivot]
        rows = replace_tuple_entry(replace_tuple_entry(rows, rows[j], pivot), row, j)
        for i in (j + 1):n
            other = rows[i]
            scale = other[j] / row[j]
            reduced = ntuple(k -> other[k] - scale * row[k], Val(m))
            rows = replace_tuple_entry(rows, reduced, i)
        end
    end
    z = zero(first(first(rows)))
    coeffs = ntuple(_ -> z, Val(n))
    for j in n:-1:1
        row = rows[j]
        value = row[m]
        for k in (j + 1):n
            value -= row[k] * coeffs[k]
        end
        coeffs = replace_tuple_entry(coeffs, value / row[j], j)
    end
    return coeffs
end

function collocation_data_moments(data, r, center, scale, kernel, tpoints, t, h, z)
    y0 = y1 = y2 = z
    for (j, time) in enumerate(tpoints)
        dt = time - t
        w = calckernel(kernel, dt / h) / h
        y = convert(eltype(data), w * (conj(data[r, j]) / scale - center))
        first_moment = dt * y
        y0 += y
        y1 += first_moment
        y2 += dt * first_moment
    end
    return y0, y1, y2
end

function construct_estimated_solution_and_derivative!(data, kernel, tpoints)
    D = typeof(first(data))
    T = float(promote_type(D, eltype(tpoints)))
    m = size(data, 1)
    n = length(tpoints)
    size(data, 2) == n || throw(DimensionMismatch("data must have one column per timepoint"))
    h = (n^(-1 / 5)) * (n^(-3 / 35)) * ((log(n))^(-1 / 16))
    estimated_derivative = similar(data, T, m, n)
    estimated_solution = similar(data, T, m, n)
    moments = similar(data, T, m, 3)
    z, o = zero(T), oneunit(T)

    for (i, t) in enumerate(tpoints)
        s0 = s1 = s2 = s3 = s4 = z
        center_idx, center_weight = i, zero(abs(z))
        fill!(moments, z)
        for (j, time) in enumerate(tpoints)
            dt = time - t
            w = calckernel(kernel, dt / h) / h
            w0 = convert(D, w)
            w1 = convert(D, w * dt)
            # Form the second moment at the precision of the weighted term.
            w2 = convert(D, dt * (dt * w))
            weight = abs(w0)
            if weight > center_weight || (j == i && weight == center_weight)
                center_idx, center_weight = j, weight
            end
            s0 += w0
            s1 += w1
            s2 += w2
            s3 += dt * w2
            s4 += dt * (dt * w2)
            for r in 1:m
                y = convert(D, w * conj(data[r, j] - data[r, i]))
                first_moment = dt * y
                moments[r, 1] += y
                moments[r, 2] += first_moment
                moments[r, 3] += dt * first_moment
            end
        end

        a, b = collocation_weights(((s0, s1, o), (s1, s2, z)))
        c, d, e = collocation_weights(((s0, s1, s2, z), (s1, s2, s3, o), (s2, s3, s4, z)))
        for r in 1:m
            center = conj(data[r, center_idx])
            y0, y1, y2 = if center_idx == i
                moments[r, 1], moments[r, 2], moments[r, 3]
            else
                collocation_data_moments(data, r, center, one(real(z)), kernel, tpoints, t, h, z)
            end
            if isfinite(y0) && isfinite(y1) && isfinite(y2)
                estimated_solution[r, i] = center + (a * y0 + b * y1)
                estimated_derivative[r, i] = c * y0 + d * y1 + e * y2
            else
                scale = maximum(abs, @view(data[r, :]))
                scaled_center = center / scale
                y0, y1, y2 = collocation_data_moments(data, r, scaled_center, scale, kernel, tpoints, t, h, z)
                estimated_solution[r, i] = scale * (scaled_center + (a * y0 + b * y1))
                estimated_derivative[r, i] = scale * (c * y0 + d * y1 + e * y2)
            end
        end
    end
    return estimated_derivative, estimated_solution
end

function construct_iip_cost_function(f, du, preview_est_sol, preview_est_deriv, tpoints)
    return function (p, _ = nothing)
        _du = PreallocationTools.get_tmp(PreallocationTools.DiffCache(du, length(p)), p)
        vecdu = vec(_du)
        cost = zero(first(p))
        for i in 1:length(preview_est_sol)
            est_sol = preview_est_sol[i]
            f(_du, est_sol, p, tpoints[i])
            vecdu .= vec(preview_est_deriv[i]) .- vec(_du)
            cost += sum(abs2, vecdu)
        end
        return cost
    end
end

function construct_oop_cost_function(f, du, preview_est_sol, preview_est_deriv, tpoints)
    return function (p, _ = nothing)
        cost = zero(first(p))
        for i in 1:length(preview_est_sol)
            est_sol = preview_est_sol[i]
            _du = f(est_sol, p, tpoints[i])
            cost += sum(abs2, vec(preview_est_deriv[i]) .- vec(_du))
        end
        return cost
    end
end

"""
    two_stage_objective(prob::SciMLBase.AbstractDEProblem, tpoints, data,
        adtype = SciMLBase.NoAD(); kernel = EpanechnikovKernel()) ->
        SciMLBase.OptimizationFunction

Build an `OptimizationFunction` for the two-stage (non-parametric collocation)
parameter estimation method.

The two-stage method avoids repeatedly solving the differential equation: it
first builds a kernel-smoothed estimate of the state trajectory and its
derivative from `data`, then measures, for a candidate `p`, the squared
mismatch between the model right-hand side `prob.f` evaluated at the smoothed
state and the smoothed derivative. It is less accurate than solve-based
objectives but much faster, and is a good way to get into the neighborhood of
good parameters before refining with another method.

# Arguments

- `prob`: the `AbstractDEProblem` whose right-hand side is being fit. Both
  in-place and out-of-place right-hand sides are supported.
- `tpoints`: the timepoints at which `data` is sampled.
- `data`: the measured state values used for collocation smoothing.
- `adtype`: the automatic differentiation choice passed to
  `OptimizationFunction`. Defaults to `SciMLBase.NoAD()`.

# Keywords

- `kernel`: the collocation smoothing kernel, either a
  [`CollocationKernel`](@ref) instance or a `Symbol` selecting one of
  `:Epanechnikov`, `:Uniform`, `:Triangular`, `:Quartic`, `:Triweight`,
  `:Tricube`, `:Gaussian`, `:Cosine`, `:Logistic`, `:Sigmoid`, and
  `:Silverman`. Defaults to `EpanechnikovKernel()`.

# Returns

An `OptimizationFunction` wrapping a [`TwoStageCost`](@ref) with `adtype`. The
returned cost also exposes the smoothed `estimated_solution` and
`estimated_derivative`.

# Examples

```julia
objective = two_stage_objective(prob, tpoints, data; kernel = :Triangular)
cost = objective([1.0])
```
"""
function two_stage_objective(
        prob::SciMLBase.AbstractDEProblem, tpoints, data,
        adtype = SciMLBase.NoAD();
        kernel = EpanechnikovKernel()
    )
    f = prob.f
    kernel_function = decide_kernel(kernel)
    estimated_derivative,
        estimated_solution = construct_estimated_solution_and_derivative!(
        data,
        kernel_function,
        tpoints
    )

    # Step - 2
    preview_est_sol = [
        @view estimated_solution[:, i]
            for i in 1:size(estimated_solution, 2)
    ]
    preview_est_deriv = [
        @view estimated_derivative[:, i]
            for i in 1:size(estimated_solution, 2)
    ]

    cost_function = if isinplace(prob)
        construct_iip_cost_function(f, prob.u0, preview_est_sol, preview_est_deriv, tpoints)
    else
        construct_oop_cost_function(f, prob.u0, preview_est_sol, preview_est_deriv, tpoints)
    end

    return OptimizationFunction(
        TwoStageCost(
            cost_function, estimated_solution,
            estimated_derivative
        ), adtype
    )
end
