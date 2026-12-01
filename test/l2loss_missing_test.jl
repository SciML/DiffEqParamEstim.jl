using DiffEqParamEstim, SciMLBase, Test

@testset "L2Loss with missing observations" begin
    times = Float32[0, 1, 2, 3]
    predictions = Float32[1, 2, 3, 4]
    data = Union{Missing, Float32}[3, missing, 1, 7]
    weights = Float32[2, Inf, 3, 4]

    @testset "Time series" begin
        prob = ODEProblem((u, p, t) -> ones(Float32, 1), [first(predictions)], (first(times), last(times)))
        sol = SciMLBase.build_solution(
            prob, nothing, times, [[value] for value in predictions];
            retcode = ReturnCode.Success
        )

        @test L2Loss(times, data)(sol) == 2.0f0^2 + (-2.0f0)^2 + 3.0f0^2
        @test L2Loss(times, data; data_weight = 2.0f0)(sol) ==
            2.0f0 * (2.0f0^2 + (-2.0f0)^2 + 3.0f0^2)
        @test L2Loss(times, data; data_weight = weights)(sol) ==
            2.0f0 * 2.0f0^2 + 3.0f0 * (-2.0f0)^2 + 4.0f0 * 3.0f0^2

        @test L2Loss(times, data; differ_weight = 2.0f0)(sol) ==
            2.0f0^2 + (-2.0f0)^2 + 3.0f0^2 + 2.0f0 * 5.0f0^2
        @test L2Loss(times, data; data_weight = weights, differ_weight = Float32[0, Inf, Inf, 3])(sol) ==
            2.0f0 * 2.0f0^2 + 3.0f0 * (-2.0f0)^2 + 4.0f0 * 3.0f0^2 + 3.0f0 * 5.0f0^2
    end

    @testset "No-time solution" begin
        prob = NonlinearProblem((u, p) -> u - predictions, predictions)
        sol = SciMLBase.build_solution(
            prob, nothing, predictions, zero(predictions); retcode = ReturnCode.Success
        )

        @test L2Loss(nothing, data)(sol) == 2.0f0^2 + (-2.0f0)^2 + 3.0f0^2
        @test L2Loss(nothing, data; data_weight = 2.0f0)(sol) ==
            2.0f0 * (2.0f0^2 + (-2.0f0)^2 + 3.0f0^2)
        @test L2Loss(nothing, data; data_weight = weights)(sol) ==
            2.0f0 * 2.0f0^2 + 3.0f0 * (-2.0f0)^2 + 4.0f0 * 3.0f0^2
    end

    @testset "Gradient" begin
        grad = zeros(Float32, 1)
        observed = reshape(data[2:end], 1, :)
        predicted = reshape(predictions[2:end], 1, :)
        for sensitivity in (Float32[1 1 1], Float32[Inf 1 1])
            @test begin
                l2lossgradient!(grad, predicted, observed, [sensitivity], 1)
                only(grad)
            end == -2.0f0 * (-2.0f0 + 3.0f0)
        end
    end

    @testset "Missing contribution types" begin
        @test DiffEqParamEstim._l2_residual(missing, 2.0f0) === 0.0f0
        @test DiffEqParamEstim._l2_weighted_square(missing, 2.0f0, Inf32) === 0.0f0
        @test DiffEqParamEstim._l2_weighted_difference(1.0f0, missing, 2.0f0, 1.0f0, Inf32) === 0.0f0
    end
end
