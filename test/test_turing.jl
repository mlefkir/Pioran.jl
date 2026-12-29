using Pioran, Test
using Turing
using DynamicPPL.TestUtils.AD: run_ad, ADResult
using Mooncake
using Enzyme
using ForwardDiff
using DelimitedFiles

data = readdlm("data/simu.txt", comments=true)

N = 450
t, y, yerr = data[1:N, 1], data[1:N, 2], data[1:N, 3]
σ2 = yerr .^ 2;

f_min, f_max = 1 / (t[end] - t[1]), 1 / minimum(diff(t)) / 2
f0, fM = f_min / 20.0, f_max * 20.0

#########
@model function inference_model(y, t, σ2; basis_function="SHO")

    # Prior distribution for the parameters
    α₁ ~ Uniform(0.0, 1.25)
    f₁ ~ LogUniform(f0 * 4.0, fM/4.0)
    α₂ ~ Uniform(1, 4)
    variance ~ LogNormal(log(0.5), 1.25)
    ν ~ Gamma(2, 0.5)
    μ ~ Normal(0, 2)

    # Rescale the measurement variance
    σ² = ν .* σ2

    # Define power spectral density function
    𝓟 = SingleBendingPowerLaw(α₁, f₁, α₂)

    # Approximation of the PSD to form a covariance function
    𝓡 = approx(𝓟, f_min, f_max, 20, variance, basis_function=basis_function, is_integrated_power=true)

    # Build the GP
    f = ScalableGP(μ, 𝓡)
    return y ~ f(t, σ²)
    # ℒ = Pioran.logl(𝓡.a, 𝓡.b, 𝓡.c, 𝓡.d, t, y.-μ, σ²)
    # Turing.@addlogprob! ℒ
end


inf_mod = inference_model(log.(y), t, yerr .^ 2 ./ y .^ 2)

@testset "Test Turing uses custom AD rules" begin
    for adtype in [AutoEnzyme(; mode=set_runtime_activity(Reverse)), AutoForwardDiff(), AutoMooncake()]
        result = run_ad(inf_mod, adtype)#; benchmark=true)
        @test !isnothing(result)
        # @show result.grad_time / result.primal_time
    end
end
