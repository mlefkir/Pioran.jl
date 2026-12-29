"""
to run from the root of the directory of Pioran.jl
benchpkg Pioran --s=benchmark/benchmarks.jl --rev="dirty" --output-dir=results/ --tune --path=.
"""
using BenchmarkTools
using DelimitedFiles
using Pioran
using Distributions
using Random
using Turing
using ForwardDiff
using Mooncake
using DynamicPPL.TestUtils.AD: run_ad, ADResult


SUITE = BenchmarkGroup()
SUITE["celerite_likelihood"] = BenchmarkGroup([])
SUITE["pioran_likelihood"] = BenchmarkGroup([])
SUITE["celerite_grad_likelihood"] = BenchmarkGroup([])
SUITE["pioran_grad_likelihood"] = BenchmarkGroup([])

# gradients
# SUITE["celerite_grad_likelihood"]["ForwardDiff"] = BenchmarkGroup([])
# SUITE["celerite_grad_likelihood"]["Mooncake"] = BenchmarkGroup([])
SUITE["celerite_grad_likelihood"]["reverse_pass"] = BenchmarkGroup([])


# groups for the basis functions
SUITE["pioran_likelihood"]["SHO"] = BenchmarkGroup([])
SUITE["pioran_likelihood"]["DRWCelerite"] = BenchmarkGroup([])
# SUITE["pioran_grad_likelihood"]["SHO"] = BenchmarkGroup([])
# SUITE["pioran_grad_likelihood"]["DRWCelerite"] = BenchmarkGroup([])

# groups for the

n_samples = 2 .^ (5:16)
n_components = 2 .^ (1:6)
n_bases = [10, 20, 30, 40, 50]


#  n_samples = 2 .^ (5:7)
#  n_components = 2 .^ (1:3)
#  n_bases = [10, 20]#, 30, 40, 50]


basis_functions = ["SHO", "DRWCelerite"]

# load data
A = readdlm("benchmark/simulate_long.txt")
t, y, yerr = collect.(eachcol(A))
σ² = yerr .^ 2

rng = MersenneTwister(1234)

# celerite_likelihood
# function loglikelihood_fast(a, b, c, d, t, y, σ²,J_complex,J_real)
#     return Pioran.logl_fast(a, b, c, d, t, y, σ²,J_complex,J_real)
# end

function loglikelihood(a, b, c, d, t, y, σ²)
    return Pioran.logl(a, b, c, d, t, y, σ²)
end

@inline function wrapper(x, t, y, σ², J)
    return Pioran.logl(x[1:J], x[(J+1):2J], x[(2J+1):3J], x[(3J+1):4J], t, y, σ²)
end
# parameter values
ν = 1.0
α₁, f₁, α₂ = 0.82, 0.01, 3.3
variance = var(y, corrected=true)
μ = mean(y)

# define the model
@model function model_GP(y::AbstractVector, t::AbstractVector, σ2::AbstractVector, J::Int64; basis_function::String="SHO")

    f_min = 1 / (t[end] - t[1])
    f_max = 1 / minimum(diff(t)) / 2
    min_f_b = f_min
    max_f_b = f_max

    # Prior distribution for the parameters
    α₁ ~ Uniform(-0.25, 2.0)
    f₁ ~ LogUniform(min_f_b, max_f_b)
    α₂ ~ Uniform(1.5, 4)
    variance ~ LogNormal(log(0.5), 1.25)
    ν ~ Gamma(2, 0.5)
    μ ~ LogNormal(log(3), 1)
    # Make the data Gaussian
    σ² = ν .* σ2 #.^ 2 ./ y .^ 2
    # y = log.(y)

    # Define power spectral density function
    𝓟 = SingleBendingPowerLaw(α₁, f₁, α₂)

    # Approximation of the PSD to form a covariance function
    𝓡 = approx(𝓟, f_min, f_max, J, variance, basis_function=basis_function)

    # Build the GP
    f = ScalableGP(μ, 𝓡)#,:vectorized)

    # sample the conditioned distribution
    return y ~ f(t, σ²) # <- this means that our data y is distributed
    # according to f conditioned with input t and variance σ²
end


a, b, c, d = collect.(eachcol(rand(rng, Float64, (maximum(n_components), 4))))

a .*= 5
for N in n_samples
    for j in n_components
        SUITE["celerite_likelihood"][string(j)][N] = @benchmarkable (
            loglikelihood(
            $a[1:($j)],
            $b[1:($j)],
            $c[1:($j)],
            $d[1:($j)],
            $t[1:($N)],
            $y[1:($N)],
            $σ²[1:($N)])
        )

        #gradient with ForwardDiff
        pars = vcat(a[1:j], b[1:j], c[1:j], d[1:j])
        ll(x) = wrapper(x, t[1:N], y[1:N], σ²[1:N], j)

        # SUITE["celerite_grad_likelihood"]["ForwardDiff"][string(j)][N] = @benchmarkable (
        #     ForwardDiff.gradient($ll, $pars)
        # )
        # gradient from custom function


        SUITE["celerite_grad_likelihood"]["reverse_pass"][string(j)][N] = @benchmarkable (
            Pioran.reverse_pass( # using the cached version causes memory issue as it is not cleared...
            $a[1:($j)],
            $b[1:($j)],
            $c[1:($j)],
            $d[1:($j)],
            $t[1:($N)],
            $y[1:($N)],
            $σ²[1:($N)])
        )
        # even using this one Pioran.clear_workspace_cache()

        # gradient with Mooncake
        # cache = Mooncake.prepare_gradient_cache(ll, ones(size(pars)))
        # SUITE["celerite_grad_likelihood"]["Mooncake"][string(j)][N] = @benchmarkable (
        #     Mooncake.value_and_gradient!!($cache, $ll, $pars) )

    end
    for J in n_bases
        SUITE["pioran_likelihood"]["SHO"][string(J)][N] = @benchmarkable (
            Turing.loglikelihood(
            model_GP($y[1:($N)], $t[1:($N)], $σ²[1:($N)], $J, basis_function="SHO"),
            (α₁=($α₁), f₁=($f₁), α₂=($α₂), variance=($variance), ν=($ν), μ=($μ))
        )
        )
        SUITE["pioran_likelihood"]["DRWCelerite"][string(J)][N] = @benchmarkable (
            Turing.loglikelihood(
            model_GP($y[1:($N)], $t[1:($N)], $σ²[1:($N)], $J, basis_function="DRWCelerite"),
            (α₁=($α₁), f₁=($f₁), α₂=($α₂), variance=($variance), ν=($ν), μ=($μ))
        )
        )
    end
end

#tune!(SUITE)
