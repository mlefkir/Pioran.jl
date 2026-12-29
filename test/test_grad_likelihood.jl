using Pioran

using Test
using ForwardDiff
using LinearAlgebra
using FiniteDifferences
using Random
using DelimitedFiles
using Mooncake
using Enzyme
using DifferentiationInterface

fdm = central_fdm(5, 1)


data = readdlm("../benchmark/simulate_long.txt")


"""
To generate celerite coefficients
"""
function generate_params(rng, J)
    while true
        a = rand(rng, J) .* 2 .+ 0.1
        b = rand(rng, J) .* 0.5
        c = rand(rng, J) .* 2 .+ 0.05
        d = rand(rng, J) .* 3 .+ 0.1
        if all(a .* c .- b .* d .> 0)
            return a, b, c, d
        end
    end
end

"""
Wrapper for ForwardDiff
"""
@inline function wrapper(x, t, y, σ2, J)
    return Pioran.logl(x[1:J], x[(J+1):2J], x[(2J+1):3J], x[(3J+1):4J], t, y, σ2)
end

"""
    Function to compute the error on the gradient with respect to ForwardDiff and FiniteDifferences
"""
function run_correctness_test(J, N, seed, data)
    rng = Xoshiro(seed)
    a, b, c, d = generate_params(rng, J)

    t, y, yerr = data[1:N, 1], data[1:N, 2], data[1:N, 3]
    σ2 = yerr .^ 2
    pars = vcat(a, b, c, d)
    # compute gradients custom
    𝓛, grad_a, grad_b, grad_c, grad_d, grad_t, grad_y, grad_σ = Pioran.reverse_pass_cached(a, b, c, d, t, y, σ2)
    # compute gradients ForwardDiff
    ll(x) = wrapper(x, t, y, σ2, J)
    𝓛_forward = ll(pars)
    fd_grad = ForwardDiff.gradient(ll, pars)
    fd_grad_a, fd_grad_b, fd_grad_c, fd_grad_d = fd_grad[1:J], fd_grad[(J+1):2J], fd_grad[(2J+1):3J], fd_grad[(3J+1):4J]
    # compute gradients with FiniteDifferences

    function loss_t(t_vec)
        # Check if t is valid (sorted and positive differences)
        for n in 2:N
            if t_vec[n] <= t_vec[n-1]
                return NaN
            end
        end
        ℒ_test = Pioran.logl(a, b, c, d, t_vec, y, σ2)
        return ℒ_test
    end

    loss_y(y_vec) = Pioran.logl(a, b, c, d, t, y_vec, σ2)

    function loss_σ(σ_vec)
        if any(σ_vec .< 0)
            return NaN
        end
        ℒ_test = Pioran.logl(a, b, c, d, t, y, σ_vec)
        return ℒ_test
    end
    err_a = norm(grad_a - fd_grad_a) / norm(fd_grad_a)
    err_b = norm(grad_b - fd_grad_b) / norm(fd_grad_b)
    err_c = norm(grad_c - fd_grad_c) / norm(fd_grad_c)
    err_d = norm(grad_d - fd_grad_d) / norm(fd_grad_d)

    if N<600

        fd_grad_t = FiniteDifferences.grad(fdm, loss_t, t)[1]
        fd_grad_y = FiniteDifferences.grad(fdm, loss_y, y)[1]
        fd_grad_σ = FiniteDifferences.grad(fdm, loss_σ, σ2)[1]

        err_t = norm(grad_t - fd_grad_t) / norm(fd_grad_t)
        err_y = norm(grad_y - fd_grad_y) / norm(fd_grad_y)
        err_σ = norm(grad_σ - fd_grad_σ) / norm(fd_grad_σ)
        # println("a:", err_a)
        # println("b:", err_b)
        # println("c:", err_c)
        # println("d:", err_d)
        # println("t:", err_t)
        # println("y:", err_y)
        # println("sig", err_σ)

        return abs.(𝓛-𝓛_forward), err_a, err_b, err_c, err_d, err_t, err_y, err_σ
    end

    return abs.(𝓛_forward-𝓛_forward), err_a, err_b, err_c, err_d
end


function test_mooncake_integration(J, N, seed,data)
    rng = Xoshiro(seed)
    a, b, c, d = generate_params(rng, J)

    t, y, yerr = data[1:N, 1], data[1:N, 2], data[1:N, 3]
    σ2 = yerr .^ 2
    pars = vcat(a, b, c, d)
    # compute gradients custom
    𝓛, grad_a, grad_b, grad_c, grad_d, _, _, _ = Pioran.reverse_pass_cached(a, b, c, d, t, y, σ2)
    # compute gradients ForwardDiff
    ll(x) = wrapper(x, t, y, σ2, J)

    cache = Mooncake.prepare_gradient_cache(ll, ones(size(pars)))
    val,grads = Mooncake.value_and_gradient!!(cache, ll, pars)
    fd_grad = grads[end]
    mc_grad_a, mc_grad_b, mc_grad_c, mc_grad_d = fd_grad[1:J], fd_grad[(J+1):2J], fd_grad[(2J+1):3J], fd_grad[(3J+1):4J]

    err_a = norm(mc_grad_a - grad_a) / norm(grad_a)
    err_b = norm(mc_grad_b - grad_b) / norm(grad_b)
    err_c = norm(mc_grad_c - grad_c) / norm(grad_c)
    err_d = norm(mc_grad_d - grad_d) / norm(grad_d)


    return abs.(𝓛-val), err_a, err_b, err_c, err_d
end

"""
    test_enzyme_integration(J, N, seed, data)

Compare AutoEnzyme and AutoMooncake backends via DifferentiationInterface
on Pioran.logl. Returns (val_diff, grad_maxdiff) between the two backends.
"""
function test_enzyme_integration(J, N, seed, data)
    rng = Xoshiro(seed)
    a, b, c, d = generate_params(rng, J)

    t, y, yerr = data[1:N, 1], data[1:N, 2], data[1:N, 3]
    σ2 = yerr .^ 2
    pars = vcat(a, b, c, d)
    ll(x) = Pioran.logl(x[1:J], x[(J+1):2J], x[(2J+1):3J], x[(3J+1):4J], t, y, σ2)

    en_val, en_grad = DifferentiationInterface.value_and_gradient(ll, AutoEnzyme(), pars)
    mc_val, mc_grad = DifferentiationInterface.value_and_gradient(ll, AutoMooncake(), pars)

    val_diff = abs(en_val - mc_val)
    grad_maxdiff = maximum(abs.(en_grad .- mc_grad))

    return val_diff, grad_maxdiff, en_val, mc_val
end

@testset "grad_likelihood" begin
    @testset "large J" begin
        for J in [1, 2, 4, 8, 16, 24, 32]
            for N in [16, 32, 64, 128, 256, 512]
                err_loglike, err_a, err_b, err_c, err_d, err_t, err_y, err_σ2 = run_correctness_test(J, N, J+N+3, data)
                @test all(isapprox.(err_loglike, 0, atol=1e-10, rtol=1e-10))
                @test all(isapprox.(err_a, 0, atol=1e-10, rtol=1e-10))
                @test all(isapprox.(err_b, 0, atol=1e-10, rtol=1e-10))
                @test all(isapprox.(err_c, 0, atol=1e-10, rtol=1e-10))
                @test all(isapprox.(err_d, 0, atol=1e-10, rtol=1e-10))
                @test all(isapprox.(err_t, 0, atol=1e-8, rtol=1e-9))
                @test all(isapprox.(err_y, 0, atol=1e-8, rtol=1e-9))
                @test all(isapprox.(err_σ2, 0, atol=1e-6, rtol=1e-6))
                Pioran.clear_workspace_cache()
            end
        end
    end

    @testset "Mooncake integration" begin
        for J in [1, 4, 8,]
            for N in [128, 256]
                err_loglike, err_a, err_b, err_c, err_d = test_mooncake_integration(J, N, J*J+N+450,data)
                @test all(isapprox.(err_loglike, 0))
                @test all(isapprox.(err_a, 0))
                @test all(isapprox.(err_b, 0))
                @test all(isapprox.(err_c, 0))
                Pioran.clear_workspace_cache()

            end
        end
    end

    @testset "Enzyme integration (AutoEnzyme vs AutoMooncake)" begin
        for J in [1, 4, 8]
            for N in [128, 256]
                val_diff, grad_maxdiff, en_val, mc_val = test_enzyme_integration(J, N, J*J+N+450, data)
                @test isapprox(val_diff, 0; atol=1e-10, rtol=1e-10)
                @test isapprox(grad_maxdiff, 0; atol=1e-10, rtol=1e-10)
                Pioran.clear_workspace_cache()
            end
        end
    end

    @testset "Large N" begin
        # Larger N correctness (using smaller J where FD is tractable)
        for J in [1, 2, 4]
            for N in [256, 512, 1024, 2048, 4096]
                err_loglike, err_a, err_b, err_c, err_d = run_correctness_test(J, N, 3 + J + N, data)
                @test all(isapprox.(err_loglike, 0, atol=1e-10, rtol=1e-10))
                @test all(isapprox.(err_a, 0, atol=1e-10, rtol=1e-10))
                @test all(isapprox.(err_b, 0, atol=1e-10, rtol=1e-10))
                @test all(isapprox.(err_c, 0, atol=1e-10, rtol=1e-10))
                @test all(isapprox.(err_d, 0, atol=1e-10, rtol=1e-10))
                Pioran.clear_workspace_cache()
            end
        end
    end

    # @testset "Enzyme benchmark (vs Mooncake)" begin
    #     J, N = 4, 100
    #     rng = Xoshiro(42)
    #     a, b, c, d = generate_params(rng, J)
    #     t, y, yerr = data[1:N, 1], data[1:N, 2], data[1:N, 3]
    #     σ2 = yerr .^ 2
    #     pars = vcat(a, b, c, d)
    #     ll(x) = Pioran.logl(x[1:J], x[(J+1):2J], x[(2J+1):3J], x[(3J+1):4J], t, y, σ2)

    #     # Warmup
    #     DifferentiationInterface.value_and_gradient(ll, AutoEnzyme(), pars)
    #     DifferentiationInterface.value_and_gradient(ll, AutoMooncake(), pars)

    #     en_b = @benchmark DifferentiationInterface.value_and_gradient($ll, AutoEnzyme(), $pars) samples=3
    #     mc_b = @benchmark DifferentiationInterface.value_and_gradient($ll, AutoMooncake(), $pars) samples=3

    #     speedup = minimum(mc_b).time / minimum(en_b).time
    #     @show speedup median(en_b) median(mc_b)
    #     Pioran.clear_workspace_cache()
    # end

end





# J, N = 32, 1024
# # println(run_correctness_test(J, N, J*N*100))
# # println(run_benchmark(J, N, 30; samples=5))

# # Correctness tests - limited to smaller sizes for ForwardDiff
