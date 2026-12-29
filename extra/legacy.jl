
# COV_EXCL_START
"""
    get_values!(a, b, c, d, zp, U, V, P, D, t)

Compute the values of the matrices and vectors needed for the celerite algorithm.
This is a vectorised version of the `init_semi_separable!` and `solve_prec!` functions.
This function appears to be faster than the two previous functions when J > 16 but it also uses more memory.

More study of this implementation is needed.

"""
@inline function get_values!(
        a::AbstractVector, b::AbstractVector, c::AbstractVector, d::AbstractVector, zp::AbstractVector, U::AbstractMatrix, V::AbstractMatrix, P::AbstractMatrix, D::AbstractVector, t::AbstractVector
    )
    R, N = size(U)
    T = eltype(U)
    S_n = zeros(T, R, R)
    f = zeros(T, R)
    return @views begin
        odd = 1:2:R
        even = 2:2:R
        dτ = diff(t)
        td = @turbo @. t' * d
        co = @turbo @. cos(td)
        si = @turbo @. sin(td)
        ec = @turbo @. exp(-dτ' * c)
        U[odd, :] = @turbo @. a * co + b * si
        U[even, :] = @turbo @. a * si - b * co
        V[odd, :] = co
        V[even, :] = si
        P[even, :] = ec
        P[odd, :] = ec
        V[:, 1] /= D[1]
        @inbounds for n in 2:N
            un = U[:, n]
            vn1 = V[:, n - 1]
            pn1 = P[:, n - 1]
            @turbo @. S_n += D[n - 1] * vn1 * vn1'
            @turbo @. S_n *= pn1 * pn1'
            buff = @turbo S_n * un
            D[n] -= @turbo un' * buff
            V[:, n] = (V[:, n] - buff) / D[n]
            @turbo @. f += (vn1) * zp[n - 1]
            @turbo @. f *= pn1
            zp[n] -= @turbo un' * f
        end
        f = zeros(T, R)
        zp[N] /= D[N]
        @inbounds for n in (N - 1):-1:1
            @turbo @. f += U[:, n + 1] * zp[n + 1]
            @turbo @. f *= P[:, n]
            zp[n] /= D[n]
            zp[n] -= @turbo V[:, n]' * f
        end
    end
end

"""
    compute_nll(t, y, σ², a, b, c, d)

    Compute the likelihood using the vectorised implementation in `get_values!`.

    Still experimental.
"""
@inline function compute_nll(t, y, σ², a, b, c, d)
    N = length(y)
    J = length(a)
    T = eltype(a)
    R = 2 * J
    U = Matrix{T}(undef, R, N)
    V = Matrix{T}(undef, R, N)
    P = Matrix{T}(undef, R, N - 1)
    suma = sum(a)

    D = @turbo @. σ² + suma
    zp = copy(y)

    get_values!(
        a, b, c, d, zp,
        U,
        V,
        P,
        D,
        t
    )
    𝓛 = @turbo -sum(log.(D)) / 2 - N * log(2π) / 2 - y'zp / 2
    return 𝓛
end
# COV_EXCL_STOP