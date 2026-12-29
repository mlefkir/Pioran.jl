@doc raw"""
    Workspace{T}

Matrices, vectors and arrays of type T used in the computation of the gradient of the celerite likelihood.
"""
struct Workspace{T}
    U::Matrix{T}
    V::Matrix{T}
    P::Matrix{T}
    D::Vector{T}
    f::Vector{T}
    g::Vector{T}
    G_ws::Matrix{T}
    F_ws::Matrix{T}
    S_n::Matrix{T}
    S_n_ws::Array{T,3}
    z::Vector{T}
    Ū::Matrix{T}
    W̄::Matrix{T}
    P̄::Matrix{T}
    S̄::Matrix{T}
    Ḡ::Vector{T}
    grad_a::Vector{T}
    grad_b::Vector{T}
    grad_c::Vector{T}
    grad_d::Vector{T}
    grad_t::Vector{T}
    grad_y::Vector{T}
    ā::Vector{T}
    y_copy::Vector{T}  # copy of y for reverse pass
    co_::Matrix{T}
    si_::Matrix{T}

end

@doc raw"""
    Workspace(T::Type, J::Int, N::Int)

Function constructor for the Workspace type

# Arguments
- `T::Type`: type of the elements in the Workspace
- `J::Int`: number of celerite terms
- `N::Int`: number of points in the time series

# Return
- `Workspace{T}`
"""
@inline function Workspace(T::Type, J::Int, N::Int)
    R = 2J
    return Workspace{T}(
        Matrix{T}(undef, R, N),      # U
        Matrix{T}(undef, R, N),      # V
        Matrix{T}(undef, R, N-1),    # P
        Vector{T}(undef, N),         # D
        Vector{T}(undef, R),         # f
        Vector{T}(undef, R),         # g
        Matrix{T}(undef, R, N),      # G_ws
        Matrix{T}(undef, R, N),      # F_ws
        Matrix{T}(undef, R, R),      # S_n
        Array{T}(undef, R, R, N-1),  # S_n_ws
        Vector{T}(undef, N),         # z
        Matrix{T}(undef, R, N),      # Ū
        Matrix{T}(undef, R, N),      # W̄
        Matrix{T}(undef, R, N-1),    # P̄
        Matrix{T}(undef, R, R),      # S̄
        Vector{T}(undef, R),         # Ḡ
        Vector{T}(undef, J),         # grad_a
        Vector{T}(undef, J),         # grad_b
        Vector{T}(undef, J),         # grad_c
        Vector{T}(undef, J),         # grad_d
        Vector{T}(undef, N),         # grad_t
        Vector{T}(undef, N),         # grad_y
        Vector{T}(undef, N),         # ā
        Vector{T}(undef, N),         # y_copy
        Matrix{T}(undef, J, N),      # co_
        Matrix{T}(undef, J, N),      # si_
    )
end

# ============================================================
# Workspace Cache for avoiding allocations
# ============================================================
const WORKSPACE_CACHE = Dict{Tuple{Type,Int,Int},Workspace}()

"""
    get_workspace(T::Type, J::Int, N::Int) -> Workspace{T}

Retrieve or create a cached workspace for the given dimensions.
This avoids allocating large arrays on every gradient call.
"""
function get_workspace(T::Type, J::Int, N::Int)
    key = (T, J, N)
    get!(WORKSPACE_CACHE, key) do
        Workspace(T, J, N)
    end
end
function clear_workspace_cache()
    empty!(WORKSPACE_CACHE)
end

"""
    reset_workspace!(ws::Workspace)

Reset mutable workspace arrays to zero for reuse.
"""
function reset_workspace!(ws::Workspace{T}) where T
    fill!(ws.Ḡ, zero(T)) # only rest one array
end

"""
    reverse_full!(U, V, P, Ȳ, D, z, F, G, Ū, P̄, W̄, S_n_ws, t, a, b, c, d, S̄, Ḡ, grad_a, grad_b, grad_c, grad_d, grad_t, grad_y, ā, co_, si_)

Compute the reverse pass of the celerite algorithm as described in 2018RNAAS...2...31F.

It fills the values of the gradient
"""
function reverse_full!(U::AbstractMatrix{T}, V::AbstractMatrix{T}, P::AbstractMatrix{T}, Ȳ::AbstractVector{T}, D::AbstractVector{T}, z::AbstractVector{T}, F::AbstractMatrix{T}, G::AbstractMatrix{T}, Ū::AbstractMatrix{T}, P̄::AbstractMatrix{T}, W̄::AbstractMatrix{T}, S_n_ws::AbstractArray{T,3}, t::AbstractVector{T}, a, b, c, d, S̄::AbstractMatrix{T}, Ḡ::AbstractVector{T}, grad_a::AbstractVector{T}, grad_b::AbstractVector{T}, grad_c::AbstractVector{T}, grad_d::AbstractVector{T}, grad_t::AbstractVector{T}, grad_y::AbstractVector{T}, ā::AbstractVector{T}, co_::AbstractMatrix{T}, si_::AbstractMatrix{T}) where T
    # init matrix - use pre-allocated buffers
    R, N = size(U)
    J = length(a)

    @inbounds begin
        for n in 1:(N-1)
            ā[n] = one(T)/D[n]
            grad_y[n] = z[n]
            grad_t[n] = zero(T) # initialise gradients
            for j in 1:R
                W̄[j, n] = -P[j, n] * G[j, n] * Ȳ[n]
                z[n] += V[j, n] * P[j, n] * G[j, n]
                Ḡ[j] -= V[j, n] * Ȳ[n]
                P̄[j, n] = G[j, n] * Ḡ[j]
                Ḡ[j] = P[j, n] * Ḡ[j]
                Ū[j, n+1] = Ḡ[j] * z[n+1]
                Ȳ[n+1] += U[j, n+1]*Ḡ[j]
            end

            Ȳ[n] /= D[n]
            ā[n] -= Ȳ[n] * z[n]

        end
        ā[N] = one(T)/D[N]
        @turbo for j in 1:R
            Ū[j, 1] = zero(T)
            W̄[j, N] = zero(T)
            Ḡ[j] = zero(T)
            for k in 1:R
                S̄[k,j] = zero(T)
            end
        end

        @turbo for j in 1:J
            grad_a[j] = zero(T)
            grad_b[j] = zero(T)
            grad_c[j] = zero(T)
            grad_d[j] = zero(T)
        end

        Ȳ[N] /= D[N]
        ā[N] -= Ȳ[N] * z[N]
        grad_t[N] = zero(T)
        grad_y[N] = z[N]

        for n in N:-1:2
            tn = t[n]
            for j in 1:R
                Ū[j, n] -= P[j, n-1] * F[j, n] * Ȳ[n]
                Ḡ[j] -= U[j, n] * Ȳ[n]
                P̄[j, n-1] += F[j, n] * Ḡ[j]
                Ḡ[j] = P[j, n-1] * Ḡ[j]
                W̄[j, n-1] += Ḡ[j] * z[n-1] * D[n-1]
                Ȳ[n-1] += V[j, n-1] * Ḡ[j]

                if n == N
                    W̄[j, N] /= D[N]
                end
                ā[n] -= V[j, n] * W̄[j, n]  #1
            end
            grad_y[n-1] += Ȳ[n-1]

            for j in 1:R         # 2
                acc = zero(T)
                val = W̄[j, n] + ā[n] * U[j, n]
                @simd for k in 1:R
                    acc += S_n_ws[k, j, n-1] * P[k, n-1] * (W̄[k, n] + 2 * ā[n] * U[k, n])
                    S̄[k,j] -= val * U[k, n] # originally S̄[j,k]=  can I just reverse the indexes???? If so huge perf gain?!?
                end
                Ū[j, n] -= P[j, n-1] * acc
            end

            for j in 1:R        # 3
                acc_P = zero(T)
                acc_a = zero(T)
                acc_V = zero(T)
                Pj = P[j, n-1]
                vnj = V[j, n-1]
                for k in 1:R
                    Skj = S̄[k, j]
                    Pk = P[k, n-1]
                    vkPj = V[k, n-1]*Pj
                    buff = (S̄[j, k] + Skj)*Pk

                    acc_P += buff*S_n_ws[k, j, n-1]
                    acc_a += Skj * Pk * vkPj # changed to Skj due to line with reveersed in previous loop
                    acc_V += buff * vkPj
                end
                P̄[j, n-1] = (P̄[j, n-1] + acc_P) * Pj
                # P̄[j, n-1] *=Pj
                ā[n-1] += vnj * acc_a
                W̄[j, n-1] = W̄[j, n-1] / D[n-1] + acc_V
            end

            for j in 1:R
                @simd for k in 1:R
                    S̄[k, j] *= P[j, n-1] * P[k, n-1]
                end
            end

            buff, buff_t = zero(T), zero(T)
            for j in 1:J
                oj = 2j - 1
                ej = 2j

                # grad a and b
                grad_a[j] += Ū[oj, n] * co_[j, n] + Ū[ej, n] * si_[j, n] + ā[n]
                grad_b[j] += Ū[oj, n] * si_[j, n] - Ū[ej, n] * co_[j, n]

                # grad d
                buff_d = -Ū[oj, n] * U[ej, n] + Ū[ej, n] * U[oj, n] - W̄[oj, n] * si_[j, n] + W̄[ej, n] * co_[j, n]
                grad_d[j] += buff_d * tn

                # grad t
                buff_t += d[j] * buff_d

                # grad_c[j] -= ifelse(n<N, (t[n+1] - tn) * (P̄[oj, n] + P̄[ej, n]), zero(T))
                # buff += ifelse(n<N, c[j] * (P̄[oj, n] + P̄[ej, n]), zero(T))
                # grad c
                if n!=N
                    buff_c =  (P̄[oj, n] + P̄[ej, n])
                    grad_c[j] -= (t[n+1] - tn) *buff_c
                    buff +=  c[j] * buff_c
                end
            end
            grad_t[n] += buff+buff_t
            if n!=N
                grad_t[n+1] -= buff
            end

        end
        for j in 1:R
            Ū[j, 1] = zero(T)
            ā[1] -= V[j, 1] * W̄[j, 1]
        end

        grad_y[N] += Ȳ[N]

        tn = t[1]
        dt = t[2] - tn
        buff, buff_t = zero(T), zero(T)
        for j in 1:J
            oj = 2j - 1
            ej = 2j

            grad_a[j] += ā[1]

            buff_d = -Ū[oj, 1] * U[ej, 1] + Ū[ej, 1] * U[oj, 1] - W̄[oj, 1] * si_[j, 1] + W̄[ej, 1] * co_[j, 1]

            buff_t += d[j] * buff_d
            grad_d[j] += buff_d * tn

            # grad c
            buff1 = P̄[oj, 1] + P̄[ej, 1]
            buff += c[j] * buff1
            grad_c[j] -= dt * buff1
        end
        # grad t
        grad_t[1] += buff+buff_t
        grad_t[2] -= buff


    end
    # Scale gradients in-place (no allocation)
    @turbo for j in 1:J
        grad_a[j] *= -0.5
        grad_b[j] *= -0.5
        grad_c[j] *= -0.5
        grad_d[j] *= -0.5
    end
    @turbo for n in 1:N
        grad_t[n] *= -0.5
        grad_y[n] *= -0.5
        ā[n] *= -0.5
    end
    return nothing
end

"""
    reverse_pass(a, b, c, d, t, y, σ2)

Compute the reverse pass of the celerite algorithm as described in [Foreman-Mackey et al. (2018)](https://scixplorer.org/abs/2018RNAAS...2...31F). It creates a Workspace type and fill it with `forward_full!` then apply the reverse pass with `reverse_full!`

# Arguments
- `a::Vector`
- `b::Vector`
- `c::Vector`
- `d::Vector`
- `τ::Vector`: the time points
- `y::Vector`: the data
- `σ2::Vector`: the measurement variances

# Return
- `ℒ::Float64`: likelihood value
- `grad_a::Vector`: gradient of the likelihood with respect to a
- `grad_b::Vector`: gradient of the likelihood with respect to b
- `grad_c::Vector`: gradient of the likelihood with respect to c
- `grad_d::Vector`: gradient of the likelihood with respect to d
- `grad_t::Vector`: gradient of the likelihood with respect to t
- `grad_y::Vector`: gradient of the likelihood with respect to y
- `grad_σ2::Vector`: gradient of the likelihood with respect to σ2

"""
function reverse_pass(a, b, c, d, t::AbstractVector, y::AbstractVector, σ2::AbstractVector)
    N = length(y)
    J = length(a)
    T = eltype(a)

    ws = Workspace(T, J, N)
    reset_workspace!(ws)

    ℒ = forward_full!(ws.U, ws.V, ws.P, ws.D, ws.S_n, ws.S_n_ws, ws.z, ws.f, ws.g, ws.G_ws, ws.F_ws, a, b, c, d, t, y, σ2,ws.co_,ws.si_)

    # Copy y to pre-allocated buffer (avoids allocation in reverse_full!)
    ws.y_copy .= y

    reverse_full!(
        ws.U, ws.V, ws.P, ws.y_copy, ws.D, ws.z, ws.F_ws, ws.G_ws, ws.Ū, ws.P̄, ws.W̄, ws.S_n_ws, t, a, b, c, d,
        ws.S̄, ws.Ḡ, ws.grad_a, ws.grad_b, ws.grad_c, ws.grad_d, ws.grad_t, ws.grad_y, ws.ā,
    ws.co_,ws.si_)

    return ℒ, ws.grad_a, ws.grad_b, ws.grad_c, ws.grad_d, ws.grad_t, ws.grad_y, ws.ā
end

"""
    reverse_pass_cached(a, b, c, d, t, y, σ2)

Compute the reverse pass of the celerite algorithm as described in [Foreman-Mackey et al. (2018)](https://scixplorer.org/abs/2018RNAAS...2...31F). It creates a Workspace type and reuse it as needed as it saved in cache. Fill it with `forward_full!` then apply the reverse pass with `reverse_full!`

# Arguments
- `a::Vector`
- `b::Vector`
- `c::Vector`
- `d::Vector`
- `τ::Vector`: the time points
- `y::Vector`: the data
- `σ2::Vector`: the measurement variances

# Return
- `ℒ::Float64`: likelihood value
- `grad_a::Vector`: gradient of the likelihood with respect to a
- `grad_b::Vector`: gradient of the likelihood with respect to b
- `grad_c::Vector`: gradient of the likelihood with respect to c
- `grad_d::Vector`: gradient of the likelihood with respect to d
- `grad_t::Vector`: gradient of the likelihood with respect to t
- `grad_y::Vector`: gradient of the likelihood with respect to y
- `grad_σ2::Vector`: gradient of the likelihood with respect to σ2

"""
function reverse_pass_cached(a, b, c, d, t::AbstractVector, y::AbstractVector, σ2::AbstractVector)
    N = length(y)
    J = length(a)
    T = eltype(a)

    ws = get_workspace(T, J, N)
    reset_workspace!(ws)

    ℒ = 0.0
    try
        ℒ = forward_full!(ws.U, ws.V, ws.P, ws.D, ws.S_n, ws.S_n_ws, ws.z, ws.f, ws.g, ws.G_ws, ws.F_ws, a, b, c, d, t, y, σ2, ws.co_, ws.si_)
    catch e
        if isa(e, DomainError)
            @warn "Non positive definite covariance"
            return ntuple(_ -> -Inf, Val(8))
        end
    end
    # Copy y to pre-allocated buffer (avoids allocation)
    ws.y_copy .= y

    reverse_full!(
        ws.U, ws.V, ws.P, ws.y_copy, ws.D, ws.z, ws.F_ws, ws.G_ws, ws.Ū, ws.P̄, ws.W̄, ws.S_n_ws, t, a, b, c, d,
        ws.S̄, ws.Ḡ, ws.grad_a, ws.grad_b, ws.grad_c, ws.grad_d, ws.grad_t, ws.grad_y, ws.ā, ws.co_, ws.si_
    )

    return ℒ, ws.grad_a, ws.grad_b, ws.grad_c, ws.grad_d, ws.grad_t, ws.grad_y, ws.ā
end

"""
    forward_full!(U, V, P, D, S_n, S_n_ws, z, f, g, G_ws, F_ws, a, b, c, d, t, y, σ2, co_, si_)

Compute the forward pass of the celerite algorithm as described in [Foreman-Mackey et al. (2017)](https://ui.adsabs.harvard.edu/abs/2017AJ....154..220F) and returns the likelihood value.
"""
function forward_full!(U::AbstractMatrix{T}, V::AbstractMatrix{T}, P::AbstractMatrix{T}, D::AbstractVector{T}, S_n::AbstractMatrix{T}, S_n_ws::AbstractArray{T,3}, z::AbstractVector{T}, f::AbstractVector{T}, g::AbstractVector{T}, G_ws::AbstractMatrix{T}, F_ws::AbstractMatrix{T}, a, b, c, d, t::AbstractVector{T}, y::AbstractVector{T}, σ2::AbstractVector{T}, co_::AbstractMatrix{T}, si_::AbstractMatrix{T}) where T
    suma = sum(a)

    J::Int64 = length(a)
    R::Int64 = 2 * J
    # T = eltype(a)
    # sum of a coefficients
    suma = sum(a)
    # number of data points
    N::Int64 = length(t)


    @inbounds begin
        # initialise matrices and vectors
        # it is faster to access the columns
        D[1] = suma + σ2[1]
        dn = D[1]
        buff = one(T) / dn
        t1 = t[1]
        gp = zeros(T, R)
        z[1] = y[1]    # because P[j,1] = 0
        𝓛 = N*log(2π)+log(dn)

        # initialise first row
        @turbo for j in 1:J
            co = cos(d[j] * t1)
            si = sin(d[j] * t1)
            co_[j, 1] = co
            si_[j, 1] = si

            V[2j, 1] = si * buff
            V[2j-1, 1] = co * buff

            U[2j, 1] = a[j] * si - b[j] * co
            U[2j-1, 1] = a[j] * co + b[j] * si

            for k in 1:R
                S_n[k, 2j] = zero(T)
                S_n[k, 2j-1] = zero(T)
            end
        end

        for n in 2:N
            s = zero(T)
            tn = t[n]
            dt = tn - t[n-1]

            # initialise the U,V and P matrices
            @simd for j in 1:J
                co = cos(d[j] * tn)
                si = sin(d[j] * tn)
                ec = exp(-c[j] * dt)
                co_[j, n] = co
                si_[j, n] = si

                P[2j, n-1] = ec
                P[2j-1, n-1] = ec

                U[2j, n] = a[j] * si - b[j] * co
                U[2j-1, n] = a[j] * co + b[j] * si

                V[2j, n] = si
                V[2j-1, n] = co
            end

            # use the property that S_n is symmetric to fill only the lower triangle
            # compute the triple product U*S*U and the sum for D at the same time
            # no Float64 order is needed for the computation
            for j in 1:R
                uj = U[j, n]
                Pnj = P[j, n-1]
                vn = V[j, n-1]
                dn = D[n-1] * vn
                vnj = V[j, n]

                for k in 1:(j-1)
                    uk = U[k, n]

                    S_n_ws[k, j, n-1] = S_n_ws[j, k, n-1] = S_n[k, j] + dn * V[k, n-1]


                    r = Pnj * P[k, n-1] * S_n_ws[k, j, n-1]
                    S_n[k, j] = r

                    v = uj * r
                    V[k, n] -= v
                    vnj -= uk * r
                    s += 2 * v * uk # 2 times because of symmetry
                end
                S_n_ws[j, j, n-1] = S_n[j, j] + dn * vn
                S_n[j, j] = Pnj * Pnj * S_n_ws[j, j, n-1]

                # S_n[j, j] = Pnj^2 * (S_n[j, j] + dn * vn)
                r = S_n[j, j] * uj

                s += r * uj
                V[j, n] = vnj - r
            end
            # compute the diagonal element
            dn = suma + σ2[n] - s
            D[n] = dn
            𝓛 += log(dn)

            s = zero(T)
            z_p = z[n-1]
            # update V ( which is W in the paper )
            for j in 1:R
                V[j, n] /= dn
                F_ws[j, n] = (gp[j] + V[j, n-1] * z_p)
                f[j] = F_ws[j, n] * P[j, n-1]
                s += U[j, n] * f[j]
            end
            gp = f
            # logdetD += log(abs(D[n]))
            z[n] = y[n] - s
        end

        @turbo for j in 1:R
            gp[j] = zero(T)
        end

        # backward substitution
        z[N] /= D[N]
        for n in (N-1):-1:1
            s = zero(T)
            zn = z[n+1]
            for j in 1:R
                G_ws[j, n] = (gp[j] + U[j, n+1] * zn)
                g[j] = G_ws[j, n] * P[j, n]
                s += V[j, n] * g[j]
            end
            gp = g
            z[n] = z[n] / D[n] - s
            𝓛 += y[n]*z[n]
        end
        𝓛 += y[N]*z[N]
    end
    return -𝓛/2

end
