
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

    # Pre-allocated buffers for reverse pass (avoid allocations)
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
end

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
        Matrix{T}(undef, R, R),      # S̄ (pre-allocated for reverse)
        Vector{T}(undef, R),         # Ḡ (pre-allocated for reverse)
        Vector{T}(undef, J),         # grad_a
        Vector{T}(undef, J),         # grad_b
        Vector{T}(undef, J),         # grad_c
        Vector{T}(undef, J),         # grad_d
        Vector{T}(undef, N),         # grad_t
        Vector{T}(undef, N),         # grad_y
        Vector{T}(undef, N),         # ā
        Vector{T}(undef, N),         # y_copy
    )
end

# ============================================================
# Workspace Cache for avoiding allocations
# ============================================================
const WORKSPACE_CACHE = Dict{Tuple{Int,Int,Type}, Workspace}()

"""
    get_workspace(T::Type, J::Int, N::Int) -> Workspace{T}

Retrieve or create a cached workspace for the given dimensions.
This avoids allocating large arrays on every gradient call.
"""
function get_workspace(T::Type, J::Int, N::Int)
    key = (J, N, T)
    get!(WORKSPACE_CACHE, key) do
        Workspace(T, J, N)
    end
end

"""
    reset_workspace!(ws::Workspace)

Reset mutable workspace arrays to zero for reuse.
"""
function reset_workspace!(ws::Workspace{T}) where T
#     R = size(ws.U, 1)
#     N = size(ws.U, 2)

#     # Reset arrays that are overwritten in forward pass
#     fill!(ws.S_n, zero(T))
#     fill!(ws.S_n_ws, zero(T))
#     fill!(ws.Ū, zero(T))
#     fill!(ws.W̄, zero(T))
#     fill!(ws.P̄, zero(T))
#     fill!(ws.G_ws, zero(T))
#     fill!(ws.F_ws, zero(T))
#     fill!(ws.f, zero(T))
#     fill!(ws.g, zero(T))
#     # Note: U, V, P, D, z are fully overwritten in forward_full!

#     # Reset reverse pass buffers
#     fill!(ws.S̄, zero(T))
    fill!(ws.Ḡ, zero(T))
#     fill!(ws.grad_a, zero(T))
#     fill!(ws.grad_b, zero(T))
#     fill!(ws.grad_c, zero(T))
#     fill!(ws.grad_d, zero(T))
#     fill!(ws.grad_t, zero(T))
#     fill!(ws.grad_y, zero(T))
#     fill!(ws.ā, zero(T))
end

function reverse_full!(U::AbstractMatrix{T}, V::AbstractMatrix{T}, P::AbstractMatrix{T}, Ȳ::AbstractVector{T}, D::AbstractVector{T}, z::AbstractVector{T}, F::AbstractMatrix{T}, G::AbstractMatrix{T}, Ū::AbstractMatrix{T}, P̄::AbstractMatrix{T}, W̄::AbstractMatrix{T}, S_n_ws::AbstractArray{T,3}, t::AbstractVector{T}, a, b, c, d, S̄::AbstractMatrix{T}, Ḡ::AbstractVector{T}, grad_a::AbstractVector{T}, grad_b::AbstractVector{T}, grad_c::AbstractVector{T}, grad_d::AbstractVector{T}, grad_t::AbstractVector{T}, grad_y::AbstractVector{T}, ā::AbstractVector{T}) where T
    # init matrix - use pre-allocated buffers
    R, N = size(U)
    J = length(a)

    @inbounds begin
        for n in 1:(N-1)
            ā[n] = 1/D[n]
            grad_y[n] = z[n]
            grad_t[n] = 0. # initialise gradients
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
        ā[N] = 1/D[N]
        for j in 1:R
            Ū[j, 1] = W̄[j, N] = Ḡ[j] = 0

            if j<=J
                grad_a[j]=grad_b[j]=grad_c[j]=grad_d[j] = 0
            end
            for k in 1:R
                S̄[j, k] = 0
            end
        end
        Ȳ[N] /= D[N]
        ā[N] -= Ȳ[N] * z[N]
        grad_t[N] = 0
        grad_y[N] = z[N]

        for n in N:-1:2
            tn = t[n]
            for j in 1:R
                Ū[j, n] += -P[j, n-1] * F[j, n] * Ȳ[n]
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
                acc = 0.0
                val = W̄[j, n] + ā[n] * U[j, n]
                for k in 1:R
                    acc += S_n_ws[j, k, n-1] * P[k, n-1] * (W̄[k, n] + 2 * ā[n] * U[k, n])
                    S̄[j, k] -= val * U[k, n]
                end
                Ū[j, n] += -P[j, n-1] * acc
            end

            for j in 1:R        # 3
                acc_P = 0.0
                acc_a = 0.0
                acc_V = 0.0
                Pj = P[j, n-1]
                vnj = V[j, n-1]
                for k in 1:R
                    Sjk = S̄[j, k]
                    Skj = S̄[k, j]
                    Pk = P[k, n-1]
                    vk = V[k, n-1]
                    acc_P += Sjk * Pk * S_n_ws[k, j, n-1] + S_n_ws[j, k, n-1] * Pk * Skj
                    acc_a += Sjk * Pk * Pj * vk
                    acc_V += (Sjk + Skj) * vk * Pk * Pj
                end
                P̄[j, n-1] += acc_P
                ā[n-1] += vnj * acc_a
                W̄[j, n-1] = W̄[j, n-1] / D[n-1] + acc_V
            end

            for j in 1:R
                for k in 1:R
                    S̄[j, k] *= P[j, n-1] * P[k, n-1]
                end
            end

            for j in 1:J
                oj = 2j - 1
                ej = 2j
                co = cos(d[j] * tn)
                si = sin(d[j] * tn)

                # grad a and b
                grad_a[j] += Ū[oj, n] * co + Ū[ej, n] * si + ā[n]
                grad_b[j] += Ū[oj, n] * si - Ū[ej, n] * co


                # grad d
                buff_d = - W̄[oj, n] * si + W̄[ej, n] * co
                grad_d[j] += (Ū[oj, n] * (-a[j]*si + b[j]*co) + Ū[ej, n] * (a[j]*co + b[j]*si) + buff_d) * tn

                # grad t
                grad_t[n] += d[j] * (-Ū[oj, n] * U[ej, n] + Ū[ej, n] * U[oj, n] + buff_d)

                # grad c
                if n<N
                    dt = t[n+1] - tn
                    buff_c = (P̄[oj, n] * P[oj, n] + P̄[ej, n] * P[ej, n])
                    buff = c[j] * buff_c

                    grad_c[j] += - dt * buff_c

                    # grad t
                    grad_t[n] += buff
                    grad_t[n+1] -= buff
                end

            end
        end
        for j in 1:R
            Ū[j, 1] = 0
            ā[1] -= V[j, 1] * W̄[j, 1]
        end

        grad_y[N] += Ȳ[N]

        for j in 1:J
            oj = 2j - 1
            ej = 2j
            grad_a[j] += ā[1]
            n = 1
            tn = t[n]
            co = cos(d[j] * tn)
            si = sin(d[j] * tn)

            # grad d
            buff_d = - W̄[oj, n] * si + W̄[ej, n] * co
            grad_d[j] += (Ū[oj, n] * (-a[j]*si + b[j]*co) + Ū[ej, n] * (a[j]*co + b[j]*si) + buff_d) * tn

            # grad c
            dt = t[n+1] - tn
            buff_c = (P̄[oj, n] * P[oj, n] + P̄[ej, n] * P[ej, n])
            buff = c[j] * buff_c
            grad_c[j] += - dt * buff_c

            # grad t
            grad_t[n] += buff
            grad_t[n+1] -= buff
            grad_t[n] += d[j] * (-Ū[oj, n] * U[ej, n] + Ū[ej, n] * U[oj, n] + buff_d)

        end

    end
    # Scale gradients in-place (no allocation)
    @inbounds for j in 1:J
        grad_a[j] *= -0.5
        grad_b[j] *= -0.5
        grad_c[j] *= -0.5
        grad_d[j] *= -0.5
    end
    @inbounds for n in 1:N
        grad_t[n] *= -0.5
        grad_y[n] *= -0.5
        ā[n] *= -0.5
    end
    return grad_a, grad_b, grad_c, grad_d, grad_t, grad_y, ā

end

function reverse_pass(a, b, c, d, t::AbstractVector, y::AbstractVector, σ2::AbstractVector)
    N = length(y)
    J = length(a)
    T = eltype(a)

    ws = Workspace(T, J, N)

    ℒ = forward_full!(ws.U, ws.V, ws.P, ws.D, ws.S_n, ws.S_n_ws, ws.z, ws.f, ws.g, ws.G_ws, ws.F_ws, a, b, c, d, t, y, σ2)

    # Copy y to pre-allocated buffer (avoids allocation in reverse_full!)
    ws.y_copy .= y

    grad_a, grad_b, grad_c, grad_d, grad_t, grad_y, grad_σ2 = reverse_full!(
        ws.U, ws.V, ws.P, ws.y_copy, ws.D, ws.z, ws.F_ws, ws.G_ws, ws.Ū, ws.P̄, ws.W̄, ws.S_n_ws, t, a, b, c, d,
        ws.S̄, ws.Ḡ, ws.grad_a, ws.grad_b, ws.grad_c, ws.grad_d, ws.grad_t, ws.grad_y, ws.ā
    )

    return ℒ, grad_a, grad_b, grad_c, grad_d, grad_t, grad_y, grad_σ2
end

# ============================================================
# Cached version for Mooncake/Enzyme - avoids workspace allocation
# ============================================================
function reverse_pass_cached(a, b, c, d, t::AbstractVector, y::AbstractVector, σ2::AbstractVector)
    N = length(y)
    J = length(a)
    T = eltype(a)

    ws = get_workspace(T, J, N)
    reset_workspace!(ws)

    ℒ = forward_full!(ws.U, ws.V, ws.P, ws.D, ws.S_n, ws.S_n_ws, ws.z, ws.f, ws.g, ws.G_ws, ws.F_ws, a, b, c, d, t, y, σ2)

    # Copy y to pre-allocated buffer (avoids allocation)
    ws.y_copy .= y

    grad_a, grad_b, grad_c, grad_d, grad_t, grad_y, grad_σ2 = reverse_full!(
        ws.U, ws.V, ws.P, ws.y_copy, ws.D, ws.z, ws.F_ws, ws.G_ws, ws.Ū, ws.P̄, ws.W̄, ws.S_n_ws, t, a, b, c, d,
        ws.S̄, ws.Ḡ, ws.grad_a, ws.grad_b, ws.grad_c, ws.grad_d, ws.grad_t, ws.grad_y, ws.ā
    )

    return ℒ, grad_a, grad_b, grad_c, grad_d, grad_t, grad_y, grad_σ2
end

function forward_full!(U::AbstractMatrix{T}, V::AbstractMatrix{T}, P::AbstractMatrix{T}, D::AbstractVector{T}, S_n::AbstractMatrix{T}, S_n_ws::AbstractArray{T,3}, z::AbstractVector{T}, f::AbstractVector{T}, g::AbstractVector{T}, G_ws::AbstractMatrix{T}, F_ws::AbstractMatrix{T}, a, b, c, d, t::AbstractVector{T}, y::AbstractVector{T}, σ2::AbstractVector{T}) where T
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
        buff = 1.0 / dn
        t1 = t[1]
        gp = zeros(T, R)
        z[1] = y[1]    # because P[j,1] = 0
        𝓛 = N*log(2π)+log(dn)

        # initialise first row
        for j in 1:J
            co = cos(d[j] * t1)
            si = sin(d[j] * t1)

            V[2j, 1] = si * buff
            V[2j-1, 1] = co * buff

            U[2j, 1] = a[j] * si - b[j] * co
            U[2j-1, 1] = a[j] * co + b[j] * si

            for k in 1:R
                S_n[2j, k] = 0
                S_n[2j-1, k] = 0
            end
        end

        for n in 2:N
            s = 0.0
            tn = t[n]
            dt = tn - t[n-1]

            # initialise the U,V and P matrices
            for j in 1:J
                co = cos(d[j] * tn)
                si = sin(d[j] * tn)
                ec = exp(-c[j] * dt)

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

                    S_n_ws[j, k, n-1] = S_n[j, k] + dn * V[k, n-1]
                    S_n_ws[k, j, n-1] = S_n_ws[j, k, n-1]


                    r = Pnj * P[k, n-1] * S_n_ws[j, k, n-1]
                    S_n[j, k] = r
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

            s = 0.0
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

        for j in 1:R
            gp[j] = 0.
        end

        # backward substitution
        z[N] /= D[N]
        for n in (N-1):-1:1
            s = 0.0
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
