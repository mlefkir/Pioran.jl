
struct Workspace{T}
    U::Matrix{T}
    V::Matrix{T}
    ϕ::Matrix{T}
    D::Vector{T}
    f::Matrix{T}
    g::Matrix{T}
    G_ws::Matrix{T}
    F_ws::Matrix{T}
    S_n::Matrix{T}
    S_n_ws::Array{T,3}
    z::Vector{T}
    Ȳ::Vector{T}
    # D̄::Vector{T}
    Ū::Matrix{T}
    W̄::Matrix{T}
    P̄::Matrix{T}
    Ū1::Matrix{T}
    P̄1::Matrix{T}
    V̄::Matrix{T}
    ā::Vector{T}
end

function Workspace(T::Type, J::Int, N::Int)
    R = 2J
    return Workspace{T}(
        Matrix{T}(undef, R, N),      # U
        Matrix{T}(undef, R, N),      # V
        Matrix{T}(undef, R, N-1),    # ϕ
        Vector{T}(undef, N),         # D
        Matrix{T}(undef, R, N),      # f
        Matrix{T}(undef, R, N),      # g
        Matrix{T}(undef, R, N),      # G_ws
        Matrix{T}(undef, R, N),      # F_ws
        Matrix{T}(undef, R, R),           # S_n
        Array{T}(undef, R, R, N-1),           # S_n_ws is of N-2 length because we only loop over N-1
        Vector{T}(undef, N),         # z
        Vector{T}(undef, N),         # Ȳ
        # Vector{T}(undef, N),         # D̄
        Matrix{T}(undef, R, N),      # Ū
        Matrix{T}(undef, R, N),      # W̄
        Matrix{T}(undef, R, N-1),    # P̄
        Matrix{T}(undef, R, N),      # Ū1
        Matrix{T}(undef, R, N-1),    # P̄1
        Matrix{T}(undef, R, N),      # V̄
        Vector{T}(undef, N)          # ā
    )
end

function reverse_full!(U::AbstractMatrix{T}, V::AbstractMatrix{T}, P::AbstractMatrix{T}, Ȳ::AbstractVector{T}, D::AbstractVector{T}, z::AbstractVector{T}, F::AbstractMatrix{T}, G::AbstractMatrix{T}, Ū::AbstractMatrix{T}, V̄::AbstractMatrix{T}, P̄::AbstractMatrix{T}, W̄::AbstractMatrix{T}, S_n_ws::AbstractArray{T,3}, ā::AbstractVector{T}, Ū1::AbstractMatrix{T}, P̄1::AbstractMatrix{T}, t, a, b, c, d) where T
    # init matrix
    R, N = size(U)
    J = R÷2
    S̄ = Matrix{Float64}(undef, R, R)
    Ḡ = zeros(R)

    # gradients
    grad_a = Vector{T}(undef, J)
    grad_b = Vector{T}(undef, J)
    grad_c = Vector{T}(undef, J)
    grad_d = Vector{T}(undef, J)
    grad_t = Vector{T}(undef, N)
    grad_y = Vector{T}(undef, N)

    @inbounds for n in 1:(N-1)
        grad_y[n] = z[n]
        grad_t[n] = 0. # initialise gradients
        @inbounds for j in 1:R
            V̄[j, n] = -P[j, n] * G[j, n] * Ȳ[n]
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
    @inbounds for j in 1:R
        Ū[j, 1] = V̄[j, N] = Ḡ[j] = 0
        grad_a[j]=grad_b[j]=grad_c[j]=grad_d[j] = 0
        @inbounds for k in 1:R
            S̄[j, k] = 0
        end
    end
    Ȳ[N] /= D[N]
    ā[N] -= Ȳ[N] * z[N]

    @inbounds for n in N:-1:2
        tn = t[n]
        @inbounds for j in 1:R
            Ū[j, n] += -P[j, n-1] * F[j, n] * Ȳ[n]
            Ḡ[j] -= U[j, n] * Ȳ[n]
            P̄[j, n-1] += F[j, n] * Ḡ[j]
            Ḡ[j] = P[j, n-1] * Ḡ[j]
            V̄[j, n-1] += Ḡ[j] * z[n-1] * D[n-1]
            Ȳ[n-1] += V[j, n-1] * Ḡ[j]

            W̄[j, n-1] = V̄[j, n-1]
            if n == N
                W̄[j, N] = V̄[j, N]
                W̄[j, N] /= D[N]
            end
            ā[n] -= V[j, n] * W̄[j, n]  #1
        end

        @inbounds for j in 1:R         # 2
            acc = 0.0
            val = W̄[j, n] + ā[n] * U[j, n]
            @inbounds for k in 1:R
                acc += S_n_ws[j, k, n-1] * P[k, n-1] * (W̄[k, n] + 2 * ā[n] * U[k, n])
                S̄[j, k] -= val * U[k, n]
            end
            Ū1[j, n] = -P[j, n-1] * acc
        end

        @inbounds for j in 1:R        # 3
            acc_P = 0.0
            acc_a = 0.0
            acc_V = 0.0
            Pj = P[j, n-1]
            vnj = V[j, n-1]
            @inbounds for k in 1:R
                Sjk = S̄[j, k]
                Skj = S̄[k, j]
                Pk = P[k, n-1]
                vk = V[k, n-1]
                acc_P += Sjk * Pk * S_n_ws[k, j, n-1] + S_n_ws[j, k, n-1] * Pk * Skj
                acc_a += Sjk * Pk * Pj * vk
                acc_V += (Sjk + Skj) * vk * Pk * Pj
            end
            P̄1[j, n-1] = acc_P
            ā[n-1] += vnj * acc_a
            W̄[j, n-1] = W̄[j, n-1] / D[n-1] + acc_V
        end

        @inbounds for j in 1:R
            @inbounds for k in 1:R
                S̄[j, k] *= P[j, n-1] * P[k, n-1]
            end
        end


        @inbounds for j in 1:J
            oj = 2j - 1
            ej = 2j
            co = cos(d[j] * tn)
            si = sin(d[j] * tn)

            # accum
            grad_a[j] += (Ū[oj, n]+Ū1[oj, n]) * co + (Ū[ej, n]+Ū1[ej, n]) * si + ā[n]
            grad_b[j] += (Ū[oj, n]+Ū1[oj, n]) * si - (Ū[ej, n]+Ū1[ej,n]) * co

            grad_d[j] += (Ū[oj, n]+Ū1[oj, n]) * (-a[j]*si + b[j]*co) * tn + (Ū[ej, n]+Ū1[ej, n]) * (a[j]*co + b[j]*si) * tn + W̄[oj, n] * (-si * tn) + W̄[ej, n] * (co * tn)

            if n<N
                dt = t[n+1] - t[n]
                grad_c[j] += (P̄[oj, n]+P̄1[oj, n]) * (-dt * P[oj, n]) + (P̄[ej, n] + P̄1[ej, n]) * (-dt * P[ej, n])
            end

        end
    end
    @inbounds for j in 1:R
        Ū1[j, 1] = 0
        ā[1] -= V[j, 1] * W̄[j, 1]
    end
    for j in 1:J
        grad_a[j] += ā[1]
        tn = t[1]
        n = 1
        oj = 2j - 1
        ej = 2j
        co = cos(d[j] * tn)
        si = sin(d[j] * tn)

        # accum

        grad_d[j] += (Ū[oj, n]+Ū1[oj, n]) * (-a[j]*si + b[j]*co) * tn + (Ū[ej, n]+Ū1[ej, n]) * (a[j]*co + b[j]*si) * tn + W̄[oj, n] * (-si * tn) + W̄[ej, n] * (co * tn)

        # grad c
        n = 1
        dt = t[n+1] - t[n]
        grad_c[j] += (P̄[oj, n]+P̄1[oj, n]) * (-dt * P[oj, n]) + (P̄[ej, n] + P̄1[ej, n]) * (-dt * P[ej, n])

    end

    return grad_a, grad_b, grad_c, grad_d

end

function reverse_pass(a, b, c, d, t, y, σ2)
    N = length(y)
    J = length(a)
    T = eltype(a)

    ws = Workspace(T, J, N)
    # Forward pass
    # forward_pass!(,   , a, b, c, d, t, y, σ2)

    ℒ = forward_full!(ws.U, ws.V, ws.ϕ, ws.D, ws.S_n, ws.S_n_ws, ws.z, ws.f, ws.g, ws.G_ws, ws.F_ws, a, b, c, d, t, y, σ2)

    z_saved = copy(ws.z)

    # ℒ = -0.5*(sum(log.(ws.D)) + y'ws.z + N*log(2π))
    # Adjoint initialization
    ws.Ȳ .= y
    ws.ā .= ws.D .\ one(T)  # 1./D

    grad_a1, grad_b1, grad_c1, grad_d1 = reverse_full!(ws.U, ws.V, ws.ϕ, ws.Ȳ, ws.D, ws.z, ws.F_ws, ws.G_ws, ws.Ū, ws.W̄, ws.P̄, ws.V̄, ws.S_n_ws, ws.ā, ws.Ū1, ws.P̄1, t, a, b, c, d)

    # Accumulate
    ws.Ū .+= ws.Ū1
    ws.P̄ .+= ws.P̄1

    # Convert to gradients
    grad_a = Vector{T}(undef, J)
    grad_b = zeros(T, J)
    grad_c = zeros(T, J)
    grad_d = zeros(T, J)
    grad_t = zeros(T, N)
    grad_y = zeros(T, N)

    # Gradient w.r.t y: direct term z + gradient through solve (Ȳ)
    grad_y .= ws.Ȳ .+ z_saved
    # println("diff y:", extrema(grad_y1.-grad_y))


    sumabar = sum(ws.ā)

    @inbounds for j in 1:J
        oj = 2j - 1
        ej = 2j
        grad_a[j] = sumabar
        @inbounds for n in 1:(N-1)
            tn = t[n]
            co = cos(d[j] * tn)
            si = sin(d[j] * tn)

            grad_a[j] += ws.Ū[oj, n] * co + ws.Ū[ej, n] * si
            grad_b[j] += ws.Ū[oj, n] * si - ws.Ū[ej, n] * co

            grad_d[j] += ws.Ū[oj, n] * (-a[j]*si + b[j]*co) * tn + ws.Ū[ej, n] * (a[j]*co + b[j]*si) * tn +
                ws.V̄[oj, n] * (-si * tn) + ws.V̄[ej, n] * (co * tn)

            dt = t[n+1] - t[n]
            grad_c[j] += ws.P̄[oj, n] * (-dt * ws.ϕ[oj, n]) + ws.P̄[ej, n] * (-dt * ws.ϕ[ej, n])

            # grad_t from U and V (which depend on t directly)
            # U[oj, n] = a*co + b*si, U[ej, n] = a*si - b*co
            # V[oj, n] = co, V[ej, n] = si
            # ∂U[oj]/∂t = -a*d*si + b*d*co = -d*U[ej]
            # ∂U[ej]/∂t = a*d*co + b*d*si = d*U[oj]
            # ∂V[oj]/∂t = -d*si = -d*V[ej]
            # ∂V[ej]/∂t = d*co = d*V[oj]
            djn = d[j]
            U_oj = a[j]*co + b[j]*si
            U_ej = a[j]*si - b[j]*co
            V_oj = co
            V_ej = si
            grad_t[n] += djn * (-ws.Ū[oj, n] * U_ej + ws.Ū[ej, n] * U_oj -
                ws.V̄[oj, n] * V_ej + ws.V̄[ej, n] * V_oj)

            # grad_t from ϕ[n] = exp(-c*(t[n+1]-t[n]))
            # ∂ϕ[n]/∂t[n] = +c*ϕ[n], ∂ϕ[n]/∂t[n+1] = -c*ϕ[n]
            # P̄[n] = ∂ℒ/∂ϕ[n]
            grad_t[n] += c[j] * ws.P̄[oj, n] * ws.ϕ[oj, n] + c[j] * ws.P̄[ej, n] * ws.ϕ[ej, n]
            grad_t[n+1] -= c[j] * ws.P̄[oj, n] * ws.ϕ[oj, n] + c[j] * ws.P̄[ej, n] * ws.ϕ[ej, n]
        end

        n = N
        tn = t[n]
        co = cos(d[j] * tn)
        si = sin(d[j] * tn)
        grad_a[j] += ws.Ū[oj, n] * co + ws.Ū[ej, n] * si
        grad_b[j] += ws.Ū[oj, n] * si - ws.Ū[ej, n] * co
        grad_d[j] += ws.Ū[oj, n] * (-a[j]*si + b[j]*co) * tn + ws.Ū[ej, n] * (a[j]*co + b[j]*si) * tn +
            ws.V̄[oj, n] * (-si * tn) + ws.V̄[ej, n] * (co * tn)

        # grad_t from U and V at n=N
        djn = d[j]
        U_oj = a[j]*co + b[j]*si
        U_ej = a[j]*si - b[j]*co
        V_oj = co
        V_ej = si
        grad_t[n] += djn * (-ws.Ū[oj, n] * U_ej + ws.Ū[ej, n] * U_oj -
            ws.V̄[oj, n] * V_ej + ws.V̄[ej, n] * V_oj)

        # Note: grad_t[N] already gets contribution from ϕ[N-1] in the loop above (when n=N-1)
    end

    println("diff a:", extrema(grad_a1 .- grad_a))
    println("diff b:", extrema(grad_b1 .- grad_b))
    println("diff c:", extrema(grad_c1 .- grad_c))
    println("diff d:", extrema(grad_d1 .- grad_d))

    return ℒ, -0.5*grad_a, -0.5*grad_b, -0.5*grad_c, -0.5*grad_d, -0.5*grad_t, -0.5*grad_y
end

function forward_full!(U, V, ϕ, D, S_n, S_n_ws, z, f, g, G_ws, F_ws, a, b, c, d, τ, y, σ2)
    suma = sum(a)

    J::Int64 = length(a)
    R::Int64 = 2 * J
    T = eltype(a)
    # sum of a coefficients
    suma = sum(a)
    # number of data points
    N::Int64 = length(τ)

    # initialise matrices and vectors
    # it is faster to access the columns
    D[1] = suma + σ2[1]
    dn = D[1]
    buff = 1.0 / dn
    τ1 = τ[1]
    gp = zeros(T, R)
    z[1] = y[1]    # because ϕ[j,1] = 0
    𝓛 = N*log(2π)

    # initialise first row
    @inbounds for j in 1:J
        co = cos(d[j] * τ1)
        si = sin(d[j] * τ1)

        V[2j, 1] = si * buff
        V[2j-1, 1] = co * buff

        U[2j, 1] = a[j] * si - b[j] * co
        U[2j-1, 1] = a[j] * co + b[j] * si

        for k in 1:R
            S_n[2j, k] = 0
            S_n[2j-1, k] = 0
        end
    end

    @inbounds for n in 2:N
        s = 0.0
        τn = τ[n]
        dτ = τn - τ[n-1]

        # initialise the U,V and ϕ matrices
        @inbounds for j in 1:J
            co = cos(d[j] * τn)
            si = sin(d[j] * τn)
            ec = exp(-c[j] * dτ)

            ϕ[2j, n-1] = ec
            ϕ[2j-1, n-1] = ec

            U[2j, n] = a[j] * si - b[j] * co
            U[2j-1, n] = a[j] * co + b[j] * si

            V[2j, n] = si
            V[2j-1, n] = co
        end

        # use the property that S_n is symmetric to fill only the lower triangle
        # compute the triple product U*S*U and the sum for D at the same time
        # no Float64 order is needed for the computation
        @inbounds for j in 1:R
            uj = U[j, n]
            ϕnj = ϕ[j, n-1]
            vn = V[j, n-1]
            dn = D[n-1] * vn
            vnj = V[j, n]

            @inbounds for k in 1:(j-1)
                uk = U[k, n]

                S_n_ws[j, k, n-1] = S_n[j, k] + dn * V[k, n-1]
                S_n_ws[k, j, n-1] = S_n_ws[j, k, n-1]


                r = ϕnj * ϕ[k, n-1] * S_n_ws[j, k, n-1]
                S_n[j, k] = r
                S_n[k, j] = r

                v = uj * r
                V[k, n] -= v
                vnj -= uk * r
                s += 2 * v * uk # 2 times because of symmetry
            end
            S_n_ws[j, j, n-1] = S_n[j, j] + dn * vn
            S_n[j, j] = ϕnj * ϕnj * S_n_ws[j, j, n-1]

            # S_n[j, j] = ϕnj^2 * (S_n[j, j] + dn * vn)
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
        @inbounds for j in 1:R
            V[j, n] /= dn
            F_ws[j, n] = (gp[j] + V[j, n-1] * z_p)
            f[j] = F_ws[j, n] * ϕ[j, n-1]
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
    @inbounds for n in (N-1):-1:1
        s = 0.0
        zn = z[n+1]
        @inbounds for j in 1:R
            G_ws[j, n] = (gp[j] + U[j, n+1] * zn)
            g[j] = G_ws[j, n] * ϕ[j, n]
            s += V[j, n] * g[j]
        end
        gp = g
        z[n] = z[n] / D[n] - s
        𝓛 += y[n]*z[n]
    end
    𝓛 += y[N]*z[N]

    return -𝓛/2

end

@inline function celerite_log_likelihood(a, b, c, d, t, y, σ2)
    N = length(y)
    J = length(a)

    ws = Workspace(eltype(a), J, N)
    return forward_full!(ws.U, ws.V, ws.ϕ, ws.D, ws.f, ws.g, ws.G_ws, ws.F_ws, ws.S_n, ws.S_n_ws, ws.z, a, b, c, d, t, y, σ2)
end

@inline function wrapper(x, t, y, σ2, J)
    return celerite_log_likelihood(x[1:J], x[(J+1):2J], x[(2J+1):3J], x[(3J+1):4J], t, y, σ2)
end