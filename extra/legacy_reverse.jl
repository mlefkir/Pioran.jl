function solve_celerite_rev!(U, V, P, Ȳ, D̄, D, z, F, G, Ū, W̄, P̄)
    R, N = size(U)
    Ḡ = zeros(R)

    @inbounds for n in 1:(N-1)
        @inbounds for j in 1:R
            W̄[j, n] = -P[j, n] * G[j, n] * Ȳ[n]
            z[n] += V[j, n] * P[j, n] * G[j, n]
            Ḡ[j] -= V[j, n] * Ȳ[n]
            P̄[j, n] = G[j, n] * Ḡ[j]
            Ḡ[j] = P[j, n] * Ḡ[j]
            Ū[j, n+1] = Ḡ[j] * z[n+1]
            Ȳ[n+1] += U[j, n+1]*Ḡ[j]
        end

        Ȳ[n] /= D[n]
        D̄[n] -= Ȳ[n] * z[n]
    end

    @inbounds for j in 1:R
        Ū[j, 1] = W̄[j, N] = Ḡ[j] = 0
    end
    Ȳ[N] /= D[N]
    D̄[N] -= Ȳ[N] * z[N]

    @inbounds for n in N:-1:2
        @inbounds for j in 1:R
            Ū[j, n] += -P[j, n-1] * F[j, n] * Ȳ[n]
            Ḡ[j] -= U[j, n] * Ȳ[n]
            P̄[j, n-1] += F[j, n] * Ḡ[j]
            Ḡ[j] = P[j, n-1] * Ḡ[j]
            W̄[j, n-1] += Ḡ[j] * z[n-1] * D[n-1]
            Ȳ[n-1] += V[j, n-1] * Ḡ[j]
        end
    end
end

function factor_celerite_rev!(U, P, V, V̄, S_n_ws, ā, D, Ū1, P̄1)
    R, N = size(U)
    S̄ = zeros(R, R)

    # V̄ ./= D' (broadcast across columns)
    # Ū1[:, n] = - diagm(p) * S_n_ws[:, :, n] * diagm(p) * (V̄[:, n] + 2 * ā[n] * U[:, n])
    # = -p[j] * sum_k S_n_ws[j,k] * p[k] * (V̄[k] + 2*ā*U[k])
    # S̄ -= (V̄[:, n] + ā[n] * U[:, n]) * U[:, n]'
    # P̄1[:, n-1] = diag(S̄ * diagm(p) * S_n_ws[:, :, n] + S_n_ws[:, :, n]' * diagm(p) * S̄)
    # S̄ = diagm(p) * S̄ * diagm(p)
    # ā[n-1] += dot(V[:, n-1], S̄ * V[:, n-1])
    # V̄[:, n-1] += (S̄ + S̄') * V[:, n-1]
    # @inbounds for n in 1:N,

    for j in 1:R
        V̄[j, N] /= D[N]
    end
    # V̄[:, N] /= D[N]
    @inbounds for n in N:-1:2

        # 1
        @inbounds for j in 1:R
            ā[n] -= V[j, n] * V̄[j, n] #=  =#
        end

        # 2
        @inbounds for j in 1:R
            acc = 0.0
            val = V̄[j, n] + ā[n] * U[j, n]
            @inbounds for k in 1:R
                acc += S_n_ws[j, k, n] * P[k, n-1] * (V̄[k, n] + 2 * ā[n] * U[k, n])
                S̄[j, k] -= val * U[k, n]
            end
            Ū1[j, n] = -P[j, n-1] * acc
        end

        # 3
        @inbounds for j in 1:R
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
                acc_P += Sjk * Pk * S_n_ws[k, j, n] + S_n_ws[j, k, n] * Pk * Skj
                acc_a += Sjk * Pk * Pj * vk
                acc_V += (Sjk + Skj) * vk * Pk * Pj
            end
            P̄1[j, n-1] = acc_P
            ā[n-1] += vnj * acc_a
            V̄[j, n-1] = V̄[j, n-1] / D[n-1] + acc_V
        end

        @inbounds for j in 1:R
            @inbounds for k in 1:R
                S̄[j, k] *= P[j, n-1] * P[k, n-1]
            end
        end
    end

    @inbounds for j in 1:R
        Ū1[j, 1] = 0
        ā[1] -= V[j, 1] * V̄[j, 1]
    end
end
@inline function fill_matrices!(U, V, ϕ, a, b, c, d, t)
    J = length(a)
    N = length(t)
    @inbounds for n in 1:N
        τn = t[n]
        for j in 1:J
            co = cos(d[j] * τn)
            si = sin(d[j] * τn)
            U[2j, n] = a[j] * si - b[j] * co
            U[2j-1, n] = a[j] * co + b[j] * si
            V[2j, n] = si
            V[2j-1, n] = co
            if n > 1
                dτ = τn - t[n-1]
                ec = exp(-c[j] * dτ)
                ϕ[2j, n-1] = ec
                ϕ[2j-1, n-1] = ec
            end
        end
    end
    return nothing
end

@inline function factor_celerite!(U, V, ϕ, D, S_n, S_n_ws, suma, σ2)
    R, N = size(U)
    @inbounds for n in 1:N
        D[n] = suma + σ2[n]
    end
    @. V[:, 1] = V[:, 1] / D[1]
    # S_n .= 0
    S_n .= 0
    # S_n_ws[:, :, 1] .= 0

    @inbounds for n in 2:N
        s = 0.0
        ϕ_col_n1 = @view ϕ[:, n-1]
        V_col_n1 = @view V[:, n-1]
        D_n1 = D[n-1]
        U_col_n = @view U[:, n]
        V_col_n = @view V[:, n]
        # S_n_n = @view S_n[:, :, n]
        # S_n_n1 = @view S_n[:, :, n-1]
        S_n_ws_n = @view S_n_ws[:, :, n]

        for j in 1:R
            uj = U_col_n[j]
            ϕnj = ϕ_col_n1[j]
            vn = V_col_n1[j]
            dn = D_n1 * vn
            vnj = V_col_n[j]

            for k in 1:(j-1)
                uk = U_col_n[k]
                S_n_ws_n[j, k] = S_n[j, k] + dn * V_col_n1[k]
                S_n_ws_n[k, j] = S_n_ws_n[j, k]

                r = ϕnj * ϕ_col_n1[k] * S_n_ws_n[j, k]
                S_n[j, k] = r
                S_n[k, j] = r
                v = uj * r
                V_col_n[k] -= v
                vnj -= uk * r
                s += 2 * v * uk
            end
            S_n_ws_n[j, j] = S_n[j, j] + dn * vn
            S_n[j, j] = ϕnj * ϕnj * S_n_ws_n[j, j]
            r = S_n[j, j] * uj
            s += r * uj
            V_col_n[j] = vnj - r
        end

        D[n] -= s
        @. V_col_n = V_col_n / D[n]
    end
    return nothing
end

@inline function solve_celerite!(U, V, ϕ, y, D, z, f, g, G_ws, F_ws)
    R, N = size(U)
    z[1] = y[1]

    @inbounds for j in 1:R
        G_ws[j, N] = 0
        F_ws[j, 1] = 0
        f[j, 1] = 0
        g[j, N] = 0
    end

    @inbounds for n in 2:N
        s = 0.0
        z_p = z[n-1]
        ϕ_col_n1 = @view ϕ[:, n-1]
        V_col_n1 = @view V[:, n-1]
        U_col_n = @view U[:, n]
        f_col_n = @view f[:, n]
        F_ws_col_n = @view F_ws[:, n]
        f_col_n1 = @view f[:, n-1]
        for j in 1:R
            F_ws_col_n[j] = f_col_n1[j] + V_col_n1[j] * z_p
            f_col_n[j] = F_ws_col_n[j] * ϕ_col_n1[j]
            s += U_col_n[j] * f_col_n[j]
        end
        z[n] = y[n] - s
    end

    z[N] /= D[N]
    @inbounds for n in (N-1):-1:1
        s = 0.0
        zn = z[n+1]
        ϕ_col_n = @view ϕ[:, n]
        U_col_n1 = @view U[:, n+1]
        V_col_n = @view V[:, n]
        g_col_n = @view g[:, n]
        G_ws_col_n = @view G_ws[:, n]
        g_col_n1 = @view g[:, n+1]
        for j in 1:R
            G_ws_col_n[j] = g_col_n1[j] + U_col_n1[j] * zn
            g_col_n[j] = G_ws_col_n[j] * ϕ_col_n[j]
            s += V_col_n[j] * g_col_n[j]
        end
        z[n] = z[n] / D[n] - s
    end
    return nothing
end

@inline function forward_pass!(U, V, ϕ, D, f, g, G_ws, F_ws, S_n, S_n_ws, z, a, b, c, d, t, y, σ2)
    suma = sum(a)
    # fill_matrices!(U, V, ϕ, a, b, c, d, t)
    # factor_celerite!(U, V, ϕ, D, S_n, S_n_ws, suma, σ2)
    # solve_celerite!(U, V, ϕ, y, D, z, f, g, G_ws, F_ws)
    return nothing
end