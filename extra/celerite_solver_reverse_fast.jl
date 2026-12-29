"""
This code is slower than the regular foward pass in Pioran.logl for J_complex=10, J_real=10, N=1024
"""

struct Workspace_fast{T}
    U::Matrix{T}
    V::Matrix{T}
    P::Matrix{T}
    D::Vector{T}
    f::Vector{T}
    gp::Vector{T}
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

@inline function Workspace_fast(T::Type, J_complex::Int, J_real::Int, N::Int)
    R::Int64 = 2 * J_complex + J_real
    J = J_real+J_complex
    return Workspace_fast{T}(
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
const WORKSPACE_FAST_CACHE = Dict{Tuple{Type,Int,Int,Int},Workspace_fast}()

"""
    get_workspace_fast(T::Type, J_complex::Int, J_real::Int, N::Int) -> Workspace{T}

Retrieve or create a cached workspace for the given dimensions.
This avoids allocating large arrays on every gradient call.
"""
function get_workspace_fast(T::Type, J_complex::Int, J_real::Int, N::Int)
    key = (T, J_complex, J_real, N)
    get!(WORKSPACE_FAST_CACHE, key) do
        Workspace_fast(T, J_complex, J_real, N)
    end
end
function clear_workspace_fast_cache()
    empty!(WORKSPACE_FAST_CACHE)
end

"""
    reset_workspace_fast!(ws::Workspace_fast)

Reset mutable workspace arrays to zero for reuse.
"""
function reset_workspace_fast!(ws::Workspace_fast{T}) where T
    fill!(ws.Ḡ, zero(T)) # only rest one array
end


function forward_full_fast!(U::AbstractMatrix{T}, V::AbstractMatrix{T}, P::AbstractMatrix{T}, D::AbstractVector{T}, S_n::AbstractMatrix{T}, S_n_ws::AbstractArray{T,3}, z::AbstractVector{T}, f::AbstractVector{T}, gp::AbstractVector{T}, G_ws::AbstractMatrix{T}, F_ws::AbstractMatrix{T}, a, b, c, d, t::AbstractVector{T}, y::AbstractVector{T}, σ2::AbstractVector{T}, co_::AbstractMatrix{T}, si_::AbstractMatrix{T}, J_complex::Int, J_real::Int) where T

    R = 2*J_complex+J_real

    # T = eltype(a)
    # sum of a coefficients
    suma = sum(a)
    # number of data points
    N::Int64 = length(t)

    fill!(S_n, zero(T))

    @inbounds begin
        # initialise matrices and vectors
        # it is faster to access the columns
        D[1] = suma + σ2[1]
        dn = D[1]
        buff = one(T) / dn
        t1 = t[1]
        fill!(gp, zero(T))

        z[1] = y[1]    # because P[j,1] = 0
        𝓛 = N*log(2π)+log(dn)

        # initialise first row
        for j in 1:(J_complex+J_real)
            co = cos(d[j] * t1)
            si = sin(d[j] * t1)

            if j<=J_complex
                V[2j, 1] = si * buff
                V[2j-1, 1] = co * buff

                U[2j, 1] = a[j] * si - b[j] * co
                U[2j-1, 1] = a[j] * co + b[j] * si
            else
                V[j+J_complex, 1] = buff
                U[j+J_complex, 1] = a[j]

            end
        end

        # # loop over the real terms
        # for j in (2J_complex+1):R
        #     V[j, 1] = buff
        #     U[j, 1] = a[j-J_complex]
        # end


        for n in 2:N
            s = 0.0
            tn = t[n]
            dt = tn - t[n-1]

            # initialise the U,V and P matrices
            for j in 1:(J_complex+J_real)
                co = cos(d[j] * tn)
                si = sin(d[j] * tn)
                ec = exp(-c[j] * dt)

                if j<=J_complex

                    P[2j, n-1] = ec
                    P[2j-1, n-1] = ec

                    U[2j, n] = a[j] * si - b[j] * co
                    U[2j-1, n] = a[j] * co + b[j] * si

                    V[2j, n] = si
                    V[2j-1, n] = co
                else
                    V[j+J_complex, n] = one(T)
                    P[j+J_complex, n-1] = ec
                    U[j+J_complex, n] = a[j]

                end

            end


            # # initialise the U,V and P matrices
            # for j in 1:J_complex
            #     co = cos(d[j] * tn)
            #     si = sin(d[j] * tn)
            #     ec = exp(-c[j] * dt)

            #     P[2j, n-1] = ec
            #     P[2j-1, n-1] = ec

            #     U[2j, n] = a[j] * si - b[j] * co
            #     U[2j-1, n] = a[j] * co + b[j] * si

            #     V[2j, n] = si
            #     V[2j-1, n] = co

            # end
            # # fill the real terms only
            # for j in (2J_complex+1):R
            #     ec = exp(-c[j-J_complex] * dt)
            #     V[j, n] = one(T)
            #     P[j, n-1] = ec
            #     U[j, n] = a[j-J_complex]
            # end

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
                    S_n_ws[k, j, n-1] = (S_n[k, j] + dn * V[k, n-1])
                    r = Pnj * P[k, n-1] * S_n_ws[k, j, n-1]
                    S_n[k, j] = r

                    v = uj * r
                    V[k, n] -= v
                    vnj -= uk * r
                    s += 2 * v * uk # 2 times because of symmetry
                end
                S_n[j, j] = Pnj^2 * (S_n[j, j] + dn * vn)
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

        fill!(gp, zero(T))

        # backward substitution
        z[N] /= D[N]
        for n in (N-1):-1:1
            s = zero(T)
            zn = z[n+1]
            for j in 1:R
                G_ws[j, n] = (gp[j] + U[j, n+1] * zn)
                f[j] = G_ws[j, n] * P[j, n]
                s += V[j, n] * f[j]
            end
            gp = f
            z[n] = z[n] / D[n] - s
            𝓛 += y[n]*z[n]
        end
        𝓛 += y[N]*z[N]
    end
    return -𝓛/2
end


function reverse_pass_fast_cached(a, b, c, d, t::AbstractVector, y::AbstractVector, σ2::AbstractVector, J_complex, J_real)
    N = length(y)
    T = eltype(a)

    #
    # clear_workspace_fast_cache()
    ws = Workspace_fast(Float64, J_complex, J_real, N)
    reset_workspace_fast!(ws)
    return forward_full_fast!(ws.U, ws.V, ws.P, ws.D, ws.S_n, ws.S_n_ws, ws.z, ws.f, ws.gp, ws.G_ws, ws.F_ws, a, b, c, d, t, y, yerr .^ 2, ws.co_, ws.si_, J, J)
end

struct Workspace{T}
    U::Matrix{T}
    V::Matrix{T}
    P::Matrix{T}
    D::Vector{T}
    f::Vector{T}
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

@inline function Workspace_fast(T::Type, J_complex::Int, J_real::Int, N::Int)
    R::Int64 = 2 * J_complex + J_real
    return Workspace{T}(
        Matrix{T}(undef, R, N),      # U
        Matrix{T}(undef, R, N),      # V
        Matrix{T}(undef, R, N-1),    # P
        Vector{T}(undef, N),         # D
        Vector{T}(undef, R),         # f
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
        Vector{T}(undef, J_real+J_complex),         # grad_a
        Vector{T}(undef, J_real+J_complex),         # grad_b
        Vector{T}(undef, J_real+J_complex),         # grad_c
        Vector{T}(undef, J_real+J_complex),         # grad_d
        Vector{T}(undef, N),         # grad_t
        Vector{T}(undef, N),         # grad_y
        Vector{T}(undef, N),         # ā
        Vector{T}(undef, N),         # y_copy
    )
end

const WORKSPACE_CACHE = Dict{Tuple{Int,Int,Int,Type},Workspace}()

"""
    get_workspace(T::Type, J::Int, N::Int) -> Workspace{T}

Retrieve or create a cached workspace for the given dimensions.
This avoids allocating large arrays on every gradient call.
"""
function get_workspace_fast(T::Type, J_complex::Int, J_real::Int, N::Int)
    key = (J_complex, J_real, N, T)
    get!(WORKSPACE_CACHE, key) do
        Workspace_fast(T, J_complex, J_real, N)
    end
end

"""
    reset_workspace!(ws::Workspace)

Reset mutable workspace arrays to zero for reuse.
"""
function reset_workspace_fast!(ws::Workspace{T}) where T
    #     R = size(ws.U, 1)
    #     N = size(ws.U, 2)

    #     # Reset arrays that are overwritten in forward pass
    fill!(ws.S_n, zero(T))
    # fill!(ws.S_n_ws, zero(T))
    # fill!(ws.Ū, zero(T))
    # fill!(ws.W̄, zero(T))
    # fill!(ws.P̄, zero(T))
    # fill!(ws.G_ws, zero(T))
    # fill!(ws.F_ws, zero(T))
    fill!(ws.f, zero(T))
    # fill!(ws.g, zero(T))
    #     # Note: U, V, P, D, z are fully overwritten in forward_full!

    #     # Reset reverse pass buffers
    # fill!(ws.S̄, zero(T))
    fill!(ws.Ḡ, zero(T))
    # fill!(ws.grad_a, zero(T))
    # fill!(ws.grad_b, zero(T))
    # fill!(ws.grad_c, zero(T))
    # fill!(ws.grad_d, zero(T))
    # fill!(ws.grad_t, zero(T))
    # fill!(ws.grad_y, zero(T))
    # fill!(ws.ā, zero(T))
end

# ws.U, ws.V, ws.P, ws.D, ws.S_n, ws.S_n_ws, ws.z, ws.f, ws.g, ws.G_ws, ws.F_ws  ,

@inline function forward_full_fast!(U::AbstractMatrix, V::AbstractMatrix, P::AbstractMatrix,
    D::AbstractVector, S_n::AbstractMatrix, S_n_ws::AbstractArray, z::AbstractVector, f::AbstractVector,  G_ws::AbstractMatrix, F_ws::AbstractMatrix, a::AbstractVector, b::AbstractVector, c::AbstractVector, d::AbstractVector, t::AbstractVector, y::AbstractVector, σ2::AbstractVector, J_complex::Int64, J_real::Int64
)
    R::Int64 = 2 * J_complex + J_real
    T = eltype(a)
    N::Int64 = length(t)

    @views @inbounds begin
        odd = 1:2:2J_complex
        even = 2:2:2J_complex
        indexes_real = (2J_complex+1):(2J_complex+J_real)

        dτ = diff(t)
        td = @turbo @.. t' * d[1:J_complex]
        co = @turbo @.. cos(td)
        si = @turbo @.. sin(td)
        ec = @turbo @.. exp(-dτ' * c[1:J_complex])
        U[odd, :] = @turbo @.. a[1:J_complex] * co + b[1:J_complex] * si
        U[even, :] = @turbo @.. a[1:J_complex] * si - b[1:J_complex] * co
        V[odd, :] = co
        V[even, :] = si
        P[even, :] = P[odd, :] = ec

        # fill the real part of the array
        V[(2J_complex+1):(2J_complex+J_real), :] .= 1
        U[(2J_complex+1):(2J_complex+J_real), :] = repeat(a[(J_complex+1):(J_complex+J_real)], 1, N)
        ec = @turbo @.. exp(-dτ' * c[(J_complex+1):(J_complex+J_real)])
        P[(2J_complex+1):(2J_complex+J_real), :] = ec
        V[:, 1] /= D[1]

        ## loop over the data points
        @inbounds for n in 2:N
            un = U[:, n]
            vn1 = V[:, n-1]
            pn1 = P[:, n-1]
            @turbo @. S_n_ws[:, :, n-1] = S_n + D[n-1] * vn1*ˡvn1' # with lazy multipl *ˡ from LoopVectorisation
            @turbo @. S_n = S_n_ws[:, :, n-1] * pn1 * pn1'
            buff = @turbo S_n * un
            D[n] -= @turbo un' * buff
            V[:, n] = @turbo (V[:, n] - buff)/D[n]
            @turbo @.. F_ws[:, n] = (f + (vn1) * z[n-1])
            @turbo @.. f = F_ws[:, n] * pn1

            z[n] -= @turbo un' * f
        end
        f .=zero(T)
        z[N] /= D[N]
        @inbounds for n in (N-1):-1:1
            @turbo @.. G_ws[:, n] = (f + U[:, n+1] * z[n+1])
            @turbo @.. f = G_ws[:, n] * P[:, n]
            z[n] = z[n]/D[n]-V[:, n]' * f
        end
    end
    @turbo -sum(log.(D)) / 2 - N * log(2π) / 2 - y'z / 2
end


function reverse_full!(U::AbstractMatrix{T}, V::AbstractMatrix{T}, P::AbstractMatrix{T}, Ȳ::AbstractVector{T}, D::AbstractVector{T}, z::AbstractVector{T}, F::AbstractMatrix{T}, G::AbstractMatrix{T}, Ū::AbstractMatrix{T}, P̄::AbstractMatrix{T}, W̄::AbstractMatrix{T}, S_n_ws::AbstractArray{T,3}, t::AbstractVector{T}, a, b, c, d, S̄::AbstractMatrix{T}, Ḡ::AbstractVector{T}, grad_a::AbstractVector{T}, grad_b::AbstractVector{T}, grad_c::AbstractVector{T}, grad_d::AbstractVector{T}, grad_t::AbstractVector{T}, grad_y::AbstractVector{T}, ā::AbstractVector{T}, J_complex::Int, J_real::Int) where T
    # init matrix - use pre-allocated buffers
    R, N = size(U)
    J = length(a)

    odd = 1:2:2J_complex
    even = 2:2:2J_complex
    indexes_real = (2J_complex+1):(2J_complex+J_real)
    dτ = diff(t)
    td = @turbo @.. t' * d[1:J_complex]
    co = @turbo @.. cos(td)
    si = @turbo @.. sin(td)
    ec = @turbo @.. exp(-dτ' * c[1:J_complex])

    @views begin
        @inbounds for n in 1:(N-1)
            ā[n] = 1. / D[n]
            grad_y[n] = z[n]
            pn = P[:, n]
            png = @turbo @. P[:, n] * G[:, n]

            @turbo @. W̄[:, n] .= -png * Ȳ[n]
            @turbo z[n] +=  V[:, n]' * png
            Ḡ -= @turbo V[:, n] * Ȳ[n]
            @turbo @. P̄[:, n] =  G[:, n] * Ḡ
            @turbo @.. Ḡ = pn * Ḡ
            @turbo Ū[:, n+1] = Ḡ .* z[n+1]
            @turbo Ȳ[n+1] +=  U[:, n+1]'*Ḡ

            Ȳ[n] /= D[n]
            ā[n] -= Ȳ[n] * z[n]

        end
        ā[N] = 1 ./ D[N]

        # @turbo Ū[:, 1] .= zero(T)
        @turbo W̄[:, N] .= zero(T)
        Ḡ .= zero(T)
        S̄ .= zero(T)

        Ȳ[N] /= D[N]
        ā[N] -= Ȳ[N] * z[N]
        # grad_t[N] = 0
        grad_y[N] = z[N]

        @inbounds for n in N:-1:2
            vn1 = V[:, n-1]
            pn = @turbo diagm(P[:, n-1])
            w̄n = W̄[:, n]
            un = U[:, n]
            Sn1 = S_n_ws[:, :, n-1]
            fn = F[:, n]
            w̄n1 = W̄[:, n-1]

            @turbo @. Ū[:, n] -=  P[:, n-1] * fn * Ȳ[n]
            Ḡ -= @turbo U[:, n] * Ȳ[n]
            @turbo @. P̄[:, n-1] +=  fn * Ḡ
            Ḡ = @turbo pn * Ḡ
            w̄n1 += @turbo  Ḡ * z[n-1] * D[n-1]
            @turbo Ȳ[n-1] +=  vn1' * Ḡ
            # @turbo W̄[:, N] /= D[N]

            @turbo ā[n] -=  V[:, n]' * w̄n  #1

            buff = @turbo pn * Sn1
            Ū[:, n] -= @turbo buff * pn * (w̄n + 2 * ā[n] * un)
            S̄ -= @turbo (w̄n + ā[n] * un) * un'

            P̄[:, n-1] += @turbo diag(S̄ * buff + buff' * S̄)
            S̄ =  @turbo pn * S̄ * pn
            ā[n-1] += @turbo vn1' * (S̄ * vn1)
            W̄[:, n-1] = @turbo w̄n1 / D[n-1] + (S̄ + S̄') * vn1
        end

        ā[1] -= @turbo V[:, 1]' * W̄[:, 1]
        Ū[:, 1] .= zero(T)
        grad_y += Ȳ

        # complex terms

        uodd = Ū[odd, :]
        ueven = Ū[even, :]
        grad_a[1:J_complex] = @turbo -0.5*(sum(uodd .* co + ueven .* si, dims=2) .+ sum(ā))
        grad_b[1:J_complex] = @turbo -0.5*sum(uodd .* si - ueven .* co, dims=2)

        buff_d = @turbo @. -W̄[odd, :] * si + W̄[even, :] * co
        grad_d[1:J_complex] = @turbo -0.5 * (uodd .* (-a[1:J_complex] .* si + b[1:J_complex] .* co) + ueven .* (a[1:J_complex] .* co + b[1:J_complex] .* si) + buff_d) * t

        buff_c = @turbo @. (P̄[odd, :] * P[odd, :] + P̄[even, :] * P[even, :])
        buff = @turbo @. buff_c * c[1:J_complex]
        grad_c[1:J_complex] = 0.5*buff_c*dτ # was just -1 but becomes +0.5 due to -1/2

        grad_t = @turbo -0.5*(d[1:J_complex]'*(-uodd .* U[even, :]+ueven .* U[odd, :]+buff_d))[:]

        grad_t[1:(end-1)] -= @turbo 0.5*sum(buff, dims=1)'
        grad_t[2:end] += @turbo 0.5*sum(buff, dims=1)'

        # real term
        grad_a[(1+J_complex):(J_complex+J_real)] = @turbo -0.5*(sum(Ū[indexes_real, :], dims=2)[:] .+ sum(ā))

        buff_c = @turbo @. P̄[indexes_real, :] * P[indexes_real, :]
        buff = @turbo @. buff_c * c[(1+J_complex):(J_real+J_complex)]
        @turbo grad_c[(1+J_complex):(J_complex+J_real)] = 0.5*buff_c*dτ


        @turbo grad_t[1:(end-1)] -= 0.5*sum(buff, dims=1)[:]
        @turbo grad_t[2:end] += 0.5*sum(buff, dims=1)[:]

    end

    return grad_a, grad_b, grad_c, grad_d, grad_t, grad_y, -0.5*ā
end


function reverse_pass_fast(a, b, c, d, t, y, yerr, J_complex, J_real)
    N = length(t)
    T = eltype(a)

    ws = Workspace_fast(T, J_complex, J_real, N)
    reset_workspace_fast!(ws)

    suma = sum(a)
    ws.z .= y
    @turbo @. ws.D .= yerr .^ 2 .+ suma

    ℒ = forward_full_fast!(ws.U, ws.V, ws.P, ws.D, ws.S_n, ws.S_n_ws, ws.z, ws.f,  ws.G_ws, ws.F_ws, a, b, c, d, t, y, yerr .^ 2, J_complex, J_real)
    # Copy y to pre-allocated buffer (avoids allocation in reverse_full!)
    # ws.y_copy .= y

    # grad_a, grad_b, grad_c, grad_d, grad_t, grad_y, grad_σ2 = reverse_full!(ws.U, ws.V, ws.P, ws.y_copy, ws.D, ws.z, ws.F_ws, ws.G_ws, ws.Ū, ws.P̄, ws.W̄, ws.S_n_ws, t, a, b, c, d, ws.S̄, ws.Ḡ, ws.grad_a, ws.grad_b, ws.grad_c, ws.grad_d, ws.grad_t, ws.grad_y, ws.ā, J_complex, J_real)


    return ℒ, grad_a, grad_b, grad_c, grad_d, grad_t, -0.5*grad_y, grad_σ2, ws
end
ℒ_rev, grad_a, grad_b, grad_c, grad_d, grad_t, grad_y, grad_σ2, ws = reverse_pass_fast(a, b, c, d, t[1:N], y[1:N], yerr[1:N], J, J)

# reverse_pass_fast(a, b, c, d, t[1:N], y[1:N], yerr[1:N], J, J)

#
println(extrema(𝓛-ℒ_rev))
println("coefficients of SHO")
println(extrema(grad_a[1:J]-grad_a_rev[1:J]))
println(extrema(grad_b[1:J]-grad_b_rev[1:J]))
println(extrema(grad_c[1:J]-grad_c_rev[1:J]))
println(extrema(grad_d[1:J]-grad_d_rev[1:J]))
println("coefficients of DRW")
println(extrema(grad_a[(J+1):2J]-grad_a_rev[(J+1):2J]))
println(extrema(grad_c[(J+1):2J]-grad_c_rev[(J+1):2J]))
println("Gradients of t,y,sigma")
println(extrema(grad_t-grad_t_rev))
println(extrema(grad_y-grad_y_rev))
println(extrema(grad_σ2-grad_σ2_rev))