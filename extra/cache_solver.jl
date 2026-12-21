
# -----------------------------------------------------------------------------
# Caching for logl workspace matrices and vectors
# These depend only on (J, N) - number of components and data points
# -----------------------------------------------------------------------------
const LOG_WORKSPACE_CACHE = Dict{Tuple{Int,Int,Type},NamedTuple}()

"""
    get_logl_workspace(J, N, T)

Get cached workspace matrices and vectors for logl computation.
"""
function get_logl_workspace(J::Int, N::Int, T::Type)
    key = (J, N, T)
    if haskey(LOG_WORKSPACE_CACHE, key)
        return LOG_WORKSPACE_CACHE[key]
    end

    R = 2 * J
    S_n = zeros(T, R, R)
    ϕ = Matrix{T}(undef, R, N - 1)
    U = Matrix{T}(undef, R, N)
    V = Matrix{T}(undef, R, N)
    D = Vector{T}(undef, N)
    z = Vector{T}(undef, N)

    ws = (S_n=S_n, ϕ=ϕ, U=U, V=V, D=D, z=z)
    LOG_WORKSPACE_CACHE[key] = ws
    return ws
end

"""
    reset_logl_workspace!(ws)

Reset workspace matrices and vectors to zero/undef for reuse.
"""
function reset_logl_workspace!(ws)
    fill!(ws.S_n, 0)
    # ϕ, U, V, D, z will be overwritten by init_semi_separable! and solve_prec!
    # so we don't need to reset them
    return nothing
end

"""
    clear_logl_workspace_cache()

Clear the logl workspace cache.
"""
function clear_logl_workspace_cache()
    empty!(LOG_WORKSPACE_CACHE)
end


"""
    logl_cached(a, b, c, d, τ, y, σ2)

Cached version of logl that reuses workspace matrices and vectors to avoid allocations.
Uses a global cache keyed by (J, N, element_type).
"""
function logl_cached(a, b, c, d, τ, y, σ2)
    N::Int64 = length(y)
    T = eltype(a)
    J::Int64 = length(a)

    # Get or create cached workspace
    ws = get_logl_workspace(J, N, T)
    reset_logl_workspace!(ws)

    # Use cached matrices/vectors
    S_n = ws.S_n
    ϕ = ws.ϕ
    U = ws.U
    V = ws.V
    D = ws.D
    z = ws.z

    init_semi_separable!(a, b, c, d, τ, σ2, V, D, U, ϕ, S_n)

    logdetD = solve_prec!(z, y, U, V, D, ϕ)
    return -logdetD / 2 - N * log(2π) / 2 - y'z / 2
end
