# -----------------------------------------------------------------------------
#
# spectral_points, spectral_matrix = get_spectral_cache(n_components, f0, fM, basis_function)
# Caching for spectral points and matrices
# These depend only on (J, f0, fM, basis_function) and can be reused
# -----------------------------------------------------------------------------
const SPECTRAL_CACHE = Dict{Tuple{Int,Float64,Float64,String}, Tuple{Vector{Float64}, Matrix{Float64}}}()

# -----------------------------------------------------------------------------
# Caching for approx decomposition
# Caches the spectral matrix and its LU factorization for pullback
# -----------------------------------------------------------------------------
const APPROX_DECOMP_CACHE = Dict{Tuple{Int,Float64,Float64,String}, Tuple{Matrix{Float64}, Matrix{Float64}, Vector{Float64}}}()

"""
    get_approx_decomp(J, f0, fM, basis_function)

Get cached spectral matrix and LU factorization for approx pullback.
"""
function get_approx_decomp(J::Int, f0::T, fM::T, basis_function::String = "SHO") where T
    key = (J, Float64(f0), Float64(fM), basis_function)
    if haskey(APPROX_DECOMP_CACHE, key)
        return APPROX_DECOMP_CACHE[key]
    end

    spectral_points = Vector{T}(undef, J)
    spectral_matrix = Matrix{T}(undef, J, J)
    init_psd_decomp!(spectral_points, spectral_matrix, J, f0, fM, basis_function = basis_function)

    # Compute LU factorization for reuse in pullback
    lu_fact = lu(spectral_matrix)
    # Store L, U matrices and spectral points
    L = Matrix{Float64}(lu_fact.L)
    U = Matrix{Float64}(lu_fact.U)
    cached_points = Vector{Float64}(spectral_points)
    APPROX_DECOMP_CACHE[key] = (L, U, cached_points)

    return (L, U, cached_points)
end

"""
    clear_approx_decomp_cache()
Clear the approx decomposition cache.
"""
function clear_approx_decomp_cache()
    empty!(APPROX_DECOMP_CACHE)
end

"""
    get_spectral_cache(J, f0, fM, basis_function)

Get cached spectral points and matrix for given parameters, or compute and cache them.
"""
function get_spectral_cache(J::Int, f0::T, fM::T, basis_function::String = "SHO") where T
    key = (J, Float64(f0), Float64(fM), basis_function)
    if haskey(SPECTRAL_CACHE, key)
        return SPECTRAL_CACHE[key]
    end

    spectral_points = Vector{T}(undef, J)
    spectral_matrix = Matrix{T}(undef, J, J)
    init_psd_decomp!(spectral_points, spectral_matrix, J, f0, fM, basis_function = basis_function)

    # Store as Float64 for cache key consistency (the actual values are type T)
    cached_points = Vector{Float64}(spectral_points)
    cached_matrix = Matrix{Float64}(spectral_matrix)
    SPECTRAL_CACHE[key] = (cached_points, cached_matrix)

    return (spectral_points, spectral_matrix)
end

"""
    clear_spectral_cache()
Clear the spectral cache.
"""
function clear_spectral_cache()
    empty!(SPECTRAL_CACHE)
end

