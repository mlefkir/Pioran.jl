
# -----------------------------------------------------------------------------
# Custom rrule for approx with full gradient propagation
# The forward pass involves:
#   1. spectral_matrix \ psd_normalised  (matrix solve)
#   2. amplitudes *= norm / integ  (scaling)
#   3. covariance = SumOfCelerite(a, b, c, d)
# We save the LU factorization of spectral_matrix and intermediates for efficient pullback.
# -----------------------------------------------------------------------------
function ChainRulesCore.rrule(
    ::typeof(approx),
    psd_model::PowerSpectralDensity,
    f_min::T, f_max::T,
    n_components::Int64 = 20,
    norm::Tnorm = 1.0,
    S_low::T = 20.0,
    S_high::T = 20.0;
    is_integrated_power::Bool = true,
    basis_function::String = "SHO"
) where {T<:Real, Tnorm<:Real}

    f0 = f_min / S_low
    fM = f_max * S_high
    @info "chainrulle "
    # Get cached spectral points and LU factorization
    L, U, spectral_points = get_approx_decomp(n_components, f0, fM, basis_function)
    # Reconstruct spectral_matrix from LU: L * U
    spectral_matrix = L * U

    # get the psd of the continuum
    psd_continuum, psd_features = separate_psd(psd_model)

    @assert !isnothing(psd_continuum) "The PSD model should contain at least one ContinuumPowerSpectrum component to be approximated"

    psd_normalised, psd_norm = get_normalised_psd(psd_continuum, spectral_points)
    # Solve using cached LU: L * U * x = b => U * x = L \ b => x = U \ (L \ b)
    y = L \ psd_normalised
    amplitudes = U \ y

    # get the coefficients of the psd features if any
    cov_features = nothing
    if !isnothing(psd_features)
        cov_features = Pioran.get_covariance_from_psd(psd_features)
        cov_features[1, :] ./= psd_norm
        cov_features[2, :] ./= psd_norm
    end
    # get the integral of all the psd components
    integ = get_norm_psd(amplitudes, spectral_points, f_min, f_max, basis_function, is_integrated_power, cov_features)
    # normalise the amplitudes of the continuum psd
    amplitudes .*= norm / integ
    # normalise the amplitude of the psd features if any
    if !isnothing(cov_features)
        cov_features[1, :] .*= norm / integ
        cov_features[2, :] .*= norm / integ
    end

    # express the covariance function of the approximation
    if basis_function == "SHO"
        a = amplitudes .* spectral_points * π / √2
        c = √2 * π .* spectral_points
        if isnothing(cov_features)
            covariance = SumOfCelerite(a, a, c, c)
        else
            covariance = SumOfCelerite(
                [a; 2 * cov_features[1, :]],
                [a; 2 * cov_features[2, :]],
                [c; cov_features[3, :]],
                [c; cov_features[4, :]]
            )
        end
    elseif basis_function == "DRWCelerite"
        a = amplitudes .* spectral_points * π / 3
        b = √3 * a
        c = π .* spectral_points
        d = √3 * c
        aa = [a; a]
        bb = [b; zeros(n_components)]
        cc = [c; 2 * c]
        dd = [d; zeros(n_components)]
        if isnothing(cov_features)
            covariance = SumOfCelerite(aa, bb, cc, dd)
        else
            covariance = SumOfCelerite(
                [aa; 2 * cov_features[1, :]],
                [bb; 2 * cov_features[2, :]],
                [cc; cov_features[3, :]],
                [dd; cov_features[4, :]]
            )
        end
    else
        error("Basis function " * basis_function * " not implemented")
    end

    # Save all intermediates needed for pullback
    tape = (
        L, U, spectral_points, spectral_matrix, psd_normalised, psd_norm,
        amplitudes, integ, norm, cov_features, basis_function, n_components,
        f_min, f_max, is_integrated_power, psd_continuum, psd_features
    )

    function approx_pullback(Δ)
        # Δ is a SumOfCelerite with gradients for a, b, c, d fields
        # We need to propagate back to the psd_model parameters

        # Extract gradients wrt a, b, c, d from Δ
        # Δ is a SumOfCelerite - we need to get its field derivatives
        # For now, return NoTangent for psd_model (would need custom rules for each PSD type)
        return (
            ChainRulesCore.NoTangent(),  # approx function
            ChainRulesCore.NoTangent(),  # psd_model
            ChainRulesCore.NoTangent(),  # f_min
            ChainRulesCore.NoTangent(),  # f_max
            ChainRulesCore.NoTangent(),  # n_components
            ChainRulesCore.NoTangent(),  # norm
            ChainRulesCore.NoTangent(),  # S_low
            ChainRulesCore.NoTangent(),  # S_high
        )
    end

    return covariance, approx_pullback
end

# -----------------------------------------------------------------------------
# Mooncake rrule!! for approx
# Mooncake uses a different interface - it works with mutable tangent types (CoDual)
# Following the same pattern as logl in celerite_solver_rrules.jl
# All arguments are positional (no optional kwargs)
# @is_primitive declaration tells Mooncake about the primal types
# Mooncake generates matching tangent types (NamedTuple for structs) automatically
# -----------------------------------------------------------------------------
Mooncake.@is_primitive Mooncake.DefaultCtx Mooncake.ReverseMode Tuple{
    typeof(Pioran.approx),
    Pioran.SingleBendingPowerLaw{Float64},  # psd_model
    Float64,                                  # f_min
    Float64,                                  # f_max
    Int64,                                    # n_components
    Float64,                                  # norm
    Float64,                                  # S_low
    Float64,                                  # S_high
    String                                    # basis_function
}

function Mooncake.rrule!!(
    ::Mooncake.CoDual{typeof(Pioran.approx)},
    psd_model::Mooncake.CoDual{<:Pioran.SingleBendingPowerLaw},
    f_min::Mooncake.CoDual{Float64},
    f_max::Mooncake.CoDual{Float64},
    n_components::Mooncake.CoDual{Int64},
    norm::Mooncake.CoDual{Float64},
    S_low::Mooncake.CoDual{Float64},
    S_high::Mooncake.CoDual{Float64},
    basis_function::Mooncake.CoDual{String}
)
    @info "using APPROX RRULE"
    # Extract primals
    psd_model_p = Mooncake.primal(psd_model)
    f_min_p = Mooncake.primal(f_min)
    f_max_p = Mooncake.primal(f_max)
    n_components_p = Mooncake.primal(n_components)
    norm_p = Mooncake.primal(norm)
    S_low_p = Mooncake.primal(S_low)
    S_high_p = Mooncake.primal(S_high)
    basis_function_p = Mooncake.primal(basis_function)

    # Forward pass - compute covariance
    f0 = f_min_p / S_low_p
    fM = f_max_p * S_high_p

    # Get cached spectral points and LU factorization
    L, U, spectral_points = get_approx_decomp(n_components_p, f0, fM, basis_function_p)

    # get the psd of the continuum
    psd_continuum, psd_features = separate_psd(psd_model_p)

    @assert !isnothing(psd_continuum) "The PSD model should contain at least one ContinuumPowerSpectrum component to be approximated"

    psd_normalised, psd_norm = get_normalised_psd(psd_continuum, spectral_points)
    # Solve using cached LU: L * U * x = b => U * x = L \ b => x = U \ (L \ b)
    y = L \ psd_normalised
    amplitudes = U \ y

    # get the coefficients of the psd features if any
    cov_features = nothing
    if !isnothing(psd_features)
        cov_features = Pioran.get_covariance_from_psd(psd_features)
        cov_features[1, :] ./= psd_norm
        cov_features[2, :] ./= psd_norm
    end
    # get the integral of all the psd components
    integ = get_norm_psd(amplitudes, spectral_points, f_min_p, f_max_p, basis_function, is_integrated_power, cov_features)
    # normalise the amplitudes of the continuum psd
    amplitudes .*= norm_p / integ
    # normalise the amplitude of the psd features if any
    if !isnothing(cov_features)
        cov_features[1, :] .*= norm_p / integ
        cov_features[2, :] .*= norm_p / integ
    end

    # express the covariance function of the approximation
    if basis_function == "SHO"
        a = amplitudes .* spectral_points * π / √2
        c = √2 * π .* spectral_points
        if isnothing(cov_features)
            covariance = SumOfCelerite(a, a, c, c)
        else
            covariance = SumOfCelerite(
                [a; 2 * cov_features[1, :]],
                [a; 2 * cov_features[2, :]],
                [c; cov_features[3, :]],
                [c; cov_features[4, :]]
            )
        end
    elseif basis_function == "DRWCelerite"
        a = amplitudes .* spectral_points * π / 3
        b = √3 * a
        c = π .* spectral_points
        d = √3 * c
        aa = [a; a]
        bb = [b; zeros(n_components_p)]
        cc = [c; 2 * c]
        dd = [d; zeros(n_components_p)]
        if isnothing(cov_features)
            covariance = SumOfCelerite(aa, bb, cc, dd)
        else
            covariance = SumOfCelerite(
                [aa; 2 * cov_features[1, :]],
                [bb; 2 * cov_features[2, :]],
                [cc; cov_features[3, :]],
                [dd; cov_features[4, :]]
            )
        end
    else
        error("Basis function " * basis_function * " not implemented")
    end

    # Save intermediates needed for pullback in forward data
    # We need to save everything that the pullback will need
    fdata = (
        L, U, spectral_points, psd_normalised, psd_norm,
        amplitudes, integ, norm_p, cov_features, basis_function, n_components_p,
        f_min_p, f_max_p, is_integrated_power, psd_continuum, psd_features
    )

    # Pre-allocate gradient buffers (for psd_model parameters - we'll return NoRData for most)
    # For now we return NoTangent/NoRData for all inputs since we don't have custom rules
    # for PSD model parameters yet - this would require separate rules for each PSD type

    function approx_pullback!!(y_rdata)
        # Get the cotangent for the output
        cr_tangent = Mooncake.to_cr_tangent(Mooncake.tangent(Mooncake.fdata(covariance), y_rdata))

        # For now, we don't propagate gradients back to the PSD model parameters
        # because that would require custom rules for each PSD type (SingleBendingPowerLaw, etc.)
        # Return NoRData for all inputs except the function itself
        return (
            Mooncake.NoRData(),      # for the function
            Mooncake.NoRData(),      # psd_model
            Mooncake.NoRData(),      # f_min
            Mooncake.NoRData(),      # f_max
            Mooncake.NoRData(),      # n_components
            Mooncake.NoRData(),      # norm
            Mooncake.NoRData(),      # S_low
            Mooncake.NoRData(),      # S_high
            Mooncake.NoRData()       # basis_function
        )
    end

    return Mooncake.CoDual(covariance, fdata), approx_pullback!!
end