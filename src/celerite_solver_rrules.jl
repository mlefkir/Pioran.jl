Mooncake.@is_primitive Mooncake.DefaultCtx Tuple{
    typeof(Pioran.logl),
    AbstractVector{Float64},  # a
    AbstractVector{Float64},  # b
    AbstractVector{Float64},  # c
    AbstractVector{Float64},  # d
    AbstractVector{Float64},  # τ
    AbstractVector{Float64},  # y
    AbstractVector{Float64}   # σ2
}
# -----------------------------------------------------------------------------
# Direct Mooncake rrule!! for Pioran.logl
# Optimized: uses reverse_pass for both forward value and gradients
# (avoids duplicate forward pass)
# Accept any tangent type (including Mooncake.FData for SubArray)
# -----------------------------------------------------------------------------
function Mooncake.rrule!!(
    ::Mooncake.CoDual{typeof(Pioran.logl)},
    a::Mooncake.CoDual{<:AbstractVector{Float64}},
    b::Mooncake.CoDual{<:AbstractVector{Float64}},
    c::Mooncake.CoDual{<:AbstractVector{Float64}},
    d::Mooncake.CoDual{<:AbstractVector{Float64}},
    τ::Mooncake.CoDual{<:AbstractVector{Float64}},
    y::Mooncake.CoDual{<:AbstractVector{Float64}},
    σ2::Mooncake.CoDual{<:AbstractVector{Float64}},
)

    # println(">>> MOONCAKE_RRULE_FORWARD_CALLED <<<")  # Unique marker
    # @info "logl is used"

    # Extract primals
    a_p = Mooncake.primal(a)
    b_p = Mooncake.primal(b)
    c_p = Mooncake.primal(c)
    d_p = Mooncake.primal(d)
    τ_p = Mooncake.primal(τ)
    y_p = Mooncake.primal(y)
    σ2_p = Mooncake.primal(σ2)

    # Single call to reverse_pass computes BOTH the log-likelihood AND gradients
    # Pioran.logl = -ℒ/2 - N*log(2π)/2 where ℒ = sum(log(D)) + y'z
    ℒ_raw, grad_a, grad_b, grad_c, grad_d, grad_τ, grad_y = reverse_pass(a_p, b_p, c_p, d_p, τ_p, y_p, σ2_p)

    N = length(y_p)
    ℒ = -ℒ_raw / 2 - N * log(2π) / 2
    y_fdata = Mooncake.fdata(Mooncake.zero_tangent(ℒ))

    # Pullback
    function pb!!(y_rdata)
        # Get the cotangent for the output
        cr_tangent = Mooncake.to_cr_tangent(Mooncake.tangent(y_fdata, y_rdata))
        scale = -cr_tangent / 2

        # Convert gradients to Mooncake tangents
        da = Mooncake.increment_and_get_rdata!(
            Mooncake.tangent(a), Mooncake.instantiate(Mooncake.lazy_zero_rdata(a_p)), scale .* grad_a
        )
        db = Mooncake.increment_and_get_rdata!(
            Mooncake.tangent(b), Mooncake.instantiate(Mooncake.lazy_zero_rdata(b_p)), scale .* grad_b
        )
        dc = Mooncake.increment_and_get_rdata!(
            Mooncake.tangent(c), Mooncake.instantiate(Mooncake.lazy_zero_rdata(c_p)), scale .* grad_c
        )
        dd = Mooncake.increment_and_get_rdata!(
            Mooncake.tangent(d), Mooncake.instantiate(Mooncake.lazy_zero_rdata(d_p)), scale .* grad_d
        )
        dτ = Mooncake.increment_and_get_rdata!(
            Mooncake.tangent(τ), Mooncake.instantiate(Mooncake.lazy_zero_rdata(τ_p)), scale .* grad_τ
        )
        dy = Mooncake.increment_and_get_rdata!(
            Mooncake.tangent(y), Mooncake.instantiate(Mooncake.lazy_zero_rdata(y_p)), scale .* grad_y
        )
        # σ2 gradient not implemented - return zero
        dσ2 = Mooncake.increment_and_get_rdata!(
            Mooncake.tangent(σ2), Mooncake.instantiate(Mooncake.lazy_zero_rdata(σ2_p)), zeros(Float64, length(σ2_p))
        )

        return (
            Mooncake.NoRData(),  # for the function
            da, db, dc, dd, dτ, dy, dσ2
        )
    end

    return Mooncake.CoDual(ℒ, y_fdata), pb!!
end

"""
 Rrule
"""
function ChainRulesCore.rrule(::typeof(logl), a::AbstractVector, b::AbstractVector, c::AbstractVector, d::AbstractVector, τ::AbstractVector, y::AbstractVector, σ2::AbstractVector)
    # Use reverse_pass which computes both the value and gradients in one pass
    ℒ_raw, grad_a, grad_b, grad_c, grad_d, grad_τ, grad_y = reverse_pass(a, b, c, d, τ, y, σ2)

    N = length(y)
    ℒ = -ℒ_raw / 2 - N * log(2π) / 2

    function logl_pullback(Δ)
        println("test chainrules_rrule")
        scale = -Δ / 2
        return (
            ChainRulesCore.NoTangent(),          # for logl function itself
            scale .* grad_a,                     # ∂ℒ/∂a
            scale .* grad_b,                     # ∂ℒ/∂b
            scale .* grad_c,                     # ∂ℒ/∂c
            scale .* grad_d,                     # ∂ℒ/∂d
            scale .* grad_τ,                     # ∂ℒ/∂τ
            scale .* grad_y,                     # ∂ℒ/∂y
            ChainRulesCore.NoTangent()           # ∂ℒ/∂σ2 (not implemented)
        )
    end

    return ℒ, logl_pullback
end
