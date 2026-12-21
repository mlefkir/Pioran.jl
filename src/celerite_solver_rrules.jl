Mooncake.@is_primitive Mooncake.DefaultCtx Mooncake.ReverseMode Tuple{
    typeof(Pioran.logl),
    Vector{Float64},  # a
    Vector{Float64},  # b
    Vector{Float64},  # c
    Vector{Float64},  # d
    Vector{Float64},  # t
    Vector{Float64},  # y
    Vector{Float64}   # σ2
}
# -----------------------------------------------------------------------------
# Direct Mooncake rrule!! for Pioran.logl
# Optimized: uses cached reverse_pass for both forward value and gradients
# (avoids duplicate forward pass AND workspace allocation)
# Accept Vector{Float64} primal type (matches @is_primitive declaration)
# -----------------------------------------------------------------------------
function Mooncake.rrule!!(
    ::Mooncake.CoDual{typeof(Pioran.logl)},
    a::Mooncake.CoDual{Vector{Float64}},
    b::Mooncake.CoDual{Vector{Float64}},
    c::Mooncake.CoDual{Vector{Float64}},
    d::Mooncake.CoDual{Vector{Float64}},
    t::Mooncake.CoDual{Vector{Float64}},
    y::Mooncake.CoDual{Vector{Float64}},
    σ2::Mooncake.CoDual{Vector{Float64}},
)
    ℒ, grad_a, grad_b, grad_c, grad_d, grad_t, grad_y, grad_σ2 = reverse_pass_cached(
        Mooncake.primal(a), Mooncake.primal(b), Mooncake.primal(c),
        Mooncake.primal(d), Mooncake.primal(t), Mooncake.primal(y), Mooncake.primal(σ2)
    )

    da, db, dc, dd, dt, dy, dσ2 = (
        Mooncake.tangent(a), Mooncake.tangent(b), Mooncake.tangent(c),
        Mooncake.tangent(d), Mooncake.tangent(t), Mooncake.tangent(y), Mooncake.tangent(σ2)
    )

    function pb!!(y_rdata::Float64)
        da .+= y_rdata .* grad_a
        db .+= y_rdata .* grad_b
        dc .+= y_rdata .* grad_c
        dd .+= y_rdata .* grad_d
        dt .+= y_rdata .* grad_t
        dy .+= y_rdata .* grad_y
        dσ2 .+= y_rdata .* grad_σ2

        return ntuple(_ -> Mooncake.NoRData(), Val(8))
    end

    return Mooncake.CoDual(ℒ, Mooncake.NoFData()), pb!!
end

"""
 Rrule - optimized with pre-allocated gradient buffers to avoid allocation in pullback
"""
function ChainRulesCore.rrule(::typeof(logl), a::AbstractVector, b::AbstractVector, c::AbstractVector, d::AbstractVector, t::AbstractVector, y::AbstractVector, σ2::AbstractVector)
    # Use reverse_pass_cached which computes both the value and gradients in one pass
    # with cached workspace to avoid allocation overhead
    ℒ, grad_a, grad_b, grad_c, grad_d, grad_t, grad_y, grad_σ2 = reverse_pass_cached(a, b, c, d, t, y, σ2)

    # Pre-allocate gradient buffers to avoid allocation in pullback
    da_buf = similar(grad_a)
    db_buf = similar(grad_b)
    dc_buf = similar(grad_c)
    dd_buf = similar(grad_d)
    dt_buf = similar(grad_t)
    dy_buf = similar(grad_y)
    dσ2_buf = similar(grad_σ2)

    function logl_pullback(Δ)
        scale = Δ
        # In-place scaling - NO allocation
        da_buf .= scale .* grad_a
        db_buf .= scale .* grad_b
        dc_buf .= scale .* grad_c
        dd_buf .= scale .* grad_d
        dt_buf .= scale .* grad_t
        dy_buf .= scale .* grad_y
        dσ2_buf .= scale .* grad_σ2

        return (
            ChainRulesCore.NoTangent(),  # for logl function itself
            da_buf,                      # ∂ℒ/∂a
            db_buf,                      # ∂ℒ/∂b
            dc_buf,                      # ∂ℒ/∂c
            dd_buf,                      # ∂ℒ/∂d
            dt_buf,                      # ∂ℒ/∂t
            dy_buf,                      # ∂ℒ/∂y
            dσ2_buf                      # ∂ℒ/∂σ2
        )
    end

    return ℒ, logl_pullback
end

"""
Enzyme rules --- is not read by DifferentiationInterface but can be evaluated as in:

grad_enzyme = Enzyme.gradient(
    ReverseWithPrimal,
    logl,
    a, b, c, d,
    t, y, σ2
)

Would be nice to make it work for
    value_and_gradient(Pioran.logl,AutoEnzyme(;mode=Reverse,function_annotation::Type{A}=Nothing),𝓡.a, 𝓡.b, 𝓡.c, 𝓡.d, t, y, σ2)





const VecOrConst{V} = Union{Const{V}, Duplicated{V}}

function EnzymeRules.augmented_primal(
    config::EnzymeRules.RevConfigWidth{1},
    ::Const{typeof(Pioran.logl)},
    ::Type{<:Active},
    a::Duplicated{Ta},
    b::Duplicated{Tb},
    c::Duplicated{Tc},
    d::Duplicated{Td},
    t::VecOrConst{Tt},
    y::VecOrConst{Ty},
    σ2::VecOrConst{Tσ2},
) where {
    Ta<:AbstractVector{Float64},
    Tb<:AbstractVector{Float64},
    Tc<:AbstractVector{Float64},
    Td<:AbstractVector{Float64},
    Tt<:AbstractVector{Float64},
    Ty<:AbstractVector{Float64},
    Tσ2<:AbstractVector{Float64},
}
    a_p, b_p, c_p, d_p = a.val, b.val, c.val, d.val
    t_p, y_p, σ2_p = t.val, y.val, σ2.val

    N = length(y_p)
    J = length(a_p)
    T = eltype(a_p)

    # Use cached workspace to avoid allocation
    ws = get_workspace(T, J, N)
    reset_workspace!(ws)

    # println("we are in the primal")
    L = forward_full!(
        ws.U, ws.V, ws.P, ws.D, ws.S_n, ws.S_n_ws,
        ws.z, ws.f, ws.g, ws.G_ws, ws.F_ws,
        a_p, b_p, c_p, d_p, t_p, y_p, σ2_p
    )

    primal = EnzymeRules.needs_primal(config) ? L : nothing

    # Save everything needed for reverse; copy if callers might mutate inputs in-place
    tape = (ws, t_p, copy(y_p))
    return EnzymeRules.AugmentedReturn(primal, nothing, tape)
end

function EnzymeRules.reverse(
    config::EnzymeRules.RevConfigWidth{1},
    ::Const{typeof(Pioran.logl)},
    dret::Active{T},
    tape,
    a::Duplicated{Ta},
    b::Duplicated{Tb},
    c::Duplicated{Tc},
    d::Duplicated{Td},
    t::VecOrConst{Tt},
    y::VecOrConst{Ty},
    σ2::VecOrConst{Tσ2},
) where {
    T,
    Ta<:AbstractVector{Float64},
    Tb<:AbstractVector{Float64},
    Tc<:AbstractVector{Float64},
    Td<:AbstractVector{Float64},
    Tt<:AbstractVector{Float64},
    Ty<:AbstractVector{Float64},
    Tσ2<:AbstractVector{Float64},
}
    ws, t_p, y_p = tape

    grad_a, grad_b, grad_c, grad_d, grad_t, grad_y = reverse_full!(
        ws.U, ws.V, ws.P, y_p, ws.D, ws.z,
        ws.F_ws, ws.G_ws, ws.Ū, ws.P̄, ws.W̄, ws.S_n_ws,
        t_p, a.val, b.val, c.val, d.val
    )

    scale = dret.val
    @inbounds begin
        a.dval .+= scale .* grad_a
        b.dval .+= scale .* grad_b
        c.dval .+= scale .* grad_c
        d.dval .+= scale .* grad_d
        t.dval .+= scale .* grad_t
        y.dval .+= scale .* grad_y

        # t, y, σ2 shadows are intentionally left untouched (zero contribution)
    end

    return (nothing, nothing, nothing, nothing, nothing, nothing, nothing)
end
"""