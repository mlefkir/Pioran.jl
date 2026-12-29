module PioranEnzymeExt

using Pioran
using Enzyme: EnzymeRules

const _EnzymeLoglArg{V} = Union{EnzymeRules.Const{V},EnzymeRules.Duplicated{V}}

function EnzymeRules.augmented_primal(
    config::EnzymeRules.RevConfigWidth{1},
    ::EnzymeRules.Const{typeof(Pioran.logl)},
    ::Type{<:EnzymeRules.Active},
    a::EnzymeRules.Duplicated{Ta},
    b::EnzymeRules.Duplicated{Tb},
    c::EnzymeRules.Duplicated{Tc},
    d::EnzymeRules.Duplicated{Td},
    t::_EnzymeLoglArg{Tt},
    y::_EnzymeLoglArg{Ty},
    σ2::_EnzymeLoglArg{Tσ2},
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

    ws = Pioran.get_workspace(T, J, N)
    Pioran.reset_workspace!(ws)

    # A non-positive-definite covariance makes `forward_full!` throw a
    # DomainError, in which case `logl` returns `-Inf` and has no gradient.
    ℒ = try
        Pioran.forward_full!(
            ws.U, ws.V, ws.P, ws.D, ws.S_n, ws.S_n_ws, ws.z, ws.f, ws.g,
            ws.G_ws, ws.F_ws, a_p, b_p, c_p, d_p, t_p, y_p, σ2_p, ws.co_,
            ws.si_
        )
    catch e
        if isa(e, DomainError)
            return EnzymeRules.AugmentedReturn(
                EnzymeRules.needs_primal(config) ? -Inf : nothing,
                nothing,
                (ws, t_p, y_p, false),
            )
        else
            rethrow(e)
        end
    end

    primal = EnzymeRules.needs_primal(config) ? ℒ : nothing
    tape = (ws, t_p, copy(y_p), true)
    return EnzymeRules.AugmentedReturn(primal, nothing, tape)
end

function EnzymeRules.reverse(
    config::EnzymeRules.RevConfigWidth{1},
    ::EnzymeRules.Const{typeof(Pioran.logl)},
    dret::EnzymeRules.Active{T},
    tape,
    a::EnzymeRules.Duplicated{Ta},
    b::EnzymeRules.Duplicated{Tb},
    c::EnzymeRules.Duplicated{Tc},
    d::EnzymeRules.Duplicated{Td},
    t::_EnzymeLoglArg{Tt},
    y::_EnzymeLoglArg{Ty},
    σ2::_EnzymeLoglArg{Tσ2},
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
    ws, t_p, y_p, ok = tape

    if ok
        # `y_p` is the copy stored on the tape: `reverse_full!` mutates its
        # argument, so the caller's data must not be aliased here.
        Pioran.reverse_full!(
            ws.U, ws.V, ws.P, y_p, ws.D, ws.z, ws.F_ws, ws.G_ws, ws.Ū, ws.P̄,
            ws.W̄, ws.S_n_ws, t_p, a.val, b.val, c.val, d.val, ws.S̄, ws.Ḡ,
            ws.grad_a, ws.grad_b, ws.grad_c, ws.grad_d, ws.grad_t, ws.grad_y,
            ws.ā, ws.co_, ws.si_
        )

        scale = dret.val
        @inbounds begin
            a.dval .+= scale .* ws.grad_a
            b.dval .+= scale .* ws.grad_b
            c.dval .+= scale .* ws.grad_c
            d.dval .+= scale .* ws.grad_d
            if t isa EnzymeRules.Duplicated
                t.dval .+= scale .* ws.grad_t
            end
            if y isa EnzymeRules.Duplicated
                y.dval .+= scale .* ws.grad_y
            end
            if σ2 isa EnzymeRules.Duplicated
                # `ws.ā` holds ∂ℒ/∂σ2 as computed by the reverse pass.
                σ2.dval .+= scale .* ws.ā
            end
        end
    else
        # No meaningful gradient for a `-Inf` likelihood: zero the shadows.
        @inbounds begin
            a.dval .= 0
            b.dval .= 0
            c.dval .= 0
            d.dval .= 0
            if t isa EnzymeRules.Duplicated
                t.dval .= 0
            end
            if y isa EnzymeRules.Duplicated
                y.dval .= 0
            end
            if σ2 isa EnzymeRules.Duplicated
                σ2.dval .= 0
            end
        end
    end

    return (nothing, nothing, nothing, nothing, nothing, nothing, nothing)
end


end