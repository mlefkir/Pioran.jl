module PioranMooncakeExt

using Pioran, Mooncake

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
"""
    Define the rrule! for the function logl
"""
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
    ℒ, grad_a, grad_b, grad_c, grad_d, grad_t, grad_y, grad_σ2 = Pioran.reverse_pass_cached(
        Mooncake.primal(a), Mooncake.primal(b), Mooncake.primal(c),
        Mooncake.primal(d), Mooncake.primal(t), Mooncake.primal(y), Mooncake.primal(σ2)
    )

    function pb!!(y_rdata::Float64)
        a.dx .+= y_rdata .* grad_a
        b.dx .+= y_rdata .* grad_b
        c.dx .+= y_rdata .* grad_c
        d.dx .+= y_rdata .* grad_d
        t.dx .+= y_rdata .* grad_t
        y.dx .+= y_rdata .* grad_y
        σ2.dx .+= y_rdata .* grad_σ2

        return ntuple(_ -> Mooncake.NoRData(), Val(8))
    end

    return Mooncake.CoDual(ℒ, Mooncake.NoFData()), pb!!
end


end