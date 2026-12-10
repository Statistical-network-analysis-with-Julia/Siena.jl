"""
Creation and maintenance (endowment) effects: moment statistics.

An evaluation effect weighs a tie the same whether it is created or kept. RSiena's
`type = "creation"` and `type = "endow"` split that: a creation effect enters the
objective function only when a tie is created, a maintenance (endowment) effect
only when a tie is dissolved (Snijders & Steglich 2026, §8.2). The change
statistics are those of the wrapped effect ([`CreationEffect`](@ref),
[`EndowmentEffect`](@ref)); this file holds the statistics the Method of Moments
needs for them, RSiena's `calculateNetworkCreationStatistics` and
`calculateNetworkEndowmentStatistics`:

- creation: ``\\sum_{(i,j)\\ \\text{gained}} s_{ij}(x(t_{m+1}))`` — the wrapped
  effect's tie statistics, in the network at the end of the period, summed over the
  ties that were absent at its start;
- maintenance: ``-\\sum_{(i,j)\\ \\text{lost}} s_{ij}(x(t_m))`` — its tie statistics
  in the network at the start of the period, summed over the ties that are gone at
  its end (the minus sign makes the statistic increase with the parameter).
"""

#==============================================================================#
# Tie statistics of the structural effects (RSiena's `tieStatistic`)
#==============================================================================#

_two_paths(e, state, i, j) = _esp_count(state.networks[e.variable], i, j, true, false)

_tie_statistic(e::TransitiveTripletsEffect, state, data, i::Int, j::Int) =
    Float64(_two_paths(e, state, i, j))
_tie_statistic(e::TransitiveMediatedTripletsEffect, state, data, i::Int, j::Int) =
    Float64(_esp_count(state.networks[e.variable], i, j, false, false))
_tie_statistic(e::TransitiveRecipTripletsEffect, state, data, i::Int, j::Int) =
    state.networks[e.variable][j, i] == 0 ? 0.0 : Float64(_two_paths(e, state, i, j))
_tie_statistic(e::CyclicTripletsEffect, state, data, i::Int, j::Int) =
    _esp_count(state.networks[e.variable], i, j, false, true) / 3
_tie_statistic(e::TransitiveTiesEffect, state, data, i::Int, j::Int) =
    _two_paths(e, state, i, j) > 0 ? 1.0 : 0.0
_tie_statistic(e::TransitiveTriadsEffect, state, data, i::Int, j::Int) =
    _two_paths(e, state, i, j) / 6
# RSiena counts the three-paths i -> h <- k -> j and divides by four ("avoid
# counting each 4-cycle four times"), for the maintenance and creation statistics too.
_tie_statistic(e::FourCyclesEffect, state, data, i::Int, j::Int) =
    compute_contribution(e, state, data, i, j) / 4

#==============================================================================#
# Which effects have creation and maintenance versions
#==============================================================================#

# The kinds of network for which RSiena offers the effect with `type = "endow"` and
# `type = "creation"` *and* computes a statistic that depends on the lost (gained)
# ties. Pinned against `RSiena:::getTargets` in `s50_creation_endow.toml`.
_change_type_kinds(::NetworkEffect) = ()
_change_type_kinds(::OutdegreeEffect) = (:directed, :undirected, :twomode)
_change_type_kinds(::IndegreePopularityEffect) = (:directed, :undirected, :twomode)
_change_type_kinds(e::OutdegreePopularityEffect) = e.sqrt ? () : (:directed,)
_change_type_kinds(::IndegreeActivityEffect) = (:directed,)
_change_type_kinds(::OutdegreeActivityEffect) = (:directed, :twomode)
_change_type_kinds(::DegreeAssortativityEffect) = (:undirected,)
_change_type_kinds(::TransitiveTriadsEffect) = (:undirected,)
_change_type_kinds(::FourCyclesEffect) = (:twomode,)
_change_type_kinds(::Union{TransitiveTiesEffect, GWESPEffect}) = (:directed, :undirected)
for T in (ReciprocityEffect, TransitiveTripletsEffect, TransitiveMediatedTripletsEffect,
          TransitiveRecipTripletsEffect, CyclicTripletsEffect, GWESPBackwardEffect,
          GWESPMixedEffect, SameXRecipEffect, SimXRecipEffect, SimXTransTripEffect,
          CrossNetworkTiesEffect, CrossNetworkReciprocityEffect)
    @eval _change_type_kinds(::$T) = (:directed,)
end
for T in (AlterEffect, AlterSqEffect, SimilarityEffect, SameEffect, DifferenceEffect,
          DifferenceSqEffect, AbsDifferenceEffect, HigherEffect, EgoTimesAlterEffect,
          EgoPlusAlterEffect)
    @eval _change_type_kinds(::$T) = (:directed, :undirected)
end
for T in (EgoEffect, EgoSqEffect, DyadCovariateEffect)
    @eval _change_type_kinds(::$T) = (:directed, :undirected, :twomode)
end

# Why an RSiena effect that has an `endow`/`creation` row is not offered here.
_change_type_refusal(::NetworkEffect) = ""
_change_type_refusal(::Union{OutdegreeTruncEffect, OutIsolateEffect, GWDSPEffect}) =
    " RSiena's statistic for the creation/maintenance version of this effect does " *
    "not depend on the ties gained or lost (it is the evaluation statistic), so " *
    "the parameter is not identified by it."

function _check_change_type(base::NetworkEffect, kind::Symbol, type::Symbol)
    kind in _change_type_kinds(base) && return nothing
    throw(ArgumentError(
        "effect $(effect_name(base)) has no $(type === :endow ? "maintenance " *
        "(endowment)" : "creation") version for " *
        (kind === :directed ? "a directed" : kind === :undirected ? "an undirected" :
         "a two-mode") * " network." * _change_type_refusal(base) *
        (isempty(_change_type_kinds(base)) ? "" : " It has one for " *
         join(string.(_change_type_kinds(base)), ", ") * " networks.")))
end

#==============================================================================#
# The statistics
#==============================================================================#

# Σ of the effect's tie statistics, evaluated in `X`, over the ties of `from` that
# are absent from `minus`.
function _tie_sum(base::NetworkEffect, X::NetworkState, from, minus, data::SienaData)
    total = 0.0
    for i in 1:size(from, 1), j in from.outneighbors[i]
        minus[i, j] == 0 || continue
        total += _tie_statistic(base, X, data, i, j)
    end
    return total
end

# RSiena's degree-activity effects override `endowmentStatistic` (which the
# creation statistic reuses): the actor's degree at the START of the period, times
# the number of ties the actor lost (gained).
function _start_degree_sum(f::F, from, minus, start_net) where {F}
    total = 0.0
    for i in 1:size(from, 1)
        k = 0
        for j in from.outneighbors[i]
            k += minus[i, j] == 0
        end
        k == 0 || (total += f(start_net, i) * k)
    end
    return total
end

_change_sum(base::NetworkEffect, X, from, minus, start, data) =
    _tie_sum(base, X, from, minus, data)
_change_sum(e::OutdegreeActivityEffect, X, from, minus, start, data) =
    _start_degree_sum(from, minus, start.networks[e.variable]) do net, i
        d = Float64(_row_sum(net, i)); e.sqrt ? sqrt(d) : d
    end
_change_sum(e::IndegreeActivityEffect, X, from, minus, start, data) =
    _start_degree_sum(from, minus, start.networks[e.variable]) do net, i
        d = Float64(_col_sum(net, i)); e.sqrt ? sqrt(d) : d
    end
_change_sum(e::DegreeAssortativityEffect, X, from, minus, start, data) =
    _start_degree_sum(from, minus, start.networks[e.variable]) do net, i
        2.0 * _col_sum(net, i)
    end

"""
    compute_statistic(effect::EndowmentEffect, start_state, end_state, data)
    compute_statistic(effect::CreationEffect, start_state, end_state, data)

Moment statistic of a maintenance (endowment) or creation effect for one period,
from the state at its start and at its end (RSiena's definitions):

- maintenance: minus the sum of the wrapped effect's tie statistics, in the
  period-start network, over the ties lost during the period;
- creation: the sum of its tie statistics, in the period-end network, over the ties
  gained during the period.

For `outAct`, `outActSqrt`, `inAct`, `inActSqrt` and `degPlus` RSiena uses the
actor's degree at the start of the period in both.

# Example
```julia
using Siena
w1 = [0 1 0; 1 0 1; 1 0 0]; w2 = [0 1 1; 0 0 1; 1 0 0]
data = siena_data()
add_dependent!(data, DependentNetwork(:advice, [w1, w2]))
s1 = initialize!(NetworkState(), data, 1)
s2 = initialize!(NetworkState(), data, 2; period=1)
compute_statistic(EndowmentEffect(ReciprocityEffect(:advice)), s1, s2, data),  # -1.0
compute_statistic(CreationEffect(ReciprocityEffect(:advice)), s1, s2, data)    #  1.0
```
"""
function compute_statistic(e::EndowmentEffect, start::NetworkState, st::NetworkState,
                           data::SienaData)
    v = target_variable(e)
    x0 = start.networks[v]
    return -_change_sum(e.base_effect, start, x0, st.networks[v], start, data)
end

function compute_statistic(e::CreationEffect, start::NetworkState, st::NetworkState,
                           data::SienaData)
    v = target_variable(e)
    x1 = st.networks[v]
    return _change_sum(e.base_effect, st, x1, start.networks[v], start, data)
end
