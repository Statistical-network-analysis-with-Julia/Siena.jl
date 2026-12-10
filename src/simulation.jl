"""
Simulation module for SAOM.
Implements the continuous-time Markov chain simulation of network and behavior dynamics.
"""

#==============================================================================#
# Parameter Map
#==============================================================================#

"""
    ParameterMap

Mapping between the full free-parameter vector θ and the included effect entries.

The canonical θ layout is: free rate parameters first (in effects-table order,
basic rates parameterized as the rate ``\\rho_m`` itself), then free objective
parameters (in effects-table order). Fixed included effects keep their
`initial_value` and are not part of θ.
# Example
```julia
using Siena
w1 = [0 1 0; 0 0 1; 1 0 0]
w2 = [0 1 1; 0 0 1; 0 0 0]
data = siena_data()
add_dependent!(data, DependentNetwork(:advice, [w1, w2]))
effects = get_effects(data)
include_effects!(effects, :advice, [:outdegree, :recip])
pm = build_param_map(effects)
Siena.n_free_parameters(pm)      # 1 rate + 2 objective parameters
```
"""
struct ParameterMap
    rate_entries::Vector{EffectEntry}   # included rate entries (free and fixed)
    obj_entries::Vector{EffectEntry}    # included objective entries (free and fixed)
    free::Vector{EffectEntry}           # free rate entries, then free objective entries
    index::IdDict{EffectEntry, Int}     # entry -> position in θ
end

"""
    build_param_map(effects::SienaEffects)

Build the [`ParameterMap`](@ref) for the included effects.
# Example
```julia
using Siena
w1 = [0 1 0; 0 0 1; 1 0 0]
w2 = [0 1 1; 0 0 1; 0 0 0]
data = siena_data()
add_dependent!(data, DependentNetwork(:advice, [w1, w2]))
effects = get_effects(data)
include_effects!(effects, :advice, [:outdegree, :recip])
pm = build_param_map(effects)
length(pm.free)          # 3
```
"""
function build_param_map(effects::SienaEffects)
    rate_entries = EffectEntry[e for e in effects.effects
                               if e.include && e.effect isa RateEffect]
    obj_entries = EffectEntry[e for e in effects.effects
                              if e.include &&
                                 (e.effect isa NetworkEffect || e.effect isa BehaviorEffect)]
    free = vcat(EffectEntry[e for e in rate_entries if !e.fix],
                EffectEntry[e for e in obj_entries if !e.fix])
    index = IdDict{EffectEntry, Int}(e => i for (i, e) in enumerate(free))
    return ParameterMap(rate_entries, obj_entries, free, index)
end

n_free_parameters(pm::ParameterMap) = length(pm.free)
n_free_rate_parameters(pm::ParameterMap) = count(e -> e.effect isa RateEffect, pm.free)

"""
    entry_value(pm::ParameterMap, θ::Vector{Float64}, entry::EffectEntry)

Current parameter value of an included entry: its θ component if free, its
`initial_value` if fixed.
"""
entry_value(pm::ParameterMap, θ::Vector{Float64}, entry::EffectEntry) =
    haskey(pm.index, entry) ? θ[pm.index[entry]] : entry.initial_value

"""
    objective_theta(pm::ParameterMap, θ::Vector{Float64})

The objective-function part of the full parameter vector.
# Example
```julia
using Siena
w1 = [0 1 0; 0 0 1; 1 0 0]
w2 = [0 1 1; 0 0 1; 0 0 0]
data = siena_data()
add_dependent!(data, DependentNetwork(:advice, [w1, w2]))
effects = get_effects(data)
include_effects!(effects, :advice, [:outdegree, :recip])
objective_theta(build_param_map(effects), [2.5, -1.0, 0.5])     # [-1.0, 0.5]
```
"""
function objective_theta(pm::ParameterMap, θ::Vector{Float64})
    length(θ) == n_free_parameters(pm) ||
        throw(ArgumentError("θ has length $(length(θ)) but the model has " *
                            "$(n_free_parameters(pm)) free parameters " *
                            "($(n_free_rate_parameters(pm)) rate + " *
                            "$(n_free_parameters(pm) - n_free_rate_parameters(pm)) objective)"))
    return θ[(n_free_rate_parameters(pm) + 1):end]
end

"""
    basic_rate(pm::ParameterMap, θ::Vector{Float64}, variable::Symbol, period::Int)

Basic rate parameter ``\\rho_m`` for a dependent variable and period (1.0 if the
model has no basic rate entry for it).
# Example
```julia
using Siena
w1 = [0 1 0; 0 0 1; 1 0 0]
w2 = [0 1 1; 0 0 1; 0 0 0]
data = siena_data()
add_dependent!(data, DependentNetwork(:advice, [w1, w2]))
effects = get_effects(data)
include_effects!(effects, :advice, [:outdegree, :recip])
pm = build_param_map(effects)
basic_rate(pm, [2.5, -1.0, 0.5], :advice, 1)      # 2.5
```
"""
function basic_rate(pm::ParameterMap, θ::Vector{Float64}, variable::Symbol, period::Int)
    for entry in pm.rate_entries
        eff = entry.effect
        if eff isa BasicRateEffect && eff.variable == variable && eff.period == period
            return max(entry_value(pm, θ, entry), 1e-6)
        end
    end
    return 1.0
end

# Non-basic rate entries for a variable, with their current parameter values.
function _nonbasic_rates(pm::ParameterMap, θ::Vector{Float64}, variable::Symbol)
    entries = EffectEntry[e for e in pm.rate_entries
                          if !(e.effect isa BasicRateEffect) &&
                             target_variable(e.effect) == variable]
    values = Float64[entry_value(pm, θ, e) for e in entries]
    return entries, values
end

"""
    parameter_names(effects::SienaEffects)

Display names of the free parameters, aligned with the θ vector.
# Example
```julia
using Siena
w1 = [0 1 0; 0 0 1; 1 0 0]
w2 = [0 1 1; 0 0 1; 0 0 0]
data = siena_data()
add_dependent!(data, DependentNetwork(:advice, [w1, w2]))
effects = get_effects(data)
include_effects!(effects, :advice, [:outdegree, :recip])
parameter_names(effects)       # ["Rate advice (period 1)", "outdegree", "recip"]
```
"""
function parameter_names(effects::SienaEffects)
    pm = build_param_map(effects)
    return String[e.effect isa RateEffect ? e.name : e.shortname for e in pm.free]
end

#==============================================================================#
# Simulated Variable Set (algorithm.model_type)
#==============================================================================#

"""
    simulated_variables(data::SienaData, model_type::Symbol)
    simulated_variables(data::SienaData, algorithm::SienaAlgorithm)

The dependent variables that take ministeps under `model_type` (see
[`SienaAlgorithm`](@ref)), in the order of `data.dependents`:

- `:standard` — every dependent variable;
- `:networkonly` — the [`DependentNetwork`](@ref) variables only;
- `:behavioronly` — the [`DependentBehavior`](@ref) variables only.

The variables that are *not* returned stay in the [`NetworkState`](@ref) fixed at
their period-start values: they never change, but they remain readable by the
effects of the simulated variables (a network effect may depend on a frozen
behavior, and vice versa).

Throws if the restriction leaves no variable to simulate.
# Example
```julia
using Siena
data = siena_data()
add_dependent!(data, DependentNetwork(:net, [[0 1; 0 0], [0 1; 1 0]]))
add_dependent!(data, DependentBehavior(:mood, [[1, 2], [2, 2]]))
simulated_variables(data, :networkonly)       # [:net]
```
"""
function simulated_variables(data::SienaData, model_type::Symbol)
    all_vars = collect(keys(data.dependents))
    vars = if model_type == :standard
        all_vars
    elseif model_type == :networkonly
        Symbol[v for v in all_vars if data.dependents[v] isa DependentNetwork]
    elseif model_type == :behavioronly
        Symbol[v for v in all_vars if data.dependents[v] isa DependentBehavior]
    else
        throw(ArgumentError("model_type must be :standard, :networkonly or " *
                            ":behavioronly, got :$model_type"))
    end
    isempty(vars) && throw(ArgumentError(
        "model_type = :$model_type leaves no dependent variable to simulate: the " *
        "data has no " *
        (model_type == :networkonly ? "network" : "behavior") *
        " dependent variable (dependents: " *
        join((":$v" for v in all_vars), ", ") * ")"))
    return vars
end

simulated_variables(data::SienaData, algorithm::SienaAlgorithm) =
    simulated_variables(data, algorithm.model_type)

"""
    restrict_effects(effects::SienaEffects, variables::Vector{Symbol})

The effects of `variables` only: an effects object holding the entries whose *target*
variable is simulated, sharing the [`EffectEntry`](@ref) objects with `effects` (so
`fix`/`include` flags and estimated values stay in sync). Returns `effects` itself
when nothing has to be dropped.

This is the seam through which [`SienaAlgorithm`](@ref)'s `model_type` reaches the
parameter vector: the rate *and* objective effects of a frozen dependent variable are
not identified (the variable never changes, so its moments are constant), and are
therefore removed from the model rather than estimated. Effects of a *simulated*
variable that merely read a frozen one (e.g. a network rate effect depending on a
behavior) are kept.
# Example
```julia
using Siena
data = siena_data()
add_dependent!(data, DependentNetwork(:net, [[0 1 0; 0 0 1; 1 0 0], [0 1 1; 0 0 1; 0 0 0]]))
add_dependent!(data, DependentBehavior(:mood, [[1, 2, 3], [2, 2, 3]]))
effects = get_effects(data)
length(restrict_effects(effects, [:net])) < length(effects)       # true: :mood's effects dropped
```
"""
function restrict_effects(effects::SienaEffects, variables::Vector{Symbol})
    all(e -> target_variable(e.effect) in variables, effects.effects) && return effects
    kept = SienaEffects(Symbol[v for v in effects.variable_names if v in variables];
                        kinds=effects.kinds)
    for entry in effects.effects
        target_variable(entry.effect) in variables && add_effect!(kept, entry)
    end
    return kept
end

#==============================================================================#
# Objective Effect Set (tuple-backed, statically dispatched)
#==============================================================================#

"""
    ObjectiveEffectSpec

One included objective effect with the entry metadata the simulation hot loop needs
(target variable, effect type, fix status, θ-index). The `effect` field is
concretely typed, so `compute_contribution` calls through a spec are statically
dispatched.
"""
struct ObjectiveEffectSpec{E<:AbstractEffect}
    effect::E
    variable::Symbol
    etype::Symbol           # :eval, :creation, or :endow
    fix::Bool
    initial_value::Float64
    param_idx::Int          # index into the objective part of θ (0 if fixed)
end

"""
    ObjectiveEffectSet

The included objective effects of a model, stored as a tuple of
[`ObjectiveEffectSpec`](@ref)s (mirroring `ERGM.TermSet`) so that the per-candidate
contribution loop compiles to statically dispatched calls instead of dynamic dispatch
through an abstractly-typed effects table.

Build one with [`build_objective_set`](@ref) and pass it to [`simulate_period!`](@ref),
[`compute_objective`](@ref), or the choice-probability functions in place of the
`SienaEffects` argument; results are identical, evaluation is just faster.
# Example
```julia
using Siena
w1 = [0 1 0; 0 0 1; 1 0 0]
w2 = [0 1 1; 0 0 1; 0 0 0]
data = siena_data()
add_dependent!(data, DependentNetwork(:advice, [w1, w2]))
effects = get_effects(data)
include_effects!(effects, :advice, [:outdegree, :recip])
oset = build_objective_set(effects)
length(oset)        # 2 included objective effects
```
"""
struct ObjectiveEffectSet{T<:Tuple}
    specs::T

    function ObjectiveEffectSet(specs::T) where {T<:Tuple}
        all(s -> s isa ObjectiveEffectSpec, specs) ||
            throw(ArgumentError("all elements must be ObjectiveEffectSpecs"))
        new{T}(specs)
    end
end

Base.length(oset::ObjectiveEffectSet) = length(oset.specs)

"""
    build_objective_set(effects::SienaEffects)

Snapshot the included objective effects (network and behavior effects, in effects-table
order) into an [`ObjectiveEffectSet`](@ref). The spec's `param_idx` follows the layout
of [`objective_theta`](@ref): consecutive indices over the non-fixed objective entries.

The set is a snapshot: rebuild it after changing inclusion/fix flags or initial values.
# Example
```julia
using Siena
w1 = [0 1 0; 0 0 1; 1 0 0]
w2 = [0 1 1; 0 0 1; 0 0 0]
data = siena_data()
add_dependent!(data, DependentNetwork(:advice, [w1, w2]))
effects = get_effects(data)
include_effects!(effects, :advice, [:outdegree, :recip])
build_objective_set(effects).specs isa Tuple       # true
```
"""
function build_objective_set(effects::SienaEffects)
    specs = ObjectiveEffectSpec[]
    param_idx = 0
    for entry in get_objective_effects(effects)
        idx = 0
        if !entry.fix
            param_idx += 1
            idx = param_idx
        end
        push!(specs, ObjectiveEffectSpec(entry.effect, target_variable(entry.effect),
                                         effect_type(entry.effect), entry.fix,
                                         entry.initial_value, idx))
    end
    return ObjectiveEffectSet(Tuple(specs))
end

# Whether the spec enters the objective for this ministep direction.
@inline function _spec_active(spec::ObjectiveEffectSpec, adding::Bool)
    etype = spec.etype
    return etype == :eval || (etype == :creation && adding) ||
           (etype == :endow && !adding)
end

# Left fold of the objective over the spec tuple: same accumulation order (and hence
# bitwise-identical result) as the original loop over the effects table, but with
# statically dispatched compute_contribution calls.
@inline _objective_fold(::Tuple{}, acc::Float64, θ, state, data, actor, alter,
                        variable, adding, sgn) = acc

@inline function _objective_fold(specs::Tuple, acc::Float64, θ, state, data,
                                 actor, alter, variable, adding, sgn)
    spec = specs[1]
    if spec.variable == variable
        θ_k = spec.fix ? spec.initial_value : θ[spec.param_idx]
        if _spec_active(spec, adding) && θ_k != 0.0
            acc += θ_k * sgn * compute_contribution(spec.effect, state, data,
                                                    actor, alter)
        end
    end
    return _objective_fold(Base.tail(specs), acc, θ, state, data, actor, alter,
                           variable, adding, sgn)
end

# As _objective_fold, but also writes each free effect's θ-gradient (sign * change
# statistic) into `col` at position n_rate + param_idx. Mirrors the score path.
@inline _objective_contrib_fold(::Tuple{}, acc::Float64, col, n_rate, θ, state, data,
                                actor, alter, variable, adding, sgn) = acc

@inline function _objective_contrib_fold(specs::Tuple, acc::Float64, col, n_rate, θ,
                                         state, data, actor, alter, variable,
                                         adding, sgn)
    spec = specs[1]
    if spec.variable == variable && _spec_active(spec, adding)
        θ_k = spec.fix ? spec.initial_value : θ[spec.param_idx]
        contrib = compute_contribution(spec.effect, state, data, actor, alter)
        acc += θ_k * sgn * contrib
        spec.fix || (col[n_rate + spec.param_idx] = sgn * contrib)
    end
    return _objective_contrib_fold(Base.tail(specs), acc, col, n_rate, θ, state, data,
                                   actor, alter, variable, adding, sgn)
end

# Toggle direction and sign for one candidate ministep.
@inline function _ministep_direction(state::NetworkState, data::SienaData,
                                     actor::Int, alter::Int, variable::Symbol)
    dep = data.dependents[variable]
    if dep isa DependentNetwork
        adding = state.networks[variable][actor, alter] == 0
        return adding, adding ? 1.0 : -1.0
    else
        return alter > 0, 1.0
    end
end

#==============================================================================#
# Objective Function
#==============================================================================#

"""
    compute_objective(effects, θ::Vector{Float64},
                     state::NetworkState, data::SienaData,
                     actor::Int, alter::Int, variable::Symbol)

Objective-function change for a potential ministep, using the **objective part** of
the parameter vector (see [`objective_theta`](@ref)). `effects` may be a
`SienaEffects` table or a prebuilt [`ObjectiveEffectSet`](@ref) (the simulation hot
path builds the set once per simulation and reuses it for every candidate alter).

For networks the change is a toggle of the tie `actor -> alter`; since
`compute_contribution` returns the add-direction change statistic, deletions get the
sign flip ``(1 - 2 x_{ij})``. For behavior, `alter` encodes the direction (±1) and the
contributions are already directional differences. Creation effects only enter for
additions/increases, endowment effects only for deletions/decreases.
# Example
```julia
using Siena
w1 = [0 1 0; 0 0 1; 1 0 0]
w2 = [0 1 1; 0 0 1; 0 0 0]
data = siena_data()
add_dependent!(data, DependentNetwork(:advice, [w1, w2]))
effects = get_effects(data)
include_effects!(effects, :advice, [:outdegree, :recip])
state = initialize!(NetworkState(), data, 1)
compute_objective(effects, [-1.0, 0.5], state, data, 2, 1, :advice)   # -1.0 + 0.5
```
"""
function compute_objective(oset::ObjectiveEffectSet, θ::Vector{Float64},
                          state::NetworkState, data::SienaData,
                          actor::Int, alter::Int, variable::Symbol)
    adding, sgn = _ministep_direction(state, data, actor, alter, variable)
    return _objective_fold(oset.specs, 0.0, θ, state, data, actor, alter, variable,
                           adding, sgn)
end

compute_objective(effects::SienaEffects, θ::Vector{Float64},
                  state::NetworkState, data::SienaData,
                  actor::Int, alter::Int, variable::Symbol) =
    compute_objective(build_objective_set(effects), θ, state, data, actor, alter,
                      variable)

#==============================================================================#
# Choice Probabilities
#==============================================================================#

"""
    compute_network_choice_probs(effects, θ::Vector{Float64},
                                state::NetworkState, data::SienaData,
                                actor::Int, variable::Symbol)

Compute multinomial-logit probabilities for all possible tie toggles of an actor
(plus the no-change option). Returns `(probabilities, alters)` where alter 0 is the
no-change option. For two-mode networks the alters are the events (columns).

Structurally determined dyads (structural zeros/ones of the period-start wave;
see [`DependentNetwork`](@ref)) are excluded from the candidate set: an actor
can never toggle them. Likewise, when the data have composition changes, dyads
involving actors absent in the current period are excluded (an inactive ego
gets only the no-change option). In an up-only period of the observed network only
absent ties are candidates, and in a down-only period only present ones (RSiena's
`allowOnly`; see [`DependentNetwork`](@ref)).

`effects` may be a `SienaEffects` table or a prebuilt [`ObjectiveEffectSet`](@ref);
with a `SienaEffects` argument the set is built once (hoisted out of the alter loop).
# Example
```julia
using Siena
w1 = [0 1 0; 0 0 1; 1 0 0]
w2 = [0 1 1; 0 0 1; 0 0 0]
data = siena_data()
add_dependent!(data, DependentNetwork(:advice, [w1, w2]))
effects = get_effects(data)
include_effects!(effects, :advice, [:outdegree, :recip])
state = initialize!(NetworkState(), data, 1)
probs, alters = compute_network_choice_probs(effects, [-1.0, 0.5], state, data, 1, :advice)
alters          # [0, 2, 3]: no change, or toggle a tie to 2 or 3
```
"""
function compute_network_choice_probs(oset::ObjectiveEffectSet, θ::Vector{Float64},
                                     state::NetworkState, data::SienaData,
                                     actor::Int, variable::Symbol)
    net = state.networks[variable]
    dep = data.dependents[variable]::DependentNetwork
    n_alters = size(net, 2)
    onemode = dep.type == :onemode
    smask = _structural_mask(dep, state.period)
    act = state.active

    if act !== nothing && !act[actor]
        return [1.0], [0]     # inactive ego: only the no-change option
    end

    objectives = Float64[0.0]     # no-change option
    valid_alters = Int[0]

    up_only = _up_only(dep, state.period)
    down_only = _down_only(dep, state.period)
    for alter in 1:n_alters
        if onemode && alter == actor && !dep.allow_self_loops
            continue
        end
        if smask !== nothing && smask[actor, alter]
            continue    # structurally determined: not a candidate
        end
        if (up_only && net[actor, alter] == 1) || (down_only && net[actor, alter] == 0)
            continue    # up-only period: no tie can be dropped (down-only: added)
        end
        if act !== nothing && onemode && !act[alter]
            continue    # alter absent this period: not a candidate
        end
        obj = compute_objective(oset, θ, state, data, actor, alter, variable)
        push!(objectives, obj)
        push!(valid_alters, alter)
    end

    max_obj = maximum(objectives)
    exp_obj = exp.(objectives .- max_obj)
    probs = exp_obj ./ sum(exp_obj)

    return probs, valid_alters
end

compute_network_choice_probs(effects::SienaEffects, θ::Vector{Float64},
                             state::NetworkState, data::SienaData,
                             actor::Int, variable::Symbol) =
    compute_network_choice_probs(build_objective_set(effects), θ, state, data,
                                 actor, variable)

"""
    compute_behavior_choice_probs(effects, θ::Vector{Float64},
                                 state::NetworkState, data::SienaData,
                                 actor::Int, variable::Symbol)

Compute probabilities for behavior changes (-1, 0, +1) for an actor.
Returns (probabilities, directions). A step outside the observed range is not a
candidate, and neither is a decrease in an up-only period or an increase in a
down-only period (RSiena's `allowOnly`; see [`DependentBehavior`](@ref)).

`effects` may be a `SienaEffects` table or a prebuilt [`ObjectiveEffectSet`](@ref).
# Example
```julia
using Siena
data = siena_data()
add_dependent!(data, DependentNetwork(:net, [[0 1 0; 0 0 1; 1 0 0], [0 1 1; 0 0 1; 0 0 0]]))
add_dependent!(data, DependentBehavior(:mood, [[1, 2, 3], [2, 2, 2]]))
effects = get_effects(data)       # net: outdegree, recip; mood: linear, quad (RSiena)
state = initialize!(NetworkState(), data, 1)
θ = [-1.0, 0.5, 0.3, -0.1]          # the four included objective parameters, in order
compute_behavior_choice_probs(effects, θ, state, data, 2, :mood)   # (probs, [-1, 0, 1])
```
"""
function compute_behavior_choice_probs(oset::ObjectiveEffectSet, θ::Vector{Float64},
                                      state::NetworkState, data::SienaData,
                                      actor::Int, variable::Symbol)
    beh = state.behaviors[variable]
    dep = data.dependents[variable]::DependentBehavior
    current = beh[actor]

    if state.active !== nothing && !state.active[actor]
        return [1.0], [0]     # inactive ego: only the no-change option
    end

    objectives = Float64[]
    valid_directions = Int[]

    for dir in (-1, 0, 1)
        new_val = current + dir
        if new_val < dep.min_val || new_val > dep.max_val
            continue
        end
        # up-only period: no decrease; down-only period: no increase
        (dir < 0 && _up_only(dep, state.period)) && continue
        (dir > 0 && _down_only(dep, state.period)) && continue
        # Contributions are s_ki(z_i + d) - s_ki(z_i), so the no-change option is
        # exactly 0 on the same baseline.
        obj = dir == 0 ? 0.0 :
              compute_objective(oset, θ, state, data, actor, dir, variable)
        push!(objectives, obj)
        push!(valid_directions, dir)
    end

    if isempty(objectives)
        return [1.0], [0]
    end

    max_obj = maximum(objectives)
    exp_obj = exp.(objectives .- max_obj)
    probs = exp_obj ./ sum(exp_obj)

    return probs, valid_directions
end

compute_behavior_choice_probs(effects::SienaEffects, θ::Vector{Float64},
                              state::NetworkState, data::SienaData,
                              actor::Int, variable::Symbol) =
    compute_behavior_choice_probs(build_objective_set(effects), θ, state, data,
                                  actor, variable)

#==============================================================================#
# Score Accumulation (likelihood-ratio derivative estimation)
#==============================================================================#

"""
    ScoreAccumulator(pm::ParameterMap)

Accumulator for the score function ``S = \\partial \\log P(\\text{path}; θ)/\\partial θ``
of a simulated trajectory, aligned with the full free-parameter vector θ.

Passed to [`simulate_saom`](@ref) via the `scores` keyword. Every ministep adds its
multinomial-choice score ``s_{\\text{chosen}} - \\sum_a P(a)\\, s_a`` over the
candidate set, and every waiting time adds the rate-parameter exposure terms of the
time-truncated CTMC likelihood. The accumulated scores drive the score-function
(Schweinberger–Snijders) derivative estimator ``D = \\mathrm{cov}(s, S)`` used for
standard errors.

Valid for unconditional simulation (the exposure of the last, unfinished waiting
time is censored at the end of the unit period) **and** for conditional simulation:
a conditional period ends at the ministep that reaches the observed distance, a
stopping time of the simulated chain, so the score of the path up to that point is
still the derivative of its log-probability and ``D = \\mathrm{cov}(s, S)`` remains
unbiased (Schweinberger & Snijders 2007). The conditioning variable's basic rate is
not a free parameter then and gets no score.

# Example
```julia
using Siena, Random
w1 = [0 1 0; 0 0 1; 1 0 0]; w2 = [0 1 1; 0 0 1; 0 0 0]
data = siena_data()
add_dependent!(data, DependentNetwork(:advice, [w1, w2]))
effects = get_effects(data)
include_effects!(effects, :advice, [:outdegree, :recip])
sacc = ScoreAccumulator(build_param_map(effects))
simulate_saom(data, effects, [2.0, -1.0, 0.5]; rng=MersenneTwister(1), scores=sacc)
length(sacc.scores)        # 3: one score per free parameter
```
"""
struct ScoreAccumulator
    pm::ParameterMap
    scores::Vector{Float64}
    period_scores::Vector{Vector{Float64}}   # one entry per period simulated
end

ScoreAccumulator(pm::ParameterMap) =
    ScoreAccumulator(pm, zeros(n_free_parameters(pm)), Vector{Float64}[])

"""
    reset_scores!(sacc::ScoreAccumulator)

Zero the accumulated scores (for reuse across simulations).

# Example
```julia
using Siena
data = siena_data()
add_dependent!(data, DependentNetwork(:advice, [[0 1; 0 0], [0 0; 1 0]]))
effects = get_effects(data)                                  # rate, outdegree, recip
include_effects!(effects, :advice, [:recip]; include=false)
sacc = ScoreAccumulator(build_param_map(effects))
reset_scores!(sacc).scores           # [0.0, 0.0]
```
"""
reset_scores!(sacc::ScoreAccumulator) =
    (fill!(sacc.scores, 0.0); empty!(sacc.period_scores); sacc)

# Objective value of one candidate ministep plus, for every *free* objective effect
# targeting `variable`, its θ-gradient (sign * change statistic) written into `col`
# at the effect's position in the full θ vector. Mirrors `compute_objective`.
function _objective_and_contrib!(col::AbstractVector{Float64}, oset::ObjectiveEffectSet,
                                 θ::Vector{Float64}, state::NetworkState,
                                 data::SienaData, actor::Int, alter::Int,
                                 variable::Symbol, n_rate::Int)
    adding, sgn = _ministep_direction(state, data, actor, alter, variable)
    return _objective_contrib_fold(oset.specs, 0.0, col, n_rate, θ, state, data,
                                   actor, alter, variable, adding, sgn)
end

"""
    MinistepWorkspace(n_alters::Int, n_parameters::Int=0)

Reusable network-choice buffers. `n_parameters` is the full free-parameter count
when collecting trajectory scores, or zero for probabilities only. Allocate one
per concurrent simulation. Reuse it with [`compute_network_choice_probs!`](@ref).
The buffers are overwritten by each call; only the first `n_candidates` entries
are active (remaining probabilities are zero).
# Example
```julia
using Siena
w1 = [0 1 0; 0 0 1; 1 0 0]
w2 = [0 1 1; 0 0 1; 0 0 0]
data = siena_data()
add_dependent!(data, DependentNetwork(:advice, [w1, w2]))
effects = get_effects(data)
include_effects!(effects, :advice, [:outdegree, :recip])
oset = build_objective_set(effects)
state = initialize!(NetworkState(), data, 1)
work = MinistepWorkspace(3)
compute_network_choice_probs!(work, oset, [-1.0, 0.5], state, data, 1, :advice)
work.probabilities[1:work.n_candidates]      # no change, then alters 2 and 3
```
"""
mutable struct MinistepWorkspace
    probabilities::Vector{Float64}
    alters::Vector{Int}
    contributions::Matrix{Float64}
    n_candidates::Int
end

function MinistepWorkspace(n_alters::Int, n_parameters::Int=0)
    n_alters >= 0 && n_parameters >= 0 || throw(ArgumentError("buffer sizes must be nonnegative"))
    return MinistepWorkspace(zeros(n_alters + 1), zeros(Int, n_alters + 1),
                             zeros(n_parameters, n_alters + 1), 0)
end

"""
    compute_network_choice_probs!(workspace::MinistepWorkspace, effects::ObjectiveEffectSet,
                                  theta, state, data, actor, variable; param_map=nothing)

Write network-choice probabilities and alter indices into reusable buffers and
return `workspace`. Pass the full `param_map` to also compute objective gradients
for trajectory scores. This method allocates no choice buffers; the allocating
[`compute_network_choice_probs`](@ref) remains available when owned outputs are needed.
# Example
```julia
using Siena
w1 = [0 1 0; 0 0 1; 1 0 0]
w2 = [0 1 1; 0 0 1; 0 0 0]
data = siena_data()
add_dependent!(data, DependentNetwork(:advice, [w1, w2]))
effects = get_effects(data)
include_effects!(effects, :advice, [:outdegree, :recip])
oset = build_objective_set(effects)
state = initialize!(NetworkState(), data, 1)
work = MinistepWorkspace(3)
compute_network_choice_probs!(work, oset, [-1.0, 0.5], state, data, 1, :advice).n_candidates   # 3
```
"""
function compute_network_choice_probs!(work::MinistepWorkspace, oset::ObjectiveEffectSet,
                                      θ::Vector{Float64}, state::NetworkState,
                                      data::SienaData, actor::Int, variable::Symbol;
                                      param_map::Union{Nothing, ParameterMap}=nothing)
    net = state.networks[variable]
    dep = data.dependents[variable]::DependentNetwork
    n_alters = size(net, 2)
    length(work.probabilities) == n_alters + 1 ||
        throw(DimensionMismatch("workspace must match the number of alters"))
    param_map === nothing || size(work.contributions, 1) == n_free_parameters(param_map) ||
        throw(DimensionMismatch("workspace must match the free parameter count"))
    fill!(work.probabilities, 0.0)
    fill!(work.alters, 0)
    fill!(work.contributions, 0.0)
    work.n_candidates = 1
    onemode = dep.type == :onemode
    smask = _structural_mask(dep, state.period)
    act = state.active
    if act !== nothing && !act[actor]
        work.probabilities[1] = 1.0
        return work
    end
    n_rate = param_map === nothing ? 0 : n_free_rate_parameters(param_map)
    up_only = _up_only(dep, state.period)
    down_only = _down_only(dep, state.period)
    for alter in 1:n_alters
        onemode && alter == actor && !dep.allow_self_loops && continue
        smask !== nothing && smask[actor, alter] && continue
        up_only && net[actor, alter] == 1 && continue      # up-only period: no drops
        down_only && net[actor, alter] == 0 && continue    # down-only period: no additions
        act !== nothing && onemode && !act[alter] && continue
        k = work.n_candidates += 1
        work.alters[k] = alter
        work.probabilities[k] = if param_map === nothing
            compute_objective(oset, θ, state, data, actor, alter, variable)
        else
            _objective_and_contrib!(view(work.contributions, :, k), oset, θ,
                                    state, data, actor, alter, variable, n_rate)
        end
    end
    probs = work.probabilities
    max_obj = maximum(view(probs, 1:work.n_candidates))
    for k in 1:work.n_candidates
        probs[k] = exp(probs[k] - max_obj)
    end
    scale = sum(probs)
    probs ./= scale
    return work
end

# Compatibility helper returning owned outputs for callers needing them.
function _network_choice_probs_contribs(oset::ObjectiveEffectSet, θ::Vector{Float64},
                                        pm::ParameterMap, state::NetworkState,
                                        data::SienaData, actor::Int, variable::Symbol)
    work = MinistepWorkspace(size(state.networks[variable], 2), n_free_parameters(pm))
    compute_network_choice_probs!(work, oset, θ, state, data, actor, variable; param_map=pm)
    k = work.n_candidates
    return work.probabilities[1:k], work.alters[1:k], work.contributions[:, 1:k]
end

# As compute_behavior_choice_probs, but also returns the θ-gradient matrix.
function _behavior_choice_probs_contribs(oset::ObjectiveEffectSet, θ::Vector{Float64},
                                         pm::ParameterMap, state::NetworkState,
                                         data::SienaData, actor::Int, variable::Symbol)
    beh = state.behaviors[variable]
    dep = data.dependents[variable]::DependentBehavior
    current = beh[actor]
    n_free = n_free_parameters(pm)
    n_rate = n_free_rate_parameters(pm)

    if state.active !== nothing && !state.active[actor]
        return [1.0], [0], zeros(n_free, 1)   # inactive ego: no-change only
    end

    objectives = Float64[]
    valid_directions = Int[]
    cols = Vector{Float64}[]

    for dir in (-1, 0, 1)
        new_val = current + dir
        if new_val < dep.min_val || new_val > dep.max_val
            continue
        end
        # up-only period: no decrease; down-only period: no increase
        (dir < 0 && _up_only(dep, state.period)) && continue
        (dir > 0 && _down_only(dep, state.period)) && continue
        col = zeros(n_free)
        obj = dir == 0 ? 0.0 :
              _objective_and_contrib!(col, oset, θ, state, data, actor, dir,
                                      variable, n_rate)
        push!(objectives, obj)
        push!(valid_directions, dir)
        push!(cols, col)
    end

    if isempty(objectives)
        return [1.0], [0], zeros(n_free, 1)
    end

    max_obj = maximum(objectives)
    exp_obj = exp.(objectives .- max_obj)
    probs = exp_obj ./ sum(exp_obj)

    return probs, valid_directions, reduce(hcat, cols)
end

# Choice score for one executed ministep: gradient of the chosen candidate minus the
# probability-weighted gradient over the candidate set.
function _accumulate_choice_scores!(sacc::ScoreAccumulator, C::Matrix{Float64},
                                    probs::Vector{Float64}, chosen_idx::Int)
    for i in eachindex(sacc.scores)
        expected = 0.0
        for j in eachindex(probs)
            expected += C[i, j] * probs[j]
        end
        sacc.scores[i] += C[i, chosen_idx] - expected
    end
    return sacc
end

# Exposure (waiting-time / survival) part of the rate-parameter scores for one step:
# d/dρ_v of -λ_tot * exposure is -(Λ_v/ρ_v); for a non-basic rate parameter with
# score r_ki it is -Σ_i λ_{v,i} r_ki.
#
# For a pairwise decision rule (D.2, M.2, C.2) the ordered pair (i, j) gets the
# opportunity at rate λ_i λ_j, so the variable's total rate is
# Λ_v = Σ_i λ_i (S - λ_i) with S = Σ_i λ_i (`ego_weights[v][i] = λ_i (S - λ_i)`):
# d/dρ Λ_v = 2 Λ_v/ρ, and d/dα Λ_v = 2 Σ_i r_i λ_i (S - λ_i).
function _accumulate_rate_exposure_scores!(sacc::ScoreAccumulator, state::NetworkState,
                                           data::SienaData, variables::Vector{Symbol},
                                           actor_rates::Dict{Symbol, Vector{Float64}},
                                           var_totals::Vector{Float64},
                                           rate_params::Dict{Symbol, Float64},
                                           exposure::Float64,
                                           ego_weights::Union{Nothing,
                                               Dict{Symbol, Vector{Float64}}}=nothing)
    exposure <= 0.0 && return sacc
    for (idx, entry) in enumerate(sacc.pm.free)
        eff = entry.effect
        eff isa RateEffect || continue
        v = target_variable(eff)
        k = findfirst(==(v), variables)
        k === nothing && continue
        pair = ego_weights !== nothing && haskey(ego_weights, v)
        if eff isa BasicRateEffect
            eff.period == state.period || continue
            ρ = max(get(rate_params, v, 1.0), 1e-6)
            sacc.scores[idx] -= (pair ? 2.0 : 1.0) * exposure * var_totals[k] / ρ
        else
            rates = pair ? ego_weights[v] : actor_rates[v]
            total = 0.0
            for a in eachindex(rates)
                total += rates[a] * rate_score(eff, state, data, a)
            end
            sacc.scores[idx] -= (pair ? 2.0 : 1.0) * exposure * total
        end
    end
    return sacc
end

# Selection part of the rate-parameter scores when actor `actor` moves on
# `selected_var`: d/dρ_v log λ_{v,i} = 1/ρ_v; for a non-basic parameter it is r_ki.
# With a pairwise decision rule the selected pair (actor, partner) has rate
# λ_i λ_j, so both actors contribute.
function _accumulate_rate_selection_scores!(sacc::ScoreAccumulator, state::NetworkState,
                                            data::SienaData, selected_var::Symbol,
                                            ρ::Float64, actor::Int, partner::Int=0)
    for (idx, entry) in enumerate(sacc.pm.free)
        eff = entry.effect
        eff isa RateEffect || continue
        target_variable(eff) == selected_var || continue
        if eff isa BasicRateEffect
            eff.period == state.period || continue
            sacc.scores[idx] += (partner > 0 ? 2.0 : 1.0) / max(ρ, 1e-6)
        else
            sacc.scores[idx] += rate_score(eff, state, data, actor)
            partner > 0 && (sacc.scores[idx] += rate_score(eff, state, data, partner))
        end
    end
    return sacc
end

#==============================================================================#
# Mini-Step Execution
#==============================================================================#

"""
    execute_network_ministep!(state::NetworkState, effects,
                             θ::Vector{Float64}, data::SienaData,
                             actor::Int, variable::Symbol, rng::AbstractRNG;
                             scores::Union{Nothing, ScoreAccumulator}=nothing)

Execute a network mini-step for the given actor. Returns the chosen alter (0 for
no change). If `scores` is given, the choice score of the ministep is accumulated.

For an undirected network the chosen tie is toggled in both directions. Under the
default decision rule D.1 (RSiena's model type 2, the forcing model) ego's choice is
imposed on the alter. Under M.1 (`decision_rule=:M1`, RSiena's model type 3) a *new*
tie is created only if the alter confirms it, which it does with probability
``\\mathrm{logistic}(\\Delta_j)``, its own objective change for the tie; a refused
proposal leaves the network unchanged (and returns 0). The pairwise rules (D.2, M.2,
C.2) give the opportunity to a pair of actors: [`simulate_period!`](@ref) draws the
pair and handles them; this function refuses such a variable.
`effects` may be a `SienaEffects` table or a prebuilt [`ObjectiveEffectSet`](@ref).
"""
function execute_network_ministep!(state::NetworkState,
                                  effects::Union{SienaEffects, ObjectiveEffectSet},
                                  θ::Vector{Float64}, data::SienaData,
                                  actor::Int, variable::Symbol, rng::AbstractRNG;
                                  scores::Union{Nothing, ScoreAccumulator}=nothing,
                                  workspace::Union{Nothing, MinistepWorkspace}=nothing)
    oset = effects isa ObjectiveEffectSet ? effects : build_objective_set(effects)
    dep = data.dependents[variable]::DependentNetwork
    _is_pairwise(dep) && throw(ArgumentError(
        "network :$variable has the pairwise decision rule :$(dep.decision_rule): " *
        "the opportunity for change goes to a pair of actors, which " *
        "simulate_period! draws (see pair_change_probability)"))
    work = workspace === nothing ? MinistepWorkspace(size(state.networks[variable], 2),
                scores === nothing ? 0 : length(scores.scores)) : workspace
    compute_network_choice_probs!(work, oset, θ, state, data, actor, variable;
                                   param_map=scores === nothing ? nothing : scores.pm)
    probs, alters, C = work.probabilities, work.alters, work.contributions

    u = rand(rng)
    cumsum_p = 0.0
    chosen_idx = 1                # option 1 is the no-change option
    for i in eachindex(probs)
        cumsum_p += probs[i]
        if u <= cumsum_p
            chosen_idx = i
            break
        end
    end
    chosen_alter = alters[chosen_idx]

    scores === nothing || _accumulate_choice_scores!(scores, C, probs, chosen_idx)

    if chosen_alter > 0
        net = state.networks[variable]
        new_value = 1 - net[actor, chosen_alter]
        if dep.decision_rule === :M1 && new_value == 1
            # M.1 (RSiena model type 3, unilateral initiative and reciprocal
            # confirmation): the alter accepts the proposed tie with probability
            # logistic(its own objective change).
            if scores === nothing
                p = _logistic(compute_objective(oset, θ, state, data, chosen_alter,
                                                actor, variable))
                accepted = rand(rng) < p
            else
                g = view(C, :, 1)           # the choice score is already accumulated
                fill!(g, 0.0)
                p = _logistic(_objective_and_contrib!(
                    g, oset, θ, state, data, chosen_alter, actor, variable,
                    n_free_rate_parameters(scores.pm)))
                accepted = rand(rng) < p
                w = accepted ? 1.0 - p : -p
                for i in eachindex(scores.scores)
                    scores.scores[i] += w * g[i]
                end
            end
            accepted || return 0
        end
        net[actor, chosen_alter] = new_value
        # Undirected network: the tie is created or dissolved in both directions.
        _is_undirected(dep) && (net[chosen_alter, actor] = new_value)
    end

    return chosen_alter
end

@inline _logistic(x::Float64) = x >= 0 ? 1.0 / (1.0 + exp(-x)) : (e = exp(x); e / (1.0 + e))

# Whether the tie variable (i, j) may be changed in the current period: not the
# diagonal, not structurally determined, both actors present, and in the allowed
# direction of an up-only or down-only period.
function _pair_permitted(dep::DependentNetwork, state::NetworkState, net, i::Int, j::Int)
    i == j && return false
    smask = _structural_mask(dep, state.period)
    smask !== nothing && smask[i, j] && return false
    act = state.active
    act !== nothing && !(act[i] && act[j]) && return false
    _up_only(dep, state.period) && net[i, j] == 1 && return false
    _down_only(dep, state.period) && net[i, j] == 0 && return false
    return true
end

"""
    pair_change_probability(effects, θ, state, data, i, j, variable)

Probability that the tie `i–j` of an undirected network with a pairwise decision rule
changes when the ordered pair `(i, j)` gets the opportunity (Snijders & Pickup 2017;
RSiena model types 4–6). With ``\\Delta_i``, ``\\Delta_j`` the two actors' objective
changes for toggling the tie and ``p = \\mathrm{logistic}(\\Delta)``:

- D.2 (`:D2`, pairwise forcing): ``p_i`` — actor `i` decides alone;
- M.2 (`:M2`, pairwise mutual): ``p_i p_j`` to create the tie (both must agree),
  ``1 - (1 - p_i)(1 - p_j)`` to dissolve it (either may);
- C.2 (`:C2`, pairwise joint): ``\\mathrm{logistic}(\\Delta_i + \\Delta_j)``.

`θ` is the objective part of the parameter vector ([`objective_theta`](@ref)). A
tie that may not change (structurally determined, an absent actor, the wrong
direction in an up-only or down-only period) has probability 0.

# Example
```julia
using Siena
u1 = [0 1 0; 1 0 0; 0 0 0]; u2 = [0 1 1; 1 0 0; 1 0 0]
data = siena_data()
add_dependent!(data, DependentNetwork(:friends, [u1, u2]; directed=false, decision_rule=:M2))
effects = get_effects(data)                         # rate + degree (density)
state = initialize!(NetworkState(), data, 1)
pair_change_probability(effects, [-1.0], state, data, 1, 3, :friends)   # logistic(-1)^2
```
"""
function pair_change_probability(oset::ObjectiveEffectSet, θ::Vector{Float64},
                                 state::NetworkState, data::SienaData,
                                 i::Int, j::Int, variable::Symbol)
    dep = data.dependents[variable]::DependentNetwork
    _is_pairwise(dep) || throw(ArgumentError(
        "pair_change_probability needs an undirected network with a pairwise " *
        "decision rule (:D2, :M2 or :C2); :$variable has :$(dep.decision_rule)"))
    net = state.networks[variable]
    _pair_permitted(dep, state, net, i, j) || return 0.0
    a_i = compute_objective(oset, θ, state, data, i, j, variable)
    a_j = compute_objective(oset, θ, state, data, j, i, variable)
    return _pair_probability(dep.decision_rule, net[i, j] == 0, a_i, a_j)
end

pair_change_probability(effects::SienaEffects, θ::Vector{Float64}, state::NetworkState,
                        data::SienaData, i::Int, j::Int, variable::Symbol) =
    pair_change_probability(build_objective_set(effects), θ, state, data, i, j, variable)

function _pair_probability(rule::Symbol, creating::Bool, a_i::Float64, a_j::Float64)
    rule === :D2 && return _logistic(a_i)
    rule === :C2 && return _logistic(a_i + a_j)
    p_i = _logistic(a_i); p_j = _logistic(a_j)
    return creating ? p_i * p_j : p_i + p_j - p_i * p_j
end

# One opportunity for the ordered pair (ego, alter) of a pairwise undirected network.
# Returns `alter` when the tie changed and 0 otherwise. With `scores`, the score of
# the accept/reject outcome is accumulated (the derivative of its log-probability
# with respect to the free objective parameters).
function _execute_pair_ministep!(state::NetworkState, oset::ObjectiveEffectSet,
                                 θ::Vector{Float64}, data::SienaData, ego::Int,
                                 alter::Int, variable::Symbol, rng::AbstractRNG;
                                 scores::Union{Nothing, ScoreAccumulator}=nothing,
                                 workspace::Union{Nothing, MinistepWorkspace}=nothing)
    dep = data.dependents[variable]::DependentNetwork
    net = state.networks[variable]
    _pair_permitted(dep, state, net, ego, alter) || return 0
    rule = dep.decision_rule
    creating = net[ego, alter] == 0
    if scores === nothing
        a_i = compute_objective(oset, θ, state, data, ego, alter, variable)
        a_j = rule === :D2 ? 0.0 :
              compute_objective(oset, θ, state, data, alter, ego, variable)
        accepted = rand(rng) < _pair_probability(rule, creating, a_i, a_j)
    else
        C = (workspace === nothing ?
             MinistepWorkspace(size(net, 2), length(scores.scores)) : workspace).contributions
        g_i = view(C, :, 1); g_j = view(C, :, 2)
        fill!(g_i, 0.0); fill!(g_j, 0.0)
        n_rate = n_free_rate_parameters(scores.pm)
        a_i = _objective_and_contrib!(g_i, oset, θ, state, data, ego, alter, variable,
                                      n_rate)
        a_j = rule === :D2 ? 0.0 :
              _objective_and_contrib!(g_j, oset, θ, state, data, alter, ego, variable,
                                      n_rate)
        p = _pair_probability(rule, creating, a_i, a_j)
        accepted = rand(rng) < p
        # d log P(outcome) / dθ = w_i g_i + w_j g_j
        w_i = 0.0; w_j = 0.0
        if rule === :D2
            w_i = accepted ? 1.0 - p : -p
        elseif rule === :C2
            w_i = w_j = accepted ? 1.0 - p : -p
        else
            p_i = _logistic(a_i); p_j = _logistic(a_j)
            if creating                      # P = p_i p_j
                if accepted
                    w_i = 1.0 - p_i; w_j = 1.0 - p_j
                else
                    f = -p / max(1.0 - p, 1e-300)
                    w_i = f * (1.0 - p_i); w_j = f * (1.0 - p_j)
                end
            else                             # P = 1 - (1 - p_i)(1 - p_j)
                if accepted
                    f = (1.0 - p_i) * (1.0 - p_j) / max(p, 1e-300)
                    w_i = f * p_i; w_j = f * p_j
                else
                    w_i = -p_i; w_j = -p_j
                end
            end
        end
        for k in eachindex(scores.scores)
            scores.scores[k] += w_i * g_i[k] + w_j * g_j[k]
        end
    end
    accepted || return 0
    new_value = 1 - net[ego, alter]
    net[ego, alter] = new_value
    net[alter, ego] = new_value
    return alter
end

"""
    execute_behavior_ministep!(state::NetworkState, effects,
                              θ::Vector{Float64}, data::SienaData,
                              actor::Int, variable::Symbol, rng::AbstractRNG;
                              scores::Union{Nothing, ScoreAccumulator}=nothing)

Execute a behavior mini-step for the given actor. Returns the chosen direction.
If `scores` is given, the choice score of the ministep is accumulated.
`effects` may be a `SienaEffects` table or a prebuilt [`ObjectiveEffectSet`](@ref).
"""
function execute_behavior_ministep!(state::NetworkState,
                                   effects::Union{SienaEffects, ObjectiveEffectSet},
                                   θ::Vector{Float64}, data::SienaData,
                                   actor::Int, variable::Symbol, rng::AbstractRNG;
                                   scores::Union{Nothing, ScoreAccumulator}=nothing)
    oset = effects isa ObjectiveEffectSet ? effects : build_objective_set(effects)
    if scores === nothing
        probs, directions = compute_behavior_choice_probs(oset, θ, state, data,
                                                          actor, variable)
        C = nothing
    else
        probs, directions, C = _behavior_choice_probs_contribs(oset, θ, scores.pm,
                                                               state, data, actor,
                                                               variable)
    end

    u = rand(rng)
    cumsum_p = 0.0
    chosen_idx = findfirst(==(0), directions)   # fall back to the no-change option
    for i in eachindex(probs)
        cumsum_p += probs[i]
        if u <= cumsum_p
            chosen_idx = i
            break
        end
    end
    chosen_dir = directions[chosen_idx]

    scores === nothing || _accumulate_choice_scores!(scores, C, probs, chosen_idx)

    if chosen_dir != 0
        state.behaviors[variable][actor] += chosen_dir
    end

    return chosen_dir
end

#==============================================================================#
# Period Simulation
#==============================================================================#

"""
    SimulationResult

Result of simulating a period.

# Fields
- `final_state::NetworkState`: snapshot of the state at the end of the period
- `n_network_changes::Dict{Symbol, Int}`: number of tie changes per network
- `n_behavior_changes::Dict{Symbol, Int}`: number of behavior changes per behavior
# Example
```julia
using Siena
w1 = [0 1 0; 0 0 1; 1 0 0]
w2 = [0 1 1; 0 0 1; 0 0 0]
data = siena_data()
add_dependent!(data, DependentNetwork(:advice, [w1, w2]))
effects = get_effects(data)
include_effects!(effects, :advice, [:outdegree, :recip])
state, periods = simulate_saom(data, effects, [2.0, -1.0, 0.5]; rng=Siena.Random.Xoshiro(1))
periods[1] isa SimulationResult, periods[1].n_network_changes[:advice]
```
"""
struct SimulationResult
    final_state::NetworkState
    n_network_changes::Dict{Symbol, Int}
    n_behavior_changes::Dict{Symbol, Int}
end

_n_variable_actors(state::NetworkState, data::SienaData, variable::Symbol) =
    data.dependents[variable] isa DependentNetwork ?
        size(state.networks[variable], 1) : length(state.behaviors[variable])

# Per-actor rates for one dependent variable. Actors absent in the current
# period (composition change) get rate 0: they take no ministeps.
function _variable_actor_rates!(rates::Vector{Float64}, state::NetworkState,
                                data::SienaData, variable::Symbol, λ_basic::Float64,
                                nb_entries::Vector{EffectEntry}, nb_θ::Vector{Float64})
    n = _n_variable_actors(state, data, variable)
    resize!(rates, n)
    if isempty(nb_entries)
        fill!(rates, λ_basic)
    else
        for i in 1:n
            rates[i] = actor_rate(λ_basic, nb_entries, nb_θ, state, data, i)
        end
    end
    act = state.active
    if act !== nothing
        for i in 1:min(n, length(act))
            act[i] || (rates[i] = 0.0)
        end
    end
    return rates
end

function _sample_categorical(rng::AbstractRNG, weights::Vector{Float64}, total::Float64)
    u = rand(rng) * total
    acc = 0.0
    for i in eachindex(weights)
        acc += weights[i]
        u <= acc && return i
    end
    return length(weights)
end

"""
    simulate_period!(state::NetworkState, effects,
                    θ_obj::Vector{Float64}, rate_params::Dict{Symbol, Float64},
                    data::SienaData, rng::AbstractRNG; kwargs...)

Simulate one period of network/behavior dynamics over the unit time interval.

# Arguments
- `effects`: a `SienaEffects` table or a prebuilt [`ObjectiveEffectSet`](@ref)
  ([`simulate_saom`](@ref) builds the set once and reuses it across periods)
- `θ_obj`: objective-function parameters (see [`objective_theta`](@ref))
- `rate_params`: basic rate ``\\rho`` per dependent variable for this period
- `nonbasic_rates`: optional `Dict(variable => (entries, values))` of non-basic rate
  effect entries and their parameters
- `conditional`/`target_changes`: if `conditional=true`, simulate until each
  variable in `target_changes` has reached the target *distance* from its
  period-start state (network: Hamming distance; behavior: L1 distance), instead
  of until time 1 — RSiena's conditional simulation
- `variables`: the dependent variables that take ministeps (`nothing`, the default:
  all of them). Variables left out are *frozen*: they keep their period-start values
  for the whole period, but stay in `state` and remain readable by the effects of the
  simulated variables. This is how `SienaAlgorithm`'s `model_type` restricts the
  model (see [`simulated_variables`](@ref))
- `max_steps`: safety cap on the number of ministeps
- `scores`: optional [`ScoreAccumulator`](@ref) collecting the score function of the
  simulated trajectory (unconditional simulation only)

Per-actor rates are cached between ministeps: a variable's rates are recomputed only
after a ministep actually changed the state, and only for variables whose rate
function is state-dependent (i.e. with non-basic rate effects). Variables with only
a basic rate have constant rates that are computed once per period.
# Example
```julia
using Siena
w1 = [0 1 0; 0 0 1; 1 0 0]
w2 = [0 1 1; 0 0 1; 0 0 0]
data = siena_data()
add_dependent!(data, DependentNetwork(:advice, [w1, w2]))
effects = get_effects(data)
include_effects!(effects, :advice, [:outdegree, :recip])
state = initialize!(NetworkState(), data, 1)
oset = build_objective_set(effects)
res = simulate_period!(state, oset, [-1.0, 0.5], Dict(:advice => 2.0), data,
                       Siena.Random.Xoshiro(3))
res.n_network_changes[:advice]
```
"""
function simulate_period!(state::NetworkState,
                         effects::Union{SienaEffects, ObjectiveEffectSet},
                         θ_obj::Vector{Float64}, rate_params::Dict{Symbol, Float64},
                         data::SienaData, rng::AbstractRNG;
                         nonbasic_rates::Dict{Symbol, Tuple{Vector{EffectEntry}, Vector{Float64}}} =
                             Dict{Symbol, Tuple{Vector{EffectEntry}, Vector{Float64}}}(),
                         conditional::Bool=false,
                         target_changes::Union{Nothing, Dict{Symbol, Int}}=nothing,
                         variables::Union{Nothing, Vector{Symbol}}=nothing,
                         max_steps::Int=100_000,
                         scores::Union{Nothing, ScoreAccumulator}=nothing)

    oset = effects isa ObjectiveEffectSet ? effects : build_objective_set(effects)

    # One buffer per variable and simulation; no choice arrays per ministep.
    workspaces = Dict(v => MinistepWorkspace(size(state.networks[v], 2),
                            scores === nothing ? 0 : length(scores.scores))
                      for (v, dep) in data.dependents if dep isa DependentNetwork)

    n_network_changes = Dict{Symbol, Int}()
    n_behavior_changes = Dict{Symbol, Int}()
    for (name, dep) in data.dependents
        if dep isa DependentNetwork
            n_network_changes[name] = 0
        else
            n_behavior_changes[name] = 0
        end
    end

    # The simulated variables: only these take ministeps and only their rate
    # machinery (per-actor rates, totals, the categorical variable draw) is built.
    # Frozen variables stay in `state` untouched and readable.
    vars = if variables === nothing
        collect(keys(data.dependents))
    else
        isempty(variables) &&
            throw(ArgumentError("no dependent variable to simulate"))
        for v in variables
            haskey(data.dependents, v) ||
                throw(ArgumentError("unknown dependent variable :$v"))
        end
        variables
    end
    empty_entries = (EffectEntry[], Float64[])
    actor_rates = Dict(v => Float64[] for v in vars)
    var_totals = zeros(length(vars))
    # Rate caching: a variable's per-actor rates depend on the state only through
    # its non-basic rate effects. `dirty[k]` marks variables whose cached rates
    # must be recomputed; state-independent variables are computed once and stay
    # cached for the whole period.
    state_dependent = [!isempty(get(nonbasic_rates, v, empty_entries)[1])
                       for v in vars]
    dirty = trues(length(vars))
    # Pairwise decision rules (undirected D.2, M.2, C.2): the ordered pair (i, j)
    # gets the opportunity at rate λ_i λ_j. Ego is drawn with weight
    # λ_i (S - λ_i), S = Σ λ, and the partner with weight λ_j among the others.
    pairwise = [_is_pairwise(data.dependents[v]) for v in vars]
    ego_weights = any(pairwise) ?
        Dict(v => Float64[] for (k, v) in enumerate(vars) if pairwise[k]) : nothing
    var_sums = zeros(length(vars))

    # Conditional simulation (RSiena): track the distance of each conditioned
    # variable from its period-start state incrementally, and stop once every
    # target distance is reached (a toggle towards the start state decreases
    # the distance, so this is not a plain change count).
    cond_start_nets = Dict{Symbol, Matrix{Int8}}()
    cond_start_behs = Dict{Symbol, Vector{Int}}()
    cond_dist = Dict{Symbol, Int}()
    cond_done = false
    if conditional
        target_changes === nothing &&
            throw(ArgumentError("conditional simulation requires target_changes"))
        for name in keys(target_changes)
            if data.dependents[name] isa DependentNetwork
                cond_start_nets[name] = copy(state.networks[name].m)
            else
                cond_start_behs[name] = copy(state.behaviors[name])
            end
            cond_dist[name] = 0
        end
        cond_done = all(t <= 0 for t in values(target_changes))
    end

    step = 0
    while step < max_steps
        conditional && cond_done && break
        step += 1

        # Per-actor rates for every variable (cached; recomputed only when dirty)
        total_rate = 0.0
        for (k, v) in enumerate(vars)
            if dirty[k]
                λ = get(rate_params, v, 1.0)
                nb_entries, nb_θ = get(nonbasic_rates, v, empty_entries)
                rates = _variable_actor_rates!(actor_rates[v], state, data, v, λ,
                                               nb_entries, nb_θ)
                var_totals[k] = sum(rates)
                if pairwise[k]
                    S = var_sums[k] = var_totals[k]
                    w = resize!(ego_weights[v], length(rates))
                    tot = 0.0
                    for a in eachindex(rates)
                        w[a] = rates[a] * (S - rates[a])
                        tot += w[a]
                    end
                    var_totals[k] = tot
                end
                dirty[k] = false
            end
            total_rate += var_totals[k]
        end

        total_rate <= 0 && break

        # Waiting time
        dt = sample_waiting_time(total_rate, rng)
        t_before = state.time
        state.time += dt
        ended = !conditional && state.time >= 1.0
        if scores !== nothing
            # Exposure term of the rate scores: full waiting time for a completed
            # jump, censored at the end of the unit period otherwise.
            exposure = ended ? max(1.0 - t_before, 0.0) : dt
            _accumulate_rate_exposure_scores!(scores, state, data, vars,
                                              actor_rates, var_totals, rate_params,
                                              exposure, ego_weights)
        end
        ended && break

        # Which variable changes, and which actor moves
        k = _sample_categorical(rng, var_totals, total_rate)
        selected_var = vars[k]
        partner = 0
        if pairwise[k]
            rates = actor_rates[selected_var]
            actor = _sample_categorical(rng, ego_weights[selected_var], var_totals[k])
            u = rand(rng) * (var_sums[k] - rates[actor])
            acc = 0.0
            for a in eachindex(rates)
                a == actor && continue
                partner = a
                acc += rates[a]
                u <= acc && break
            end
        else
            actor = _sample_categorical(rng, actor_rates[selected_var], var_totals[k])
        end

        scores === nothing ||
            _accumulate_rate_selection_scores!(scores, state, data, selected_var,
                                               get(rate_params, selected_var, 1.0),
                                               actor, partner)

        dep = data.dependents[selected_var]
        state_changed = false
        if dep isa DependentNetwork
            change = if pairwise[k]
                _execute_pair_ministep!(state, oset, θ_obj, data, actor, partner,
                                        selected_var, rng; scores=scores,
                                        workspace=workspaces[selected_var])
            else
                execute_network_ministep!(state, oset, θ_obj, data, actor,
                                          selected_var, rng; scores=scores,
                                          workspace=workspaces[selected_var])
            end
            if change > 0
                n_network_changes[selected_var] += 1
                state_changed = true
            end
        else
            change = execute_behavior_ministep!(state, oset, θ_obj, data, actor,
                                                selected_var, rng; scores=scores)
            if change != 0
                n_behavior_changes[selected_var] += 1
                state_changed = true
            end
        end

        # Invalidate cached rates of state-dependent variables after a real change
        if state_changed
            for k2 in eachindex(dirty)
                state_dependent[k2] && (dirty[k2] = true)
            end
        end

        # Conditional termination: update the conditioned variable's distance
        # from the period-start state and stop once every target is reached
        if conditional && state_changed && haskey(cond_dist, selected_var)
            if dep isa DependentNetwork
                start_val = Int(cond_start_nets[selected_var][actor, change])
                new_val = state.networks[selected_var][actor, change]
                # An undirected toggle changes two entries of the matrix (RSiena
                # counts symmetric changes in steps of two, like the target).
                step_size = _is_undirected(dep) ? 2 : 1
                cond_dist[selected_var] += new_val == start_val ? -step_size : step_size
            else
                start_val = cond_start_behs[selected_var][actor]
                new_val = state.behaviors[selected_var][actor]
                cond_dist[selected_var] +=
                    abs(new_val - start_val) - abs(new_val - change - start_val)
            end
            cond_done = all(cond_dist[name] >= target
                            for (name, target) in target_changes)
            cond_done && break
        end
    end

    step >= max_steps &&
        @warn "simulate_period! hit the max_steps limit ($max_steps); period may be incomplete"

    return SimulationResult(snapshot(state), n_network_changes, n_behavior_changes)
end

#==============================================================================#
# Full Simulation
#==============================================================================#

"""
    simulate_saom(data::SienaData, effects::SienaEffects, θ::Vector{Float64};
                 rng::AbstractRNG=Random.default_rng())

Simulate the SAOM across all periods. `θ` is the **full** free-parameter vector
(rate parameters first, then objective parameters — see [`build_param_map`](@ref)).

Each period starts from the corresponding *observed* wave (as in unconditional
Method-of-Moments estimation), so per-period results are conditionally independent
given the data.

Returns `(final_state, results::Vector{SimulationResult})` with one result per period.

If `scores` is given, the score function of the simulated trajectory is accumulated
across all periods (see [`ScoreAccumulator`](@ref)).

If `condvar` is given, every period is simulated *conditionally* on the observed
amount of change of that dependent variable (RSiena's conditional simulation): the
period runs until the variable's distance from the period-start observation reaches
`cond_targets[period]` instead of until time 1. Scores can be accumulated in either
mode (see [`ScoreAccumulator`](@ref)).

The model is checked against the data first ([`validate_effects`](@ref)); the
estimator, which simulates thousands of times, passes `validate=false` after
checking once.

# Example
```julia
using Siena, Random
w1 = [0 1 0; 0 0 1; 1 0 0]; w2 = [0 1 1; 0 0 1; 0 0 0]
data = siena_data()
add_dependent!(data, DependentNetwork(:advice, [w1, w2]))
effects = get_effects(data)
include_effects!(effects, :advice, [:outdegree, :recip])
state, periods = simulate_saom(data, effects, [2.0, -1.0, 0.5]; rng=MersenneTwister(1))
size(state.networks[:advice])          # (3, 3)
```

`variables` restricts the ministeps to a subset of the dependent variables (the
`model_type` restriction, see [`simulated_variables`](@ref)); the others are frozen at
their period-start values but stay readable. `θ` must then be the parameter vector of
the *restricted* effects (see [`restrict_effects`](@ref)).
"""
function simulate_saom(data::SienaData, effects::SienaEffects, θ::Vector{Float64};
                      rng::AbstractRNG=Random.default_rng(),
                      scores::Union{Nothing, ScoreAccumulator}=nothing,
                      condvar::Union{Symbol, Nothing}=nothing,
                      cond_targets::Union{Nothing, Vector{Int}}=nothing,
                      variables::Union{Nothing, Vector{Symbol}}=nothing,
                      validate::Bool=true)
    data.n_waves >= 2 ||
        throw(ArgumentError("simulate_saom requires at least 2 observation waves"))
    validate && validate_effects(data, effects)
    if variables !== nothing && condvar !== nothing && condvar ∉ variables
        throw(ArgumentError("the conditioning variable :$condvar is not simulated " *
                            "(it is frozen by the model_type restriction)"))
    end
    if condvar !== nothing
        haskey(data.dependents, condvar) ||
            throw(ArgumentError("unknown conditioning variable :$condvar"))
        (cond_targets !== nothing && length(cond_targets) == data.n_waves - 1) ||
            throw(ArgumentError("cond_targets must give one target distance per period"))
    end
    r = rng

    pm = build_param_map(effects)
    θ_obj = objective_theta(pm, θ)
    # Build the tuple-backed objective set once; every ministep of every period
    # reuses it (statically dispatched contribution calls, no per-step filtering).
    oset = build_objective_set(effects)

    state = NetworkState()
    all_results = SimulationResult[]
    for period in 1:(data.n_waves - 1)
        before = scores === nothing ? nothing : copy(scores.scores)
        initialize!(state, data, period)
        rate_params = Dict{Symbol, Float64}()
        nonbasic = Dict{Symbol, Tuple{Vector{EffectEntry}, Vector{Float64}}}()
        for name in keys(data.dependents)
            rate_params[name] = basic_rate(pm, θ, name, period)
            nonbasic[name] = _nonbasic_rates(pm, θ, name)
        end
        if condvar === nothing
            result = simulate_period!(state, oset, θ_obj, rate_params, data, r;
                                      nonbasic_rates=nonbasic, scores=scores,
                                      variables=variables)
        else
            result = simulate_period!(state, oset, θ_obj, rate_params, data, r;
                                      nonbasic_rates=nonbasic, conditional=true,
                                      target_changes=Dict(condvar =>
                                                          cond_targets[period]),
                                      variables=variables, scores=scores)
        end
        # Per-period scores: the derivative estimator pairs each period's
        # statistics with that period's score only (RSiena), which removes the
        # cross-period terms that are zero in expectation but add noise.
        scores === nothing || push!(scores.period_scores, scores.scores .- before)
        push!(all_results, result)
    end

    return state, all_results
end
