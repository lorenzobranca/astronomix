"""
Configuration and parameter containers for the chemistry module.

Defines the integer tags selecting the stiff ODE solver and the NamedTuples that
carry the reaction network (split into a static structure and dynamic array
leaves, following the neural-network cooling pattern), the unit-conversion
factors between astronomix code units and the CGS units carbox expects, and the
per-network physical parameters.
"""

# typing
from typing import Any, NamedTuple, Tuple, Union
from types import NoneType
from jaxtyping import PyTree

# jax
import jax.numpy as jnp

# Stiff-solver tags (select which Diffrax solver integrates the network). Only
# Kvaerno5 is wired up for now; the others leave room to switch without changing
# the container layout.
KVAERNO5 = 1
DOPRI5 = 2
TSIT5 = 3
# Neural emulator of the per-cell operator (species, T, dt) -> (species, T); see
# ``_chemistry._emulate_single_cell`` and ``setup_helpers.attach_emulator``.
EMULATOR = 4


class ChemistryConfig(NamedTuple):
    """Top-level chemistry configuration.

    Every field must be hashable because the simulation configuration is passed
    as a static argument to the jitted update. The number of species and their
    order are needed at registry-build time to allocate the contiguous species
    block in the state array. The reaction network itself is deliberately *not*
    stored here: a carbox ``JNetwork`` holds a Python list of reactions and is
    therefore unhashable, so it lives in ``ChemistryParams`` (a dynamic argument)
    instead.

    Attributes:
        chemistry: Master switch for the chemistry module.
        number_of_chemical_species: Length of the species block in the state.
        species_names: Species ordering, matching both the state block and the
            carbox network's ``species`` list.
        number_of_reactions: Number of reactions in the network (length of the
            rate-modifier vectors).
        solver: Stiff-solver tag (see the module-level constants).
        max_steps: Maximum internal Diffrax steps per cell per hydro step.
        reaction_chunk_size: When positive and smaller than the number of grid
            cells, react the grid in sequential chunks of this many cells
            (``jax.lax.map`` with this ``batch_size``) instead of a single
            ``vmap`` over the whole grid. Each chunk is still vmapped internally,
            so throughput is preserved once a chunk saturates the device, but the
            stiff-solver working set is bounded to one chunk rather than the whole
            grid. The per-cell solves are independent, so the result is identical
            to the unchunked path; this only bounds peak memory. Zero (the
            default) reacts the whole grid at once (original behaviour).
        thermochemistry: When True, the temperature is evolved together with the
            abundances (heating/cooling feedback) and written back into the
            pressure field. When False the species react at a fixed temperature
            and the energy field is left untouched.
        hydrogen_index: Position of atomic H in the species block, or -1 if the
            network has no such species. Resolved once from ``species_names``;
            the thermochemistry terms that reference a missing species contribute
            zero.
        molecular_hydrogen_index: Position of H2, or -1.
        electron_index: Position of the electron (E), or -1.
        atomic_oxygen_index: Position of atomic O, or -1.
        ionized_hydrogen_index: Position of H+, or -1 (H2-H+ cooling collider).
        helium_index: Position of He, or -1 (H2-He cooling collider).
        ionized_carbon_index: Position of C+, or -1 ([C II] 158 um cooling).
        co_cooling: When True, add tabulated CO rotational-line cooling
            (Neufeld & Kaufman 1993). Requires the table in ``ChemistryParams``.
        carbon_monoxide_index: Position of CO, or -1 (CO cooling).
    """

    chemistry: bool = False
    number_of_chemical_species: int = 0
    species_names: Tuple[str, ...] = ()
    number_of_reactions: int = 0
    solver: int = KVAERNO5
    max_steps: int = 4096
    reaction_chunk_size: int = 0

    # thermochemistry (chemistry-driven heating/cooling of the energy field)
    thermochemistry: bool = False
    hydrogen_index: int = -1
    molecular_hydrogen_index: int = -1
    electron_index: int = -1
    atomic_oxygen_index: int = -1
    ionized_hydrogen_index: int = -1
    helium_index: int = -1
    ionized_carbon_index: int = -1
    co_cooling: bool = False
    carbon_monoxide_index: int = -1
    # Chemistry sub-cycling: react only once the hydro time accumulated since the
    # last reaction reaches this many code time units (and at the end of every
    # integration call), so the per-cell operator takes one long step instead of
    # several short ones. 0 = react every hydro step (Lie-Trotter as before). The
    # accumulated dt is what the operator (stiff solve or emulator) is asked to
    # advance; the species are advected by the hydro in between as usual. Meant
    # for the emulator, whose rollout error grows with the number of calls rather
    # than with the elapsed time, and to give a fine-CFL run the chemistry step of
    # a coarser one (e.g. 0.1 code units, the validated 160^3 dt_max, at 256^3).
    chemistry_step_target: float = 0.0
    # Density gate for the sub-cycling: cells at or above this hydrogen nuclei
    # density [cm^-3] react EVERY hydro step with the hydro dt (their cooling time
    # is short and the hydro cannot take a long chemistry step: at 256^3 a 2-3 step
    # chemistry step drove hundreds of dense cells non-finite), while the cells
    # below it react on the accumulated clock. 0 = no gate (every cell on the clock).
    chemistry_subcycle_density_threshold_cgs: float = 0.0
    # Temperature gate (with the density gate): cells at or above this temperature
    # [K] are treated like the dense cells - they react every hydro step, and in
    # the stiff-core hybrid they are re-solved by the stiff network. Motivation
    # (2026-09-29): behind the collision shock the void gas is heated to 1e3-1e4 K
    # and must cool within a hydro step; on the accumulated clock the emulator
    # under-cools it and the shocked void settles at ~2000 K instead of ~450 K.
    # 0 = off.
    chemistry_subcycle_temperature_threshold_kelvin: float = 0.0
    # With the density gate, apply the reaction in this many passes of dt/n per
    # call (Lie splitting of the chemistry step itself). Lets the diffuse gas take
    # an accumulated step longer than the emulator's training time grid (v3 ends
    # at 3e11 s = 0.11 code units): e.g. a 0.18 code-unit accumulated step as two
    # passes of 0.09. Dense cells pay the same n passes of their hydro dt / n.
    chemistry_call_splits: int = 1
    # --- consistent advection of the species ---
    # The finite-volume scheme limits the slope of every species on its own, so
    # the slopes of the species that share an element need not add up to the
    # slope of the element. The atoms of an element (and the net charge) of a cell
    # then drift away from the gas they belong to, although their totals over the
    # grid are conserved. With this switch the limited slopes of the species are
    # corrected in every cell so that each linear combination listed below is
    # advected exactly as a passive scalar of its own (see
    # ``reconstruction._make_species_gradients_consistent``). False = the slopes
    # are left as the limiter returns them (original behaviour).
    consistent_advection: bool = False
    # One tuple per conserved linear combination of the species (an element, the
    # net charge), each holding one coefficient per species in the order of
    # ``species_names``: the number of atoms of the element in the species, or its
    # charge. Static (hashable) because the coefficients are constants of the
    # compiled update. Filled by ``setup_helpers.enable_consistent_advection``.
    advection_conserved_combinations: Tuple[Tuple[float, ...], ...] = ()
    # With the per-step hard floor of the density, scale the species of a floored
    # cell with its density, so that the gas the floor adds has the composition of
    # the cell. False = the floor raises the density only (original behaviour),
    # which leaves a floored cell with fewer nuclei than its density implies.
    # The same switch acts on the reset of a non-finite cell to the floor state
    # (thermochemistry runs): the cell then gets the composition it had at the
    # start of the step instead of no species.
    species_follow_density_floor: bool = False
    # --- neural emulator (solver == EMULATOR) ---
    # "fcnn": one dense network on [state, tau, log10 nH] (CODES FullyConnected).
    # "multionet": a branch net on [state, log10 nH] and a trunk net on [tau] whose
    # outputs are split per quantity and dotted (CODES MultiONet).
    emulator_architecture: str = "fcnn"
    emulator_activation: str = "softplus"
    emulator_residual: bool = True
    # After the emulator step, rescale the H-bearing species to the cell's
    # hydrogen-nuclei budget and reset electrons to charge neutrality.
    emulator_project_conservation: bool = True
    # Guards against off-manifold runaway (an emulator is unbounded where it was
    # not trained): clip standardised inputs to +-this many sigma, and cap the
    # per-step change of log10 species fractions and of log10 T (dex; 0 = off).
    # Species are bounded by the per-element projection (a species can never
    # exceed its element's budget), so the species cap is off by default; the
    # stiff solve itself moves species by up to ~6 dex and T by up to ~2.6 dex in
    # one hydro step in hot dense gas, so the T cap only stops the absurd.
    emulator_input_clip_sigma: float = 5.0
    emulator_max_log_change: float = 0.0
    emulator_max_log_temperature_change: float = 3.0
    # Training-domain guard: a cell whose log10 n_H or log10 T lies more than this
    # many dex outside the range the emulator was trained on (emulator_domain_* in
    # the params, written by the exporter from the training set) is left unchanged
    # instead of being extrapolated. Negative = guard off.
    emulator_domain_margin_dex: float = 0.1
    # --- second emulator for the dense gas (emulator_dense_threshold_cgs > 0) ---
    # Cells at or above this hydrogen-nuclei density [cm^-3] are advanced by the
    # "dense" emulator leaves (emulator_dense_* in the params, see
    # ``attach_emulator(dense_emulator_npz_path=...)``) instead of the main ones.
    # Both nets are evaluated for every cell and the result selected per cell, so
    # the emulator costs two forward passes. Meant to pair a short-time-grid model
    # that resolves a single hydro step in the cores (where the chemistry reacts
    # every step) with a long-grid model for the gated diffuse gas: a model trained
    # on a 1e13 s grid freezes at an 8e10 s call, one trained to 3e11 s cannot take
    # the 1e12 s diffuse step (CONTEXT.md 2026-09-22). 0 = one emulator everywhere.
    emulator_dense_threshold_cgs: float = 0.0
    emulator_dense_architecture: str = "fcnn"
    emulator_dense_activation: str = "softplus"
    emulator_dense_residual: bool = True
    # Stiff-core hybrid (solver == EMULATOR with the density gate): the cells at or
    # above chemistry_subcycle_density_threshold_cgs are advanced by the STIFF
    # network solve instead of the emulator, up to this many cells per device per
    # call (a fixed capacity keeps the gather/scatter jit-able; cells beyond it keep
    # the emulator result). The cores are ~0.5% of a 256^3 grid, so exact core
    # chemistry costs a small fraction of the full stiff run. 0 = off.
    stiff_core_capacity: int = 0
    # Due-cell gather for the emulator under the density gate (2026-11-09): on the
    # steps where only the gated cells react, gather them (up to this many per
    # device per call) before the network evaluation instead of evaluating every
    # cell and masking. 0 = evaluate every cell (the earlier behaviour). Exact.
    emulator_due_capacity: int = 0
    # With the stiff-core hybrid: also re-solve the cells OUTSIDE the emulator's
    # training domain (which the domain guard would otherwise freeze) with the
    # stiff network. 2026-09-29: the density-floor / shocked void carries 10-35% of
    # the density hydrogen in its species, i.e. species n_H ~ 0.3-1 cm^-3, below the
    # pool of every emulator; frozen, it never cools behind the collision shock.
    stiff_outside_domain: bool = False
    # Ionisation gate (with the density gate / stiff-core hybrid): cells at or above
    # stiff_ionised_nh_cgs whose electron fraction x_e = n_e/n_H is at or above
    # stiff_ionised_xe are treated like the cores (react every step; in the hybrid,
    # solved by the stiff network). 2026-10-06: the emulator does not recombine
    # over-ionised post-shock gas at 10-100 cm^-3 (truth -0.1..-1.4 dex per call,
    # emulator ~0), and the warm ionised layer is advected into the cores. In the
    # implicit reference no cell at n_H >= 10 cm^-3 ever exceeds x_e = 1.1e-4
    # (99.9th percentile 8.5e-5 x X_H), so a gate at 2e-4 flags emulator errors only.
    # 0 = off.
    stiff_ionised_xe: float = 0.0
    stiff_ionised_nh_cgs: float = 10.0
    # Stiff-core solver (2026-10-12): "diffrax" = the vmapped Kvaerno5 of _advance_single_cell; "warp" = the fused
    # per-cell Rosenbrock23 Warp kernel of _warp_stiff.py, 9-13x faster on the cores at the same tolerance. The kernel
    # closes over the concrete chemistry parameters, so it is built at set-up time (make_vector_field +
    # build_fused_core_solver) and carried here as a static callable.
    stiff_core_solver: str = "diffrax"
    stiff_core_fn: Any = None


class ChemistryParams(NamedTuple):
    """Runtime chemistry parameters (differentiable leaves).

    Bundles the network's array leaves, the code-unit <-> CGS conversion factors,
    the physical parameters the rate expressions read, and the per-reaction rate
    modifiers.

    Attributes:
        network: The carbox reaction network (``JNetwork``). It is an Equinox
            module — a JAX pytree of arrays plus structure — so it rides here as
            a dynamic argument and stays differentiable in its rate constants.
        hydrogen_mass_fraction: Hydrogen mass fraction X, used for the mean
            molecular weight in the pressure-to-temperature conversion.
        metal_mass_fraction: Metal mass fraction Z, used likewise.
        number_density_unit_cgs: Number density [cm^-3] per code number-density
            unit; converts species and hydrogen densities into CGS.
        temperature_unit_kelvin: Kelvin per code (rescaled) temperature unit.
        time_unit_seconds: Seconds per code time unit.
        cosmic_ray_rate: Cosmic-ray ionization rate [s^-1].
        fuv_field: FUV radiation field strength (Draine units).
        visual_extinction: Visual extinction Av [mag].
        dust_to_gas_ratio: Dust-to-gas mass ratio, used by the grain
            photoelectric heating term.
        floor_temperature: Lower bound [K] on the post-reaction temperature
            before it is written back to the pressure field.
        hydrogen_molecule_formation_rate_coefficient: The H + H -> H2 grain
            formation rate coefficient [cm^3 s^-1], used by the H2 formation
            heating term.
        atol: Absolute tolerance of the stiff solver.
        rtol: Relative tolerance of the stiff solver.
        rate_modifier_a: Per-reaction multiplicative rate modifier (ones = no-op).
        rate_modifier_b: Per-reaction additive rate modifier (zeros = no-op).
        co_cooling_table: The 3D Neufeld & Kaufman CO cooling table, shape
            ``(n_logT, n_logn, n_logNCO)`` of ``log10`` cooling coefficients.
            Empty when CO cooling is inactive.
        co_cooling_bounds: The six uniform-log-grid limits
            ``[logT_min, logT_max, logn_min, logn_max, logNCO_min, logNCO_max]``.
    """

    network: Union[PyTree, NoneType] = None

    # composition used to convert pressure to temperature (mean molecular weight)
    hydrogen_mass_fraction: float = 0.76
    metal_mass_fraction: float = 0.02

    # code-unit <-> CGS conversion factors (the chemistry boundary)
    number_density_unit_cgs: float = 1.0
    temperature_unit_kelvin: float = 1.0
    time_unit_seconds: float = 1.0

    # physical parameters entering the rate expressions
    cosmic_ray_rate: float = 1e-17
    fuv_field: float = 1.0
    visual_extinction: float = 2.0

    # thermochemistry parameters (heating/cooling)
    dust_to_gas_ratio: float = 1e-2
    floor_temperature: float = 1e1
    # H + H -> H2 grain formation rate coefficient [cm^3 s^-1] (formation heating)
    hydrogen_molecule_formation_rate_coefficient: float = 3e-17

    # Cooling limiter: the maximum fractional change in temperature the
    # operator-split thermochemistry may apply to a cell in one hydro step
    # (``|dT|/T <= cooling_courant``). Bounds the pressure change the fixed-grid
    # hydro sees per step, stabilising the coupling to stiff radiative cooling
    # while keeping the timestep at the fast hydro CFL. A cell needing more
    # cooling converges over the next few steps.
    cooling_courant: float = 0.3

    # stiff-solver tolerances
    atol: float = 1e-18
    rtol: float = 1e-10

    # per-reaction rate modifiers, rate -> rate * a + b
    rate_modifier_a: jnp.ndarray = jnp.array([])
    rate_modifier_b: jnp.ndarray = jnp.array([])

    # tabulated CO rotational cooling (Neufeld & Kaufman 1993)
    co_cooling_table: jnp.ndarray = jnp.array([])
    co_cooling_bounds: jnp.ndarray = jnp.array([])
    # --- neural emulator leaves (solver == EMULATOR); filled by attach_emulator ---
    # Dense layers W_i (out, in) and b_i, applied as act(W h + b); the last layer is linear.
    # For the "fcnn" architecture this is the whole network; for "multionet" it is the
    # branch net and the trunk net rides in the two leaves below. Their dtype (float64, or
    # float32 with attach_emulator(network_dtype="float32"), or float32 hidden layers between
    # float64 first and last layers with "mixed") is the precision each layer is evaluated
    # in; all the other leaves stay float64.
    emulator_weights: Tuple[jnp.ndarray, ...] = ()
    emulator_biases: Tuple[jnp.ndarray, ...] = ()
    emulator_trunk_weights: Tuple[jnp.ndarray, ...] = ()
    emulator_trunk_biases: Tuple[jnp.ndarray, ...] = ()
    # Standardisation of the 17 quantities [log10 x_i (species), log10 T] and of log10 nH.
    emulator_input_mean: jnp.ndarray = jnp.array([])
    emulator_input_std: jnp.ndarray = jnp.array([])
    emulator_param_mean: float = 0.0
    emulator_param_std: float = 1.0
    # The time grid [s] (t=0 + saved times) whose index fraction is the model's time input.
    emulator_time_grid: jnp.ndarray = jnp.array([])
    # Hydrogen atoms and charge per species (for the conservation projection).
    emulator_hydrogen_atoms: jnp.ndarray = jnp.array([])
    emulator_charges: jnp.ndarray = jnp.array([])
    # Atoms of each element per species, shape (species, elements); every element is
    # conserved per cell by rescaling its species after the emulator step.
    emulator_element_matrix: jnp.ndarray = jnp.array([])
    # [min, max] of log10 n_H and log10 T in the training set (empty = unknown, guard off).
    emulator_domain_log_nh: jnp.ndarray = jnp.array([])
    emulator_domain_log_t: jnp.ndarray = jnp.array([])
    # Leaves of the optional dense-gas emulator (ChemistryConfig.emulator_dense_threshold_cgs
    # > 0); same layout as the main leaves above. Activation and residual flag are shared.
    emulator_dense_weights: Tuple[jnp.ndarray, ...] = ()
    emulator_dense_biases: Tuple[jnp.ndarray, ...] = ()
    emulator_dense_trunk_weights: Tuple[jnp.ndarray, ...] = ()
    emulator_dense_trunk_biases: Tuple[jnp.ndarray, ...] = ()
    emulator_dense_input_mean: jnp.ndarray = jnp.array([])
    emulator_dense_input_std: jnp.ndarray = jnp.array([])
    emulator_dense_param_mean: float = 0.0
    emulator_dense_param_std: float = 1.0
    emulator_dense_time_grid: jnp.ndarray = jnp.array([])
    emulator_dense_domain_log_nh: jnp.ndarray = jnp.array([])
    emulator_dense_domain_log_t: jnp.ndarray = jnp.array([])
