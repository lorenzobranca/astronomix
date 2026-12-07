"""
Interface reconstruction for the finite-volume scheme.

Provides the MUSCL split reconstruction (with the predictor half-step) and the
unsplit reconstructions (including the positivity-preserving van Albada-PP
variant) that extrapolate the cell-centred primitive state to the left/right
states at each interface.
"""

# general
from functools import partial

# typing
from typing import Union
from beartype import beartype as typechecker
from jaxtyping import Array, Float, jaxtyped

# jax
import jax
import jax.numpy as jnp

# astronomix constants
from astronomix.option_classes.simulation_config import (
    CARTESIAN,
    MUSCL,
    STATE_TYPE,
    STATE_TYPE_ALTERED,
    VAN_ALBADA,
    VAN_ALBADA_PP,
)

# astronomix containers
from astronomix.option_classes.simulation_config import SimulationConfig
from astronomix.data_classes.simulation_helper_data import HelperData
from astronomix.variable_registry.registered_variables import RegisteredVariables
from astronomix.option_classes.simulation_params import SimulationParams

# astronomix functions
from astronomix._modules._cosmic_rays.cr_fluid_equations import speed_of_sound_crs
from astronomix._modules._gravity._poisson_solver import (
    _compute_gravitational_potential,
)
from astronomix._finite_volume._state_evolution.limiters import _van_albada_limiter, _minmod
from astronomix._stencil_operations._stencil_operations import _stencil_add, custom_roll
from astronomix._fluid_equations._equations import speed_of_sound
from astronomix._finite_volume._state_evolution.limited_gradients import _calculate_limited_gradients


def _project_gradients_onto_primitive_system(
    primitive_state: STATE_TYPE,
    limited_gradients: STATE_TYPE_ALTERED,
    sound_speed,
    registered_variables: RegisteredVariables,
    axis: int,
) -> STATE_TYPE_ALTERED:
    """Apply the matrix of the primitive system along ``axis`` to the gradients.

    The predictor of the MUSCL scheme needs ``A_W @ gradients`` in every cell,
    with ``A_W`` the matrix of the quasi-linear primitive system (see
    https://diglib.uibk.ac.at/download/pdf/4422963.pdf, 2.11). The matrix has the
    velocity along the axis on its diagonal, because every variable is advected,
    and three further entries that couple the density, the velocities and the
    pressure. The variables registered after the pressure (advected tracers such
    as chemical species) only ever use the diagonal.

    The full ``num_vars x num_vars`` matrix per cell costs time and memory that
    grow with the square of the number of variables. Here the matrix is built
    for the coupled variables only, density to pressure, and the tracers are
    multiplied by the velocity directly, which is linear in their number.

    The result is the one of the full matrix product, including where a gradient
    is not finite: there the full product multiplied that gradient by the zero
    entries of every other row, which is not a number, so that the whole cell
    became non-finite. This is reproduced, so that the scheme treats such cells
    as before.

    Args:
        primitive_state: The primitive state array.
        limited_gradients: The limited gradients of the primitive state along
            ``axis``, with the shape of the state.
        sound_speed: The sound speed in every cell.
        registered_variables: The registered variables (locate density and
            pressure, and count the variables).
        axis: The axis of the sweep, which is also the index of the velocity
            component along it.

    Returns:
        The gradients projected onto the primitive system, with the shape of the
        state.
    """

    density_index = registered_variables.density_index
    pressure_index = registered_variables.pressure_index
    number_of_variables = registered_variables.num_vars

    density = primitive_state[density_index]
    velocity_along_axis = primitive_state[axis]

    # The pressure row takes the gradient of the first velocity component, as in
    # the full matrix that this function replaces.
    first_velocity_index = 1

    # The coupled variables are the leading ones, up to the pressure. Without a
    # pressure variable at a regular position every variable is treated as
    # coupled, which is the full matrix.
    if pressure_index >= 0:
        number_of_coupled_variables = max(density_index, pressure_index, axis, first_velocity_index) + 1
    else:
        number_of_coupled_variables = number_of_variables

    # -------------------------------------------------------------
    # =============== ↓ Coupled variables: the matrix ↓ ===========
    # -------------------------------------------------------------

    coupled_gradients = limited_gradients[:number_of_coupled_variables]

    primitive_matrix = jnp.zeros(
        (number_of_coupled_variables,) + coupled_gradients.shape
    )

    # The diagonal: every variable is advected with the velocity along the axis.
    primitive_matrix = primitive_matrix.at[
        jnp.arange(number_of_coupled_variables),
        jnp.arange(number_of_coupled_variables),
    ].set(velocity_along_axis)

    # The three entries off the diagonal.
    primitive_matrix = primitive_matrix.at[density_index, axis].set(density)
    primitive_matrix = primitive_matrix.at[pressure_index, first_velocity_index].set(
        density * sound_speed**2
    )
    primitive_matrix = primitive_matrix.at[axis, pressure_index].set(1 / density)

    # Contract the variable index of the matrix with the gradients, cell by cell.
    projected_coupled_gradients = jnp.einsum(
        "ba..., a... -> b...",
        primitive_matrix,
        coupled_gradients,
    )

    if number_of_coupled_variables == number_of_variables:
        return projected_coupled_gradients

    # -------------------------------------------------------------
    # =============== ↑ Coupled variables: the matrix ↑ ===========
    # -------------------------------------------------------------

    # -------------------------------------------------------------
    # =============== ↓ Tracers: the diagonal ↓ ===================
    # -------------------------------------------------------------

    tracer_gradients = limited_gradients[number_of_coupled_variables:]
    projected_tracer_gradients = velocity_along_axis * tracer_gradients

    # The full matrix multiplied every gradient by zero in the rows that do not
    # use it, and zero times a non-finite gradient is not a number. A coupled
    # row therefore was not a number wherever a tracer gradient was not finite,
    # and a tracer row wherever any other gradient was not finite.
    coupled_gradient_not_finite = ~jnp.isfinite(coupled_gradients)
    tracer_gradient_not_finite = ~jnp.isfinite(tracer_gradients)
    number_not_finite_coupled = jnp.sum(coupled_gradient_not_finite, axis=0, dtype=jnp.int32)
    number_not_finite_tracers = jnp.sum(tracer_gradient_not_finite, axis=0, dtype=jnp.int32)

    projected_coupled_gradients = jnp.where(
        number_not_finite_tracers > 0,
        jnp.nan,
        projected_coupled_gradients,
    )
    number_not_finite_elsewhere = (
        number_not_finite_coupled
        + number_not_finite_tracers
        - tracer_gradient_not_finite.astype(jnp.int32)
    )
    projected_tracer_gradients = jnp.where(
        number_not_finite_elsewhere > 0,
        jnp.nan,
        projected_tracer_gradients,
    )

    # -------------------------------------------------------------
    # =============== ↑ Tracers: the diagonal ↑ ===================
    # -------------------------------------------------------------

    return jnp.concatenate(
        [projected_coupled_gradients, projected_tracer_gradients],
        axis=0,
    )


def _make_species_gradients_consistent(
    specific_abundances,
    limited_species_gradients,
    velocity_along_axis,
    dt: Union[float, Float[Array, ""]],
    config: SimulationConfig,
    helper_data: HelperData,
    axis: int,
):
    """Correct the limited gradients of the species for a consistent advection.

    The limiter acts on every species on its own. For species that share an
    element the limited gradients therefore need not add up to the gradient of
    the element, and the reconstructed interface states carry more or fewer
    atoms of the element than the gas they belong to: the element is conserved
    over the grid but not cell by cell (Plewa & Mueller 1999). The same holds
    for the net charge.

    Here every conserved linear combination of the species (an element, the net
    charge; ``advection_conserved_combinations`` of the chemistry configuration)
    is treated as a passive scalar of its own: its abundance in the cell is
    summed from the species and limited once. The gradients of the species are
    then corrected by the smallest change that makes them add up to it. The
    change is measured relative to the abundance of each species, so that it is
    the same relative gradient for all species of one composition,

        gradient_s  ->  gradient_s + X_s * sum_k M_ks mu_k ,

    with ``M_ks`` the coefficient of species ``s`` in combination ``k`` and the
    multipliers ``mu`` the solution of the small linear system
    ``(sum_s M_ks M_ls X_s) mu_l = mismatch_k`` in every cell. For a single
    combination this is the renormalisation of the interface abundances of the
    consistent multi-fluid advection; several combinations with shared species
    (CO, OH, ...) only couple the multipliers.

    The predictor and the extrapolation to the interfaces are linear in the
    gradients, so both interface states of the cell then carry exactly the
    reconstructed abundance of every combination, and the flux of an element is
    the flux of that scalar. Where the abundance of an element is uniform, its
    flux is that abundance times the mass flux.

    Args:
        specific_abundances: The species per unit density, ``n_s / rho``, in the
            cells, shape ``(number_of_species, ...)``.
        limited_species_gradients: Their limited gradients along ``axis``.
        velocity_along_axis: The velocity component along ``axis`` in the cells.
        dt: The time step of the sweep.
        config: The simulation configuration.
        helper_data: The helper data (cell geometry for the limiter).
        axis: The axis of the sweep.

    Returns:
        The corrected gradients of the species, with the shape of the input.
    """

    conserved_combinations = config.chemistry_config.advection_conserved_combinations
    number_of_combinations = len(conserved_combinations)
    number_of_species = specific_abundances.shape[0]

    if number_of_combinations == 0:
        raise ValueError(
            "consistent_advection needs advection_conserved_combinations; "
            "set both with setup_helpers.enable_consistent_advection."
        )
    if any(len(combination) != number_of_species for combination in conserved_combinations):
        raise ValueError(
            "every entry of advection_conserved_combinations needs one coefficient per species."
        )
    if config.geometry != CARTESIAN:
        # The bound on the correction below uses the interface distances of a
        # Cartesian grid.
        raise NotImplementedError(
            "consistent_advection is implemented for Cartesian geometry only."
        )

    combination_matrix = jnp.asarray(
        conserved_combinations,
        dtype=specific_abundances.dtype,
    )

    # -------------------------------------------------------------
    # =============== ↓ Mismatch of the gradients ↓ ===============
    # -------------------------------------------------------------

    # The abundance of every combination in the cells and the gradient the
    # limiter gives it as a scalar of its own.
    combined_abundances = jnp.einsum(
        "ks, s... -> k...",
        combination_matrix,
        specific_abundances,
    )
    target_gradients = _calculate_limited_gradients(
        combined_abundances,
        config,
        helper_data,
        axis=axis,
    )

    gradient_mismatch = target_gradients - jnp.einsum(
        "ks, s... -> k...",
        combination_matrix,
        limited_species_gradients,
    )

    # -------------------------------------------------------------
    # =============== ↑ Mismatch of the gradients ↑ ===============
    # -------------------------------------------------------------

    # -------------------------------------------------------------
    # =============== ↓ Multipliers: a small solve per cell ↓ =====
    # -------------------------------------------------------------

    # The correction of a species is weighted with its abundance, which keeps a
    # species that is absent from a cell absent at the interfaces.
    weights = jnp.maximum(specific_abundances, 0.0)

    # The matrix of the system, sum_s M_ks M_ls X_s, is symmetric; its lower
    # triangle is assembled in one contraction with constant coefficients.
    lower_triangle = [
        (row, column)
        for row in range(number_of_combinations)
        for column in range(row + 1)
    ]
    coefficient_products = jnp.asarray(
        [
            [
                conserved_combinations[row][species] * conserved_combinations[column][species]
                for species in range(number_of_species)
            ]
            for row, column in lower_triangle
        ],
        dtype=specific_abundances.dtype,
    )
    system_entries = jnp.einsum(
        "ps, s... -> p...",
        coefficient_products,
        weights,
    )
    system_matrix = {
        entry: system_entries[position] for position, entry in enumerate(lower_triangle)
    }

    # The system is solved by an L D L^T factorisation written out entry by
    # entry: with a handful of combinations this is a short list of elementwise
    # operations on the grid, which needs no batched linear algebra and runs
    # unchanged on a sharded grid. A pivot that vanishes belongs to a combination
    # that no species of the cell carries, or that the cell cannot tell from the
    # ones before it; that combination is left uncorrected.
    relative_pivot_tolerance = 1e-10
    factor_entries = {}
    pivots = []
    inverse_pivots = []
    for column in range(number_of_combinations):
        pivot = system_matrix[(column, column)]
        for previous in range(column):
            pivot = pivot - factor_entries[(column, previous)] ** 2 * pivots[previous]
        pivot_usable = pivot > relative_pivot_tolerance * system_matrix[(column, column)]
        pivot = jnp.where(pivot_usable, pivot, 0.0)
        inverse_pivot = jnp.where(
            pivot_usable,
            1.0 / jnp.where(pivot_usable, pivot, 1.0),
            0.0,
        )
        pivots.append(pivot)
        inverse_pivots.append(inverse_pivot)
        for row in range(column + 1, number_of_combinations):
            entry = system_matrix[(row, column)]
            for previous in range(column):
                entry = entry - (
                    factor_entries[(row, previous)]
                    * factor_entries[(column, previous)]
                    * pivots[previous]
                )
            factor_entries[(row, column)] = entry * inverse_pivot

    # Forward substitution, division by the pivots, backward substitution.
    forward_solution = []
    for row in range(number_of_combinations):
        value = gradient_mismatch[row]
        for previous in range(row):
            value = value - factor_entries[(row, previous)] * forward_solution[previous]
        forward_solution.append(value)

    multipliers = [None] * number_of_combinations
    for row in reversed(range(number_of_combinations)):
        value = forward_solution[row] * inverse_pivots[row]
        for later in range(row + 1, number_of_combinations):
            value = value - factor_entries[(later, row)] * multipliers[later]
        multipliers[row] = value
    multipliers = jnp.stack(multipliers, axis=0)

    # -------------------------------------------------------------
    # =============== ↑ Multipliers: a small solve per cell ↑ =====
    # -------------------------------------------------------------

    # -------------------------------------------------------------
    # =============== ↓ Corrected gradients ↓ =====================
    # -------------------------------------------------------------

    relative_gradient_correction = jnp.einsum(
        "ks, k... -> s...",
        combination_matrix,
        multipliers,
    )

    gradient_correction = weights * relative_gradient_correction

    # The limiter keeps the interface abundances positive; the correction must
    # not undo that in a cell where the species limit each other in an extreme
    # way. The two interface abundances of the cell are the cell value moved by
    # the predictor (half a time step along the velocity) and by half a cell to
    # either side. Where the full correction would take more than a set fraction
    # of one of them away, the correction of the whole cell is reduced by a
    # common factor, i.e. the cell is corrected in part only.
    largest_fraction_removed = 0.5
    predicted_abundances = specific_abundances - 0.5 * dt * velocity_along_axis * limited_species_gradients
    damping = jnp.ones_like(velocity_along_axis)
    for direction in (-1.0, 1.0):
        interface_distance = direction * 0.5 * config.grid_spacing
        interface_abundances = predicted_abundances + interface_distance * limited_species_gradients
        interface_change = (interface_distance - 0.5 * dt * velocity_along_axis) * gradient_correction
        removes = interface_change < 0.0
        allowed_fraction = jnp.where(
            removes,
            largest_fraction_removed
            * jnp.maximum(interface_abundances, 0.0)
            / jnp.where(removes, -interface_change, 1.0),
            1.0,
        )
        damping = jnp.minimum(damping, jnp.min(allowed_fraction, axis=0))

    gradient_correction = gradient_correction * damping

    # A cell with a non-finite abundance or gradient keeps the gradients of the
    # limiter, so that the scheme treats it as without the correction.
    gradient_correction = jnp.where(
        jnp.isfinite(gradient_correction),
        gradient_correction,
        0.0,
    )

    # -------------------------------------------------------------
    # =============== ↑ Corrected gradients ↑ =====================
    # -------------------------------------------------------------

    return limited_species_gradients + gradient_correction


# @jaxtyped(typechecker=typechecker)
@partial(jax.jit, static_argnames=["config", "registered_variables", "axis"])
def _reconstruct_at_interface_split(
    primitive_state: STATE_TYPE,
    dt: Union[float, Float[Array, ""]],
    gamma: Union[float, Float[Array, ""]],
    config: SimulationConfig,
    helper_data: HelperData,
    registered_variables: RegisteredVariables,
    axis: int,
) -> tuple[STATE_TYPE_ALTERED, STATE_TYPE_ALTERED]:

    # get fluid variables for convenience
    rho = primitive_state[registered_variables.density_index]
    p = primitive_state[registered_variables.pressure_index]
    u = primitive_state[axis]

    # Mass-fraction (specific-abundance) reconstruction for the chemical species.
    # The species are carried as absolute number densities that span ~9 orders of
    # magnitude (fraction x density, both with huge dynamic range); reconstructing
    # them directly makes the high-order interface extrapolation produce
    # non-physical / non-finite states. Instead reconstruct the specific abundance
    # X_i = n_i / rho (bounded, ~O(fraction)); the interface values are turned back
    # into number densities below using the reconstructed interface density, so the
    # species stay consistent with the mass flux. No-op when chemistry is off.
    if registered_variables.chemistry_species_active:
        species_start = registered_variables.chemistry_species_index
        number_of_species = registered_variables.num_chemical_species
        primitive_state = primitive_state.at[
            species_start : species_start + number_of_species
        ].set(
            primitive_state[species_start : species_start + number_of_species] / rho
        )

    # get the limited gradients on the cells
    limited_gradients = _calculate_limited_gradients(
        primitive_state, config, helper_data, axis=axis
    )

    # Consistent advection of the species: correct their limited gradients so
    # that the elements and the net charge they carry are reconstructed as
    # passive scalars of their own. Both the predictor and the interface states
    # below use the corrected gradients. No-op unless switched on.
    if (
        registered_variables.chemistry_species_active
        and config.chemistry_config.consistent_advection
    ):
        species_start = registered_variables.chemistry_species_index
        number_of_species = registered_variables.num_chemical_species
        limited_gradients = limited_gradients.at[
            species_start : species_start + number_of_species
        ].set(
            _make_species_gradients_consistent(
                primitive_state[species_start : species_start + number_of_species],
                limited_gradients[species_start : species_start + number_of_species],
                u,
                dt,
                config,
                helper_data,
                axis,
            )
        )

    if config.time_integrator == MUSCL:
        # calculate the sound speed
        if not config.cosmic_ray_config.cosmic_rays:
            c = speed_of_sound(rho, p, gamma)
        else:
            c = speed_of_sound_crs(primitive_state, registered_variables)

        # Apply the matrix of the primitive system to the limited gradients
        # (see https://diglib.uibk.ac.at/download/pdf/4422963.pdf, 2.11).
        projected_gradients = _project_gradients_onto_primitive_system(
            primitive_state,
            limited_gradients,
            c,
            registered_variables,
            axis,
        )

        # predictor step
        predictors = primitive_state - dt / 2 * projected_gradients
    else:
        raise ValueError(
            f"Time integrator {config.time_integrator} not supported for split reconstruction. Only MUSCL is supported."
        )

    # compute primitives at the interfaces
    if config.geometry == CARTESIAN:
        distances_to_left_interfaces = (
            config.grid_spacing / 2
        )  # distances r_i - r_{i-1/2}
        distances_to_right_interfaces = (
            config.grid_spacing / 2
        )  # distances r_{i+1/2} - r_i
    else:
        r = helper_data.geometric_centers
        rv = helper_data.volumetric_centers

        distances_to_left_interfaces = rv - (r - config.grid_spacing / 2)
        distances_to_right_interfaces = (r + config.grid_spacing / 2) - rv

    primitives_left = predictors - distances_to_left_interfaces * limited_gradients
    primitives_right = predictors + distances_to_right_interfaces * limited_gradients

    # primitives left at i is the left state at the interface
    # between i-1 and i so the right extrapolation from the cell i-1.
    # ``custom_roll`` so the shift crosses device-slab boundaries under sharding
    # (a plain ``jnp.roll`` would wrap within each slab and corrupt the halos).
    p_left_interface = custom_roll(primitives_right, 1, axis)

    # primitives right at i is the right state at the interface
    # between i-1 and i so the left extrapolation from the cell i
    p_right_interface = primitives_left

    # Convert the reconstructed specific abundances X_i back into number
    # densities n_i = X_i * rho at each interface, using the reconstructed
    # interface density (so species advect consistently with the mass flux).
    if registered_variables.chemistry_species_active:
        species_start = registered_variables.chemistry_species_index
        number_of_species = registered_variables.num_chemical_species
        density_index = registered_variables.density_index
        p_left_interface = p_left_interface.at[
            species_start : species_start + number_of_species
        ].set(
            p_left_interface[species_start : species_start + number_of_species]
            * p_left_interface[density_index]
        )
        p_right_interface = p_right_interface.at[
            species_start : species_start + number_of_species
        ].set(
            p_right_interface[species_start : species_start + number_of_species]
            * p_right_interface[density_index]
        )

    return p_left_interface, p_right_interface


# @jaxtyped(typechecker=typechecker)
@partial(jax.jit, static_argnames=["config", "registered_variables"])
def _reconstruct_at_interface_unsplit(
    primitive_state: STATE_TYPE,
    dt: Union[float, Float[Array, ""]],
    gamma: Union[float, Float[Array, ""]],
    config: SimulationConfig,
    params: SimulationParams,
    helper_data: HelperData,
    registered_variables: RegisteredVariables,
):
    """
    Unsplit reconstruction (all axes at once).

    Computes the limited gradients along every axis simultaneously, which is
    needed for the multidimensional positivity-preserving van Albada-PP
    limiting. NOTE: this materialises a full ``(dimensionality, *state_shape)``
    gradient buffer and is therefore comparatively memory-hungry.
    """

    # The consistent advection of the species corrects the gradients of the
    # split reconstruction only; refuse the combination instead of running
    # without the correction that was asked for.
    if config.chemistry_config.consistent_advection:
        raise NotImplementedError(
            "consistent_advection is implemented for the split reconstruction only."
        )

    # Limited gradients buffer, shape (dimensionality, *state_shape).
    limited_gradients = jnp.zeros((config.dimensionality,) + primitive_state.shape)

    for axis in range(1, config.dimensionality + 1):
        limited_gradients = limited_gradients.at[axis - 1].set(
            _calculate_limited_gradients(
                primitive_state, config, helper_data, axis=axis
            )
        )

    differences = limited_gradients * config.grid_spacing / 2

    primitives_left_interface = jnp.zeros(
        (config.dimensionality,) + primitive_state.shape
    )
    primitives_right_interface = jnp.zeros(
        (config.dimensionality,) + primitive_state.shape
    )

    if config.limiter == VAN_ALBADA_PP:
        # positivity preserving reconstruction

        eps = 1e-14

        rho = primitive_state[registered_variables.density_index]
        p = primitive_state[registered_variables.pressure_index]
        c = speed_of_sound(rho, p, gamma)
        alpha_lax = jnp.zeros((config.dimensionality,))
        for axis in range(1, config.dimensionality + 1):
            u = primitive_state[axis]
            alpha_lax_i = jnp.max(jnp.abs(u) + c)
            alpha_lax = alpha_lax.at[axis - 1].set(alpha_lax_i)

        # NOTE: formula will change for different grid spacings along dimensions!!!

        C = alpha_lax / jnp.sum(alpha_lax)

        if config.mhd:
            # in the MHD case we go half-time steps as of
            # the strang splitting, so effectively, for the
            # hydro part we use C_cfl / 2, so 1 / (C_cfl / 2)
            # = 2 / C_cfl
            q = 2 / params.C_cfl
        else:
            q = 1 / params.C_cfl

        density_diff_protected = jnp.where(
            jnp.abs(differences[:, registered_variables.density_index]) > eps,
            differences[:, registered_variables.density_index],
            eps,
        )

        pressure_diff_protected = jnp.where(
            jnp.abs(differences[:, registered_variables.pressure_index]) > eps,
            differences[:, registered_variables.pressure_index],
            eps,
        )

        alpha_density = jnp.where(
            jnp.abs(differences[:, registered_variables.density_index]) > eps,
            jnp.minimum(
                primitive_state[registered_variables.density_index]
                / (jnp.abs(density_diff_protected) * (1 + eps)),
                1,
            ),
            1,
        )

        kappa_pressure = jnp.where(
            jnp.abs(differences[:, registered_variables.pressure_index]) > eps,
            jnp.minimum(
                primitive_state[registered_variables.pressure_index]
                / (jnp.abs(pressure_diff_protected) * (1 + eps)),
                1,
            ),
            1,
        )

        if config.dimensionality == 1:
            A1 = jnp.sum(
                jnp.sum(
                    C[:, None]
                    * alpha_density
                    * differences[:, registered_variables.density_index]
                    * differences[:, registered_variables.velocity_index],
                    axis=0,
                )
                ** 2,
                axis=0,
            )
            A2 = jnp.sum(
                C[:, None]
                * jnp.sum(
                    differences[:, registered_variables.velocity_index] ** 2, axis=1
                ),
                axis=0,
            )
        elif config.dimensionality == 2:
            A1 = jnp.sum(
                jnp.sum(
                    C[:, None, None]
                    * alpha_density
                    * differences[:, registered_variables.density_index]
                    * differences[
                        :,
                        registered_variables.velocity_index.x : registered_variables.velocity_index.x
                        + config.dimensionality,
                    ],
                    axis=0,
                )
                ** 2,
                axis=0,
            )
            A2 = jnp.sum(
                C[:, None, None]
                * jnp.sum(
                    differences[
                        :,
                        registered_variables.velocity_index.x : registered_variables.velocity_index.x
                        + config.dimensionality,
                    ]
                    ** 2,
                    axis=1,
                ),
                axis=0,
            )
        elif config.dimensionality == 3:
            A1 = jnp.sum(
                jnp.sum(
                    C[:, None, None, None]
                    * alpha_density
                    * differences[:, registered_variables.density_index]
                    * differences[
                        :,
                        registered_variables.velocity_index.x : registered_variables.velocity_index.x
                        + config.dimensionality,
                    ],
                    axis=0,
                )
                ** 2,
                axis=0,
            )
            A2 = jnp.sum(
                C[:, None, None, None]
                * jnp.sum(
                    differences[
                        :,
                        registered_variables.velocity_index.x : registered_variables.velocity_index.x
                        + config.dimensionality,
                    ]
                    ** 2,
                    axis=1,
                ),
                axis=0,
            )
        vsum = jnp.sum(
            jnp.sum(
                differences[
                    :,
                    registered_variables.velocity_index.x : registered_variables.velocity_index.x
                    + config.dimensionality,
                ]
                ** 2,
                axis=1,
            ),
            axis=0,
        )
        A1 = jnp.where(vsum > eps, A1, eps)
        A2 = jnp.where(vsum > eps, A2, eps)

        beta = jnp.where(
            vsum > eps,
            jnp.minimum(
                jnp.sqrt(
                    (
                        (q - 2) ** 2
                        * primitive_state[registered_variables.density_index]
                        * primitive_state[registered_variables.pressure_index]
                    )
                    / (
                        (gamma - 1)
                        * (
                            2 * A1
                            + (q - 2)
                            * primitive_state[registered_variables.density_index] ** 2
                            * A2
                        )
                    )
                ),
                1,
            ),
            1,
        )

        differences_pp = differences

        differences_pp = differences_pp.at[:, registered_variables.density_index].set(
            differences[:, registered_variables.density_index] * alpha_density
        )

        differences_pp = differences_pp.at[:, registered_variables.pressure_index].set(
            differences[:, registered_variables.pressure_index] * kappa_pressure
        )

        differences_pp = differences_pp.at[
            :,
            registered_variables.velocity_index.x : registered_variables.velocity_index.x
            + config.dimensionality,
        ].set(
            differences[
                :,
                registered_variables.velocity_index.x : registered_variables.velocity_index.x
                + config.dimensionality,
            ]
            * beta
        )

        differences = differences_pp

    for axis in range(1, config.dimensionality + 1):
        # i-1/2R, ...
        primitives_left_center = (
            primitive_state - differences[axis - 1]
        )  # left of the cell center but the right of the interface
        # i+1/2L, ...
        primitives_right_center = (
            primitive_state + differences[axis - 1]
        )  # right of the cell center but the left of the interface

        # primitives left at i is the left state at the interface
        # between i-1 and i so the right extrapolation from the cell i-1
        p_left_interface = jnp.roll(primitives_right_center, shift=1, axis=axis)

        # primitives right at i is the right state at the interface
        # between i-1 and i so the left extrapolation from the cell i
        p_right_interface = primitives_left_center

        # set the values
        primitives_left_interface = primitives_left_interface.at[axis - 1].set(
            p_left_interface
        )
        primitives_right_interface = primitives_right_interface.at[axis - 1].set(
            p_right_interface
        )

    return primitives_left_interface, primitives_right_interface


# @jaxtyped(typechecker=typechecker)
@partial(jax.jit, static_argnames=["config", "axis"])
def _reconstruct_at_interface_unsplit_single(
    primitive_state: STATE_TYPE,
    config: SimulationConfig,
    helper_data: HelperData,
    axis: int,
):
    """
    Unsplit reconstruction.
    """

    limited_gradients = _calculate_limited_gradients(
        primitive_state, config, helper_data, axis=axis
    )
    differences = limited_gradients * config.grid_spacing / 2

    # i-1/2R, ...
    primitives_left_center = (
        primitive_state - differences
    )  # left of the cell center but the right of the interface
    # i+1/2L, ...
    primitives_right_center = (
        primitive_state + differences
    )  # right of the cell center but the left of the interface

    # primitives left at i is the left state at the interface
    # between i-1 and i so the right extrapolation from the cell i-1
    p_left_interface = jnp.roll(primitives_right_center, shift=1, axis=axis)

    # primitives right at i is the right state at the interface
    # between i-1 and i so the left extrapolation from the cell i
    p_right_interface = primitives_left_center

    return p_left_interface, p_right_interface
