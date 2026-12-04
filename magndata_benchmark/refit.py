"""Refit an exchange model on its stable orderings, with as many shells as the data supports."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from pymatgen.analysis.magnetism.heisenberg import HeisenbergMapper, HeisenbergModel
from pymatgen.core import Structure

# Nested models with the J's of the 1 to MAX_SHELLS shortest bond lengths are compared.
MAX_SHELLS = 4
# Neighbour search radius for the bond lengths; must hold MAX_SHELLS + 1 of them.
SHELL_SEARCH_RADIUS = 10.0  # Angstrom
# An ordering is stable if every moment is within this factor of its sublattice's
# mean moment in the lowest ordering.
MAX_MOMENT_RATIO = 1.15
# The smallest model whose leave-one-out error is within this fraction of the best wins.
SHELL_SELECTION_TOLERANCE = 0.1


@dataclass(frozen=True)
class SelectedModel:
    """The refitted model and how it was chosen."""

    model: HeisenbergModel
    shells: int
    leave_one_out_by_shells: dict[int, float]  # meV per magnetic ion
    stable_orderings: int


def absolute_moments(structure: Structure) -> list[float]:
    """Return |m| of every site of `structure`, in muB."""
    return [abs(float(magmom)) for magmom in structure.site_properties["magmom"]]


def stable_ordering_indices(model: HeisenbergModel) -> list[int]:
    """Return the indices of `model`'s orderings whose moments stay near those of its lowest ordering."""
    lowest = int(np.argmin(model.energies_per_magnetic_ion))
    reference_moments: defaultdict[int, list[float]] = defaultdict(list)
    for sublattice, moment in zip(
        model.sublattice_ids[lowest], absolute_moments(model.magnetic_structures[lowest]), strict=True
    ):
        reference_moments[sublattice].append(moment)
    reference = {sublattice: float(np.mean(moments)) for sublattice, moments in reference_moments.items()}

    def is_stable(index: int) -> bool:
        moments = absolute_moments(model.magnetic_structures[index])
        return all(
            1 / MAX_MOMENT_RATIO <= moment / reference[sublattice] <= MAX_MOMENT_RATIO
            for sublattice, moment in zip(model.sublattice_ids[index], moments, strict=True)
        )

    return [index for index in range(len(model.structures)) if is_stable(index)]


def shell_lengths(model: HeisenbergModel, parent: Structure) -> list[float]:
    """Return the distinct bond lengths between magnetic sites of `parent`, shortest first, in Angstrom."""
    magnetic_species = {site.species_string for site in model.magnetic_structures[0]}
    distances: list[float] = sorted(
        float(neighbor.nn_distance)
        for site in parent
        if site.species_string in magnetic_species
        for neighbor in parent.get_neighbors(site, SHELL_SEARCH_RADIUS)
        if neighbor.species_string in magnetic_species
    )
    lengths: list[float] = []
    for distance in distances:
        if not lengths or distance - lengths[-1] > model.symprec:
            lengths.append(distance)
    if len(lengths) <= MAX_SHELLS:
        raise ValueError(f"Fewer than {MAX_SHELLS + 1} bond lengths within {SHELL_SEARCH_RADIUS} Angstrom.")
    return lengths


def shell_cutoffs(model: HeisenbergModel, parent: Structure) -> dict[int, float]:
    """Return, for n = 1 to MAX_SHELLS, a cutoff halfway between the n-th and the next bond length."""
    lengths = shell_lengths(model, parent)
    return {shells: (lengths[shells - 1] + lengths[shells]) / 2 for shells in range(1, MAX_SHELLS + 1)}


def refit(model: HeisenbergModel, parent: Structure, indices: list[int], cutoff: float) -> HeisenbergModel | None:
    """Return the model fitted to `model`'s orderings at `indices` with `cutoff`, or None if no J is left."""
    try:
        mapper = HeisenbergMapper(
            [model.structures[index] for index in indices],
            [model.energies[index] for index in indices],
            parent,
            cutoff=cutoff,
            symprec=model.symprec,
        )
        return mapper.get_heisenberg_model()
    except ValueError:
        return None


def select_model(model: HeisenbergModel, parent: Structure) -> SelectedModel | None:
    """Return the smallest refit on the stable orderings within tolerance of the best, or None if none fits."""
    indices = stable_ordering_indices(model)
    fits = {
        shells: fitted
        for shells, cutoff in shell_cutoffs(model, parent).items()
        if (fitted := refit(model, parent, indices, cutoff)) is not None
    }
    if not fits:
        return None
    errors = {shells: fitted.leave_one_out_error for shells, fitted in fits.items()}
    best = min(errors.values())
    shells = min(shells for shells, error in errors.items() if error <= (1 + SHELL_SELECTION_TOLERANCE) * best)
    return SelectedModel(
        model=fits[shells], shells=shells, leave_one_out_by_shells=errors, stable_orderings=len(indices)
    )
