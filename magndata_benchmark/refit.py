"""Refit an exchange model on its stable orderings, with a chosen number of shells."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from pymatgen.analysis.magnetism.heisenberg import HeisenbergMapper, HeisenbergModel
from pymatgen.core import Structure

# An ordering is stable if every moment is within this factor of its sublattice's
# mean moment in the lowest ordering.
MAX_MOMENT_RATIO = 1.15
# The leave-one-out error is also reported for refits with 1 to this many shells.
MAX_DIAGNOSTIC_SHELLS = 4


@dataclass(frozen=True)
class Refit:
    """The refitted model and the data it was fitted on."""

    model: HeisenbergModel
    shells: int
    stable_orderings: int
    leave_one_out_by_shells: dict[int, float]  # meV per magnetic ion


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


def fit_orderings(model: HeisenbergModel, parent: Structure, indices: list[int], shells: int) -> HeisenbergModel | None:
    """Return the model fitted to `model`'s orderings at `indices` with `shells`, or None if it cannot be fitted."""
    try:
        mapper = HeisenbergMapper(
            [model.structures[index] for index in indices],
            [model.energies[index] for index in indices],
            parent,
            shells=shells,
            symprec=model.symprec,
        )
        return mapper.get_heisenberg_model()
    except ValueError:
        return None


def refit_model(model: HeisenbergModel, parent: Structure, shells: int) -> Refit | None:
    """Return `model` refitted on its stable orderings with `shells`, or None if that cannot be fitted."""
    indices = stable_ordering_indices(model)
    fitted = fit_orderings(model, parent, indices, shells)
    if fitted is None:
        return None
    leave_one_out_by_shells = {
        diagnostic_shells: diagnostic.leave_one_out_error
        for diagnostic_shells in range(1, MAX_DIAGNOSTIC_SHELLS + 1)
        if (diagnostic := fit_orderings(model, parent, indices, diagnostic_shells)) is not None
    }
    return Refit(
        model=fitted,
        shells=shells,
        stable_orderings=len(indices),
        leave_one_out_by_shells=leave_one_out_by_shells,
    )
