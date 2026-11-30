# pylint: disable=missing-module-docstring,missing-class-docstring,missing-function-docstring
import numpy as np
import pytest

from PyMPDATA import Options, ScalarField, Solver, Stepper, VectorField
from PyMPDATA.boundary_conditions import Periodic

OPTIONS = (
    Options(n_iters=2, nonoscillatory=True),
    Options(n_iters=3, nonoscillatory=True),
    Options(n_iters=2, nonoscillatory=True, infinite_gauge=True),
)


def advect(advectee, advector, options, n_steps):
    boundary_conditions = tuple(Periodic() for _ in advectee.shape)
    solver = Solver(
        stepper=Stepper(options=options, n_dims=advectee.ndim, n_threads=1),
        advectee=ScalarField(
            advectee.astype(options.dtype),
            halo=options.n_halo,
            boundary_conditions=boundary_conditions,
        ),
        advector=VectorField(
            tuple(component.astype(options.dtype) for component in advector),
            halo=options.n_halo,
            boundary_conditions=boundary_conditions,
        ),
    )
    solver.advance(n_steps=n_steps)
    return solver.advectee.get().copy()


def assert_bounded_and_sign_symmetric(psi, advector, options, n_steps):
    # act
    result = advect(psi, advector, options, n_steps)
    mirrored = advect(-psi, advector, options, n_steps)

    # assert
    tolerance = 1e-10
    assert np.amin(result) >= np.amin(psi) - tolerance
    assert np.amax(result) <= np.amax(psi) + tolerance
    np.testing.assert_allclose(result, -mirrored, rtol=0, atol=tolerance)


@pytest.mark.parametrize(
    "options", tuple(pytest.param(opt, id=str(opt)) for opt in OPTIONS)
)
def test_nonoscillatory_negative_signal_1d(options):
    # arrange (non-positive signal as in issue #752)
    coord = np.linspace(-2, 8, 41)
    psi = np.exp(-(coord**2)) - 1
    advector = (np.full(coord.size + 1, 0.25),)

    assert_bounded_and_sign_symmetric(psi, advector, options, n_steps=100)


def test_nonoscillatory_negative_signal_2d():
    # arrange
    options = Options(n_iters=2, nonoscillatory=True)
    grid = (16, 12)
    coord_x, coord_y = np.meshgrid(
        np.linspace(-3, 3, grid[0]), np.linspace(-3, 3, grid[1]), indexing="ij"
    )
    psi = np.exp(-(coord_x**2) - coord_y**2) - 1
    advector = (
        np.full((grid[0] + 1, grid[1]), 0.3),
        np.full((grid[0], grid[1] + 1), -0.2),
    )

    assert_bounded_and_sign_symmetric(psi, advector, options, n_steps=30)
