"""Independent numerical regression tests for G6/G7 density and curvature.

These tests deliberately use scalar reference evaluations, finite differences,
and surfaces with known curvatures, instead of mocking G6 derivatives or using
production derivatives as their own numerical oracle.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from src.features.curvature_features import gaussian_curvature, mean_curvature
from src.features.dg_gl_features import (
    _regular_density_mask,
    compute_principal_curvatures,
    density_field_derivatives,
    element_interactive_curvature_at_atoms,
    radial_kernel_derivatives,
)


def _reference_kernel(distance: float, scale: float, kernel: str, order: float) -> float:
    """Independent scalar formula; do not call production derivative helpers."""
    power = (distance / scale) ** order
    if kernel == "exponential":
        return math.exp(-power)
    if kernel == "lorentz":
        return 1.0 / (1.0 + power)
    raise ValueError(kernel)


def _reference_density(
    point: np.ndarray,
    sources: np.ndarray,
    weights: np.ndarray,
    scales: np.ndarray,
    allowed: np.ndarray,
    kernel: str,
    order: float,
) -> float:
    """Independent atom-centred density with a *fixed* geometric mask.

    Holding the eligibility mask constant is essential: the hard van der
    Waals exclusion introduces a jump when a pair crosses its boundary, so
    spatial derivatives do not exist on that boundary.
    """
    return math.fsum(
        float(weights[j]) * _reference_kernel(
            float(np.linalg.norm(point - sources[j])),
            float(scales[j]),
            kernel,
            order,
        )
        for j in range(len(sources))
        if bool(allowed[j])
    )


def _finite_difference_gradient(function, point: np.ndarray, step: float) -> np.ndarray:
    gradient = np.zeros(3, dtype=float)
    for axis in range(3):
        shift = np.eye(3)[axis] * step
        gradient[axis] = (function(point + shift) - function(point - shift)) / (2 * step)
    return gradient


def _finite_difference_hessian(function, point: np.ndarray, step: float) -> np.ndarray:
    hessian = np.zeros((3, 3), dtype=float)
    value = function(point)
    for i in range(3):
        ei = np.eye(3)[i] * step
        hessian[i, i] = (function(point + ei) - 2 * value + function(point - ei)) / step**2
        for j in range(i + 1, 3):
            ej = np.eye(3)[j] * step
            hessian[i, j] = (
                function(point + ei + ej)
                - function(point + ei - ej)
                - function(point - ei + ej)
                + function(point - ei - ej)
            ) / (4 * step**2)
            hessian[j, i] = hessian[i, j]
    return hessian


class RadialKernelMathematicalTests(unittest.TestCase):
    def test_exponential_and_lorentz_first_second_derivatives(self):
        # Avoid d=0: central differences there would evaluate negative radii.
        cases = (
            ("exponential", 2.0, 1.3, 1.17),
            ("exponential", 2.5, 1.3, 2.3),
            ("exponential", 3.5, 0.9, 1.2),
            ("lorentz", 3.0, 1.3, 1.8),
            ("lorentz", 6.5, 0.9, 1.15),
        )
        for kernel, order, scale, distance in cases:
            with self.subTest(kernel=kernel, order=order, scale=scale):
                phi, first, second = radial_kernel_derivatives(
                    np.array([distance]), np.array([scale]), kernel, order
                )
                value = lambda d: _reference_kernel(d, scale, kernel, order)
                h = 2e-4 * scale
                expected_first = (value(distance + h) - value(distance - h)) / (2 * h)
                expected_second = (
                    value(distance + h) - 2 * value(distance) + value(distance - h)
                ) / h**2
                self.assertAlmostEqual(float(phi[0]), value(distance), delta=1e-12)
                np.testing.assert_allclose(first[0], expected_first, rtol=2e-5, atol=1e-7)
                np.testing.assert_allclose(second[0], expected_second, rtol=3e-4, atol=2e-6)

    def test_radial_origin_is_twice_differentiable_for_supported_orders(self):
        for kernel, order in (("exponential", 2.0), ("exponential", 3.5),
                              ("lorentz", 2.0), ("lorentz", 6.5)):
            with self.subTest(kernel=kernel, order=order):
                value, first, second = radial_kernel_derivatives(
                    np.array([0.0]), np.array([1.7]), kernel, order
                )
                self.assertAlmostEqual(value[0], 1.0)
                self.assertAlmostEqual(first[0], 0.0)
                expected_second = -2.0 / 1.7**2 if order == 2.0 else 0.0
                self.assertAlmostEqual(second[0], expected_second, places=12)

    def test_original_narrow_kernel_can_underflow_in_float32(self):
        # An observed numerical risk, not an assertion that the kernel is useless.
        distance = 1.15 * 3.0
        scale = 0.3 * 3.0
        density, _, _ = radial_kernel_derivatives(
            np.array([distance]), np.array([scale]), "exponential", 3.5
        )
        self.assertGreater(float(density[0]), 0.0)  # double precision
        self.assertEqual(float(np.float32(density[0])), 0.0)


class DensityFieldMathematicalTests(unittest.TestCase):
    def setUp(self):
        self.points = np.array([[1.1, 0.4, -0.2], [0.2, 1.2, 0.5]], dtype=float)
        self.sources = np.array([
            [0.0, 0.0, 0.0], [1.9, -0.1, 0.6], [-0.4, 1.3, -1.1],
        ], dtype=float)
        self.weights = np.array([1.0, 0.4, -0.2], dtype=float)
        self.scales = np.array([[1.5, 2.2, 1.1], [0.9, 1.3, 1.6]], dtype=float)
        self.allowed = np.array([[True, False, True], [True, True, False]])

    def test_gradients_and_hessians_against_finite_differences_of_scalar_density(self):
        for kernel, order in (("exponential", 2.0), ("exponential", 2.5),
                              ("exponential", 3.5), ("lorentz", 3.0),
                              ("lorentz", 6.5)):
            with self.subTest(kernel=kernel, order=order):
                density, gradient, hessian = density_field_derivatives(
                    self.points, self.sources, self.weights,
                    self.scales, self.allowed, kernel, order,
                )
                for i, point in enumerate(self.points):
                    scalar = lambda x, idx=i: _reference_density(
                        x, self.sources, self.weights,
                        self.scales[idx], self.allowed[idx], kernel, order,
                    )
                    self.assertAlmostEqual(density[i], scalar(point), delta=1e-12)
                    fd_gradient = _finite_difference_gradient(scalar, point, 1e-5)
                    fd_hessian = _finite_difference_hessian(scalar, point, 3e-4)
                    np.testing.assert_allclose(gradient[i], fd_gradient, rtol=3e-5, atol=2e-6)
                    np.testing.assert_allclose(hessian[i], fd_hessian, rtol=5e-4, atol=5e-5)
                    np.testing.assert_allclose(hessian[i], hessian[i].T, rtol=0, atol=1e-13)

    def test_source_permutation_invariance(self):
        permutation = np.array([2, 0, 1])
        for kernel, order in (("exponential", 2.5), ("lorentz", 3.0)):
            original = density_field_derivatives(
                self.points, self.sources, self.weights,
                self.scales, self.allowed, kernel, order,
            )
            permuted = density_field_derivatives(
                self.points, self.sources[permutation], self.weights[permutation],
                self.scales[:, permutation], self.allowed[:, permutation], kernel, order,
            )
            for before, after in zip(original, permuted):
                np.testing.assert_allclose(before, after, rtol=1e-12, atol=1e-12)

    def test_translation_invariance_and_rotation_covariance(self):
        rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        translation = np.array([2.5, -0.5, 7.0])
        for kernel, order in (("exponential", 2.5), ("lorentz", 3.0)):
            density, gradient, hessian = density_field_derivatives(
                self.points, self.sources, self.weights,
                self.scales, self.allowed, kernel, order,
            )
            transformed = density_field_derivatives(
                self.points @ rotation.T + translation,
                self.sources @ rotation.T + translation,
                self.weights, self.scales, self.allowed, kernel, order,
            )
            np.testing.assert_allclose(transformed[0], density, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(transformed[1], gradient @ rotation.T,
                                       rtol=1e-12, atol=1e-12)
            expected_hessian = np.einsum("ai,nij,bj->nab", rotation, hessian, rotation)
            np.testing.assert_allclose(transformed[2], expected_hessian,
                                       rtol=1e-12, atol=1e-12)

    def test_absent_and_masked_sources_produce_zero_field(self):
        no_sources = density_field_derivatives(
            self.points, np.zeros((0, 3)), np.zeros(0),
            np.zeros((2, 0)), np.zeros((2, 0), dtype=bool),
            "exponential", 2.5,
        )
        all_masked = density_field_derivatives(
            self.points, self.sources, self.weights,
            self.scales, np.zeros_like(self.allowed), "exponential", 2.5,
        )
        for actual in (*no_sources, *all_masked):
            self.assertTrue(np.all(actual == 0))


class ImplicitSurfaceCurvatureMathematicalTests(unittest.TestCase):
    def test_curvature_of_sphere_plane_cylinder_and_saddle(self):
        radius = 2.0
        cases = (
            # Surface defined with the inward-pointing density gradient.
            ("sphere", [-2 * radius, 0, 0], np.diag([-2., -2., -2.]),
             1 / radius, 1 / radius**2, 1 / radius, 1 / radius),
            ("plane", [1, 0, 0], np.zeros((3, 3)),
             0., 0., 0., 0.),
            ("cylinder", [-2 * radius, 0, 0], np.diag([-2., -2., 0.]),
             1 / (2 * radius), 0., 0., 1 / radius),
            ("saddle", [0, 0, 1], np.diag([-1., 1., 0.]),
             0., -1., -1., 1.),
        )
        for name, g, h, expected_h, expected_k, expected_min, expected_max in cases:
            with self.subTest(surface=name):
                g = np.asarray([g], dtype=float)
                h = np.asarray([h], dtype=float)
                H, valid_h = mean_curvature(g, h)
                K, valid_k = gaussian_curvature(g, h)
                self.assertTrue(valid_h[0])
                self.assertTrue(valid_k[0])
                np.testing.assert_allclose(H[0], expected_h, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(K[0], expected_k, rtol=1e-12, atol=1e-12)
                k_min, k_max, valid = compute_principal_curvatures(H, K, valid_h & valid_k)
                self.assertTrue(valid[0])
                np.testing.assert_allclose(k_min[0], expected_min, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(k_max[0], expected_max, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(k_min[0] + k_max[0], 2 * H[0], atol=1e-12)
                np.testing.assert_allclose(k_min[0] * k_max[0], K[0], atol=1e-12)

    def test_curvature_is_invariant_to_positive_amplitude_scaling(self):
        g = np.array([[-4., 1., 0.5]])
        h = np.array([[[-1.2, 0.1, 0.0], [0.1, -2.0, 0.2], [0., 0.2, -0.8]]])
        H0, valid0 = mean_curvature(g, h)
        K0, valid_k0 = gaussian_curvature(g, h)
        self.assertTrue(valid0[0] and valid_k0[0])
        for factor in (0.01, 2.0, 100.0):
            H, valid_h = mean_curvature(g * factor, h * factor)
            K, valid_k = gaussian_curvature(g * factor, h * factor)
            self.assertTrue(valid_h[0] and valid_k[0])
            np.testing.assert_allclose(H, H0, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(K, K0, rtol=1e-12, atol=1e-12)

    def test_zero_gradient_and_negative_principal_discriminant_are_invalid(self):
        g = np.zeros((1, 3), dtype=float)
        h = np.eye(3, dtype=float)[None, :, :]
        H, valid_h = mean_curvature(g, h)
        K, valid_k = gaussian_curvature(g, h)
        self.assertFalse(valid_h[0])
        self.assertFalse(valid_k[0])
        self.assertTrue(np.isnan(H[0]))
        self.assertTrue(np.isnan(K[0]))
        k_min, k_max, valid = compute_principal_curvatures(
            np.array([0.0]), np.array([1.0]), np.array([True]),
        )
        self.assertFalse(valid[0])
        self.assertTrue(np.isnan(k_min[0]) and np.isnan(k_max[0]))

    def test_scale_aware_regular_mask_requires_absolute_and_relative_thresholds(self):
        density = np.array([1., 1., 0., 0.])
        gradient = np.array([[2e-6, 0, 0], [2e-8, 0, 0],
                             [2e-8, 0, 0], [0., 0, 0]])
        effective_scales = np.ones(4)
        valid = _regular_density_mask(
            density=density, gradient=gradient, effective_scales=effective_scales,
            absolute_epsilon=1e-8, relative_epsilon=1e-6,
        )
        np.testing.assert_array_equal(valid, [True, False, True, False])

    def test_atom_centered_one_source_matches_sphere_curvature(self):
        radii = np.array([1.5, 1.5])
        coords = np.array([[4.2, 0., 0.], [0., 0., 0.]])
        elements = np.array(["C", "O"])
        for kernel, order in (("exponential", 2.5), ("lorentz", 3.0)):
            with self.subTest(kernel=kernel):
                result = element_interactive_curvature_at_atoms(
                    coords=coords, mapped_symbols=elements,
                    atomic_radii=radii, atom_weights=np.ones(2),
                    target_element="C", source_element="O",
                    kernel=kernel, order=order, tau=1.3,
                )
                self.assertTrue(result["valid"][0])
                self.assertAlmostEqual(result["interaction_fraction"], 1.0)
                np.testing.assert_allclose(result["H"], [1 / 4.2], rtol=1e-12)
                np.testing.assert_allclose(result["K"], [1 / 4.2**2], rtol=1e-12)
                np.testing.assert_allclose(result["kappa_min"], [1 / 4.2], rtol=1e-7)
                np.testing.assert_allclose(result["kappa_max"], [1 / 4.2], rtol=1e-7)

    def test_vdw_exclusion_has_a_real_jump_at_boundary(self):
        # The cutoff is a hard selection, not a smooth switching function.
        # This test documents the discontinuity rather than pretending that
        # derivatives are defined when a pair crosses the cutoff.
        radii = np.array([1.5, 1.5])
        boundary = float(sum(radii))
        pair_scale = np.array([[1.3 * boundary]])
        for offset, expected_active in ((-1e-5, False), (0., False), (1e-5, True)):
            coords = np.array([[boundary + offset, 0., 0.], [0., 0., 0.]])
            target = coords[:1]
            source = coords[1:]
            dist = float(np.linalg.norm(target[0] - source[0]))
            allowed = np.array([[dist > boundary]])
            rho, _, _ = density_field_derivatives(
                target, source, np.ones(1), pair_scale,
                allowed, "exponential", 2.5,
            )
            self.assertEqual(bool(allowed[0, 0]), expected_active)
            if expected_active:
                self.assertGreater(float(rho[0]), 0.5)
            else:
                self.assertEqual(float(rho[0]), 0.)

    def test_vdw_boundary_and_missing_source_curvatures_are_masked(self):
        radii = np.array([1.5, 1.5])
        elems = np.array(["C", "O"])
        for distance in (2.9, 3.0):
            result = element_interactive_curvature_at_atoms(
                coords=np.array([[distance, 0., 0.], [0., 0., 0.]]),
                mapped_symbols=elems, atomic_radii=radii,
                atom_weights=np.ones(2), target_element="C", source_element="O",
                kernel="exponential", order=2.5, tau=1.3,
            )
            self.assertFalse(result["valid"][0])
            self.assertEqual(result["interaction_fraction"], 0.)
            for name in ("H", "K", "kappa_min", "kappa_max"):
                self.assertTrue(np.isnan(result[name][0]))
        no_source = element_interactive_curvature_at_atoms(
            coords=np.array([[4.2, 0., 0.], [0., 0., 0.]]),
            mapped_symbols=elems, atomic_radii=radii, atom_weights=np.ones(2),
            target_element="C", source_element="N",
            kernel="exponential", order=2.5, tau=1.3,
        )
        self.assertFalse(no_source["valid"][0])
        self.assertEqual(no_source["interaction_fraction"], 0.)


if __name__ == "__main__":
    unittest.main()
