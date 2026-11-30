"""Column schema and train-only fitting for G7 graph-feature normalization.

This module defines which raw feature columns are eligible for scaling,
fits their train statistics, and persists those statistics. It does not
persist graphs or training data.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Final

import numpy as np

from .config import GNNConfig
from .density_features import get_density_feature_names


_SCALABLE_ATOM_SCALARS: Final[tuple[tuple[str, str], ...]] = (
    ("include_formal_charge", "formal_charge"),
    ("include_heavy_atom_degree", "heavy_atom_degree"),
    ("include_attached_hydrogens", "attached_hydrogens"),
    ("include_atomic_mass", "atomic_mass"),
)

_SCALABLE_DG_PREFIXES: Final[tuple[str, ...]] = (
    "rho_",
    "H_",
    "K_",
    "kappa_min_",
    "kappa_max_",
)

_ALL_ATOM_SCALARS: Final[tuple[tuple[str, str], ...]] = (
    *_SCALABLE_ATOM_SCALARS,
    ("include_aromaticity", "aromaticity"),
    ("include_ring_membership", "ring_membership"),
)
_BOND_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "is_bonded",
    "bond_type_UNSPECIFIED",
    "bond_type_SINGLE",
    "bond_type_DOUBLE",
    "bond_type_TRIPLE",
    "bond_type_QUADRUPLE",
    "bond_type_QUINTUPLE",
    "bond_type_HEXTUPLE",
    "bond_type_ONEANDAHALF",
    "bond_type_TWOANDAHALF",
    "bond_type_THREEANDAHALF",
    "bond_type_FOURANDAHALF",
    "bond_type_FIVEANDAHALF",
    "bond_type_AROMATIC",
    "bond_type_IONIC",
    "bond_type_HYDROGEN",
    "bond_type_THREECENTER",
    "bond_type_DATIVEONE",
    "bond_type_DATIVE",
    "bond_type_DATIVEL",
    "bond_type_DATIVER",
    "bond_type_ZERO",
    "bond_is_aromatic",
    "bond_is_conjugated",
    "bond_is_in_ring",
)


@dataclass(frozen=True)
class FeatureStatistics:
    """Statistics fitted for one tensor group and its selected columns."""

    columns: tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray
    # A scalar is retained for unmasked groups for compatibility. DG groups
    # can have a different number of valid rows per curvature column.
    count: int | np.ndarray


@dataclass
class GraphFeatureNormalizer:
    """Train-fitted scaling with optional train-only robust curvature clipping.

    The default symmetric absolute-value 99.9th-percentile cap is applied
    only to valid H/K/principal-curvature observations when curvature is
    enabled. Raw graph tensors are never modified.
    """

    config: GNNConfig
    curvature_clip_quantile: float | None = 0.999
    columns: dict[str, tuple[str, ...]] = field(init=False)
    statistics: dict[str, FeatureStatistics] = field(default_factory=dict)
    curvature_clip_limits: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.config, GNNConfig):
            raise TypeError("config must be an instance of GNNConfig.")
        quantile = self.curvature_clip_quantile
        if quantile is not None:
            if (
                isinstance(quantile, bool)
                or not isinstance(quantile, (int, float))
                or not np.isfinite(quantile)
                or not 0.0 < quantile <= 1.0
            ):
                raise ValueError("curvature_clip_quantile must be in (0, 1] or None.")
            self.curvature_clip_quantile = float(quantile)
        self.columns = get_scalable_feature_columns(self.config)

    @classmethod
    def from_config(
        cls, config: GNNConfig, *, curvature_clip_quantile: float | None = 0.999
    ) -> "GraphFeatureNormalizer":
        """Create an unfitted normalizer; pass None for legacy z-score scaling."""
        return cls(config=config, curvature_clip_quantile=curvature_clip_quantile)

    @property
    def fitted(self) -> bool:
        """Whether train statistics have been fitted."""
        return bool(self.statistics)

    def fit(self, train_graphs) -> "GraphFeatureNormalizer":
        """Fit means and population standard deviations on ``train_graphs``.

        Statistics are computed independently for node and edge tensors. A
        configured group must provide at least one finite observation across
        the training graphs. Curvature values only contribute when their
        corresponding ``curvature_valid`` mask is active.
        """
        if isinstance(train_graphs, (str, bytes)):
            raise TypeError("train_graphs must be an iterable of graph objects.")
        try:
            graphs = list(train_graphs)
        except TypeError as exc:
            raise TypeError("train_graphs must be an iterable of graph objects.") from exc
        if not graphs:
            raise ValueError("train_graphs must contain at least one graph.")

        full_columns = _get_full_feature_columns(self.config)
        values_by_group: dict[str, list[list[np.ndarray]]] = {
            group: [[] for _ in names]
            for group, names in self.columns.items()
            if names
        }

        for graph_index, graph in enumerate(graphs):
            for group, selected_names in self.columns.items():
                if not selected_names:
                    continue
                values = _as_float_matrix(
                    getattr(graph, group, None),
                    group=group,
                    graph_index=graph_index,
                )
                expected_names = full_columns[group]
                if values.shape[1] != len(expected_names):
                    raise ValueError(
                        f"graph {graph_index} field {group!r} has {values.shape[1]} "
                        f"columns; expected {len(expected_names)}."
                    )
                selected_indices = [expected_names.index(name) for name in selected_names]
                selected_values = values[:, selected_indices]
                for column_index, column_name in enumerate(selected_names):
                    column_values = selected_values[:, column_index]
                    if group == "x_dg" and _is_curvature_value(column_name):
                        mask_name = _curvature_mask_name(column_name)
                        mask_index = expected_names.index(mask_name)
                        mask_values = values[:, mask_index]
                        if not np.isfinite(mask_values).all() or not np.isin(
                            mask_values, (0.0, 1.0)
                        ).all():
                            raise ValueError(
                                f"graph {graph_index} field {group!r} has an "
                                f"invalid {mask_name!r} mask; expected finite "
                                "binary values."
                            )
                        column_values = column_values[mask_values.astype(bool)]
                    if not np.isfinite(column_values).all():
                        raise ValueError(
                            f"graph {graph_index} field {group!r} contains "
                            "NaN or infinite values."
                        )
                    if column_values.size:
                        values_by_group[group][column_index].append(column_values)

        fitted: dict[str, FeatureStatistics] = {}
        clip_limits: dict[str, float] = {}
        clip_quantile = (
            self.curvature_clip_quantile
            if self.config.atomic_features.curvature_enabled
            else None
        )
        for group, selected_names in self.columns.items():
            if not selected_names:
                continue
            column_values = []
            for column_name, observations in zip(
                selected_names, values_by_group[group]
            ):
                if not observations:
                    raise ValueError(
                        f"no valid observations available for {group!r} "
                        f"column {column_name!r}."
                    )
                values = np.concatenate(observations, axis=0).astype(
                    np.float64, copy=False
                )
                if (
                    group == "x_dg"
                    and _is_curvature_value(column_name)
                    and clip_quantile is not None
                ):
                    # The mask has already filtered out invalid observations.
                    # Only train determines this cap; other splits reuse it.
                    limit = float(np.quantile(np.abs(values), clip_quantile))
                    clip_limits[column_name] = limit
                    values = np.clip(values, -limit, limit)
                column_values.append(values)
            means = np.array([np.mean(values) for values in column_values])
            stds = np.array([np.std(values, ddof=0) for values in column_values])
            counts = np.array([values.size for values in column_values], dtype=int)
            fitted[group] = FeatureStatistics(
                columns=selected_names,
                mean=means,
                std=stds,
                count=_collapse_counts(counts),
            )
        self.statistics = fitted
        self.curvature_clip_limits = clip_limits
        return self

    def transform_graph(self, graph):
        """Return a copy of ``graph`` with fitted numeric columns scaled.

        Only columns recorded by :meth:`fit` are changed. Curvature masks are
        preserved, and invalid curvature values are left at their raw neutral
        value rather than being treated as observations or transformed.
        """
        self._require_fitted()
        transformed = copy(graph)

        for group, statistics in self.statistics.items():
            values = getattr(graph, group, None)
            output = _clone_feature_matrix(
                values,
                group=group,
            )
            full_columns = _get_full_feature_columns(self.config)[group]
            _transform_matrix(
                output,
                full_columns=full_columns,
                statistics=statistics,
                group=group,
                curvature_clip_limits=self.curvature_clip_limits,
            )
            setattr(transformed, group, output)

        if hasattr(transformed, "x_chem") and hasattr(transformed, "x_dg"):
            transformed.x = _concatenate_node_features(
                transformed.x_chem,
                transformed.x_dg,
            )
        # A transformed graph must never remain eligible for the raw cache.
        # T6.7 validates this provenance marker before persistence.
        transformed.normalization_state = "normalized"
        return transformed

    def transform_graphs(self, graphs):
        """Return transformed copies for every graph in ``graphs``."""
        self._require_fitted()
        if isinstance(graphs, (str, bytes)):
            raise TypeError("graphs must be an iterable of graph objects.")
        try:
            return [self.transform_graph(graph) for graph in graphs]
        except TypeError as exc:
            raise TypeError("graphs must be an iterable of graph objects.") from exc

    def _require_fitted(self) -> None:
        if not self.fitted:
            raise RuntimeError("GraphFeatureNormalizer must be fitted before transforming.")

    def to_dict(self) -> dict:
        """Return a JSON-serializable representation of fitted statistics."""
        self._require_fitted()
        clipping_enabled = (
            self.config.atomic_features.curvature_enabled
            and self.curvature_clip_quantile is not None
        )
        return {
            "format_version": 2,
            "graph_config_id": self.config.graph_config_id,
            "curvature_clipping": {
                "method": "symmetric_abs_quantile" if clipping_enabled else "none",
                "quantile": self.curvature_clip_quantile if clipping_enabled else None,
                "limits": dict(self.curvature_clip_limits),
            },
            "columns": {
                group: list(names) for group, names in self.columns.items()
            },
            "statistics": {
                group: {
                    "columns": list(statistics.columns),
                    "mean": statistics.mean.tolist(),
                    "std": statistics.std.tolist(),
                    "count": _json_count(statistics.count),
                }
                for group, statistics in self.statistics.items()
            },
        }

    @classmethod
    def from_dict(cls, config: GNNConfig, payload: dict) -> "GraphFeatureNormalizer":
        """Restore fitted statistics from a dictionary and validate its schema."""
        if not isinstance(config, GNNConfig):
            raise TypeError("config must be a GNNConfig instance.")
        if not isinstance(payload, dict):
            raise TypeError("normalizer payload must be a dictionary.")
        version = payload.get("format_version")
        if version not in (1, 2):
            raise ValueError("unsupported normalizer format version.")

        # Legacy v1 normalizers must keep their original, untrimmed scaling.
        quantile: float | None = None
        limits: dict[str, float] = {}
        if version == 2:
            clipping = payload.get("curvature_clipping")
            if not isinstance(clipping, dict) or set(clipping) != {
                "method", "quantile", "limits"
            }:
                raise ValueError("invalid curvature_clipping metadata.")
            method = clipping["method"]
            raw_limits = clipping["limits"]
            if not isinstance(raw_limits, dict):
                raise ValueError("curvature clipping limits must be a mapping.")
            if method == "none":
                if clipping["quantile"] is not None or raw_limits:
                    raise ValueError("disabled curvature clipping must not have limits.")
            elif method == "symmetric_abs_quantile":
                if not config.atomic_features.curvature_enabled:
                    raise ValueError("curvature clipping requires enabled curvature.")
                quantile = clipping["quantile"]
                if (
                    isinstance(quantile, bool)
                    or not isinstance(quantile, (int, float))
                    or not np.isfinite(quantile)
                    or not 0.0 < quantile <= 1.0
                ):
                    raise ValueError("invalid curvature clipping quantile.")
                quantile = float(quantile)
                expected = {
                    name for name in get_scalable_feature_columns(config)["x_dg"]
                    if _is_curvature_value(name)
                }
                if set(raw_limits) != expected:
                    raise ValueError("curvature clipping limits do not match columns.")
                for name, value in raw_limits.items():
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not np.isfinite(value)
                        or value < 0.0
                    ):
                        raise ValueError(f"invalid curvature clipping limit for {name!r}.")
                    limits[name] = float(value)
            else:
                raise ValueError("unsupported curvature clipping method.")

        normalizer = cls.from_config(config, curvature_clip_quantile=quantile)
        if payload.get("graph_config_id") != config.graph_config_id:
            raise ValueError(
                "normalizer graph_config_id is incompatible with config."
            )
        expected_columns = {
            group: list(names) for group, names in normalizer.columns.items()
        }
        if payload.get("columns") != expected_columns:
            raise ValueError("normalizer columns are incompatible with config.")

        raw_statistics = payload.get("statistics")
        if not isinstance(raw_statistics, dict) or not raw_statistics:
            raise ValueError("normalizer payload must contain statistics.")
        statistics: dict[str, FeatureStatistics] = {}
        for group, raw in raw_statistics.items():
            if group not in normalizer.columns or not isinstance(raw, dict):
                raise ValueError(f"invalid normalizer statistics for {group!r}.")
            columns = tuple(raw.get("columns", ()))
            if columns != normalizer.columns[group]:
                raise ValueError(f"normalizer statistics columns mismatch for {group!r}.")
            mean = _load_statistic_array(raw.get("mean"), group=group, name="mean")
            std = _load_statistic_array(raw.get("std"), group=group, name="std")
            if mean.shape != std.shape or mean.shape != (len(columns),):
                raise ValueError(f"normalizer statistics shape mismatch for {group!r}.")
            if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std < 0).any():
                raise ValueError(f"normalizer statistics are not finite for {group!r}.")
            count = _load_count(raw.get("count"), expected_size=len(columns))
            statistics[group] = FeatureStatistics(
                columns=columns,
                mean=mean,
                std=std,
                count=_collapse_counts(count),
            )
        expected_groups = {group for group, names in normalizer.columns.items() if names}
        if set(statistics) != expected_groups:
            raise ValueError("normalizer statistics groups are incompatible with config.")
        normalizer.statistics = statistics
        normalizer.curvature_clip_limits = limits
        return normalizer

    def save(self, path: str | Path) -> Path:
        """Save fitted statistics as a versioned UTF-8 JSON artifact."""
        target = Path(path)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return target

    def save_json(self, path: str | Path) -> Path:
        """Compatibility alias for :meth:`save`."""
        return self.save(path)

    @classmethod
    def load(cls, path: str | Path, config: GNNConfig) -> "GraphFeatureNormalizer":
        """Load a JSON statistics artifact for ``config``."""
        source = Path(path)
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid normalizer JSON: {source}") from exc
        return cls.from_dict(config, payload)

    @classmethod
    def load_json(cls, path: str | Path, config: GNNConfig) -> "GraphFeatureNormalizer":
        """Compatibility alias for :meth:`load`."""
        return cls.load(path, config)


def get_scalable_feature_columns(
    config: GNNConfig,
) -> dict[str, tuple[str, ...]]:
    """Return the ordered raw columns eligible for numeric scaling.

    The result is grouped by the tensors that own the columns. ``x`` is not
    returned because it is the concatenation of ``x_chem`` and ``x_dg``;
    later transforms can update those source tensors and rebuild ``x``.

    Included columns are continuous or count-like numeric values:

    * scalar chemical atom features in ``x_chem``;
    * density and curvature values in ``x_dg``;
    * distance and Gaussian RBF columns in ``edge_attr``.

    Atomic numbers, one-hot columns, binary flags, and ``curvature_valid``
    masks are deliberately excluded.
    """
    if not isinstance(config, GNNConfig):
        raise TypeError("config must be a GNNConfig instance.")

    atomic_config = config.atomic_features
    x_chem = tuple(
        feature_name
        for enabled_field, feature_name in _SCALABLE_ATOM_SCALARS
        if getattr(atomic_config, enabled_field)
    )

    density_names = get_density_feature_names(atomic_config)
    x_dg = tuple(
        feature_name
        for feature_name in density_names
        if feature_name.startswith(_SCALABLE_DG_PREFIXES)
    )

    edge_names: list[str] = []
    if config.graph.include_distance:
        edge_names.append("distance")
    if config.graph.include_rbf:
        edge_names.extend(
            f"gaussian_rbf_center_{index}"
            for index in range(config.graph.rbf_num_centers)
        )

    return {
        "x_chem": x_chem,
        "x_dg": x_dg,
        "edge_attr": tuple(edge_names),
    }


def get_scalable_feature_names(
    config: GNNConfig,
) -> dict[str, tuple[str, ...]]:
    """Compatibility alias for :func:`get_scalable_feature_columns`."""
    return get_scalable_feature_columns(config)


def _get_full_feature_columns(config: GNNConfig) -> dict[str, tuple[str, ...]]:
    """Return full tensor schemas without importing RDKit or PyTorch."""
    atomic_config = config.atomic_features
    x_chem: list[str] = [
        feature_name
        for enabled_field, feature_name in _ALL_ATOM_SCALARS
        if getattr(atomic_config, enabled_field)
    ]
    if atomic_config.include_hybridization:
        x_chem.extend(
            f"hybridization_{value}"
            for value in atomic_config.hybridization_types
        )
    if atomic_config.include_chirality:
        x_chem.extend(
            f"chirality_{value}" for value in atomic_config.chirality_types
        )
    if atomic_config.include_cip:
        x_chem.extend(f"cip_{value}" for value in atomic_config.cip_types)

    edge_attr = list(_BOND_FEATURE_NAMES) if config.graph.include_bond_features else []
    if config.graph.include_distance:
        edge_attr.append("distance")
    if config.graph.include_rbf:
        edge_attr.extend(
            f"gaussian_rbf_center_{index}"
            for index in range(config.graph.rbf_num_centers)
        )
    return {
        "x_chem": tuple(x_chem),
        "x_dg": get_density_feature_names(atomic_config),
        "edge_attr": tuple(edge_attr),
    }


def _is_curvature_value(name: str) -> bool:
    """Return whether a DG column is a masked curvature value."""
    return name.startswith(("H_", "K_", "kappa_min_", "kappa_max_"))


def _curvature_mask_name(name: str) -> str:
    """Return the validity-mask column paired with one curvature value."""
    for prefix in ("H_", "K_", "kappa_min_", "kappa_max_"):
        if name.startswith(prefix):
            return f"curvature_valid_{name[len(prefix):]}"
    raise ValueError(f"not a curvature value column: {name!r}")


def _collapse_counts(counts: np.ndarray) -> int | np.ndarray:
    """Keep a scalar count when every selected column has the same count."""
    if np.all(counts == counts[0]):
        return int(counts[0])
    return counts


def _json_count(count: int | np.ndarray) -> int | list[int]:
    """Convert a scalar or per-column count to JSON-native values."""
    if isinstance(count, np.ndarray):
        return [int(value) for value in count.tolist()]
    return int(count)


def _load_statistic_array(value, *, group: str, name: str) -> np.ndarray:
    """Load one one-dimensional finite statistic vector."""
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {name} statistics for {group!r}.") from exc
    if array.ndim != 1:
        raise ValueError(f"{name} statistics for {group!r} must be one-dimensional.")
    return array


def _load_count(value, *, expected_size: int) -> np.ndarray:
    """Load and validate scalar/per-column observation counts."""
    if isinstance(value, bool):
        raise ValueError("normalizer count must be a non-negative integer.")
    if isinstance(value, (int, np.integer)):
        counts = np.full(expected_size, int(value), dtype=int)
    else:
        try:
            counts = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("normalizer count must be an integer or list.") from exc
        if counts.ndim != 1 or counts.shape != (expected_size,):
            raise ValueError("normalizer count list has an invalid shape.")
        if not np.isfinite(counts).all() or not np.equal(counts, counts.astype(int)).all():
            raise ValueError("normalizer count must contain integers.")
        counts = counts.astype(int)
    if (counts < 1).any():
        raise ValueError("normalizer count must be positive.")
    return counts


def _clone_feature_matrix(value, *, group: str):
    """Clone a graph matrix while retaining its tensor/array implementation."""
    if value is None:
        raise ValueError(f"graph is missing required field {group!r}.")
    if hasattr(value, "clone"):
        return value.clone()
    try:
        return np.asarray(value, dtype=np.float64).copy()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"graph field {group!r} must be numeric.") from exc


def _transform_matrix(
    output,
    *,
    full_columns: tuple[str, ...],
    statistics: FeatureStatistics,
    group: str,
    curvature_clip_limits: dict[str, float] | None = None,
) -> None:
    """Apply one group's statistics in place to a cloned matrix."""
    if output.ndim != 2 or output.shape[1] != len(full_columns):
        raise ValueError(
            f"graph field {group!r} has shape {tuple(output.shape)}; expected "
            f"[N, {len(full_columns)}]."
        )
    scales = np.where(statistics.std > 0.0, statistics.std, 1.0)
    for statistic_index, column_name in enumerate(statistics.columns):
        column_index = full_columns.index(column_name)
        valid_rows = None
        if group == "x_dg" and _is_curvature_value(column_name):
            mask_index = full_columns.index(_curvature_mask_name(column_name))
            valid_rows = _column_as_numpy(output[:, mask_index]).astype(bool)
        values = _column_as_numpy(output[:, column_index])
        if valid_rows is None:
            valid_rows = np.ones(values.shape[0], dtype=bool)
        if not np.isfinite(values[valid_rows]).all():
            raise ValueError(
                f"graph field {group!r} contains NaN or infinite values in "
                f"column {column_name!r}."
            )
        if group == "x_dg" and curvature_clip_limits and column_name in curvature_clip_limits:
            limit = curvature_clip_limits[column_name]
            values = np.clip(values, -limit, limit)
        normalized = (values - statistics.mean[statistic_index]) / scales[statistic_index]
        _assign_column_values(output, column_index, normalized, valid_rows)


def _column_as_numpy(values) -> np.ndarray:
    """Convert a one-dimensional tensor/array view for validation and masks."""
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    return np.asarray(values, dtype=np.float64)


def _assign_column_values(output, column_index: int, values: np.ndarray, rows: np.ndarray) -> None:
    """Assign normalized values to either a NumPy or PyTorch matrix."""
    if hasattr(output, "new_tensor"):
        output[rows, column_index] = output.new_tensor(values[rows])
    else:
        output[rows, column_index] = values[rows]


def _concatenate_node_features(x_chem, x_dg):
    """Rebuild the public ``x`` field from its transformed source tensors."""
    if hasattr(x_chem, "new_tensor"):
        import torch

        return torch.cat((x_chem, x_dg), dim=1)
    return np.concatenate((x_chem, x_dg), axis=1)


def _as_float_matrix(value, *, group: str, graph_index: int) -> np.ndarray:
    """Convert a graph tensor/array to a finite-checkable 2-D float matrix."""
    if value is None:
        raise ValueError(
            f"graph {graph_index} is missing required field {group!r}."
        )
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"graph {graph_index} field {group!r} must be numeric."
        ) from exc
    if matrix.ndim != 2:
        raise ValueError(
            f"graph {graph_index} field {group!r} must be a 2-D matrix; "
            f"got shape {matrix.shape}."
        )
    return matrix
