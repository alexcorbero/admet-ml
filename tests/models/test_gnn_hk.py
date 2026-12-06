"""T15.1 model integration: torch G7-C-HK graphs use 68 node input columns."""
import unittest
from types import SimpleNamespace

import numpy as np

try:
    import torch
    import torch_geometric
except ModuleNotFoundError:  # pragma: no cover - optional developer environment
    torch = None
    torch_geometric = None

from src.gnn.config import AtomicFeaturesConfig, GNNConfig, ModelConfig, NormalizationConfig
from src.gnn.density_features import get_density_feature_names
from src.gnn.normalizer import GraphFeatureNormalizer, _get_full_feature_columns
from src.models.gnn import MolecularGNN


@unittest.skipUnless(torch is not None and torch_geometric is not None,
                     "torch and PyG are required for G7-C-HK model integration")
class G7CHKModelTests(unittest.TestCase):
    def test_torch_preprocessing_and_checkpoint_forward(self):
        config = GNNConfig(
            atomic_features=AtomicFeaturesConfig(
                density_enabled=True, curvature_enabled=True,
                dg_kernel="lorentz", dg_kernel_configs=((2.0, 1.3),),
            ),
            normalization=NormalizationConfig(curvature_feature_set="hk"),
            model=ModelConfig(hidden_dim=8, num_message_passing_layers=1,
                              dropout=0.0, residual_connections=False),
        )
        schema = _get_full_feature_columns(config)
        names = get_density_feature_names(config.atomic_features)
        dg = torch.zeros((3, len(names)), dtype=torch.float32)
        for i, name in enumerate(names):
            if name.startswith("rho_"):
                dg[:, i] = torch.tensor([1., 2., 3.])
            elif name.startswith("H_"):
                dg[:, i] = torch.tensor([1., 2., 3.])
            elif name.startswith("K_"):
                dg[:, i] = torch.tensor([2., 3., 4.])
            elif name.startswith("curvature_valid_"):
                dg[:, i] = 1.
        chem = torch.zeros((3, len(schema["x_chem"])), dtype=torch.float32)
        edge_dim = len(schema["edge_attr"])
        edges = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
        attrs = torch.zeros((4, edge_dim), dtype=torch.float32)
        graph = SimpleNamespace(
            z=torch.tensor([6, 8, 1], dtype=torch.long),
            x_chem=chem, x_dg=dg, x=torch.cat((chem, dg), dim=1),
            edge_index=edges, edge_attr=attrs,
            normalization_state="raw",
        )
        normalizer = GraphFeatureNormalizer.from_config(config).fit([graph])
        transformed = normalizer.transform_graph(graph)
        self.assertIsInstance(transformed.x, torch.Tensor)
        self.assertEqual(tuple(transformed.x_dg.shape), (3, 48))
        self.assertEqual(tuple(transformed.x.shape), (3, 68))
        self.assertEqual(tuple(graph.x.shape), (3, 92))
        model = MolecularGNN(config, edge_dim=edge_dim).eval()
        prediction = model(transformed)
        self.assertEqual(tuple(prediction.shape), (1,))
        self.assertTrue(torch.isfinite(prediction).all().item())
        self.assertEqual(model.node_encoder.projection.in_features,
                         config.model.hidden_dim + 68)
        clone = MolecularGNN(config, edge_dim=edge_dim).eval()
        clone.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(clone(transformed), prediction)


if __name__ == "__main__":
    unittest.main()
