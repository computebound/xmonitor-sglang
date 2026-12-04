"""Category 1: Representation Decision Models (White-Box / Inline)."""

from .base import (
    RMSNorm,
    apply_anchor_centering,
    build_prompt_shift_pool,
    passage_bag_pool,
)
from .causal_dflash import CausalDFlashCompanion, DFlashKVBlock
from .deepmind_probes import (
    DeepMindAttentionProbe,
    DeepMindMaxRollingMeansProbe,
    DeepMindMultiMaxProbe,
)
from .mlp import StatelessMLPProbe

try:
    from .dom import GoodfireDoMMonitor
    from .linear import ApolloLinearProbe
except ImportError:
    GoodfireDoMMonitor = None  # type: ignore[assignment,misc]
    ApolloLinearProbe = None   # type: ignore[assignment,misc]

__all__ = [
    "RMSNorm",
    "apply_anchor_centering",
    "build_prompt_shift_pool",
    "passage_bag_pool",
    "GoodfireDoMMonitor",
    "ApolloLinearProbe",
    "DeepMindAttentionProbe",
    "DeepMindMultiMaxProbe",
    "DeepMindMaxRollingMeansProbe",
    "StatelessMLPProbe",
    "DFlashKVBlock",
    "CausalDFlashCompanion",
]
