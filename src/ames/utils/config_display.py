from collections.abc import Sequence

import rich
import rich.syntax
import rich.tree
from lightning_utilities.core.rank_zero import rank_zero_only
from omegaconf import DictConfig, OmegaConf


@rank_zero_only
def print_config_tree(
    cfg: DictConfig,
    print_order: Sequence[str] = (
        "datamodule",
        "model",
        "callbacks",
        "logger",
        "trainer",
        "tuner",
        "paths",
        "print_config",
    ),
    resolve: bool = False,
) -> None:
    """Print a Hydra configuration as a Rich tree."""
    style = "dim"
    tree = rich.tree.Tree("CONFIG", style=style, guide_style=style)
    fields = [field for field in print_order if field in cfg]
    fields.extend(field for field in cfg if field not in fields)

    for field in fields:
        branch = tree.add(field, style=style, guide_style=style)
        value = cfg[field]
        content = OmegaConf.to_yaml(value, resolve=resolve) if isinstance(value, DictConfig) else str(value)
        branch.add(rich.syntax.Syntax(content, "yaml"))

    rich.print(tree)
