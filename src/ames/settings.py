import os
import re
from pathlib import Path

from omegaconf import OmegaConf


SMARTS = {
    "halide": "[CX4,CX3,c;!$([#6]=[OX1])][F,Cl,Br,I]",
    "amine": "[NX3]([#1,#6&!$([CX3]=[O,S,N,C])&!$([#6]([NX3])[N,O,S,P])&!$(C([NX3])#N)])([#1,#6&!$([CX3]=[O,S,N,C])&!$([#6]([NX3])[N,O,S,P])&!$(C([NX3])#N)])[#1,#6&!$([CX3]=[O,S,N,C])&!$([#6]([NX3])[N,O,S,P])&!$(C([NX3])#N)]",
    "carboxylic_esters": " [#1,#6][CX3](=[OX1])[OX2][#6&!$([CX3]=[OX1,SX1,NX2])]",
    "ketone": "[#6&!$(C#N)][CX3](=[OX1])[#6&!$(C#N)]",
    "ether": " [#6&!$([CX4]([OX2])([#7,O,S,F,Cl,Br,I,P]))&!$([CX3]([OX2])=[OX1,SX1,NX2,C])][OX2][#6&!$([CX4]([OX2])([#7,O,S,F,Cl,Br,I,P]))&!$([CX3]([OX2])=[OX1,SX1,NX2,C])]",
    "carboxylic_acid": "[#1,#6][CX3](=[OX1])[OX2H1]",
    "arene": "c1ccccc1",
    "carboxylic_amides": "[#1,#6][CX3](=[OX1])[NX3]([#1,#6&!$([CX3]=[OX1,SX1,NX1])])[#1,#6&!$([CX3]=[OX1,SX1,NX1])]",
    "nitro": "[#6&!$([CX3]=[OX1,SX1])][$([NX3](=[OX1])=[OX1]),$([NX3+](=[OX1])[O-])]",
    "hydroxyl": "[#6&!$([CX4]([OH1])[#8,#16,#7,#15])&!$([CX3]([OH1])=[OX1,SX1,NH2,C])][OH1]",
}

CORE_SMARTS = {
    "halide": "[F,Cl,Br,I]",
    "amine": "[NX3]",
    "carboxylic_esters": "[CX3](=[OX1])[OX2][#6]",
    "ketone": "[CX3](=[OX1])",
    "ether": "[#6][OX2][#6]",
    "carboxylic_acid": "[CX3](=[OX1])[OX2H1]",
    "arene": "c1ccccc1",
    "carboxylic_amides": "[CX3](=[OX1])[NX3]",
    "nitro": "[NX3+](=[OX1])[O-]",
    "hydroxyl": "[OX2H1]",
}

SMARTS_NAMES = tuple(SMARTS)
NUM_LABELS = len(SMARTS_NAMES)
if tuple(CORE_SMARTS) != SMARTS_NAMES:
    raise ValueError("core SMARTS must use the canonical functional-group order")


def environment_path(key: str, default_path: Path) -> Path:
    """Resolve a project path and expose it to Hydra's environment resolver."""
    if key not in os.environ:
        os.environ[key] = default_path.resolve().as_posix()
    return Path(os.environ[key]).resolve()


PROJECT_ROOT = environment_path("PROJECT_ROOT", default_path=Path(__file__).parent.parent.parent)
DATA_DIR = environment_path("DATA_DIR", default_path=PROJECT_ROOT / "data")
CONFIG_DIR = environment_path("CONFIG_DIR", default_path=PROJECT_ROOT / "config")
LOG_DIR = environment_path("LOG_DIR", default_path=PROJECT_ROOT / "logs")


def checkpoint_run_name(checkpoint_path: str) -> str:
    """Derive a stable analysis name from a regular or multirun checkpoint path."""
    checkpoint = Path(checkpoint_path).expanduser()
    run_dir = checkpoint.parent.parent if checkpoint.parent.name == "checkpoints" else None
    if run_dir is not None and run_dir.parent.name == "runs":
        name = run_dir.name
    elif run_dir is not None and run_dir.parent.parent.name == "multiruns":
        name = f"{run_dir.parent.name}-{run_dir.name}"
    else:
        name = checkpoint.stem
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-.") or "analysis"


OmegaConf.register_new_resolver("checkpoint_run_name", checkpoint_run_name, replace=True)
