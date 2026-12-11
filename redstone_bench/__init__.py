"""redstone-bench: typed state-machine graph extractor, MC 26.3 verification oracle, and RL envs."""

from .configure import compute_filter_plan, configure_litematic_filters, detect_filter_slices
from .envs import BugManifest, FarmOptEnv, FarmTask, StorageDebugEnv, StorageTask, inject_storage_bug
from .graph import extract_circuit_graph
from .litematic import load_litematic
from .mca import extract_world_box
from .ontology import lift_minecraft_ontology
from .oracle import OracleRunner, locationality_sweep, resolve_oracle_config, verify_farm, verify_storage_sort
from .patch import inspect_region_window, patch_litematic, write_volume_to_litematic

__all__ = [
    "load_litematic",
    "extract_world_box",
    "extract_circuit_graph",
    "lift_minecraft_ontology",
    "detect_filter_slices",
    "compute_filter_plan",
    "configure_litematic_filters",
    "OracleRunner",
    "resolve_oracle_config",
    "verify_storage_sort",
    "locationality_sweep",
    "verify_farm",
    "patch_litematic",
    "write_volume_to_litematic",
    "inspect_region_window",
    "StorageDebugEnv",
    "StorageTask",
    "BugManifest",
    "inject_storage_bug",
    "FarmOptEnv",
    "FarmTask",
]
