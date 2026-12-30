"""Adapter registry mapping pilot_tools.yaml adapter_key values to adapter classes."""

from __future__ import annotations

from typing import Any, Mapping

from assayloop.tools.adapters.admet import (
    AdmetAiAdapter,
    MapLightGnnAdapter,
    PhyschemEccsPfiAdapter,
    PkSmartAdapter,
    SmartCypAdapter,
)
from assayloop.tools.adapters.base import (
    AdapterRunResult,
    ToolAdapter,
    select_stratified_smoke_subset,
)
from assayloop.tools.adapters.boltz2 import Boltz2Adapter
from assayloop.tools.adapters.docking import (
    AutoDock4Adapter,
    GninaAdapter,
    MetalProGNetAdapter,
    UniDockVinaAdapter,
)
from assayloop.tools.adapters.historical_hlm import T5HistHlmLgbmAdapter

_ADAPTER_CLASSES: dict[str, type[ToolAdapter]] = {
    "unidock_vina": UniDockVinaAdapter,
    "gnina_1_3": GninaAdapter,
    "boltz2_conf": Boltz2Adapter,
    "boltz2_aff": Boltz2Adapter,
    "autodock4zn": AutoDock4Adapter,
    "autodock4": AutoDock4Adapter,
    "metalprognet": MetalProGNetAdapter,
    "maplight_gnn": MapLightGnnAdapter,
    "admet_ai": AdmetAiAdapter,
    "pksmart": PkSmartAdapter,
    "smartcyp": SmartCypAdapter,
    "physchem_eccs_pfi": PhyschemEccsPfiAdapter,
    "t5_hist_hlm_lgbm": T5HistHlmLgbmAdapter,
}


def build_tool_adapter(tool_id: str, tool_config: Mapping[str, Any]) -> ToolAdapter:
    """Instantiate the registered adapter matching tool_config['adapter_key']."""
    key = str(tool_config.get("adapter_key", tool_id))
    cls = _ADAPTER_CLASSES.get(key)
    if cls is None:
        raise KeyError(
            f"Unknown tool adapter_key '{key}' for '{tool_id}'. "
            f"Known keys: {sorted(_ADAPTER_CLASSES)}"
        )
    return cls(tool_id, tool_config)


__all__ = [
    "AdapterRunResult",
    "ToolAdapter",
    "build_tool_adapter",
    "select_stratified_smoke_subset",
]
