from __future__ import annotations

import sys
import types


def _install_comfy_stubs() -> None:
    if "comfy.conds" in sys.modules:
        return

    comfy = types.ModuleType("comfy")
    conds = types.ModuleType("comfy.conds")

    class CONDList(list):
        pass

    conds.CONDList = CONDList
    comfy.conds = conds
    sys.modules["comfy"] = comfy
    sys.modules["comfy.conds"] = conds


_install_comfy_stubs()
