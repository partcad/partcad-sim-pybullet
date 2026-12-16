#
# PartCAD, 2026
#
# Licensed under Apache License, Version 2.0.
#
"""What every test here needs: PartCAD's sandbox helpers on the path.

A plugin's scripts run in PartCAD's sandbox, where PartCAD's 'wrappers' --
'kinematics', 'naming', 'urdf_common' -- are importable by name; this puts the
same directory of the installed PartCAD on the path, so that the tests import
them as the scripts do.
"""

import os
import sys

import importlib.util

# Found rather than imported: the helpers are plain modules a sandbox imports
# by name, and importing PartCAD itself would need everything it depends on.
_spec = importlib.util.find_spec("partcad")
WRAPPERS = os.path.join(os.path.dirname(_spec.origin), "wrappers") if _spec and _spec.origin else None
if WRAPPERS and os.path.isdir(WRAPPERS) and WRAPPERS not in sys.path:
    sys.path.append(WRAPPERS)

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
