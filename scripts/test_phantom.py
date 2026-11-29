"""Algorithm self-test without Slicer:  python scripts/test_phantom.py  (needs numpy, SimpleITK)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ParanasalSinusSegmentation"))
from sinus_core import auto_segment, class_name_tr  # noqa: E402
from sinus_core.phantom import make_phantom  # noqa: E402

r = auto_segment(make_phantom(), np.diag([-1.0, -1.0, 1.0, 1.0]))
found = {c.class_id for c in r.components}
for c in sorted(r.components, key=lambda c: c.class_id):
    print(f"{class_name_tr(c.class_id):28s} {c.final_cc:6.2f} cc")
missing = {1, 2, 3, 4, 5, 6} - found
assert not missing, f"missing classes: {missing}"
print("OK")
