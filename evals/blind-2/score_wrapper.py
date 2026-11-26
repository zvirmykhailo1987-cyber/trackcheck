"""The official command refused truth.json (key `note` in a hard negative, which FORMAT.md point 2 invites). Nothing was scored.
This wrapper drops that key before the reader; nothing else is changed and the detector is the frozen code."""
import json, sys
from dataclasses import fields
from pathlib import Path
import trackcheck.evals as E
print(E.__file__)
orig = E.Hard
keep = {f.name for f in fields(orig)}
E.Hard = lambda **k: orig(**{a: b for a, b in k.items() if a in keep})
sys.argv = ["trackcheck.evals", "--folder", "holdout", "--out", "first_run/holdout.json"]
raise SystemExit(E.main())
