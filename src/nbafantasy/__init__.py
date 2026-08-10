"""NBA fantasy draft-rank projection model.

Pipeline order (enforced by the ``nbafantasy`` CLI, see ``nbafantasy.cli``):
collect -> features (injury FOPC -> age FOPC -> role FOPC) -> build-dataset
-> train -> predict -> evaluate.
"""

__version__ = "0.1.0"
