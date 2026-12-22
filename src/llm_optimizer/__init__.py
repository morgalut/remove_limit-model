"""Local-first LLM Optimizer SDK core (specification V2.0).

The core package must never import Torch, Transformers or any vendored package
(spec section 03, ADR-001/ADR-008). Heavy work runs in isolated worker processes.
"""

__version__ = "0.0.1"
SPEC_REVISION = "2.0"
