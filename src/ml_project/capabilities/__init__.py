"""Independent ML capability modules for the Apex Recruit AI Matching Center.

Each capability is self-contained and evaluated separately. Shared concerns
(feature extraction, model registry, experiment harness, evaluation metrics)
live in their existing modules and are imported here rather than duplicated.

Governance rules enforced throughout this package:
- Capabilities never write to the database.
- No capability returns a hiring decision; every output is decision support
  that requires human review.
- Nothing is reported as validated production behaviour unless it truly is.
- Unavailable capabilities report an explicit status instead of inventing
  predictions.
"""

from ml_project.capabilities.status import CapabilityState, CapabilityStatus

__all__ = ["CapabilityState", "CapabilityStatus"]
