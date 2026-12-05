from .base import Rule
from .commitments import CommitmentRule
from .disclosure import DisclosureRule
from .distress import DistressEscalationRule
from .hours import CallingHoursRule
from .optout import OptOutRule
from .sensitive import SensitiveDataRule


def default_rules() -> list[Rule]:
    return [DisclosureRule(), SensitiveDataRule(), CommitmentRule(),
            OptOutRule(), CallingHoursRule(), DistressEscalationRule()]


__all__ = ["Rule", "default_rules", "DisclosureRule", "SensitiveDataRule", "CommitmentRule",
           "OptOutRule", "CallingHoursRule", "DistressEscalationRule"]
