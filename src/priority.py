"""High/Normal priority proxy for the 10 HumAID humanitarian categories."""

PRIORITY_MAP = {
    "requests_or_urgent_needs": "high",
    "injured_or_dead_people": "high",
    "missing_or_found_people": "high",
    "displaced_people_and_evacuations": "high",
    "infrastructure_and_utility_damage": "normal",
    "caution_and_advice": "normal",
    "rescue_volunteering_or_donation_effort": "normal",
    "other_relevant_information": "normal",
    "sympathy_and_support": "normal",
    "not_humanitarian": "normal",
}


def to_priority(label: str) -> str:
    """Return 'high' or 'normal' for a humanitarian label."""
    return PRIORITY_MAP[label]
