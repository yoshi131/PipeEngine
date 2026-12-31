"""Prefill policy for the 4096-row MUSE backend with a 4096-row draft ring."""

def retained_prefix(total: int, common: int, high: int) -> int:
    """Call after validating cache ownership, token equality and final-logit exclusion."""
    if not 0 <= common < total or high < common:
        raise ValueError("invalid prefix or history length")
    # Retain the 2047 preceding rows needed for local attention.
    minimum = high - 4096 + 2047 if high > 4096 else 0
    if common < minimum:
        return 0
    if total - common == 4095 and common > 1 and common - 1 >= minimum:
        return common - 1
    return common
