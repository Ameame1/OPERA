from .reader import EMPTY


def choose(base, record, policy):
    if record["status"] != "proposed":
        return base
    if base == EMPTY or policy == "explore" or (policy == "guard" and record["strong"]):
        return record["answer"]
    return base
