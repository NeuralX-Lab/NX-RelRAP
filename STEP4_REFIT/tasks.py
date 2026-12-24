ALL_12_TASKS = [
    # 5 fast tasks first so progress & metrics appear immediately
    "rel-f1/driver-top3",
    "rel-f1/driver-dnf",
    "rel-event/user-repeat",
    "rel-event/user-ignore",
    "rel-trial/study-outcome",
    # 7 large tasks
    "rel-avito/user-visits",
    "rel-avito/user-clicks",
    "rel-hm/user-churn",
    "rel-stack/user-engagement",
    "rel-stack/user-badge",
    "rel-amazon/item-churn",
    "rel-amazon/user-churn",
]

SMALL_5 = set(ALL_12_TASKS[:5])


def seeds_for(t):
    return [42, 43, 44, 45]

