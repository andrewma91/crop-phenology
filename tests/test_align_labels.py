import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from data.align_labels import nass_week_to_population_mean


def test_hand_derived_midseason_example():
    week = pd.Series({"PLANTED": 95, "EMERGED": 85, "SILKING": 30, "DOUGH": 10, "DENT": 2})
    result = nass_week_to_population_mean(week, "CORN")
    assert abs(result-0.381)<1e-6, f"expected 0.381, got {result}"

def test_nothing_planted_yet_is_near_zero():
    week = pd.Series({"PLANTED": 0, "EMERGED": 0})
    result = nass_week_to_population_mean(week,"CORN")
    assert result is not None and result<0.05, f"expected near 0, got {result}"

def test_fully_past_all_reported_stages_is_high():
    week = pd.Series({"PLANTED": 100, "EMERGED": 100, "SILKING": 100, "DOUGH": 100, "DENT": 100})
    result = nass_week_to_population_mean(week, "CORN")
    assert abs(result-0.90)<1e-6, f"expected 0.90, got {result}"

def test_single_stage_returns_none():
    week = pd.Series({"PLANTED": 60})
    assert nass_week_to_population_mean(week, "CORN") is None


def test_monotonicity_violation_warns_not_crashes():
    import warnings

    week = pd.Series({"PLANTED": 40, "EMERGED": 90})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = nass_week_to_population_mean(week, "CORN")
        assert any("monotonically" in str(w.message) for w in caught), "expected a monotonicity warning"
    assert result is not None


def test_falling_leaves_name_matches_real_api_data():
    from data.align_labels import PHENOPHASE_POSITIONS, npn_observation_to_progress_lower_bound

    real_phenophase_names_seen_in_api_response = ["Breaking leaf buds", "Early season leaf expansion", "Leaves", "Flowers or flower buds", "Open flowers", "Fruits", "Ripe fruits", "Recent fruit or seed drop", "Colored leaves", "Falling leaves"]
    missing = [name for name in real_phenophase_names_seen_in_api_response if name not in PHENOPHASE_POSITIONS]
    assert not missing, f"PHENOPHASE_POSITIONS is missing real phenophase names: {missing}"

    row = pd.Series({"phenophase_status": 1, "phenophase_description": "Falling leaves"})
    result = npn_observation_to_progress_lower_bound(row)
    assert result is not None, "'Falling leaves' should resolve to a position, not silently return None"


def test_build_nass_weak_labels_handles_silage_collision_and_stays_monotonic():
    from data.align_labels import build_nass_weak_labels

    rows = []

    def add(week, short_desc, value):
        rows.append({"state_alpha": "IA", "year": 2020, "reference_period_desc": f"WEEK #{week}", "short_desc": short_desc, "Value": value})

    add(20, "CORN-PROGRESS, MEASURED IN PCT PLANTED", 95)
    add(20, "CORN-PROGRESS, MEASURED IN PCT EMERGED", 80)
    add(24, "CORN-PROGRESS, MEASURED IN PCT EMERGED", 99)
    add(25, "CORN-PROGRESS, MEASURED IN PCT SILKING", 0)
    add(40, "CORN, GRAIN-PROGRESS, MEASURED IN PCT HARVESTED", 20)
    add(40, "CORN, SILAGE-PROGRESS, MEASURED IN PCT HARVESTED", 15)
    add(40, "CORN-PROGRESS, MEASURED IN PCT DENTED", 90)

    df = pd.DataFrame(rows)
    result = build_nass_weak_labels(df, "CORN")

    result = result.sort_values("week")
    values_by_week = dict(zip(result["week"], result["progress_label"]))
    weeks_in_order = sorted(values_by_week, key=lambda w: int(w.split("#")[1]))
    ordered_values = [values_by_week[w] for w in weeks_in_order]

    assert ordered_values == sorted(ordered_values), (f"progress must be non-decreasing across the season, got {ordered_values}")

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from data.align_labels import nass_week_to_population_mean


def test_hand_derived_midseason_example():
    week = pd.Series({"PLANTED": 95, "EMERGED": 85, "SILKING": 30, "DOUGH": 10, "DENT": 2})
    result = nass_week_to_population_mean(week, "CORN")
    assert abs(result-0.381)<1e-6, f"expected 0.381, got {result}"

def test_nothing_planted_yet_is_near_zero():
    week = pd.Series({"PLANTED": 0, "EMERGED": 0})
    result = nass_week_to_population_mean(week,"CORN")
    assert result is not None and result<0.05, f"expected near 0, got {result}"

def test_fully_past_all_reported_stages_is_high():
    week = pd.Series({"PLANTED": 100, "EMERGED": 100, "SILKING": 100, "DOUGH": 100, "DENT": 100})
    result = nass_week_to_population_mean(week, "CORN")
    assert abs(result-0.90)<1e-6, f"expected 0.90, got {result}"

def test_single_stage_returns_none():
    week = pd.Series({"PLANTED": 60})
    assert nass_week_to_population_mean(week, "CORN") is None


def test_monotonicity_violation_warns_not_crashes():
    import warnings

    week = pd.Series({"PLANTED": 40, "EMERGED": 90})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = nass_week_to_population_mean(week, "CORN")
        assert any("monotonically" in str(w.message) for w in caught), "expected a monotonicity warning"
    assert result is not None


def test_falling_leaves_name_matches_real_api_data():
    from data.align_labels import PHENOPHASE_POSITIONS, npn_observation_to_progress_lower_bound

    real_phenophase_names_seen_in_api_response = ["Breaking leaf buds", "Early season leaf expansion", "Leaves", "Flowers or flower buds", "Open flowers", "Fruits", "Ripe fruits", "Recent fruit or seed drop", "Colored leaves", "Falling leaves"]
    missing = [name for name in real_phenophase_names_seen_in_api_response if name not in PHENOPHASE_POSITIONS]
    assert not missing, f"PHENOPHASE_POSITIONS is missing real phenophase names: {missing}"

    row = pd.Series({"phenophase_status": 1, "phenophase_description": "Falling leaves"})
    result = npn_observation_to_progress_lower_bound(row)
    assert result is not None, "'Falling leaves' should resolve to a position, not silently return None"


def test_build_nass_weak_labels_handles_silage_collision_and_stays_monotonic():
    from data.align_labels import build_nass_weak_labels

    rows = []

    def add(week, short_desc, value):
        rows.append({"state_alpha": "IA", "year": 2020, "reference_period_desc": f"WEEK #{week}", "short_desc": short_desc, "Value": value})

    add(20, "CORN-PROGRESS, MEASURED IN PCT PLANTED", 95)
    add(20, "CORN-PROGRESS, MEASURED IN PCT EMERGED", 80)
    add(24, "CORN-PROGRESS, MEASURED IN PCT EMERGED", 99)
    add(25, "CORN-PROGRESS, MEASURED IN PCT SILKING", 0)
    add(40, "CORN, GRAIN-PROGRESS, MEASURED IN PCT HARVESTED", 20)
    add(40, "CORN, SILAGE-PROGRESS, MEASURED IN PCT HARVESTED", 15)
    add(40, "CORN-PROGRESS, MEASURED IN PCT DENTED", 90)

    df = pd.DataFrame(rows)
    result = build_nass_weak_labels(df, "CORN")

    result = result.sort_values("week")
    values_by_week = dict(zip(result["week"], result["progress_label"]))
    weeks_in_order = sorted(values_by_week, key=lambda w: int(w.split("#")[1]))
    ordered_values = [values_by_week[w] for w in weeks_in_order]

    assert ordered_values == sorted(ordered_values), (f"progress must be non-decreasing across the season, got {ordered_values}")

if __name__ == "__main__":
    test_hand_derived_midseason_example()
    test_nothing_planted_yet_is_near_zero()
    test_fully_past_all_reported_stages_is_high()
    test_single_stage_returns_none()
    test_monotonicity_violation_warns_not_crashes()
    test_falling_leaves_name_matches_real_api_data()
    test_build_nass_weak_labels_handles_silage_collision_and_stays_monotonic()
    print("ALL PASSED")
