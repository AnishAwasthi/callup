import pandas as pd
import pytest

from scripts.combine_features import combine_features


@pytest.fixture
def tables():
    roster = pd.DataFrame({
        "player_id": [7, 8, 7],
        "season": [2024, 2023, 2023],
        "aaa_pa": [218, 176, 175],
        "split": ["test", "train", "excluded_overlap"],
        "label_available": [True, False, False],
        "mlb_woba": [.31, None, None],
    })
    basic = pd.DataFrame({"player_id": [7, 7], "season": [2023, 2024], "pa": [170, 216]})
    batted = pd.DataFrame({"player_id": [7, 8], "season": [2024, 2023], "n_bbe": [125, 0]})
    return roster, basic, batted


def test_keeps_roster_order_and_distinguishes_missing_from_zero(tables):
    roster, basic, batted = tables
    result = combine_features(roster, basic, batted)

    pd.testing.assert_frame_equal(result[roster.columns], roster)
    assert result.loc[0, "pa"] == 216
    assert result.loc[2, "pa"] == 170
    assert pd.isna(result.loc[1, "pa"])
    assert result.loc[0, "n_bbe"] == 125
    assert result.loc[1, "n_bbe"] == 0
    assert pd.isna(result.loc[2, "n_bbe"])


def test_rejects_duplicate_keys(tables):
    roster, basic, batted = tables
    with pytest.raises(ValueError, match="features_basic.csv has duplicate"):
        combine_features(roster, pd.concat([basic, basic.iloc[:1]]), batted)


def test_rejects_keys_outside_the_study_even_for_known_players(tables):
    roster, basic, batted = tables
    with pytest.raises(ValueError, match="features_batted.csv has player-season keys outside"):
        combine_features(roster, basic, batted.assign(season=2025))


@pytest.mark.parametrize("column", ["aaa_pa", "split", "pa"])
def test_rejects_columns_that_would_replace_roster_or_feature_data(tables, column):
    roster, basic, batted = tables
    with pytest.raises(ValueError, match=f"would overwrite existing columns:.*{column}"):
        combine_features(roster, basic, batted.assign(**{column: 1}))


@pytest.mark.parametrize("bad_key", [pd.NA, 7.5])
def test_rejects_missing_or_fractional_player_ids(tables, bad_key):
    roster, basic, batted = tables
    with pytest.raises(ValueError, match="nonmissing integer player_id"):
        combine_features(roster, basic.assign(player_id=bad_key), batted)
