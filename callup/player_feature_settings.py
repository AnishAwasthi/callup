"""Labels for combined features using the player profile's display format."""

FEATURE_STAT_GROUPS = {
    "Triple-A Hitting Rates": {
        "k_pct": {
            "label": "Strikeout rate",
            "unit": "percentage",
            "decimals": 1,
            "description": "Share of observed completed plate appearances ending in a strikeout.",
        },
        "bb_pct": {
            "label": "Walk rate",
            "unit": "percentage",
            "decimals": 1,
            "description": "Share of observed completed plate appearances ending in a walk.",
        },
        "swing_rate": {
            "label": "Swing rate",
            "unit": "percentage",
            "decimals": 1,
            "description": "Share of eligible tracked pitches the hitter swung at.",
        },
        "contact_rate": {
            "label": "Contact rate",
            "unit": "percentage",
            "decimals": 1,
            "description": "Share of swings that made contact, including fouls.",
        },
    },
    "Triple-A Batted Balls": {
        "ev_mean": {"label": "Average exit velocity (mph)", "unit": "decimal", "decimals": 1},
        "ev_p90": {"label": "90th-percentile exit velocity (mph)", "unit": "decimal", "decimals": 1},
        "ev_max": {"label": "Maximum exit velocity (mph)", "unit": "decimal", "decimals": 1},
        "hard_hit_rate": {
            "label": "Hard-hit rate",
            "unit": "percentage",
            "decimals": 1,
            "description": "Share of batted balls with measured exit velocity that reached 95 mph.",
        },
        "la_mean": {"label": "Average launch angle (°)", "unit": "decimal", "decimals": 1},
        "la_median": {"label": "Median launch angle (°)", "unit": "decimal", "decimals": 1},
        "la_std": {"label": "Launch angle standard deviation (°)", "unit": "decimal", "decimals": 1},
    },
    "Triple-A Measurement Coverage": {
        "n_bbe": {"label": "Batted balls", "unit": "count"},
        "n_ev": {"label": "Batted balls with exit velocity", "unit": "count"},
        "n_la": {"label": "Batted balls with launch angle", "unit": "count"},
        "ev_coverage": {
            "label": "Exit velocity coverage",
            "unit": "percentage",
            "decimals": 1,
            "description": "Share of batted balls with measured exit velocity.",
        },
        "la_coverage": {
            "label": "Launch angle coverage",
            "unit": "percentage",
            "decimals": 1,
            "description": "Share of batted balls with measured launch angle.",
        },
    },
}
