"""Read-only interface to team-exported model results; never fits a model."""

import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


def validated_predictions(raw, roster):
    required = {"player_id", "season", "model", "split", "y_pred"}
    if not required.issubset(raw):
        raise ValueError("Missing export fields: " + ", ".join(sorted(required - set(raw))))
    df = raw.copy()
    if df.empty:
        raise ValueError("Prediction export is empty.")
    for c in ["player_id", "season", "y_pred"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if df[["player_id", "season", "model", "split"]].isna().any().any():
        raise ValueError("Missing prediction keys or model identifiers.")
    if df.duplicated(["player_id", "season", "model", "split"]).any():
        raise ValueError(
            "Multiple results for a player-season/model/split. Export one run at a time."
        )
    if not np.isfinite(df.y_pred.dropna()).all():
        raise ValueError("Nonfinite prediction values.")
    keys = ["player_id", "season"]
    cols = (
        keys
        + ["name"]
        + [
            c
            for c in ["aaa_pa", "outcome_year", "split", "mlb_woba", "label_available", "data_kind"]
            if c in roster
        ]
    )
    actual = roster[cols].rename(
        columns={"split": "roster_split", "outcome_year": "roster_outcome_year"}
    )
    # Avoid accepting outcome labels or identity supplied by a prediction file.
    df = df.drop(columns=[c for c in actual if c not in keys and c in df])
    df = df.merge(actual, on=keys, how="left", validate="many_to_one", indicator=True)
    if not df["_merge"].eq("both").all():
        raise ValueError("Prediction export contains player-seasons outside the loaded cohort.")
    if "roster_split" in df and not df.split.eq(df.roster_split).all():
        raise ValueError("Prediction split disagrees with cohort split.")
    if {"outcome_year", "roster_outcome_year"}.issubset(df) and not pd.to_numeric(
        df.outcome_year, errors="coerce"
    ).eq(df.roster_outcome_year).all():
        raise ValueError("Prediction outcome year disagrees with cohort.")
    for col in ["data_version", "code_version", "code_dirty"]:
        if col in df and df[col].nunique(dropna=False) > 1:
            raise ValueError(f"Multiple {col} values. Export a single run.")
    return df.drop(columns="_merge")


@st.cache_data(show_spinner=False, max_entries=4)
def parse_export(content, roster):
    from io import BytesIO

    return validated_predictions(pd.read_csv(BytesIO(content)), roster)


def prediction_data(roster, show_upload=False):
    path = os.getenv("CALLUP_PREDICTIONS_PATH", "data/processed/predictions.csv")
    if show_upload:
        with st.expander("Connect team prediction export", expanded=False):
            source = st.file_uploader(
                "Model CSV",
                type=["csv"],
                key=f"pred_upload_{st.session_state.get('pred_generation', 0)}",
                help="Use the team’s exported model results; no model is trained here.",
            )
            if source is not None:
                st.session_state.pred_bytes = source.getvalue()
            if st.button("Use local team export instead"):
                st.session_state.pop("pred_bytes", None)
                st.session_state.pred_generation = st.session_state.get("pred_generation", 0) + 1
                st.rerun()
    try:
        content = st.session_state.get("pred_bytes")
        if (
            content is None
            and path
            and (Path(path).is_file() or "CALLUP_PREDICTIONS_PATH" in os.environ)
        ):
            content = Path(path).read_bytes()
        return parse_export(content, roster) if content is not None else None
    except (OSError, ValueError, pd.errors.ParserError) as e:
        st.error(f"Prediction export rejected: {e}")
        return None


def show_predictions(data):
    st.title("MLB projections")
    st.caption("Research model outputs, not a live prospect forecast or probability of promotion.")
    if data is None:
        st.info(
            "No team prediction export connected. Use Connect team prediction export above or configure CALLUP_PREDICTIONS_PATH."
        )
        st.write(
            "Required export columns: player_id, season, model, split, y_pred. Optional provenance: outcome_year, data_version, code_version, code_dirty."
        )
        st.write(
            "Observed MLB wOBA is drawn from the shared cohort, never substituted for predictions."
        )
        return
    model = st.selectbox("Model", sorted(data.model.unique()), key="projection_model")
    subset = data.loc[data.model.eq(model)]
    splits = sorted(subset.split.unique())
    split = st.selectbox(
        "Evaluation split", splits, index=splits.index("test") if "test" in splits else 0
    )
    subset = subset.loc[subset.split.eq(split)].dropna(subset=["y_pred"])
    st.caption(f"{len(subset):,} exported player-seasons · {split} · {model}")
    st.dataframe(
        subset[
            ["name", "season", "y_pred"]
            + [c for c in ["mlb_woba", "roster_outcome_year"] if c in subset]
        ].sort_values("y_pred", ascending=False),
        hide_index=True,
        width="stretch",
        column_config={
            "y_pred": st.column_config.NumberColumn("Predicted wOBA", format="%.3f"),
            "mlb_woba": st.column_config.NumberColumn("Observed wOBA", format="%.3f"),
            "roster_outcome_year": "MLB outcome year",
            "name": "Player",
            "season": "AAA season",
        },
    )
    if split != "test" or "mlb_woba" not in subset:
        st.caption("Held-out evaluation metrics are unavailable for this selection.")
        return
    if "label_available" in subset:
        subset = subset.loc[subset.label_available.astype(str).str.lower().isin(["true", "1"])]
    paired = subset.dropna(subset=["mlb_woba"])
    if paired.empty:
        st.info("No paired observed outcomes for evaluation.")
        return
    err = paired.y_pred - paired.mlb_woba
    sst = ((paired.mlb_woba - paired.mlb_woba.mean()) ** 2).sum()
    a, b, c, d = st.columns(4)
    a.metric("Test pairs", len(paired))
    b.metric("MAE", f"{err.abs().mean():.3f}")
    c.metric("RMSE", f"{np.sqrt((err**2).mean()):.3f}")
    d.metric("R²", f"{1 - (err**2).sum() / sst:.3f}" if sst > 0 else "—")
    st.write(
        f"On these {len(paired):,} held-out pairs, the average absolute error is {err.abs().mean():.3f} wOBA. Lower MAE and RMSE are better."
    )
    if sst > 0 and 1 - (err**2).sum() / sst < 0:
        st.warning(
            "Negative R²: these predictions have greater squared error than a constant equal to the observed test-set mean. This is not evidence of reliable individual prospect forecasting."
        )
    st.caption(
        "The test-set mean is a retrospective reference, not the trained baseline model. Individual uncertainty intervals are not supplied."
    )
    low = float(min(paired.y_pred.min(), paired.mlb_woba.min()))
    high = float(max(paired.y_pred.max(), paired.mlb_woba.max()))
    high = max(high, low + 0.01)
    base = (
        alt.Chart(paired)
        .mark_circle(size=65, opacity=0.65, color="#69aaff")
        .encode(
            x=alt.X(
                "y_pred:Q", title="Predicted wOBA", scale=alt.Scale(domain=[low, high], zero=False)
            ),
            y=alt.Y(
                "mlb_woba:Q", title="Observed wOBA", scale=alt.Scale(domain=[low, high], zero=False)
            ),
            tooltip=[
                "name",
                "season",
                alt.Tooltip("y_pred", format=".3f"),
                alt.Tooltip("mlb_woba", format=".3f"),
            ],
        )
    )
    diagonal = (
        alt.Chart(pd.DataFrame({"x": [low, high], "y": [low, high]}))
        .mark_line(strokeDash=[5, 4], color="#b3c3d6")
        .encode(x="x:Q", y="y:Q")
    )
    st.altair_chart((base + diagonal).properties(height=340), width="stretch")
    st.caption(
        "Unweighted errors on available held-out pairs. No prediction intervals are inferred. Cohort labels may be provisional; reported performance is conditional on available MLB outcomes."
    )
