"""Streamlit form and saved reports for comparing and searching one-entry brackets."""

import json
from dataclasses import asdict
from datetime import datetime, timezone
from uuid import uuid4

import pandas as pd
import streamlit as st

from src.app.workspace import _write_atomic, picks_csv, save_run
from src.model.bracket import DEFAULT_ROUND_POINTS

ROUNDS = {
    1: "First Round", 2: "Second Round", 3: "Sweet 16",
    4: "Elite Eight", 5: "Final Four", 6: "Championship",
}
TIE_LABELS = {
    "split": "Split first-place credit",
    "closest_total": "Closest championship total",
}
REPORT_KEY = "pool_comparison_result"
PANEL_ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError)


def render_pool_comparison(config, season, compare=None, search=None):
    """Run a comparison or search and reopen saved simulation reports."""
    st.subheader("Compare for first place")
    report_directory = config.runs_path / "pool-comparisons"
    if compare is not None:
        st.caption("Compare one entry across Pure EV, Leverage, and Hybrid using the same simulated tournaments and opponents.")
        if search is not None:
            st.caption("Search tests different paths to the title and checks its chosen bracket on a separate simulation sample.")
        with st.form("pool_comparison_form"):
            same_season = sorted(config.runs_path.glob(f"{season}-*.json"), reverse=True)
            saved_path = None
            if same_season:
                saved_path = st.selectbox(
                    "Also compare a saved bracket", [None, *same_season], format_func=_saved_bracket_label,
                    help="Used when you choose Compare strategies.",
                )
            entries = st.number_input(
                "Total entries including yours", min_value=1, value=config.pool.pool_size, step=1,
            )
            st.markdown("**Points per correct pick**")
            columns = st.columns(2)
            configured_points = config.round_points or DEFAULT_ROUND_POINTS
            round_points = {
                round_num: int(columns[(round_num - 1) // 3].number_input(
                    f"{label} points", min_value=0, value=configured_points.get(round_num, 10), step=1,
                    key=f"pool_comparison_round_{round_num}",
                ))
                for round_num, label in ROUNDS.items()
            }
            tie = st.selectbox("Tie rule", list(TIE_LABELS), format_func=TIE_LABELS.get)
            st.caption(
                "Bracket points decide first. Closest championship total uses your guess or each bracket’s tempo estimate. "
                "Any remaining ties split first-place credit."
            )
            use_guess = st.checkbox("Use my championship total guess")
            guess = st.number_input("Your championship total guess", min_value=1, value=144, step=1)
            with st.expander("Simulation assumptions"):
                st.caption("Set the scoring and tiebreak rules to match the pool. The values below describe the simulation.")
                trials = st.number_input(
                    "Simulated tournaments", min_value=1, value=3000, step=500,
                )
                title_mean = st.number_input("Expected championship total", min_value=1.0, value=144.0, step=1.0)
                title_sd = st.number_input("Championship total standard deviation", min_value=0.0, value=15.0, step=1.0)
                opponent_sd = st.number_input("Opponent guess standard deviation", min_value=0.0, value=10.0, step=1.0)
                st.caption(
                    "The simulated championship total and opponent guesses use rounded normal distributions "
                    "centered on the expected championship total. Pick ownership comes from the optional CSV or seed estimates."
                )
            compare_button, search_button = st.columns(2)
            compare_clicked = compare_button.form_submit_button("Compare strategies")
            search_clicked = search is not None and search_button.form_submit_button("Search for best first-place odds")
        if compare_clicked or search_clicked:
            action = "search" if search_clicked else "comparison"
            try:
                from src.model.pool_simulation import PoolRules

                rules = PoolRules(
                    pool_size=int(entries), round_points=round_points, tiebreaker=tie,
                    championship_mean=float(title_mean), championship_sd=float(title_sd),
                    opponent_guess_sd=float(opponent_sd),
                )
                trial_count = int(trials)
                tiebreak_guess = int(guess) if tie == "closest_total" and use_guess else None
                if search_clicked:
                    with st.spinner("Searching candidate brackets and checking the search pick…"):
                        result, sources = search(rules, tiebreak_guess, trial_count, None)
                    report = _new_search_report(season, rules, tiebreak_guess, trial_count, result, sources)
                else:
                    with st.spinner("Comparing strategies…"):
                        result, sources = compare(rules, tiebreak_guess, trial_count, saved_path)
                    report = _new_report(season, rules, tiebreak_guess, trial_count, result, sources)
                path = report_directory / (report["id"] + ".json")
                st.session_state[REPORT_KEY] = report
                try:
                    _write_atomic(path, _report_json(report))
                except PANEL_ERRORS as error:
                    st.warning(f"The {action} could not be saved locally. Download the report. {error}")
                else:
                    st.success(f"Saved the pool {action}.")
            except PANEL_ERRORS as error:
                st.error(f"The pool {action} could not run. {error}")

    current = st.session_state.get(REPORT_KEY)
    if current:
        _render_report(current, "current", config.runs_path)
    saved = sorted(report_directory.glob("pool-*.json"), reverse=True)
    if saved:
        with st.expander("Open a saved simulation report"):
            selected = st.selectbox(
                "Saved comparison", [None, *saved],
                format_func=lambda path: path.stem if path else "Choose a saved report",
            )
            if selected is not None:
                try:
                    report = json.loads(selected.read_text(encoding="utf-8"))
                    version = report.get("schema_version")
                    if version != 1 and (version != 2 or report.get("kind") != "search"):
                        raise ValueError("This report uses an unsupported format.")
                    _render_report(report, "archive", config.runs_path)
                except PANEL_ERRORS as error:
                    st.error(f"The comparison could not be opened. {error}")


def _saved_bracket_label(path):
    if path is None:
        return "No saved bracket"
    if path.stem.endswith("-seed-only"):
        return f"Seed-only baseline · {path.stem}"
    return path.stem


def _new_report(season, rules, guess, trials, comparison, sources):
    return {
        **_report_metadata(season, rules, guess, trials, comparison, sources),
        "schema_version": 1,
        "seed": 42,
        "estimates": [asdict(estimate) for estimate in comparison.estimates],
        "candidates": [asdict(candidate) for candidate in comparison.candidates],
    }


def _new_search_report(season, rules, guess, trials, comparison, sources):
    result = comparison.result
    report = _report_metadata(season, rules, guess, trials, comparison, sources, prefix="pool-search")
    recommended = result.recommended
    baseline = result.baseline
    estimates = [asdict(result.recommended_evaluation)]
    candidates = [asdict(recommended)]
    if baseline.name != recommended.name:
        estimates.append(asdict(result.baseline_evaluation))
        candidates.append(asdict(baseline))
    return {
        **report,
        "schema_version": 2,
        "kind": "search",
        "seed": result.search_seed,
        "evaluation_seed": result.evaluation_seed,
        "estimates": estimates,
        "candidates": candidates,
        "recommended_name": recommended.name,
        "baseline_name": baseline.name,
        "candidates_searched": result.candidates_searched,
        "champions_searched": result.champions_searched,
        "search_leaderboard": [asdict(estimate) for estimate in result.leaderboard],
    }


def _report_metadata(season, rules, guess, trials, comparison, sources, *, prefix="pool"):
    now = datetime.now(timezone.utc)
    return {
        "id": f"{prefix}-{now:%Y%m%dT%H%M%SZ}-{season}-{uuid4().hex[:8]}",
        "saved_at": now.isoformat(timespec="seconds"),
        "season": season,
        "rules": asdict(rules),
        "trials": trials,
        "custom_tiebreak_guess": guess,
        "ownership_teams": comparison.ownership_teams,
        "play_ins": comparison.play_ins,
        "provenance": sources,
    }


def _report_json(report):
    return json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _render_report(report, key, runs_path):
    rules = report["rules"]
    tiebreaker = rules["tiebreaker"]
    is_search = report.get("kind") == "search"
    title = "pool search" if is_search else "strategy estimates"
    st.subheader(f"{report['season']} {title}")
    trial_label = "simulated tournaments per stage" if is_search else "simulated tournaments"
    st.caption(
        f"{rules['pool_size']} total entries · {report['trials']:,} {trial_label} · {TIE_LABELS[tiebreaker]}"
    )
    if report["provenance"].get("synthetic_demo"):
        st.warning("This comparison uses synthetic demo data.")
    if report["play_ins"]:
        st.caption("These estimates assume the projected Opening Round winners advance.")
        with st.expander("Projected Opening Round winners"):
            for game in report["play_ins"]:
                st.write(f"{game['slot']} · {game['winner']} · {game['win_prob']:.1%} matchup win")
    historical = (report["provenance"].get("field") or {}).get("opening_round")
    if historical == "Actual results":
        st.caption("This comparison uses the actual main-draw entrants after the Opening Round.")
    if report["season"] in (report["provenance"].get("training_seasons") or []):
        st.warning("In-sample comparison. The model trained on this season.")
    if report["ownership_teams"]:
        st.caption(f"Public picks supplied values for {report['ownership_teams']} teams. Remaining values use seed estimates.")
    else:
        st.caption("Opponent pick ownership uses seed estimates.")

    candidates = {candidate["name"]: candidate for candidate in report["candidates"]}
    if is_search:
        recommendation = candidates[report["recommended_name"]]
        st.metric("Search pick for champion", recommendation["picks"][-1]["winner"])
        st.caption(
            f"Tested {report['candidates_searched']} distinct brackets with "
            f"{report['champions_searched']} different champions."
        )
        st.markdown("**Independent estimate versus Pure EV**")
        st.caption("These tournaments were drawn separately from the ones used to choose the search pick.")
        if report["recommended_name"] == report["baseline_name"]:
            st.write("The search selected the Pure EV baseline.")

    rows = []
    for estimate in report["estimates"]:
        candidate = candidates[estimate["name"]]
        row = {
            "Strategy": _evaluation_label(estimate["name"], report),
            "Champion pick": candidate["picks"][-1]["winner"],
            "Est. first outright": f"{estimate['outright_first']:.1%}",
            "Est. tied first": f"{estimate['tied_first']:.1%}",
            "Est. first-place share": f"{estimate['first_place_share']:.1%}",
            "Mean points": round(estimate["mean_score"], 1),
        }
        if tiebreaker == "closest_total":
            row["Total guess"] = candidate["tiebreak_guess"]
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption(
        "First-place share gives full credit for an outright win and divides credit among any remaining tied entries. "
        "Small differences can change with the simulation sample or opponent assumptions."
    )

    if is_search:
        _render_search_leaderboard(report["search_leaderboard"])

    chosen = st.selectbox(
        "Bracket to download", [estimate["name"] for estimate in report["estimates"]],
        format_func=lambda name: _evaluation_label(name, report),
        key=f"pool_candidate_{key}_{report['id']}",
    )
    candidate = candidates[chosen]
    candidate_picks = candidate["picks"]
    guess = candidate["tiebreak_guess"]
    if guess is not None:
        st.caption(f"Championship total guess for this bracket is {guess} points.")
        candidate_picks = [
            {**pick, "championship_total_guess": guess} if pick["round"] == 6 else pick
            for pick in candidate_picks
        ]
    sources = report["provenance"]
    additional = sources.get("additional_entry") or {}
    if chosen == additional.get("name"):
        provenance = {
            "field": sources.get("field"),
            **additional.get("model_provenance", {}),
            "selection_source": additional,
            "simulation_inputs": sources,
        }
    else:
        provenance = dict(sources)
    strategy = chosen if chosen.startswith("Saved ") else chosen.lower().replace(" ", "_")
    export_name = chosen.lower().replace(" ", "-")
    if is_search:
        strategy = "pure_ev" if chosen == report["baseline_name"] else "Pool search"
        export_name = "pure-ev" if chosen == report["baseline_name"] else "search-pick"
        provenance["search_candidate"] = chosen
    bracket = {
        "season": report["season"],
        "strategy": strategy,
        "picks": candidate_picks, "play_ins": report["play_ins"],
        "settings": {
            "comparison_id": report["id"], "pool_rules": rules,
            "championship_total_guess": guess,
        },
        "provenance": {**provenance, "round_points": rules["round_points"]},
    }
    if st.button("Save this bracket", key=f"pool_candidate_save_{key}_{report['id']}"):
        try:
            path = save_run(runs_path, bracket)
            st.success(f"Saved bracket {path.stem}. Open it from the sidebar.")
        except PANEL_ERRORS as error:
            st.error(f"The bracket could not be saved. Download its CSV. {error}")
    st.download_button(
        "Download this bracket CSV",
        data=picks_csv(bracket),
        file_name=f"{report['id']}-{export_name}.csv",
        mime="text/csv", key=f"pool_candidate_csv_{key}_{report['id']}",
    )
    st.download_button(
        "Download search report" if is_search else "Download comparison report",
        data=_report_json(report), file_name=report["id"] + ".json",
        mime="application/json", key=f"pool_report_{key}_{report['id']}",
    )
    with st.expander("Simulation inputs"):
        inputs = {"rules": rules, "sources": report["provenance"], "random_seed": report["seed"]}
        if is_search:
            inputs["independent_evaluation_seed"] = report["evaluation_seed"]
        st.json(inputs)


def _evaluation_label(name, report):
    if report.get("kind") != "search":
        return name
    if name == report["baseline_name"]:
        return "Pure EV baseline"
    return "Search pick"


def _render_search_leaderboard(estimates):
    with st.expander("Top candidates from the search"):
        st.caption("These estimates were used to rank the candidates during the search.")
        st.dataframe(pd.DataFrame([
            {"Candidate and champion": row["name"], "Search first-place share": f"{row['first_place_share']:.1%}"}
            for row in estimates
        ]), use_container_width=True, hide_index=True)
