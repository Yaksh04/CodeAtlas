"""Builds ``datasets/steam_v1.jsonl``, the second-repository question set.

The wording and the choice of gold targets are human-readable below so they can be reviewed. Line
numbers are resolved mechanically with the stdlib ``ast`` module at the pinned commit. All
questions were written from the source before any search was run on this repository (see
docs/repo2_protocol.md). Reference-question targets are the non-test callers, found with
``git grep``.

Usage:
    python scripts/build_repo2_dataset.py <path-to-clone>

Gold span rules:
    function/method -> first decorator line .. last line of the definition
    class ("header") -> the ``class`` line .. end of its docstring (or the class line alone)
    module value    -> the whole top-level assignment statement
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

from build_flask_seed import find_def, span

REPO_URL = "https://github.com/Yaksh04/steam-game-success-predictor"
COMMIT = "3220f6b776c40694a9bde8a5d1db3c34f77392b5"

Target = tuple[str, str, str]  # (file, dotted name inside the file, "def" | "header" | "value")


def d(file: str, name: str) -> Target:
    return (file, name, "def")


def h(file: str, name: str) -> Target:
    return (file, name, "header")


def v(file: str, name: str) -> Target:
    return (file, name, "value")


APP = "app/streamlit_app.py"
PIPE = "run_pipeline.py"
API = "src/api/steam_api.py"
CLEAN = "src/data/clean_data.py"
VALID = "src/data/validation.py"
FEAT = "src/features/build_features.py"
TARG = "src/features/create_targets.py"
PRED = "src/models/predict.py"
SCORE = "src/models/scoring.py"
TRAIN = "src/models/train_classifier.py"
TUNE = "src/models/tune_classifier.py"
CALIB = "src/models/calibrate_classifier.py"
TRAIN_REC = "src/models/train_reception_regressor.py"
TUNE_REC = "src/models/tune_reception_regressor.py"
TRAIN_SUC = "src/models/train_success_regressor.py"
ERR_CLF = "src/models/analyze_classifier_errors.py"
ERR_REC = "src/models/analyze_reception_errors.py"
SHAP = "src/models/shap_analysis.py"

QUESTIONS: list[tuple[str, str, str, list[Target]]] = [
    # --- symbol lookup
    ("s001", "symbol_lookup", "extract_app_id", [d(API, "extract_app_id")]),
    ("s002", "symbol_lookup", "build_feature_payload", [d(PRED, "build_feature_payload")]),
    ("s003", "symbol_lookup", "HitScoreBreakdown", [h(SCORE, "HitScoreBreakdown")]),
    ("s004", "symbol_lookup", "jaccard", [d(APP, "jaccard")]),
    ("s005", "symbol_lookup", "SteamAPIError", [h(API, "SteamAPIError")]),
    # --- definition
    ("s006", "definition", "Where is the GameInput class defined?", [h(PRED, "GameInput")]),
    ("s007", "definition", "Where are the pipeline stages listed?", [v(PIPE, "STAGES")]),
    (
        "s008",
        "definition",
        "Where is the list of columns the raw data must contain defined?",
        [v(VALID, "REQUIRED_COLUMNS")],
    ),
    (
        "s009",
        "definition",
        "In which file is the breakdown of the hit score calculated?",
        [d(SCORE, "calculate_hit_score_breakdown")],
    ),
    # --- single hop
    (
        "s010",
        "single_hop",
        "How is a range of estimated owners turned into a single number?",
        [d(TARG, "convert_owners")],
    ),
    (
        "s011",
        "single_hop",
        "How are games assigned to market reach tiers?",
        [d(TARG, "create_success_target")],
    ),
    (
        "s012",
        "single_hop",
        "How is the reception score adjusted for games with only a few reviews?",
        [d(TARG, "create_reception_target")],
    ),
    (
        "s013",
        "single_hop",
        "Which games are thrown away as invalid during cleaning?",
        [d(CLEAN, "remove_invalid_rows")],
    ),
    (
        "s014",
        "single_hop",
        "How are duplicate games detected and dropped?",
        [d(CLEAN, "remove_duplicates")],
    ),
    (
        "s015",
        "single_hop",
        "How do the most common Steam tags become model features?",
        [d(FEAT, "create_tag_features")],
    ),
    (
        "s016",
        "single_hop",
        "How is a prediction's confidence described as high, medium or low?",
        [d(PRED, "confidence_label")],
    ),
    (
        "s017",
        "single_hop",
        "What checks are made on the user's game details before features are built?",
        [d(PRED, "validate_game_input")],
    ),
    (
        "s018",
        "single_hop",
        "How is the release date text from the store turned into a year and a month?",
        [d(API, "parse_release_year_month")],
    ),
    (
        "s019",
        "single_hop",
        "How is the list of languages pulled out of the store's HTML text?",
        [d(API, "parse_supported_languages")],
    ),
    (
        "s020",
        "single_hop",
        "How are raw model feature names turned into readable labels?",
        [d(PRED, "humanize_feature_name")],
    ),
    (
        "s021",
        "single_hop",
        "What preprocessing is applied to numeric and categorical features before training?",
        [d(TRAIN, "build_preprocessor")],
    ),
    (
        "s022",
        "single_hop",
        "How are past games ranked by how similar they are to the user's game?",
        [d(APP, "similar_games_for")],
    ),
    (
        "s023",
        "single_hop",
        "How are improvement suggestions for the developer produced?",
        [d(APP, "recommendations_for")],
    ),
    # --- multi hop
    (
        "s024",
        "multi_hop",
        "How does a Steam store link entered in the app end up as a prediction?",
        [
            d(APP, "render_existing_game_page"),
            d(API, "fetch_game_input_from_steam_reference"),
            d(API, "fetch_game_input_by_app_id"),
            d(PRED, "predict_game"),
        ],
    ),
    (
        "s025",
        "multi_hop",
        "How is a developer's track record computed for a new prediction and put into the "
        "model's input?",
        [d(PRED, "historical_stats"), d(PRED, "build_feature_payload")],
    ),
    (
        "s026",
        "multi_hop",
        "How do the classifier's class probabilities become the final score out of 100?",
        [
            d(PRED, "predict_game"),
            d(SCORE, "calculate_commercial_score"),
            d(SCORE, "calculate_hit_score_breakdown"),
        ],
    ),
    (
        "s027",
        "multi_hop",
        "How is data fetched from Steam converted into the input the model expects?",
        [d(API, "fetch_game_input_by_app_id"), d(API, "steam_metadata_to_game_input")],
    ),
    (
        "s028",
        "multi_hop",
        "How do SHAP values end up as the strengths and risks shown to the user?",
        [d(PRED, "explain_prediction"), d(APP, "render_contributors")],
    ),
    (
        "s029",
        "multi_hop",
        "How is the calibrated production classifier produced starting from hyperparameter tuning?",
        [d(TUNE, "tune_classifier"), d(CALIB, "main")],
    ),
    (
        "s030",
        "multi_hop",
        "What happens between submitting the future game form and seeing the results?",
        [
            d(APP, "render_future_game_page"),
            d(PRED, "predict_game"),
            d(APP, "render_prediction_result"),
        ],
    ),
    (
        "s031",
        "multi_hop",
        "How does the pipeline script end up running only the stages the user asked for?",
        [d(PIPE, "main"), d(PIPE, "parse_keys")],
    ),
    (
        "s032",
        "multi_hop",
        "How are developer and publisher histories built during training without using the "
        "current game's own outcome?",
        [d(FEAT, "create_developer_features"), d(FEAT, "create_publisher_features")],
    ),
    # --- reference
    (
        "s033",
        "reference",
        "What calls build_preprocessor?",
        [
            d(TRAIN, "train_classifier"),
            d(TUNE, "tune_classifier"),
            d(TRAIN_REC, "train_reception_regressor"),
            d(TUNE_REC, "tune_reception_regressor"),
            d(TRAIN_SUC, "train_success_regressor"),
        ],
    ),
    (
        "s034",
        "reference",
        "Who calls predict_game?",
        [
            d(APP, "render_scenario_analysis"),
            d(APP, "render_future_game_page"),
            d(APP, "render_existing_game_page"),
        ],
    ),
    (
        "s035",
        "reference",
        "Where is split_features_target used?",
        [
            d(ERR_CLF, "main"),
            d(ERR_REC, "main"),
            d(CALIB, "main"),
            d(SHAP, "explain_success"),
            d(SHAP, "explain_reception"),
            d(TRAIN, "train_classifier"),
            d(TRAIN_REC, "train_reception_regressor"),
            d(TRAIN_SUC, "train_success_regressor"),
            d(TUNE, "tune_classifier"),
            d(TUNE_REC, "tune_reception_regressor"),
        ],
    ),
    (
        "s036",
        "reference",
        "What calls calculate_hit_score_breakdown?",
        [
            d(PRED, "calculate_hit_score"),
            d(PRED, "predict_game"),
            d(SCORE, "calculate_hit_score"),
        ],
    ),
    ("s037", "reference", "Who calls historical_stats?", [d(PRED, "build_feature_payload")]),
    (
        "s038",
        "reference",
        "What calls read_json_url?",
        [d(API, "fetch_store_app_details"), d(API, "search_steam_games")],
    ),
    (
        "s039",
        "reference",
        "Which function in the prediction engine calls normalize_shap_values?",
        [d(PRED, "explain_prediction")],
    ),
    ("s040", "reference", "What calls benchmark_for_game?", [d(APP, "recommendations_for")]),
    (
        "s041",
        "reference",
        "Where is load_feature_columns used?",
        [d(APP, "model_input_options"), d(PRED, "build_feature_payload")],
    ),
    # --- debugging
    (
        "s042",
        "debugging",
        "Why do I get an error that class_probabilities is missing required classes?",
        [d(SCORE, "normalize_probabilities")],
    ),
    (
        "s043",
        "debugging",
        "Why does the app say no store metadata was found for an app id?",
        [d(API, "fetch_store_app_details")],
    ),
    (
        "s044",
        "debugging",
        "Why are some of the tags I choose ignored by the model?",
        [d(PRED, "build_feature_payload")],
    ),
    (
        "s045",
        "debugging",
        "Why does the pipeline exit saying it must be run from the project root?",
        [d(PIPE, "main")],
    ),
    (
        "s046",
        "debugging",
        "Why does loading the raw data fail with a missing columns error?",
        [d(VALID, "validate_columns")],
    ),
    (
        "s047",
        "debugging",
        "Why might a prediction come back with no strengths or risks listed?",
        [d(PRED, "explain_prediction")],
    ),
    # --- cross file
    (
        "s048",
        "cross_file",
        "Which parts of the project use the class score anchors to compute a hit score?",
        [
            v(SCORE, "CLASS_SCORE_ANCHORS"),
            d(SCORE, "calculate_commercial_score"),
            d(APP, "historical_hit_score"),
        ],
    ),
    (
        "s049",
        "cross_file",
        "Where are the columns excluded from model input listed, for training and for prediction?",
        [d(TRAIN, "split_features_target"), v(PRED, "REMOVE_COLUMNS")],
    ),
    (
        "s050",
        "cross_file",
        "Where is the reception model saved after tuning and where is it loaded for prediction?",
        [d(TUNE_REC, "tune_reception_regressor"), d(PRED, "load_reception_regressor")],
    ),
    # --- change impact
    (
        "s051",
        "change_impact",
        "If I change the price tier thresholds, which functions must be updated together?",
        [d(FEAT, "create_price_features"), d(PRED, "price_category")],
    ),
    (
        "s052",
        "change_impact",
        "If I rename one of the success tier labels, which definitions need updating?",
        [
            v(PRED, "CLASS_NAMES"),
            v(SCORE, "CLASS_SCORE_ANCHORS"),
            v(SHAP, "CLASS_NAMES"),
            v(ERR_CLF, "CLASS_NAMES"),
            v(APP, "SUCCESS_TIER_COLORS"),
        ],
    ),
]

# Features the project does not have (checked with `git grep` at the pinned commit).
UNANSWERABLE = [
    ("u001", "How does the app authenticate users before showing predictions?"),
    ("u002", "Where are predictions saved to a database?"),
    ("u003", "How does the project analyse the sentiment of player review text?"),
    ("u004", "How is the model retrained automatically on a schedule?"),
    ("u005", "Where is the REST API endpoint that serves predictions to other programs?"),
    ("u006", "How are requests to Steam retried and rate limited?"),
    ("u007", "Where is the deep neural network model defined?"),
    ("u008", "How does the app recommend an exact release day from competitors' launch dates?"),
]


def value_span(tree: ast.Module, name: str) -> tuple[int, int]:
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            assert node.end_lineno is not None
            return node.lineno, node.end_lineno
    raise LookupError(f"no top-level assignment to {name}")


def build(repo: Path, out: Path) -> None:
    trees: dict[str, ast.Module] = {}
    records: list[dict[str, object]] = [{"_meta": {"repo": REPO_URL, "commit": COMMIT}}]
    for qid, category, question, targets in QUESTIONS:
        spans = []
        for file, name, mode in targets:
            if file not in trees:
                raw = subprocess.run(
                    ["git", "-C", str(repo), "show", f"{COMMIT}:{file}"],
                    capture_output=True,
                    check=True,
                ).stdout
                trees[file] = ast.parse(raw.decode("utf-8").replace("\r\n", "\n"))
            if mode == "value":
                start, end = value_span(trees[file], name)
            else:
                start, end = span(find_def(trees[file], name, 0), mode)
            spans.append({"file_path": file, "start_line": start, "end_line": end})
        records.append({"id": qid, "question": question, "category": category, "gold_spans": spans})
    for qid, question in UNANSWERABLE:
        records.append(
            {
                "id": qid,
                "question": question,
                "category": "architecture",
                "gold_spans": [],
                "answerable": False,
            }
        )
    text = "".join(json.dumps(r) + "\n" for r in records)
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {len(records) - 1} questions to {out}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    build(Path(sys.argv[1]), root / "datasets" / "steam_v1.jsonl")
