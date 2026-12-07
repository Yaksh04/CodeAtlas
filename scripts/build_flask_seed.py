"""Builds the Flask eval datasets from lists of (question, target symbols).

* ``datasets/flask_seed.jsonl`` - the Sprint 1 set (q001-q033). Frozen, so results stay
  comparable across sprints.
* ``datasets/flask_v2.jsonl``   - the seed set plus the Sprint 2 questions (q034 onwards), which
  add the reference, debugging, change-impact and cross-file categories. The new questions were
  written before any dense or hybrid retrieval was run.
* ``datasets/flask_answers.jsonl`` - Sprint 3: the v2 set plus more unanswerable questions, for
  measuring whether answers abstain. Written before any language model was asked.
* ``datasets/flask_heldout.jsonl`` - Sprint 4: new questions for confirming results. Written
  before graph expansion, re-ranking or query rewriting existed, with gold targets found by
  reading the source (``git grep``), not by querying the code graph. Never tune on this file.

The question wording and the choice of gold symbols are human judgment and live in QUESTIONS
below, where a reviewer can read them. The *line numbers* are resolved mechanically with the
stdlib ``ast`` module at the pinned commit, so nobody types a span by hand and the labels do
not depend on CodeAtlas's own Tree-sitter extractor.

Usage:
    python scripts/build_flask_seed.py <path-to-flask-clone>

Gold span rules:
    function/method -> first decorator line .. last line of the definition
    class ("header") -> the ``class`` line .. end of its docstring (or the class line alone)
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/pallets/flask"
COMMIT = "22d924701a6ae2e4cd01e9a15bbaf3946094af65"  # tag 3.1.3

# (id, category, question, [(file, dotted name inside file, ordinal among same-named defs, mode)])
Target = tuple[str, str, int, str]


def d(file: str, name: str, ordinal: int = 0) -> Target:
    return (file, name, ordinal, "def")


def h(file: str, name: str, ordinal: int = 0) -> Target:
    return (file, name, ordinal, "header")


APP = "src/flask/app.py"
CLI = "src/flask/cli.py"
HELPERS = "src/flask/helpers.py"
SESS = "src/flask/sessions.py"
CTX = "src/flask/ctx.py"
CONFIG = "src/flask/config.py"
SANSIO_APP = "src/flask/sansio/app.py"
SANSIO_BP = "src/flask/sansio/blueprints.py"
SCAFFOLD = "src/flask/sansio/scaffold.py"
PROVIDER = "src/flask/json/provider.py"
JSON_INIT = "src/flask/json/__init__.py"

QUESTIONS: list[tuple[str, str, str, list[Target]]] = [
    # --- symbol lookup: the query is (nearly) just an identifier
    ("q001", "symbol_lookup", "find_best_app", [d(CLI, "find_best_app")]),
    ("q002", "symbol_lookup", "stream_with_context", [d(HELPERS, "stream_with_context", 2)]),
    ("q003", "symbol_lookup", "get_debug_flag", [d(HELPERS, "get_debug_flag")]),
    (
        "q004",
        "symbol_lookup",
        "SecureCookieSessionInterface",
        [h(SESS, "SecureCookieSessionInterface")],
    ),
    ("q005", "symbol_lookup", "JSONProvider", [h(PROVIDER, "JSONProvider")]),
    (
        "q006",
        "symbol_lookup",
        "TaggedJSONSerializer",
        [h("src/flask/json/tag.py", "TaggedJSONSerializer")],
    ),
    ("q007", "symbol_lookup", "load_dotenv", [d(CLI, "load_dotenv")]),
    ("q008", "symbol_lookup", "AppContext", [h(CTX, "AppContext")]),
    # --- definition: "where is X defined / implemented"
    ("q009", "definition", "Where is the Flask class defined?", [h(APP, "Flask")]),
    (
        "q010",
        "definition",
        "Where is BlueprintSetupState defined?",
        [h(SANSIO_BP, "BlueprintSetupState")],
    ),
    ("q011", "definition", "Where is the routes command implemented?", [d(CLI, "routes_command")]),
    (
        "q012",
        "definition",
        "Where is send_from_directory defined?",
        [d(HELPERS, "send_from_directory")],
    ),
    (
        "q013",
        "definition",
        "Where is the signing serializer for the session cookie created?",
        [d(SESS, "SecureCookieSessionInterface.get_signing_serializer")],
    ),
    (
        "q014",
        "definition",
        "Where is session_transaction implemented for the test client?",
        [d("src/flask/testing.py", "FlaskClient.session_transaction")],
    ),
    # --- single hop: one place holds the answer, wording is conceptual
    (
        "q015",
        "single_hop",
        "How does Flask load configuration from an environment variable?",
        [d(CONFIG, "Config.from_envvar")],
    ),
    (
        "q016",
        "single_hop",
        "How can configuration values be loaded from a Python object or class?",
        [d(CONFIG, "Config.from_object")],
    ),
    (
        "q017",
        "single_hop",
        "How does a session backend decide whether to send a Set-Cookie header?",
        [d(SESS, "SessionInterface.should_set_cookie")],
    ),
    (
        "q018",
        "single_hop",
        "How are flashed messages stored for the next request?",
        [d(HELPERS, "flash")],
    ),
    (
        "q019",
        "single_hop",
        "How is a view function's return value turned into a response object?",
        [d(APP, "Flask.make_response")],
    ),
    (
        "q020",
        "single_hop",
        "How do I register a function to run when the application context is torn down?",
        [d(SANSIO_APP, "App.teardown_appcontext")],
    ),
    (
        "q021",
        "single_hop",
        "How does the interactive shell command build its context?",
        [d(CLI, "shell_command")],
    ),
    (
        "q022",
        "single_hop",
        "What happens when an unhandled exception occurs while handling a request?",
        [d(APP, "Flask.handle_exception")],
    ),
    (
        "q023",
        "single_hop",
        "How can code check whether a request context is currently active?",
        [d(CTX, "has_request_context")],
    ),
    (
        "q024",
        "single_hop",
        "How does the development server load environment variables from dotenv files?",
        [d(CLI, "load_dotenv")],
    ),
    # --- multi hop: the answer spans several definitions (verified by reading the call chain)
    (
        "q025",
        "multi_hop",
        "How does a request travel from the WSGI entry point "
        "through dispatching to the view function?",
        [
            d(APP, "Flask.wsgi_app"),
            d(APP, "Flask.full_dispatch_request"),
            d(APP, "Flask.dispatch_request"),
        ],
    ),
    (
        "q026",
        "multi_hop",
        "How does the route decorator end up registering a URL rule with the application?",
        [d(SCAFFOLD, "Scaffold.route"), d(SANSIO_APP, "App.add_url_rule")],
    ),
    (
        "q027",
        "multi_hop",
        "How does registering a blueprint add its URL rules to the application?",
        [
            d(SANSIO_BP, "Blueprint.register"),
            d(SANSIO_BP, "BlueprintSetupState.add_url_rule"),
            d(SANSIO_APP, "App.add_url_rule"),
        ],
    ),
    (
        "q028",
        "multi_hop",
        "How does jsonify build a JSON response using the application's JSON provider?",
        [d(JSON_INIT, "jsonify"), d(PROVIDER, "DefaultJSONProvider.response")],
    ),
    (
        "q029",
        "multi_hop",
        "How is the session loaded at the start of a request "
        "and saved when the response is produced?",
        [d(CTX, "RequestContext.push"), d(APP, "Flask.process_response")],
    ),
    (
        "q030",
        "multi_hop",
        "How does the flask command find and load the user's application?",
        [d(CLI, "ScriptInfo.load_app"), d(CLI, "locate_app", 2)],
    ),
    (
        "q031",
        "multi_hop",
        "How are exceptions raised in a view routed to a registered error handler?",
        [d(APP, "Flask.handle_user_exception"), d(APP, "Flask.handle_http_exception")],
    ),
]

TEMPLATING = "src/flask/templating.py"
TESTING = "src/flask/testing.py"
DEBUG = "src/flask/debughelpers.py"
VIEWS = "src/flask/views.py"

# Sprint 2 additions. Call relationships were checked with `git grep` at the pinned commit.
EXTENSION: list[tuple[str, str, str, list[Target]]] = [
    # --- reference: "what calls X" (gold = the calling definitions, not X itself)
    ("q034", "reference", "What calls locate_app?", [d(CLI, "ScriptInfo.load_app")]),
    (
        "q035",
        "reference",
        "Which code calls save_session to persist the session?",
        [d(APP, "Flask.process_response"), d(TESTING, "FlaskClient.session_transaction")],
    ),
    (
        "q036",
        "reference",
        "Where is should_set_cookie used?",
        [d(SESS, "SecureCookieSessionInterface.save_session")],
    ),
    ("q037", "reference", "Who calls do_teardown_request?", [d(CTX, "RequestContext.pop")]),
    # --- single hop
    (
        "q038",
        "single_hop",
        "Which setting controls whether the session cookie is only sent over HTTPS?",
        [d(SESS, "SessionInterface.get_cookie_secure")],
    ),
    (
        "q039",
        "single_hop",
        "How are class-based views turned into functions that can be routed to?",
        [d(VIEWS, "View.as_view")],
    ),
    (
        "q040",
        "single_hop",
        "How does a class-based view choose a handler based on the HTTP verb?",
        [d(VIEWS, "MethodView.dispatch_request")],
    ),
    (
        "q041",
        "single_hop",
        "How are environment variables sharing a common prefix loaded into the settings?",
        [d(CONFIG, "Config.from_prefixed_env")],
    ),
    (
        "q042",
        "single_hop",
        "How can a background greenlet keep access to the current request?",
        [d(CTX, "copy_current_request_context")],
    ),
    (
        "q043",
        "single_hop",
        "How does the application set up its logger and attach a default log handler?",
        [d("src/flask/logging.py", "create_logger")],
    ),
    # --- debugging: starts from a symptom or error message
    (
        "q044",
        "debugging",
        "Why do I get an error saying the session is unavailable because no secret key was set?",
        [d(SESS, "NullSession._fail")],
    ),
    (
        "q045",
        "debugging",
        "Why am I told a setup method can no longer be called after the first request?",
        [d(SANSIO_APP, "App._check_setup_finished")],
    ),
    (
        "q046",
        "debugging",
        "Why does building a URL fail outside a request when SERVER_NAME is not configured?",
        [d(APP, "Flask.url_for")],
    ),
    (
        "q047",
        "debugging",
        "Why is my uploaded file missing from request.files, with a hint about the form enctype?",
        [d(DEBUG, "DebugFilesKeyError.__init__"), d(DEBUG, "attach_enctype_error_multidict")],
    ),
    # --- change impact
    (
        "q048",
        "change_impact",
        "If I change the signature of the session interface's open_session method, "
        "which code is affected?",
        [
            d(CTX, "RequestContext.push"),
            d(TESTING, "FlaskClient.session_transaction"),
            d(SESS, "SecureCookieSessionInterface.open_session"),
        ],
    ),
    # --- cross file
    (
        "q049",
        "cross_file",
        "How do templates get access to request, session and g?",
        [
            d(TEMPLATING, "_default_template_ctx_processor"),
            d(APP, "Flask.create_jinja_environment"),
            d(APP, "Flask.update_template_context"),
        ],
    ),
    (
        "q050",
        "cross_file",
        "How are templates located when both the application and blueprints "
        "provide template folders?",
        [
            d(TEMPLATING, "DispatchingJinjaLoader._iter_loaders"),
            d(TEMPLATING, "DispatchingJinjaLoader._get_source_fast"),
        ],
    ),
    # --- multi hop
    (
        "q051",
        "multi_hop",
        "How does rendering a template end up sending the template_rendered signal?",
        [d(TEMPLATING, "render_template"), d(TEMPLATING, "_render")],
    ),
    (
        "q052",
        "multi_hop",
        "How do before-request functions run before the view function is called?",
        [d(APP, "Flask.full_dispatch_request"), d(APP, "Flask.preprocess_request")],
    ),
    (
        "q053",
        "multi_hop",
        "How are teardown functions executed when a request ends?",
        [d(CTX, "RequestContext.pop"), d(APP, "Flask.do_teardown_request")],
    ),
]

UNANSWERABLE = [
    ("q032", "architecture", "How does Flask implement GraphQL schema stitching?"),
    ("q033", "architecture", "Which class implements the built-in database ORM layer?"),
]

# Sprint 3: features Flask does not have (checked with `git grep` at the pinned commit). Some
# are deliberately close to real ones (Celery example config mentions Redis; there are test apps
# named "admin"), so abstaining needs more than noticing a missing keyword.
MORE_UNANSWERABLE = [
    ("u001", "architecture", "How does Flask rate-limit incoming requests?"),
    ("u002", "architecture", "Where does Flask implement WebSocket connection handling?"),
    ("u003", "architecture", "How does Flask refresh expired OAuth access tokens?"),
    ("u004", "architecture", "How are database schema migrations generated and applied by Flask?"),
    (
        "u005",
        "architecture",
        "Which class implements Flask's response caching layer backed by Redis?",
    ),
    ("u006", "architecture", "How does Flask compress responses with gzip?"),
    ("u007", "architecture", "How does Flask validate request bodies against a JSON Schema?"),
    ("u008", "architecture", "Where is the CSRF token generated and checked?"),
    ("u009", "architecture", "How does the built-in admin dashboard list the registered models?"),
    (
        "u010",
        "architecture",
        "How does Flask email the maintainers when an unhandled error occurs?",
    ),
    ("u011", "architecture", "How does Flask's scheduler run periodic background jobs?"),
    ("u012", "architecture", "How does Flask paginate database query results?"),
]

# Sprint 4 held-out set (see the module docstring).
HELDOUT: list[tuple[str, str, str, list[Target]]] = [
    (
        "h001",
        "multi_hop",
        "How does url_for fill in default URL values and recover when building a URL fails?",
        [
            d(APP, "Flask.url_for"),
            d(SANSIO_APP, "App.inject_url_defaults"),
            d(SANSIO_APP, "App.handle_url_build_error"),
        ],
    ),
    (
        "h002",
        "multi_hop",
        "How is the error handler for a raised exception chosen between blueprint "
        "and application handlers?",
        [d(SANSIO_APP, "App._find_error_handler"), d(APP, "Flask.handle_user_exception")],
    ),
    (
        "h003",
        "multi_hop",
        "How does loading configuration from an environment variable end up executing "
        "a Python file?",
        [d(CONFIG, "Config.from_envvar"), d(CONFIG, "Config.from_pyfile")],
    ),
    (
        "h004",
        "multi_hop",
        "How does a function registered with after_this_request get run on the response?",
        [d(CTX, "after_this_request"), d(APP, "Flask.process_response")],
    ),
    (
        "h005",
        "multi_hop",
        "How do async view functions get executed by the synchronous request handling?",
        [d(APP, "Flask.ensure_sync"), d(APP, "Flask.async_to_sync")],
    ),
    (
        "h006",
        "multi_hop",
        "How are messages flashed in one request read back later?",
        [d(HELPERS, "flash"), d(HELPERS, "get_flashed_messages")],
    ),
    (
        "h007",
        "multi_hop",
        "How does the interactive shell get the application's extra context variables?",
        [d(CLI, "shell_command"), d(APP, "Flask.make_shell_context")],
    ),
    (
        "h008",
        "multi_hop",
        "How does the app work out its instance folder when none is given?",
        [d(SANSIO_APP, "App.auto_find_instance_path"), d(SCAFFOLD, "find_package")],
    ),
    (
        "h009",
        "reference",
        "Which methods look up registered error handlers using _find_error_handler?",
        [
            d(APP, "Flask.handle_http_exception"),
            d(APP, "Flask.handle_user_exception"),
            d(APP, "Flask.handle_exception"),
        ],
    ),
    (
        "h010",
        "reference",
        "What calls make_default_options_response?",
        [d(APP, "Flask.dispatch_request")],
    ),
    ("h011", "reference", "Who calls log_exception?", [d(APP, "Flask.handle_exception")]),
    (
        "h012",
        "reference",
        "Where is get_signing_serializer used?",
        [
            d(SESS, "SecureCookieSessionInterface.open_session"),
            d(SESS, "SecureCookieSessionInterface.save_session"),
        ],
    ),
    (
        "h013",
        "reference",
        "What calls load_app on ScriptInfo?",
        [
            d(CLI, "with_appcontext"),
            d(CLI, "FlaskGroup.get_command"),
            d(CLI, "FlaskGroup.list_commands"),
            d(CLI, "run_command"),
        ],
    ),
    (
        "h014",
        "single_hop",
        "How are dates, decimals and dataclasses converted when serialising JSON?",
        [d(PROVIDER, "_default")],
    ),
    (
        "h015",
        "single_hop",
        "How does the tagged serialiser turn a tagged value back into the original Python type?",
        [d("src/flask/json/tag.py", "TaggedJSONSerializer.untag")],
    ),
    (
        "h016",
        "single_hop",
        "How is the expiry time of a session cookie decided?",
        [d(SESS, "SessionInterface.get_expiration_time")],
    ),
    (
        "h017",
        "single_hop",
        "When does Flask escape variables automatically in templates?",
        [d(SANSIO_APP, "App.select_jinja_autoescape")],
    ),
    (
        "h018",
        "single_hop",
        "How is the default endpoint name derived from a view function?",
        [d(SCAFFOLD, "_endpoint_from_view_func")],
    ),
    (
        "h019",
        "single_hop",
        "How can an application tell Flask to ignore certain errors during teardown?",
        [d(SANSIO_APP, "App.should_ignore_error")],
    ),
    (
        "h020",
        "single_hop",
        "How is the object that abort uses to raise HTTP errors created?",
        [d(SANSIO_APP, "App.make_aborter")],
    ),
    (
        "h021",
        "single_hop",
        "What startup message is printed when the development server runs?",
        [d(CLI, "show_server_banner")],
    ),
    (
        "h022",
        "debugging",
        "Why do I get an error about a routing redirect dropping form data when posting "
        "to a URL without the trailing slash?",
        [
            d(APP, "Flask.raise_routing_exception"),
            d(DEBUG, "FormDataRoutingRedirect.__init__"),
        ],
    ),
    (
        "h023",
        "debugging",
        "Why do async views fail with a message telling me to install the async extra?",
        [d(APP, "Flask.async_to_sync")],
    ),
    (
        "h024",
        "cross_file",
        "How does the Jinja environment get its loader that searches blueprint folders?",
        [
            d(TEMPLATING, "Environment.__init__"),
            d(SANSIO_APP, "App.create_global_jinja_loader"),
        ],
    ),
    (
        "h025",
        "cross_file",
        "How does the flask command list the commands that the application itself defines?",
        [d(CLI, "FlaskGroup.list_commands"), d(CLI, "ScriptInfo.load_app")],
    ),
    (
        "h026",
        "cross_file",
        "How are send_file arguments filled in with the application's settings?",
        [d(HELPERS, "_prepare_send_file_kwargs"), d(HELPERS, "send_file")],
    ),
    ("h027", "definition", "Where is NullSession defined?", [h(SESS, "NullSession")]),
    (
        "h028",
        "definition",
        "Where is the dispatching Jinja loader implemented?",
        [h(TEMPLATING, "DispatchingJinjaLoader")],
    ),
    ("h029", "symbol_lookup", "get_root_path", [d(HELPERS, "get_root_path")]),
    ("h030", "symbol_lookup", "has_app_context", [d(CTX, "has_app_context")]),
    (
        "h031",
        "single_hop",
        "How can a blueprint run a setup function only the first time it is registered?",
        [d(SANSIO_BP, "Blueprint.record_once")],
    ),
    (
        "h032",
        "single_hop",
        "How can I add variables to every template context by registering a function?",
        [d(SCAFFOLD, "Scaffold.context_processor")],
    ),
    (
        "h033",
        "single_hop",
        "How is the maximum size of an incoming request body decided?",
        [d("src/flask/wrappers.py", "Request.max_content_length")],
    ),
]


def git_show(repo: Path, path: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(repo), "show", f"{COMMIT}:{path}"], capture_output=True, check=True
    ).stdout
    return out.decode("utf-8").replace("\r\n", "\n")


def find_def(tree: ast.Module, dotted: str, ordinal: int) -> ast.stmt:
    """The ``ordinal``-th definition matching ``dotted`` (e.g. ``Flask.make_response``)."""
    parts = dotted.split(".")
    matches: list[ast.stmt] = []

    def walk(body: list[ast.stmt], prefix: list[str]) -> None:
        for node in body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                path = [*prefix, node.name]
                if path == parts:
                    matches.append(node)
                if isinstance(node, ast.ClassDef):
                    walk(node.body, path)

    walk(tree.body, [])
    if ordinal >= len(matches):
        raise LookupError(f"{dotted}#{ordinal}: only {len(matches)} matches")
    return matches[ordinal]


def span(node: ast.stmt, mode: str) -> tuple[int, int]:
    assert isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
    start = min([x.lineno for x in node.decorator_list] + [node.lineno])
    if mode == "header":
        first = node.body[0]
        is_doc = isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
        return start, (first.end_lineno or node.lineno) if is_doc else node.lineno
    assert node.end_lineno is not None
    return start, node.end_lineno


def build(
    repo: Path,
    questions: list[tuple[str, str, str, list[Target]]],
    out: Path,
    unanswerable: list[tuple[str, str, str]] = UNANSWERABLE,
) -> None:
    trees: dict[str, ast.Module] = {}
    records: list[dict[str, object]] = [{"_meta": {"repo": REPO_URL, "commit": COMMIT}}]
    for qid, category, question, targets in questions:
        spans = []
        for file, dotted, ordinal, mode in targets:
            tree = trees.setdefault(file, ast.parse(git_show(repo, file)))
            start, end = span(find_def(tree, dotted, ordinal), mode)
            spans.append({"file_path": file, "start_line": start, "end_line": end})
        records.append({"id": qid, "question": question, "category": category, "gold_spans": spans})
    for qid, category, question in unanswerable:
        records.append(
            {
                "id": qid,
                "question": question,
                "category": category,
                "gold_spans": [],
                "answerable": False,
            }
        )
    # LF on every platform, so the recorded dataset hash is the same on Windows and in CI.
    text = "".join(json.dumps(r) + "\n" for r in records)
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {len(records) - 1} questions to {out}")


if __name__ == "__main__":
    clone = Path(sys.argv[1])
    datasets = Path(__file__).resolve().parent.parent / "datasets"
    build(clone, QUESTIONS, datasets / "flask_seed.jsonl")
    build(clone, QUESTIONS + EXTENSION, datasets / "flask_v2.jsonl")
    build(
        clone,
        QUESTIONS + EXTENSION,
        datasets / "flask_answers.jsonl",
        UNANSWERABLE + MORE_UNANSWERABLE,
    )
    build(clone, HELDOUT, datasets / "flask_heldout.jsonl", unanswerable=[])
