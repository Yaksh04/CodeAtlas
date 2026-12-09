"""Tours on a small throwaway repository whose entry points and call chains are known."""

from __future__ import annotations

import json
import re
from functools import partial
from pathlib import Path

import pytest

import codeatlas.cli
from codeatlas.core.models import Repository
from codeatlas.eval.tour import load_flows, run_tour_eval, score_walkthroughs
from codeatlas.index.pipeline import DB_NAME, build_index, index_path
from codeatlas.index.store import ChunkStore
from codeatlas.ingest.chunker import get_chunker
from codeatlas.ingest.repo import resolve_repository
from codeatlas.llm.base import LLMError, LLMResponse
from codeatlas.llm.cache import CachedLLM
from codeatlas.llm.groq import GroqLLM
from codeatlas.tours.build import first_sentence
from codeatlas.tours.cache import TOUR_NAME, load_tour, save_tour, tour_from_index
from codeatlas.tours.code import MAX_DEPTH, CallGraph, pagerank
from codeatlas.tours.entry_points import find_entry_points
from codeatlas.tours.flows import choose_walkthroughs, flow_steps
from codeatlas.tours.model import Tour
from codeatlas.tours.modules import group_files
from codeatlas.tours.narrate import narrate
from codeatlas.tours.render import to_markdown
from codeatlas.verify.checker import CitationVerifier, SourceAtCommit
from codeatlas.verify.citations import parse_answer
from tests.conftest import git

FILES = {
    "shop/__init__.py": "from shop.orders import Basket, place_order\n",
    "shop/orders.py": '''\
from shop.money import total
from shop.store import save


def audited(function):
    return function


class Base:
    def clear(self):
        """Empty it."""
        save([])


class Basket(Base):
    """What someone is buying."""

    def checkout(self):
        """Buy everything in the basket."""
        return place_order(self)

    def _hidden(self):
        return None


@audited
def place_order(basket):
    """Turn a basket into a saved order. A second sentence."""
    amount = total(basket)
    save(amount)
    return amount
''',
    "shop/money.py": '''\
def total(basket):
    """Add up the :func:`~shop.money.tax` and prices."""
    return tax(0)


def tax(amount):
    return amount
''',
    "shop/store.py": '''\
def save(value):
    """Write a value."""
    return open_database()


def open_database():
    return None
''',
    "shop/web.py": """\
from shop.orders import place_order


class _App:
    def get(self, path):
        return lambda function: function


app = _App()


@app.get("/buy")
def buy():
    return place_order(None)


@app.get("not-a-path")
def other():
    return None
""",
    "shop/tool.py": """\
import click

from shop.money import total


@click.command()
def report():
    total(None)


def main():
    report()


if __name__ == "__main__":
    main()
""",
    "shop/lonely.py": "LIMIT = 3\n",
    "examples/demo.py": "from shop.orders import place_order\n\nplace_order(None)\n",
    "tests/test_orders.py": """\
from shop.orders import place_order


def test_order():
    place_order(None)
""",
}


def _write(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")


@pytest.fixture
def shop_path(tmp_path: Path) -> Path:
    root = tmp_path / "shop_repo"
    _write(root, FILES)
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "shop")
    return root


def _index(path: Path, home: Path) -> tuple[Repository, Path]:
    repo = resolve_repository(str(path), home=home)
    chunker = get_chunker("ast")
    build_index(repo, chunker, home)
    return repo, index_path(repo, chunker, home)


@pytest.fixture
def indexed(shop_path: Path, home: Path) -> tuple[Repository, Path]:
    return _index(shop_path, home)


def _graph(repo: Repository, directory: Path) -> tuple[CallGraph, list, SourceAtCommit]:  # type: ignore[type-arg]
    source = SourceAtCommit(Path(repo.local_path), repo.indexed_commit)
    with ChunkStore(directory / DB_NAME) as store:
        edges = list(store.iter_edges())
        return CallGraph(store.iter_nodes(), edges, source), edges, source


def _id(graph: CallGraph, name: str) -> str:
    return next(i for i, n in graph.nodes.items() if n.qualified_name == name)


def _names(graph: CallGraph, ids: object) -> set[str]:
    return {graph.nodes[i].qualified_name for i in ids}  # type: ignore[attr-defined]


def test_call_graph_uses_library_code_and_sure_calls(indexed: tuple[Repository, Path]) -> None:
    graph, _, _ = _graph(*indexed)
    files = {n.file_path for n in graph.nodes.values()}
    assert not any(f.startswith(("examples/", "tests/")) for f in files)
    order = _id(graph, "shop.orders.place_order")
    # applying `@audited` is not something place_order does when it runs
    assert _names(graph, graph.reach(order)) == {
        "shop.money.total",
        "shop.money.tax",
        "shop.store.save",
        "shop.store.open_database",
    }
    assert graph.definition_line(order) == graph.nodes[order].start_line + 1


def test_reach_is_limited_in_depth(tmp_path: Path, home: Path) -> None:
    chain = "".join(f"def f{i}():\n    f{i + 1}()\n\n\n" for i in range(9))
    root = tmp_path / "chain"
    _write(root, {"chain.py": chain + "def f9():\n    return 1\n"})
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "chain")
    graph, _, _ = _graph(*_index(root, home))
    assert len(graph.reach(_id(graph, "chain.f0"))) == MAX_DEPTH
    assert len(flow_steps(graph, _id(graph, "chain.f0"))) == MAX_DEPTH + 1


def test_entry_points(indexed: tuple[Repository, Path]) -> None:
    repo, directory = indexed
    graph, edges, source = _graph(repo, directory)
    found = {
        graph.nodes[e.node_id].qualified_name: (e.kind, e.why)
        for e in find_entry_points(graph, edges, source)
    }
    assert found["shop.web.buy"] == ("route", "handles the route /buy")
    assert "shop.web.other" not in found  # not a path, so not taken for a route
    assert found["shop.tool.report"][0] == "command"
    assert found["shop.tool.main"][0] == "main"
    assert found["shop.tool"][0] == "script"
    assert found["shop.orders.place_order"][0] == "api"
    assert found["shop.orders.Basket.checkout"][0] == "api"
    assert found["shop.orders.Base.clear"][0] == "api"  # inherited, still public
    assert "shop.orders.Basket._hidden" not in found


def test_walkthroughs_skip_what_is_already_shown(indexed: tuple[Repository, Path]) -> None:
    graph, edges, source = _graph(*indexed)
    chosen = choose_walkthroughs(graph, find_entry_points(graph, edges, source))
    starts = [graph.nodes[e.node_id].qualified_name for e, _ in chosen]
    assert starts[0] in {"shop.tool", "shop.web.buy", "shop.orders.Basket.checkout"}
    assert "shop.orders.place_order" not in starts  # a step of an earlier walkthrough
    assert all(len(steps) >= 2 for _, steps in chosen)
    assert len(choose_walkthroughs(graph, find_entry_points(graph, edges, source), limit=1)) == 1


def test_steps_read_depth_first_and_prefer_reach(indexed: tuple[Repository, Path]) -> None:
    graph, _, _ = _graph(*indexed)
    start = _id(graph, "shop.orders.place_order")
    steps = flow_steps(graph, start)
    names = [graph.nodes[s.node_id].qualified_name.rsplit(".", 1)[-1] for s in steps]
    assert names == ["place_order", "total", "tax", "save", "open_database"]
    assert [s.parent for s in steps] == [None, 0, 1, 0, 3]
    short = flow_steps(graph, start, order="breadth", limit=3)
    assert [graph.nodes[s.node_id].qualified_name for s in short][1:] == [
        "shop.money.total",
        "shop.store.save",
    ]


def test_pagerank_and_groups() -> None:
    rank = pagerank(["a", "b", "c"], {("a", "c"): 1.0, ("b", "c"): 3.0})
    assert sum(rank.values()) == pytest.approx(1.0) and rank["c"] > rank["a"] == rank["b"]
    assert pagerank([], {}) == {}
    weights = {("a", "b"): 5, ("c", "d"): 5, ("b", "c"): 1}
    groups = group_files(["a", "b", "c", "d", "e"], weights, {"b": 1.0})
    assert groups == [["b", "a"], ["c", "d"], ["e"]]
    assert groups == group_files(["e", "d", "c", "b", "a"], weights, {"b": 1.0})
    assert group_files([], {}, {}) == []


def test_tour_is_cited_ordered_and_renders(indexed: tuple[Repository, Path]) -> None:
    repo, directory = indexed
    tour = tour_from_index(directory, repo)
    assert tour == tour_from_index(directory, repo)  # nothing random
    checks = tour.checks
    assert checks.steps_proposed > 0 and checks.steps_dropped == 0
    assert checks.calls_dropped == 0
    for walkthrough in tour.walkthroughs:
        assert [s.number for s in walkthrough.steps] == list(range(1, len(walkthrough.steps) + 1))
        assert all(s.parent is None or s.parent < s.number for s in walkthrough.steps)
    steps = {s.name: s for w in tour.walkthroughs for s in w.steps}
    ordered = steps["shop.orders.place_order"]
    assert ordered.code.startswith("def place_order(basket):")  # from `def`, not the decorator
    assert len(ordered.code.splitlines()) <= 6
    listed = [f for c in tour.clusters for f in c.files]
    assert len(listed) == len(set(listed)) and "shop/lonely.py" in listed
    assert any(c.name == "Other files" for c in tour.clusters)
    assert tour.reading and all(item.commits == 1 for item in tour.reading)
    assert "shop/lonely.py" not in [item.file_path for item in tour.reading]
    text = to_markdown(tour)
    assert "```mermaid" in text and "## Walkthroughs" in text and "no model was used" in text
    assert re.search(r"\(called at \[shop/\w+\.py:\d+\]\)", text)


def test_tour_without_history(shop_path: Path, home: Path) -> None:
    repo = resolve_repository(str(shop_path), home=home)
    chunker = get_chunker("ast")
    build_index(repo, chunker, home, history=False)
    tour = tour_from_index(index_path(repo, chunker, home), repo)
    assert all(item.commits is None and "commit" not in item.why for item in tour.reading)


def test_docstring_sentences() -> None:
    text = "Use :meth:`~shop.Basket.checkout` with ``None``. Then stop.\n\nMore."
    assert first_sentence(text) == "Use `checkout` with `None`."
    assert first_sentence("See :class:`the basket <shop.Basket>`") == "See `the basket`"
    assert first_sentence(None) == ""


def test_saved_tour(indexed: tuple[Repository, Path]) -> None:
    repo, directory = indexed
    assert load_tour(directory) is None
    tour = tour_from_index(directory, repo)
    save_tour(directory, tour)
    assert load_tour(directory) == tour
    old = tour.model_dump() | {"version": 0}
    (directory / TOUR_NAME).write_text(json.dumps(old))
    assert load_tour(directory) is None
    (directory / TOUR_NAME).write_text("{")
    assert load_tour(directory) is None


# ------------------------------------------------------------------ narration


class Writer:
    """Cites each excerpt's own first line, and names the definition on it."""

    model_key = "writer"

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> LLMResponse:
        self.prompts.append(prompt)
        shown = re.findall(r"=== (\S+) lines (\d+)-(\d+) \(([^)]+)\)", prompt)
        if "Excerpts of its most central definitions" in prompt:
            path, start, end, _ = shown[0]
            reply: dict[str, object] = {
                "name": "Buying things",
                "summary": f"Handles it [{path}:{start}-{end}]. Also magic [nowhere.py:1].",
            }
        else:
            steps = {
                str(i): f"Step {i} runs here [{path}:{start}-{end}]."
                for i, (path, start, end, _) in enumerate(shown, 1)
            }
            steps["1"] = "Step 1 cites nothing."
            reply = {"steps": steps}
        return LLMResponse(text=json.dumps(reply), input_tokens=1, output_tokens=1)


def _narration(repo: Repository, directory: Path, llm: object) -> Tour:
    source = SourceAtCommit(Path(repo.local_path), repo.indexed_commit)
    with ChunkStore(directory / DB_NAME) as store:
        verifier = CitationVerifier(source, store.iter_nodes())
    return narrate(tour_from_index(directory, repo), llm, source, verifier)  # type: ignore[arg-type]


def test_narration_keeps_only_checked_sentences(indexed: tuple[Repository, Path]) -> None:
    repo, directory = indexed
    plain = tour_from_index(directory, repo)
    tour = _narration(repo, directory, Writer())
    assert tour.model == "writer"
    named = [c for c in tour.clusters if c.narrated]
    assert named and all(c.name == "Buying things" for c in named)
    assert all("magic" not in c.summary and "Handles it [" in c.summary for c in named)
    for walkthrough, before in zip(tour.walkthroughs, plain.walkthroughs, strict=True):
        assert walkthrough.steps[0].text == before.steps[0].text  # no citation: not used
        assert not walkthrough.steps[0].narrated
        assert all(s.narrated and "runs here [" in s.text for s in walkthrough.steps[1:])
    assert tour.checks.narration_rejected == len(tour.walkthroughs)
    assert "Model wording accepted" in to_markdown(tour)


def test_groq_cli_tour_narration(
    indexed: tuple[Repository, Path],
    home: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from codeatlas.llm import factory
    from tests.test_groq import Reply, ok

    writer = Writer()

    def transport(url: str, headers: dict[str, str], body: bytes, timeout: float) -> Reply:
        request = json.loads(body)
        assert request["response_format"] == {"type": "json_object"}
        assert "tools" not in request
        return ok(writer.generate(request["messages"][0]["content"]).text)

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "fake-key")
    monkeypatch.setenv("GROQ_MODEL", "tour-model")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(factory, "GroqLLM", partial(GroqLLM, transport=transport))
    repo, directory = indexed
    args = ["tour", repo.local_path, "--home", str(home), "--narrate", "--json"]
    assert codeatlas.cli.main(args) == 0
    tour = Tour.model_validate_json(capsys.readouterr().out)
    assert tour.model is not None and tour.model.startswith("groq:tour-model|")
    assert any(c.narrated for c in tour.clusters)
    assert all("magic" not in c.summary for c in tour.clusters)
    assert any(s.narrated for w in tour.walkthroughs for s in w.steps)
    assert load_tour(directory) == tour
    count = len(writer.prompts)
    assert count > 0
    assert codeatlas.cli.main(args) == 0
    assert len(writer.prompts) == count  # all prompts came from the shared LLM cache


def test_the_requested_citation_form_is_one_the_checker_reads(
    indexed: tuple[Repository, Path],
) -> None:
    writer = Writer()
    _narration(*indexed, writer)
    assert writer.prompts
    for prompt in writer.prompts:
        example = re.search(r"for example (\[[^\]]+\])", prompt)
        assert example is not None
        (claim,) = parse_answer(f"It does this {example[1]}.")
        assert claim.citations[0].file_path == "pkg/module.py"
        assert (claim.citations[0].start_line, claim.citations[0].end_line) == (10, 24)


def test_narration_ignores_unusable_replies(indexed: tuple[Repository, Path]) -> None:
    class Garbage:
        model_key = "garbage"

        def __init__(self, text: str) -> None:
            self.text = text

        def generate(self, prompt: str) -> LLMResponse:
            return LLMResponse(text=self.text, input_tokens=1, output_tokens=1)

    plain = tour_from_index(*reversed(indexed))  # type: ignore[arg-type]
    for text in ("sorry", "[1]", '{"steps": "no", "summary": 3}', "{broken"):
        tour = _narration(*indexed, Garbage(text))
        assert tour.clusters == plain.clusters and tour.walkthroughs == plain.walkthroughs


def test_narration_stops_after_repeated_errors(indexed: tuple[Repository, Path]) -> None:
    class Down:
        model_key = "down"
        calls = 0

        def generate(self, prompt: str) -> LLMResponse:
            self.calls += 1
            raise LLMError("quota")

    down = Down()
    tour = _narration(*indexed, down)
    assert down.calls == 3 and tour.notes[-1].startswith("stopped asking")
    assert not any(c.narrated for c in tour.clusters)


def test_only_changed_parts_are_asked_again(shop_path: Path, home: Path, tmp_path: Path) -> None:
    writer = Writer()
    cache = tmp_path / "llm.sqlite"
    with CachedLLM(writer, cache) as llm:
        _narration(*_index(shop_path, home), llm)
    first = len(writer.prompts)
    assert first > 2
    # a new commit that changes one file no walkthrough or group depends on for its text
    (shop_path / "shop" / "lonely.py").write_text("LIMIT = 4\n", newline="\n")
    git(shop_path, "commit", "-q", "-am", "limit")
    with CachedLLM(writer, cache) as llm:
        _narration(*_index(shop_path, home), llm)
    assert len(writer.prompts) == first
    # changing a function re-asks only for the parts that show it
    store = shop_path / "shop" / "store.py"
    store.write_text(store.read_text().replace("Write a value.", "Save a value."), newline="\n")
    git(shop_path, "commit", "-q", "-am", "docstring")
    with CachedLLM(writer, cache) as llm:
        _narration(*_index(shop_path, home), llm)
    assert first < len(writer.prompts) < 2 * first
    assert all("def save" in prompt for prompt in writer.prompts[first:])


# ------------------------------------------------------------------ evaluation


def test_flow_scores() -> None:
    from codeatlas.eval.tour import Flow

    flows = [
        Flow(id="a", name="a", steps=["x", "y", "z"]),
        Flow(id="b", name="b", steps=["p", "q", "r", "s"]),
    ]
    scores = score_walkthroughs(flows, [{"x", "y"}, {"p"}, {"z"}])
    assert scores["recovered"] == 1 and scores["steps_shown_anywhere"] == pytest.approx(4 / 7, 1e-3)
    assert [r["step_recall"] for r in scores["per_flow"]] == [0.6667, 0.25]
    assert scores["per_flow"][1]["missing_everywhere"] == ["q", "r", "s"]
    assert score_walkthroughs(flows, [])["recovered"] == 0


def _flows(path: Path, repo: Path, steps: list[str]) -> Path:
    commit = git(repo, "rev-parse", "HEAD")
    lines = [
        {"meta": {"repo": str(repo), "commit": commit}},
        {"id": "f1", "name": "ordering", "steps": steps},
    ]
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return path


def test_tour_eval_and_cli(
    shop_path: Path, home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    flows = _flows(
        tmp_path / "flows.jsonl",
        shop_path,
        ["shop.orders.place_order", "shop.money.total", "shop.store.save"],
    )
    out = run_tour_eval(flows, home=home, results_root=tmp_path / "r")
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["tour"]["recovered"] == 1 and metrics["checks"]["steps_dropped"] == 0
    assert "Tour flow coverage" in (out / "report.md").read_text()
    assert load_flows(flows)[1][0].id == "f1"

    base = ["--home", str(home)]
    assert codeatlas.cli.main(["tour", str(shop_path), *base]) == 0
    assert "## Walkthroughs" in capsys.readouterr().out
    target = tmp_path / "tour.json"
    code = codeatlas.cli.main(["tour", str(shop_path), *base, "--json", "--out", str(target)])
    assert code == 0 and Tour.model_validate_json(target.read_text()).walkthroughs
    assert (
        codeatlas.cli.main(
            ["eval-tour", "--flows", str(flows), *base, "--results-dir", str(tmp_path / "r2")]
        )
        == 0
    )

    bad = _flows(tmp_path / "bad.jsonl", shop_path, ["shop.orders.nothing", "shop.money.total"])
    assert codeatlas.cli.main(["eval-tour", "--flows", str(bad), *base]) == 2
    assert "do not exist" in capsys.readouterr().err
