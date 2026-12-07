"""Graph construction on small hand-written packages: every resolution rule and its limits."""

from __future__ import annotations

from pathlib import Path

import pytest

from codeatlas.core.models import Confidence, EdgeType, GraphEdge, GraphNode, NodeKind, SourceFile
from codeatlas.index.store import ChunkStore
from codeatlas.ingest.graph import build_graph
from codeatlas.ingest.python_extractor import extract_python

R = Confidence.RESOLVED
A = Confidence.AMBIGUOUS
U = Confidence.UNRESOLVED


class Graph:
    def __init__(self, files: dict[str, str]) -> None:
        pairs = []
        for path, text in files.items():
            source = SourceFile(
                repository_id="r",
                path=path,
                language="python",
                blob_sha="b",
                commit="c",
                n_lines=text.count("\n"),
                is_test=path.startswith("tests/"),
            )
            pairs.append((source, extract_python(text, path)))
        self.nodes, self.edges = build_graph(pairs)
        self.by_id = {n.id: n for n in self.nodes}

    def name(self, node_id: str | None) -> str | None:
        return self.by_id[node_id].qualified_name if node_id else None

    def out(
        self, src: str, edge_type: EdgeType = EdgeType.CALLS
    ) -> set[tuple[str, str | None, str]]:
        """{(written name, target qualified name, confidence)} for edges leaving ``src``."""
        return {
            (e.dst_name, self.name(e.dst), e.confidence.value)
            for e in self.edges
            if e.type is edge_type and self.name(e.src) == src
        }

    def call(self, src: str, written: str) -> set[tuple[str | None, str]]:
        return {(dst, conf) for name, dst, conf in self.out(src) if name == written}


def one(files: str) -> Graph:
    return Graph({"pkg/m.py": files})


# ------------------------------------------------------------------ references


def test_extractor_records_imports_absolute_relative_and_aliased() -> None:
    text = (
        "import os\nimport a.b.c\nimport numpy as np\nfrom x.y import z, w as v\n"
        "from . import sib\nfrom .sib import f\nfrom ..up import g\nfrom star import *\n"
        "from __future__ import annotations\ndef h():\n    from lazy import thing\n"
    )
    imports = extract_python(text, "src/top/pkg/m.py").imports
    assert {(i.scope, i.local_name, i.target) for i in imports} == {
        ("top.pkg.m", "os", "os"),
        ("top.pkg.m", "a.b.c", "a.b.c"),
        ("top.pkg.m", "np", "numpy"),
        ("top.pkg.m", "z", "x.y.z"),
        ("top.pkg.m", "v", "x.y.w"),
        ("top.pkg.m", "sib", "top.pkg.sib"),
        ("top.pkg.m", "f", "top.pkg.sib.f"),
        ("top.pkg.m", "g", "top.up.g"),
        ("top.pkg.m", "*", "star"),
        ("top.pkg.m.h", "thing", "lazy.thing"),
    }


def test_imports_resolve_when_src_is_itself_the_package() -> None:
    graph = Graph(
        {
            "src/__init__.py": "",
            "src/models/__init__.py": "",
            "src/models/train.py": "class Trainer:\n    def fit(self):\n        pass\n\n\n"
            "def load():\n    pass\n",
            "run.py": "import src.models.train\nfrom src.models.train import Trainer, load\n\n\n"
            "def main():\n    load()\n    Trainer.fit(None)\n    src.models.train.load()\n",
        }
    )
    assert graph.call("run.main", "load") == {("models.train.load", "resolved")}
    assert graph.call("run.main", "Trainer.fit") == {("models.train.Trainer.fit", "resolved")}
    assert graph.call("run.main", "src.models.train.load") == {("models.train.load", "resolved")}
    assert {conf for _, _, conf in graph.out("run", EdgeType.IMPORTS)} == {"resolved"}


def test_relative_import_in_package_init_starts_at_the_package() -> None:
    (record,) = extract_python("from .app import Flask\n", "src/flask/__init__.py").imports
    assert record.target == "flask.app.Flask"


def test_extractor_records_calls_receivers_decorators_and_locals() -> None:
    text = (
        "class C(Base, t.Generic[T], metaclass=Meta):\n"
        "    @decorator\n"
        "    @factory(1)\n"
        "    def m(self, a, *args, b=2, **kw):\n"
        "        x, (y, z) = a()\n"
        "        for i in b:\n"
        "            with ctx() as handle:\n"
        "                super().m()\n"
        "        items[0].run().then()\n"
        "        def inner(q):\n"
        "            helper(q)\n"
        "        self.url = other.attr.go()\n"
    )
    extracted = extract_python(text, "m.py")
    assert extracted.class_bases[("m.C", 0)] == ("Base", "t.Generic")
    calls = {(c.scope, c.callee) for c in extracted.calls}
    assert {c for s, c in calls if s == "m.C.m"} == {
        "decorator",
        "factory",
        "a",
        "ctx",
        "super",
        "super().m",
        "?.run",
        "?.then",
        "helper",  # a call in a nested function belongs to the method
        "other.attr.go",
    }
    assert extracted.local_names[("m.C.m", 0)] == frozenset(
        {"self", "a", "args", "b", "kw", "x", "y", "z", "i", "handle", "inner", "q"}
    )


def test_deeply_nested_expression_does_not_overflow() -> None:
    text = "def f():\n    return " + " + ".join(["g()"] * 3000) + "\n"
    assert len(extract_python(text, "m.py").calls) == 3000


# ------------------------------------------------------------------ resolution


def test_module_functions_imports_and_reexports_resolve() -> None:
    g = Graph(
        {
            "src/lib/__init__.py": "from .core import Engine\nfrom .util import *\n",
            "src/lib/core.py": "class Engine:\n    @staticmethod\n    def make():\n        pass\n",
            "src/lib/util.py": "def helper():\n    pass\n",
            "app.py": (
                "import lib\nimport lib.util as u\nfrom lib import Engine, helper\n"
                "def local():\n    pass\n"
                "def main():\n"
                "    local()\n    Engine()\n    lib.Engine.make()\n    u.helper()\n    helper()\n"
            ),
        }
    )
    assert g.call("app.main", "local") == {("app.local", "resolved")}
    assert g.call("app.main", "Engine") == {("lib.core.Engine", "resolved")}
    assert g.call("app.main", "lib.Engine.make") == {("lib.core.Engine.make", "resolved")}
    assert g.call("app.main", "u.helper") == {("lib.util.helper", "resolved")}
    assert g.call("app.main", "helper") == {("lib.util.helper", "resolved")}


def test_function_level_import_resolves_only_inside_that_function() -> None:
    g = Graph(
        {
            "a.py": "def target():\n    pass\n",
            "b.py": "def uses():\n    from a import target\n    target()\n"
            "def other():\n    target()\n",
        }
    )
    assert g.call("b.uses", "target") == {("a.target", "resolved")}
    assert g.call("b.other", "target") == {(None, "unresolved")}


def test_local_names_shadow_globals() -> None:
    g = one("def run():\n    pass\ndef f(run):\n    run()\ndef g():\n    run = make()\n    run()\n")
    assert g.call("pkg.m.f", "run") == {(None, "unresolved")}
    assert g.call("pkg.m.g", "run") == {(None, "unresolved")}


def test_builtins_and_externals() -> None:
    g = one("import json\ndef f():\n    len([])\n    dict.fromkeys([])\n    json.dumps(1)\n")
    assert g.out("pkg.m.f") == {("json.dumps", None, "unresolved")}


HIERARCHY = """
class Base:
    def run(self):
        self.step()
        self.shared()
        self.missing()
        self.part.step()

    def step(self):
        pass

    def shared(self):
        pass

class Child(Base):
    def step(self):
        super().step()
        self.shared()

class GrandChild(Child):
    def step(self):
        pass
"""


def test_self_calls_follow_bases_and_mark_overrides_ambiguous() -> None:
    g = one(HIERARCHY)
    assert g.call("pkg.m.Base.run", "self.step") == {
        ("pkg.m.Base.step", "resolved"),
        ("pkg.m.Child.step", "ambiguous"),
        ("pkg.m.GrandChild.step", "ambiguous"),
    }
    assert g.call("pkg.m.Base.run", "self.shared") == {("pkg.m.Base.shared", "resolved")}
    assert g.call("pkg.m.Base.run", "self.missing") == {(None, "unresolved")}
    assert g.call("pkg.m.Child.step", "super().step") == {("pkg.m.Base.step", "resolved")}
    assert g.call("pkg.m.Child.step", "self.shared") == {("pkg.m.Base.shared", "resolved")}
    # self.part is an attribute of unknown type: all methods named `step` are candidates
    assert {conf for _, conf in g.call("pkg.m.Base.run", "self.part.step")} == {"ambiguous"}


def test_unknown_receiver_is_ambiguous_only_for_distinctive_names_with_few_candidates() -> None:
    many = "".join(f"class K{i}:\n    def common(self):\n        pass\n" for i in range(6))
    g = one(
        many
        + "class S:\n    def save_state(self):\n        pass\n    def get(self):\n        pass\n"
        "def f(obj):\n    obj.save_state()\n    obj.common()\n    obj.get()\n"
        "    obj[0].save_state()\n"
    )
    assert g.call("pkg.m.f", "obj.save_state") == {("pkg.m.S.save_state", "ambiguous")}
    assert g.call("pkg.m.f", "?.save_state") == {("pkg.m.S.save_state", "ambiguous")}
    assert g.call("pkg.m.f", "obj.common") == {(None, "unresolved")}  # six candidates
    assert g.call("pkg.m.f", "obj.get") == {(None, "unresolved")}  # dict has .get too


def test_test_code_is_never_a_guess_for_library_callers() -> None:
    g = Graph(
        {
            "lib.py": "def f(x):\n    x.frob()\n",
            "tests/test_lib.py": "class Fake:\n    def frob(self):\n        pass\n"
            "def test_f(x):\n    x.frob()\n",
        }
    )
    assert g.call("lib.f", "x.frob") == {(None, "unresolved")}
    assert g.call("tests.test_lib.test_f", "x.frob") == {("tests.test_lib.Fake.frob", "ambiguous")}
    kinds = {n.qualified_name: n.kind for n in g.nodes}
    assert kinds["tests.test_lib.test_f"] is NodeKind.TEST
    assert kinds["tests.test_lib.Fake"] is NodeKind.CLASS


def test_decorators_are_calls_made_by_the_decorated_function() -> None:
    g = one("def register(f):\n    return f\n@register\ndef view():\n    pass\n")
    assert g.call("pkg.m.view", "register") == {("pkg.m.register", "resolved")}


def test_inherits_defines_and_imports_edges() -> None:
    g = Graph(
        {
            "base.py": "class Root:\n    pass\n",
            "kid.py": "import external\nfrom base import Root\n"
            "class Kid(Root, external.Thing, Exception):\n    def m(self):\n        pass\n",
        }
    )
    assert g.out("kid.Kid", EdgeType.INHERITS) == {
        ("Root", "base.Root", "resolved"),
        ("external.Thing", None, "unresolved"),
    }
    assert g.out("kid", EdgeType.DEFINES) == {("kid.Kid", "kid.Kid", "resolved")}
    assert g.out("kid.Kid", EdgeType.DEFINES) == {("kid.Kid.m", "kid.Kid.m", "resolved")}
    assert g.out("kid", EdgeType.IMPORTS) == {
        ("external", None, "unresolved"),
        ("base.Root", "base.Root", "resolved"),
    }


def test_repeated_definitions_point_calls_at_the_last_one() -> None:
    g = one("def f():\n    pass\ndef f():\n    pass\ndef g():\n    f()\n")
    (edge,) = [e for e in g.edges if e.type is EdgeType.CALLS]
    assert edge.dst == "r:pkg/m.py:pkg.m.f#1"
    defined = {e.dst for e in g.edges if e.type is EdgeType.DEFINES}
    assert {"r:pkg/m.py:pkg.m.f#0", "r:pkg/m.py:pkg.m.f#1"} <= defined


def test_circular_reexports_terminate() -> None:
    g = Graph({"a.py": "from b import x\ndef f():\n    x()\n", "b.py": "from a import x\n"})
    assert g.call("a.f", "x") == {(None, "unresolved")}


def test_build_is_deterministic_regardless_of_file_order() -> None:
    files = {"b.py": "from a import f\ndef g():\n    f()\n", "a.py": "def f():\n    pass\n"}
    first, second = Graph(files), Graph(dict(reversed(files.items())))
    assert (first.nodes, first.edges) == (second.nodes, second.edges)


def test_edge_model_requires_destination_unless_unresolved() -> None:
    with pytest.raises(ValueError):
        GraphEdge(
            src="a",
            dst_name="f",
            type=EdgeType.CALLS,
            confidence=R,
            evidence_file="a.py",
            evidence_line=1,
        )
    with pytest.raises(ValueError):
        GraphEdge(
            src="a",
            dst="b",
            dst_name="f",
            type=EdgeType.CALLS,
            confidence=U,
            evidence_file="a.py",
            evidence_line=1,
        )


def test_store_round_trip_and_queries(tmp_path: Path) -> None:
    g = one(HIERARCHY)
    with ChunkStore(tmp_path / "i.sqlite") as store:
        store.replace_graph(g.nodes, g.edges)
        store.replace_graph(g.nodes, g.edges)  # replacing, not appending
        assert list(store.iter_nodes()) == g.nodes
        assert sorted(map(repr, store.iter_edges())) == sorted(map(repr, g.edges))
        (step,) = store.find_nodes("Base.step")
        assert isinstance(step, GraphNode) and step.qualified_name == "pkg.m.Base.step"
        assert len(store.find_nodes("step")) == 3
        assert store.find_nodes("ase.step") == []  # suffixes only on whole components
        callers = {g.name(e.src) for e in store.edges_to(step.id, EdgeType.CALLS)}
        assert callers == {"pkg.m.Base.run", "pkg.m.Child.step"}
        assert store.get_node("nope") is None


def test_tests_edges_link_a_test_to_the_library_code_it_calls() -> None:
    g = Graph(
        {
            "lib.py": "def f():\n    pass\n",
            "tests/test_lib.py": "from lib import f\ndef helper():\n    f()\n"
            "def test_f():\n    f()\n    f()\n    helper()\n",
        }
    )
    # one edge per (test, target); calls from non-test helpers and into test code do not count
    assert g.out("tests.test_lib.test_f", EdgeType.TESTS) == {("f", "lib.f", "resolved")}
    assert len([e for e in g.edges if e.type is EdgeType.TESTS]) == 1
