"""Neo4j tiruan di memori untuk uji: memahami query Cypher yang dipakai `neo4j_store` (tidak lebih), jadi kode penyimpanan yang
sebenarnya teruji tanpa jaringan. Dipasang untuk seluruh uji oleh `tests/__init__.py`, sehingga uji tidak pernah menulis ke Neo4j
sungguhan walau `.env` pengembang berisi kredensial (insiden 2026-12-02: uji sempat menulis 12 graf sintetis ke Neo4j lokal)."""
from __future__ import annotations

import re

FAKE_SETTINGS = {"NEO4J_URI": "bolt://fake-neo4j.test", "NEO4J_USER": "test", "NEO4J_PASSWORD": "kata-sandi-tiruan-7f3a"}


class Server:
    def __init__(self):
        self.nodes: dict = {}                # uid -> {"label", "props"}
        self.rels: dict = {}                 # (a, b, type) -> props
        self.fail: Exception | None = None   # galat yang dilempar saat koneksi berikutnya (uji jalur gagal)

    def clear(self):
        self.nodes.clear(), self.rels.clear()
        self.fail = None

    def namespaces(self) -> dict:
        out: dict = {}
        for v in self.nodes.values():
            out[v["props"].get("dataset")] = out.get(v["props"].get("dataset"), 0) + 1
        return out

    def driver(self, uri, user, password):
        if self.fail is not None:
            raise self.fail
        return Driver(self)


class Driver:
    def __init__(self, server):
        self.server = server

    def session(self, database="neo4j", **kw):
        return Session(self.server)

    def close(self):
        pass


class Result(list):
    def single(self):
        return self[0]


def _set(target: dict, props: dict):
    for k, v in props.items():
        if v is None:
            target.pop(k, None)
        else:
            target[k] = v


class Session:
    def __init__(self, server):
        self.s = server

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def run(self, query, **p):
        s = self.s
        in_ns = lambda uid: s.nodes[uid]["props"].get("dataset") == p.get("d")
        if query.startswith("MATCH (n {dataset: $d}) DETACH DELETE n"):
            gone = {u for u in s.nodes if in_ns(u)}
            for u in gone:
                del s.nodes[u]
            for k in [k for k in s.rels if k[0] in gone or k[1] in gone]:
                del s.rels[k]
            return Result([{"c": len(gone)}])
        if query.startswith("CREATE CONSTRAINT"):
            return Result()
        m = re.match(r"UNWIND \$rows AS r MERGE \(n:`(\w+)` \{uid: r\.uid\}\) SET n \+= r\.props$", query)
        if m:
            for r in p["rows"]:
                node = s.nodes.setdefault(r["uid"], {"label": m.group(1), "props": {"uid": r["uid"]}})
                _set(node["props"], r["props"])
            return Result()
        m = re.match(r"UNWIND \$rows AS r MATCH \(a:`(\w+)` \{uid: r\.a\}\) MATCH \(b:`(\w+)` \{uid: r\.b\}\) MERGE \(a\)-\[x:`(\w+)`\]->\(b\) SET x \+= r\.props$", query)
        if m:
            for r in p["rows"]:
                if s.nodes.get(r["a"], {}).get("label") == m.group(1) and s.nodes.get(r["b"], {}).get("label") == m.group(2):
                    _set(s.rels.setdefault((r["a"], r["b"], m.group(3)), {}), r["props"])
            return Result()
        if query == "MATCH (n {dataset: $d}) RETURN count(n) AS c":
            return Result([{"c": sum(in_ns(u) for u in s.nodes)}])
        if query == "MATCH (a {dataset: $d})-[r]->() RETURN count(r) AS c":
            return Result([{"c": sum(in_ns(a) for a, _, _ in s.rels)}])
        if query.startswith("MATCH (n {dataset: $d}) RETURN n.uid AS uid"):
            return Result([{"uid": u, "label": v["label"], "props": dict(v["props"])} for u, v in s.nodes.items() if in_ns(u)])
        if query.startswith("MATCH (a {dataset: $d})-[x]->(b) RETURN a.uid AS a"):
            return Result([{"a": a, "b": b, "la": s.nodes[a]["label"], "lb": s.nodes[b]["label"], "type": t, "props": dict(props)}
                           for (a, b, t), props in s.rels.items() if in_ns(a)])
        raise AssertionError(f"fake Neo4j does not understand this query: {query[:120]}")


SERVER = Server()


def store_graph_of(state: dict):
    """Simpan ke Neo4j tiruan graf yang dibaca tahap 6 dari `state` (untuk uji yang menyusun state alur sendiri tanpa tahap 5)."""
    import json
    from pathlib import Path

    from agentic_ds.common import knowledge_graph as kg
    from agentic_ds.common import neo4j_store
    from agentic_ds.stages.stage5_knowledge_transformation import graph as graph_stage

    df = graph_stage.read_graph_table(state["files"]["data"], state["files"].get("context"))
    saved = json.loads(Path(state["graph"]["config_file"]).read_text(encoding="utf-8"))
    neo4j_store.replace_graph(neo4j_store.settings_from_env(), *kg.assemble(df, saved["config"], saved["namespace"]), saved["namespace"])
