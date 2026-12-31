"""Penyimpanan Knowledge Graph di Neo4j: tiap alur menulis graf ke ruang nama `run_<thread>`; tahap 6 dan sesi HC2 membacanya.

Paket `neo4j` diimpor di dalam `open_driver` agar modul dapat diuji tanpa paket itu. Label dan tipe relasi divalidasi sebelum
masuk ke Cypher. Kredensial dibaca dari `.env` saat dipakai dan tidak disimpan di state alur."""
from __future__ import annotations

import collections
import json
import re

NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def open_driver(uri, user, password):
    from neo4j import GraphDatabase
    driver = GraphDatabase.driver(uri, auth=(user, password))
    driver.verify_connectivity()
    return driver


def _checked(*names):
    for n in names:
        if not NAME.match(n):
            raise ValueError(f"invalid label or relation type: {n!r}")


def load_graph(driver, nodes: dict, rels: list, namespace: str, clear: bool = False, batch: int = 1000, database: str = "neo4j"):
    with driver.session(database=database) as s:
        if clear:
            s.run("MATCH (n {dataset: $d}) DETACH DELETE n", d=namespace)
        by_label = collections.defaultdict(list)
        for uid, v in nodes.items():
            by_label[v["label"]].append({"uid": uid, "props": v["props"]})
        for label in sorted(by_label):
            _checked(label)
            s.run(f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:`{label}`) REQUIRE n.uid IS UNIQUE")
        for label, rows in by_label.items():
            for i in range(0, len(rows), batch):
                s.run(f"UNWIND $rows AS r MERGE (n:`{label}` {{uid: r.uid}}) SET n += r.props", rows=rows[i:i + batch])
        by_type = collections.defaultdict(list)
        for r in rels:
            by_type[(r["la"], r["lb"], r["type"])].append({"a": r["a"], "b": r["b"], "props": r["props"]})
        for (la, lb, kind), rows in by_type.items():
            _checked(la, lb, kind)
            for i in range(0, len(rows), batch):
                s.run(f"UNWIND $rows AS r MATCH (a:`{la}` {{uid: r.a}}) MATCH (b:`{lb}` {{uid: r.b}}) "
                      f"MERGE (a)-[x:`{kind}`]->(b) SET x += r.props", rows=rows[i:i + batch])


def settings_from_env() -> dict | None:
    """Kredensial `NEO4J_*` dari lingkungan atau `.env`; None bila URI, user, atau password belum diisi. Tidak disimpan di state alur."""
    from agentic_ds.common.llm import find_setting

    s = {"uri": find_setting("NEO4J_URI"), "user": find_setting("NEO4J_USER"), "password": find_setting("NEO4J_PASSWORD"),
         "database": find_setting("NEO4J_DATABASE") or "neo4j"}
    return s if all(s[k] for k in ("uri", "user", "password")) else None


MISSING_SETTINGS = "NEO4J_URI, NEO4J_USER, or NEO4J_PASSWORD is not set (.env); the Knowledge Graph is stored in Neo4j"


def connection_problem(settings: dict | None) -> str | None:
    """None bila Neo4j dapat dihubungi; selain itu alasan singkat (dipakai sebelum alur dimulai)."""
    if not settings:
        return MISSING_SETTINGS
    try:
        open_driver(settings["uri"], settings["user"], settings["password"]).close()
    except Exception as e:                                                   # noqa: BLE001  alasan ditampilkan ke manusia
        return f"Neo4j cannot be reached at {settings['uri']}: {type(e).__name__}: {str(e)[:200]}"
    return None


def _driver(settings: dict | None):
    if not settings:
        raise RuntimeError(MISSING_SETTINGS)
    return open_driver(settings["uri"], settings["user"], settings["password"])


def replace_graph(settings: dict | None, nodes: dict, rels: list, namespace: str) -> dict:
    """Kosongkan ruang nama `namespace`, muat graf ini, lalu hitung isinya di Neo4j."""
    driver = _driver(settings)
    try:
        load_graph(driver, nodes, rels, namespace, clear=True, database=settings["database"])
        n, e = count_graph(driver, namespace, database=settings["database"])
    finally:
        driver.close()
    return {"namespace": namespace, "database": settings["database"], "neo4j_nodes": n, "neo4j_relations": e}


def read_graph(driver, namespace: str, database: str = "neo4j") -> tuple[dict, list]:
    """Graf ruang nama `namespace` dalam bentuk payload `assemble`: ({uid: {label, props}}, [{a, b, la, lb, type, props}])."""
    with driver.session(database=database) as s:
        nodes = {r["uid"]: {"label": r["label"], "props": dict(r["props"])}
                 for r in s.run("MATCH (n {dataset: $d}) RETURN n.uid AS uid, head(labels(n)) AS label, properties(n) AS props", d=namespace)}
        rels = [{"a": r["a"], "b": r["b"], "la": r["la"], "lb": r["lb"], "type": r["type"], "props": dict(r["props"])}
                for r in s.run("MATCH (a {dataset: $d})-[x]->(b) RETURN a.uid AS a, b.uid AS b, head(labels(a)) AS la, head(labels(b)) AS lb, "
                               "type(x) AS type, properties(x) AS props", d=namespace)]
    return nodes, rels


def fetch_graph(settings: dict | None, namespace: str) -> tuple[dict, list]:
    driver = _driver(settings)
    try:
        return read_graph(driver, namespace, database=settings["database"])
    finally:
        driver.close()


def _canonical(nodes: dict, rels: list):
    """Bentuk pembanding: properti bernilai None tidak disimpan Neo4j, jadi diabaikan."""
    props = lambda p: json.dumps({k: v for k, v in p.items() if v is not None}, sort_keys=True, ensure_ascii=False, default=str)
    return ({uid: (v["label"], props(v["props"])) for uid, v in nodes.items()},
            sorted((r["a"], r["b"], r["la"], r["lb"], r["type"], props(r["props"])) for r in rels))


class GraphMismatch(RuntimeError):
    """Graf di Neo4j tidak sama dengan graf yang dirakit dari data terkunci dan konfigurasi alur."""


def verified_graph(settings: dict | None, namespace: str, nodes: dict, rels: list) -> tuple[dict, list]:
    """Graf ruang nama `namespace` dibaca dari Neo4j dan dicocokkan dengan graf rakitan (`nodes`, `rels`); GraphMismatch bila berbeda.
    Yang dikembalikan adalah graf dari Neo4j, jadi analisis memakai graf yang tersimpan."""
    stored = fetch_graph(settings, namespace)
    (sn, sr), (en, er) = _canonical(*stored), _canonical(nodes, rels)
    if sn != en or sr != er:
        missing, extra = len(en.keys() - sn.keys()), len(sn.keys() - en.keys())
        changed = sum(sn[u] != en[u] for u in sn.keys() & en.keys())
        raise GraphMismatch(f"graph in Neo4j namespace {namespace} differs from the assembled graph: {len(sn)} vs {len(en)} nodes "
                            f"({missing} missing, {extra} extra, {changed} changed), {len(sr)} vs {len(er)} relations")
    return stored


def count_graph(driver, namespace: str, database: str = "neo4j") -> tuple[int, int]:
    with driver.session(database=database) as s:
        n = s.run("MATCH (n {dataset: $d}) RETURN count(n) AS c", d=namespace).single()["c"]
        e = s.run("MATCH (a {dataset: $d})-[r]->() RETURN count(r) AS c", d=namespace).single()["c"]
    return n, e
