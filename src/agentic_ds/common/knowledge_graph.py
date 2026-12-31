"""Knowledge Graph Skema Entitas-Relasi: perakit, pembaca graf untuk Analytics, dan pemeriksa netral skema.

Payload: nodes[uid] = {"label", "props"}, rels = [{"a", "b", "la", "lb", "type", "props"}]; bentuk yang sama dimuat ke Neo4j.
Kunci `cfg`: `id_column`, `forbidden`, `entities` {kolom: {"label", "direct", "dynamic"}}, `between` [(kolom_a, kolom_b, relasi)],
`time`, `sequence` {"state", "relation"}, `year_nodes` {"columns", "link"}, `entity_properties` {kolom entitas: [kolom]}.
`dynamic`: nilai berubah antar tahun, jadi relasinya membawa tahun mulai dan selesai. Kolom lain yang konstan per karyawan
menjadi properti node karyawan."""
from __future__ import annotations

import collections
import re

import numpy as np
import pandas as pd

EMPLOYEE, YEAR = "Employee", "EmployeeYear"
HAS_YEAR = "HAS_YEAR"
ENTITY_KEYS = {"uid", "dataset", "value", "source_column"}
EMPLOYEE_KEYS = {"uid", "dataset", "employee_id"}
YEAR_KEYS = EMPLOYEE_KEYS | {"year"}


def clean(v):
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v if isinstance(v, (int, float, bool, str)) else str(v)


def value_key(v):
    """Kunci pembanding nilai graf dan data: angka dibandingkan sebagai angka ("3" sama dengan 3.0)."""
    if isinstance(v, (bool, np.bool_)):
        return ("b", bool(v))
    try:
        return ("n", round(float(v), 9))
    except (TypeError, ValueError):
        return ("s", str(v).strip())


def relation_type(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", name).upper()


def entity_relation(label: str) -> str:
    return relation_type(f"has_{label}")


def link_relation(label: str) -> str:
    return relation_type(f"in_{label}")


def year_columns(cfg) -> list:
    years = cfg.get("year_nodes")
    return list(dict.fromkeys([cfg["time"], *years["columns"]])) if years else []


def static_columns(df: pd.DataFrame, cfg) -> list:
    """Kolom yang menjadi properti node karyawan: konstan per karyawan, boleh, dan belum dipakai sebagai entitas, properti
    entitas, atau kolom tahunan."""
    idc = cfg["id_column"]
    used = set(cfg["entities"]) | {c for cols in cfg.get("entity_properties", {}).values() for c in cols} | set(year_columns(cfg))
    candidates = [c for c in df.columns if c != idc and c not in cfg["forbidden"] and c not in used]
    if not candidates:
        return []
    constant = df.groupby(idc)[candidates].nunique(dropna=False).max() <= 1
    return [c for c in candidates if constant[c]]


def assemble(df: pd.DataFrame, cfg, namespace: str):
    """Merakit graf sebagai (nodes, rels) tanpa menyentuh Neo4j. ValueError bila properti entitas tidak konstan."""
    idc, ents, time = cfg["id_column"], cfg["entities"], cfg.get("time")
    seq, years = cfg.get("sequence"), cfg.get("year_nodes")
    static = static_columns(df, cfg)
    nodes, rels = {}, []

    def entity(column, value):
        value, label = clean(value), ents[column]["label"]
        uid = f"{namespace}|{label}|{value}"
        if uid not in nodes:
            nodes[uid] = {"label": label, "props": {"uid": uid, "dataset": namespace, "value": value, "source_column": column}}
        return uid

    def relate(a, b, kind, props=None):
        rels.append({"a": a, "b": b, "la": nodes[a]["label"], "lb": nodes[b]["label"], "type": kind, "props": props or {}})

    for column in ents:
        for value in df[column].dropna().unique():
            entity(column, value)
    for column, extra in cfg.get("entity_properties", {}).items():
        for value, g in df.groupby(column):
            props = nodes[entity(column, value)]["props"]
            for c in extra:
                values = g[c].dropna().unique()
                if len(values) > 1:
                    raise ValueError(f"{c} is not constant for {column} = {value}")
                if len(values):
                    props[c] = clean(values[0])

    d = df.sort_values([idc, time]) if time else df
    for eid, g in d.groupby(idc, sort=False):
        first, uid = g.iloc[0], f"{namespace}|{EMPLOYEE}|{int(eid)}"
        nodes[uid] = {"label": EMPLOYEE, "props": {"uid": uid, "dataset": namespace, "employee_id": int(eid),
                                                   **{c: clean(first[c]) for c in static if pd.notna(first[c])}}}
        for column, spec in ents.items():
            if not spec["direct"]:
                continue
            if spec["dynamic"]:
                for value, gg in g.groupby(column, sort=False):
                    relate(uid, entity(column, value), entity_relation(spec["label"]),
                           {"start_year": int(gg[time].min()), "end_year": int(gg[time].max())})
            elif pd.notna(first[column]):
                relate(uid, entity(column, first[column]), entity_relation(spec["label"]))
        if years:
            for _, r in g.iterrows():
                t = int(r[time])
                year_uid = f"{namespace}|{YEAR}|{int(eid)}|{t}"
                nodes[year_uid] = {"label": YEAR, "props": {"uid": year_uid, "dataset": namespace, "employee_id": int(eid), "year": t,
                                                            **{c: clean(r[c]) for c in year_columns(cfg) if pd.notna(r[c])}}}
                relate(uid, year_uid, HAS_YEAR)
                link = years.get("link")
                if link and pd.notna(r[link]):
                    relate(year_uid, entity(link, r[link]), link_relation(ents[link]["label"]))

    for a, b, relation in cfg.get("between", []):
        for (va, vb), w in d.drop_duplicates([idc, a, b]).groupby([a, b]).size().items():
            relate(entity(a, va), entity(b, vb), relation_type(relation), {"weight": int(w)})
    if seq:
        moves = collections.Counter()
        for _, g in d.groupby(idc, sort=False):
            values = g[seq["state"]].dropna().tolist()
            path = [x for i, x in enumerate(values) if i == 0 or x != values[i - 1]]
            moves.update(zip(path[:-1], path[1:]))
        for (x, y), w in moves.items():
            relate(entity(seq["state"], x), entity(seq["state"], y), relation_type(seq["relation"]), {"weight": int(w)})
    return nodes, rels


class GraphIndex:
    """Pembacaan graf untuk Analytics: atribut, entitas, tahun kerja, tabel, dan karyawan yang berbagi entitas."""

    def __init__(self, nodes: dict, rels: list):
        self.nodes = nodes
        self.out, self.into = collections.defaultdict(list), collections.defaultdict(list)
        for r in rels:
            self.out[r["a"]].append(r)
            self.into[r["b"]].append(r)
        self.employees = {v["props"]["employee_id"]: uid for uid, v in nodes.items() if v["label"] == EMPLOYEE}
        reached = {nodes[r["b"]]["props"]["source_column"] for r in rels
                   if nodes[r["a"]]["label"] in (EMPLOYEE, YEAR) and self.is_entity(r["b"])}
        self.indirect = {v["props"]["source_column"] for v in nodes.values() if "source_column" in v["props"]} - reached

    def is_entity(self, uid) -> bool:
        return "source_column" in self.nodes[uid]["props"]

    def through(self, uid) -> dict:
        """{kolom: nilai} entitas tak langsung (tidak ditautkan dari karyawan atau tahun) yang bertetangga dengan entitas `uid`.
        Kolom dengan lebih dari satu tetangga dilewati karena nilainya tidak tunggal."""
        found = collections.defaultdict(set)
        for r in self.out[uid] + self.into[uid]:
            other = r["b"] if r["a"] == uid else r["a"]
            if self.is_entity(other) and self.nodes[other]["props"]["source_column"] in self.indirect:
                found[self.nodes[other]["props"]["source_column"]].add(self.nodes[other]["props"]["value"])
        return {c: next(iter(v)) for c, v in found.items() if len(v) == 1}

    def entity_properties(self, uid) -> dict:
        return {k: v for k, v in self.nodes[uid]["props"].items() if k not in ENTITY_KEYS}

    def attributes(self, eid) -> dict:
        return {k: v for k, v in self.nodes[self.employees[eid]]["props"].items() if k not in EMPLOYEE_KEYS}

    def _entity_edges(self, eid):
        return [r for r in self.out[self.employees[eid]] if self.is_entity(r["b"])]

    def entities(self, eid) -> dict:
        """{kolom: nilai} dari entitas yang terhubung langsung tanpa rentang tahun."""
        return {self.nodes[r["b"]]["props"]["source_column"]: self.nodes[r["b"]]["props"]["value"]
                for r in self._entity_edges(eid) if "start_year" not in r["props"]}

    def years(self, eid) -> list:
        """Baris per tahun: properti node tahun, entitas tautan, properti entitas tautan, dan entitas tak langsung lewat entitas
        tautan (tidak menimpa kolom yang sudah ada); urut tahun."""
        rows = []
        for r in self.out[self.employees[eid]]:
            node = self.nodes[r["b"]]
            if node["label"] != YEAR:
                continue
            row = {"year": node["props"]["year"], **{k: v for k, v in node["props"].items() if k not in YEAR_KEYS}}
            for link in self.out[r["b"]]:
                if self.is_entity(link["b"]):
                    p = self.nodes[link["b"]]["props"]
                    row.update({p["source_column"]: p["value"], **self.entity_properties(link["b"])})
                    for c, v in self.through(link["b"]).items():
                        row.setdefault(c, v)
            rows.append(row)
        return sorted(rows, key=lambda x: x["year"])

    def rows(self, eid) -> list:
        base = dict(self.attributes(eid))
        for r in self._entity_edges(eid):
            if "start_year" not in r["props"]:
                p = self.nodes[r["b"]]["props"]
                base.update({p["source_column"]: p["value"], **self.entity_properties(r["b"])})
                for c, v in self.through(r["b"]).items():
                    base.setdefault(c, v)
        years = self.years(eid)
        return [{**base, **{k: v for k, v in y.items() if k != "year"}} for y in years] if years else [base]

    def table(self, id_column: str) -> pd.DataFrame:
        """Satu baris per karyawan, atau per karyawan per tahun bila graf punya node tahun."""
        return pd.DataFrame([{id_column: eid, **row} for eid in sorted(self.employees) for row in self.rows(eid)])

    def employees_linked(self, column, value) -> list:
        """Karyawan yang terhubung ke entitas (column, value), langsung atau lewat node tahunnya."""
        found = set()
        for uid, v in self.nodes.items():
            p = v["props"]
            if p.get("source_column") == column and value_key(p.get("value")) == value_key(value):
                for r in self.into[uid]:
                    holder = self.nodes[r["a"]]
                    if holder["label"] in (EMPLOYEE, YEAR):
                        found.add(holder["props"]["employee_id"])
        return sorted(found)

    def peers(self, eid, column) -> list:
        """Karyawan lain yang berbagi entitas tetap `column` dengan `eid`."""
        value = self.entities(eid).get(column)
        return [] if value is None else [e for e in self.employees_linked(column, value) if e != eid]

    def recoverable(self, eid, indirect=(), time=None) -> set:
        """Fakta (tahun atau None, kolom, kunci nilai) yang dapat dibaca dari graf untuk satu karyawan. Entitas tidak langsung
        (`indirect`) dibaca dua langkah dari entitas karyawan; rentang relasi dinamis juga mewakili kolom `time`."""
        out = set()

        def take(uid, times):
            p = self.nodes[uid]["props"]
            facts = [(p["source_column"], p["value"]), *self.entity_properties(uid).items()]
            for r in self.out[uid] + self.into[uid]:
                other = r["b"] if r["a"] == uid else r["a"]
                if self.is_entity(other) and self.nodes[other]["props"]["source_column"] in indirect:
                    facts.append((self.nodes[other]["props"]["source_column"], self.nodes[other]["props"]["value"]))
            out.update((t, c, value_key(v)) for t in times for c, v in facts)

        out.update((None, c, value_key(v)) for c, v in self.attributes(eid).items())
        for r in self.out[self.employees[eid]]:
            node = self.nodes[r["b"]]
            if node["label"] == YEAR:
                t = node["props"]["year"]
                out.update((t, c, value_key(v)) for c, v in node["props"].items() if c not in YEAR_KEYS)
                for link in self.out[r["b"]]:
                    if self.is_entity(link["b"]):
                        take(link["b"], [t])
            elif self.is_entity(r["b"]):
                span = r["props"]
                if "start_year" in span:
                    years = range(span["start_year"], span["end_year"] + 1)
                    take(r["b"], years)
                    out.update((t, time, value_key(t)) for t in years)
                else:
                    take(r["b"], [None])
        return out


def _consistent(values: pd.Series, v) -> bool:
    present = values.dropna()
    return len(present) > 0 and all(value_key(x) == value_key(v) for x in present)


def evaluate(nodes: dict, rels: list, df: pd.DataFrame, cfg) -> dict:
    """Pemeriksa netral skema: cakupan sel yang boleh, ketepatan fakta di graf, relasi antar-entitas, kolom terlarang,
    dan atribut di luar data. `passed` bila semuanya bersih."""
    idc, forbidden, time = cfg["id_column"], set(cfg["forbidden"]), cfg.get("time")
    g = GraphIndex(nodes, rels)
    allowed = [c for c in df.columns if c != idc and c not in forbidden]
    indirect = {c for c, s in cfg["entities"].items() if not s["direct"]}
    meta = ENTITY_KEYS | YEAR_KEYS
    keyed = {c: df[c].map(value_key) for c in df.columns}

    leaked = unknown = 0
    for v in nodes.values():
        keys = set(v["props"]) - meta
        leaked += len(keys & forbidden) + int(v["props"].get("source_column") in forbidden)
        unknown += len(keys - set(df.columns) - forbidden)

    cells = covered = facts = wrong = 0
    for eid, rows in df.groupby(idc):
        eid = int(eid)
        cells += len(allowed)
        if eid not in g.employees:
            continue
        found = g.recoverable(eid, indirect, time)
        times = rows[time].astype(int).tolist() if time else [None] * len(rows)
        for c in allowed:
            covered += all(pd.isna(v) or (None, c, value_key(v)) in found or (t, c, value_key(v)) in found for v, t in zip(rows[c], times))
        uid = g.employees[eid]
        for c, v in g.attributes(eid).items():
            if c in df.columns and c not in forbidden:
                facts += 1
                wrong += not _consistent(rows[c], v)
        for r in g.out[uid]:
            node = nodes[r["b"]]
            p = node["props"]
            if node["label"] == YEAR:
                row = rows[rows[time] == p["year"]] if time else rows.iloc[:0]
                for c, v in [*((c, v) for c, v in p.items() if c not in YEAR_KEYS),
                             *((nodes[x["b"]]["props"]["source_column"], nodes[x["b"]]["props"]["value"]) for x in g.out[r["b"]] if g.is_entity(x["b"]))]:
                    if c in df.columns and c not in forbidden:
                        facts += 1
                        wrong += row.empty or value_key(row[c].iloc[0]) != value_key(v)
            elif g.is_entity(r["b"]) and p["source_column"] in df.columns and p["source_column"] not in forbidden:
                facts += 1
                c = p["source_column"]
                if "start_year" in r["props"]:
                    hit = rows[rows[c].map(value_key) == value_key(p["value"])]
                    wrong += hit.empty or (int(hit[time].min()), int(hit[time].max())) != (r["props"]["start_year"], r["props"]["end_year"])
                else:
                    wrong += not _consistent(rows[c], p["value"])
    for uid in nodes:
        if g.is_entity(uid) and nodes[uid]["props"]["source_column"] in df.columns:
            p = nodes[uid]["props"]
            same = df[keyed[p["source_column"]] == value_key(p["value"])]
            for c, v in g.entity_properties(uid).items():
                if c in df.columns and c not in forbidden:
                    facts += 1
                    wrong += not _consistent(same[c], v)

    seq = cfg.get("sequence")
    moves = set()
    if seq:
        for _, rows in df.sort_values([idc, time]).groupby(idc, sort=False):
            values = [value_key(x) for x in rows[seq["state"]].dropna()]
            path = [x for i, x in enumerate(values) if i == 0 or x != values[i - 1]]
            moves |= set(zip(path[:-1], path[1:]))
    between = between_ok = 0
    for r in rels:
        if not (g.is_entity(r["a"]) and g.is_entity(r["b"])):
            continue
        pa, pb = nodes[r["a"]]["props"], nodes[r["b"]]["props"]
        between += 1
        ca, cb = pa["source_column"], pb["source_column"]
        if ca not in df.columns or cb not in df.columns:
            continue
        if seq and ca == cb == seq["state"]:
            between_ok += (value_key(pa["value"]), value_key(pb["value"])) in moves
        else:
            between_ok += bool(((keyed[ca] == value_key(pa["value"])) & (keyed[cb] == value_key(pb["value"]))).any())

    extra = len(set(g.employees) - {int(e) for e in df[idc].unique()})
    coverage = round(covered / cells, 4) if cells else 0.0
    result = {"employees": len(g.employees), "employees_not_in_data": extra, "coverage": coverage, "facts_checked": facts,
              "precision": round(1 - wrong / facts, 4) if facts else None, "wrong_facts": wrong, "between_relations": between,
              "between_relations_correct": between_ok, "forbidden_leaked": leaked, "unknown_attributes": unknown}
    result["passed"] = bool(cells and covered == cells and wrong == 0 and leaked == 0 and unknown == 0 and between_ok == between and extra == 0)
    return result
