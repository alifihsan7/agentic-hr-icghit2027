"""Uji loop rekomendasi individu dan program pengembangan fase Development (stage6_analytics/development_programs.py)."""
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from agentic_ds.common.llm import Response
from tests.fake_llm import FakeProvider
from agentic_ds.stages.stage3_enrichment import enrichment as e
from agentic_ds.stages.stage5_knowledge_transformation import graph as G
from agentic_ds.stages.stage6_analytics import development as D
from agentic_ds.stages.stage6_analytics import development_programs as DP
from tests import fake_neo4j
from tests.test_stage6_development import DF, NODES, RELS, call, item


def training_action(data, eid):
    """Aksi pelatihan terarah yang menyebut kompetensi kunci posisi karyawan bila posisinya punya konteks O*NET."""
    row = data.table[data.table[e.ID] == eid].iloc[0]
    own = DP.context_items(row.get("key_competencies"))
    return f"Rencanakan pelatihan terarah {own[0]}" if own else "Rencanakan pelatihan terarah"


def high_ids(t, position=None):
    rows = t.d.table[t.d.table["priority"] == "high"]
    if position:
        rows = rows[rows[G.POSITION] == position]
    return [int(x) for x in rows[e.ID]]


class TestSelection(unittest.TestCase):
    def test_round_robin_over_positions_in_priority_list_order(self):
        data = D.prepare_data(NODES, RELS)
        t = data.table[data.table["priority"] == "high"]
        positions = sorted(t[G.POSITION].unique())
        self.assertGreater(len(positions), 1)
        order = lambda p: list(t[t[G.POSITION] == p].sort_values(["training_gap", "YearsSinceLastPromotion", e.ID], ascending=[False, False, True])[e.ID])
        queues = {p: order(p) for p in positions}
        ids = DP.select_employees(data, len(positions) + 1)
        self.assertEqual(ids[:len(positions)], [queues[p][0] for p in positions])                 # satu per posisi dulu
        self.assertEqual(ids[-1], queues[positions[0]][1])                                         # lalu giliran kedua
        everyone = DP.select_employees(data, 10_000)
        self.assertEqual(sorted(everyone), sorted(int(x) for x in t[e.ID]))                        # tidak lebih dari yang ada, tanpa ganda
        self.assertEqual(DP.select_employees(D.DevelopmentData(table=data.table.assign(priority="low"), ladder=data.ladder), 5), [])
        with self.assertRaisesRegex(ValueError, "at least 1"):
            DP.select_employees(data, 0)

    def test_positions_take_turns_in_name_order_not_size(self):
        rows = [("B|Big", i, 3 - i % 3) for i in range(1, 6)] + [("A|Small", 10, 1)]
        table = pd.DataFrame({G.POSITION: [r[0] for r in rows], e.ID: [r[1] for r in rows], "training_gap": [float(r[2]) for r in rows],
                              "YearsSinceLastPromotion": 3, "priority": "high"})
        data = D.DevelopmentData(table=table, ladder={})
        self.assertEqual(DP.select_employees(data, 3), [10, 3, 1])                                # A dulu (nama), lalu B dengan kesenjangan terbesar


class TestIndividualTools(unittest.TestCase):
    def setUp(self):
        self.t = DP.IndividualTools(D.prepare_data(NODES, RELS))
        self.table = self.t.d.table

    def test_employee_evidence(self):
        low = int(self.table[self.table["priority"] != "high"][e.ID].iloc[0])
        self.assertIn("GUARDRAIL", self.t.employee_evidence(low)["error"])
        self.assertIn("unknown employee", self.t.employee_evidence(999999)["error"])
        self.assertIn("must be a number", self.t.employee_evidence("x")["error"])
        eid = high_ids(self.t, "Sales|Sales Executive")[0]
        b = self.t.employee_evidence(eid)
        row = self.table[self.table[e.ID] == eid].iloc[0]
        self.assertEqual((b["JobLevel"], b["training_gap"], b["priority"]), (int(row["JobLevel"]), float(row["training_gap"]), "high"))
        self.assertEqual(b["next_levels"]["within_position"], [lv for lv in self.t.d.ladder[row[G.POSITION]] if lv > row["JobLevel"]])

    def test_batch_guardrail(self):
        a, b = high_ids(self.t)[:2]
        t = DP.IndividualTools(self.t.d, [a])
        self.assertIn("not in this batch", t.employee_evidence(b)["error"])
        r = t.record_individual_recommendation(b, "Ringkas.", [item(["training_gap"])], "Satu proksi.", program="targeted_training")
        self.assertIn("not in this batch", r["problems"][0])
        self.assertEqual([x["reason"] for x in t.rejections], ["outside the batch", "outside the batch"])
        t.employee_evidence(a)
        self.assertTrue(t.record_individual_recommendation(a, "Ringkas.", [item(["training_gap"])], "Satu proksi.", program="targeted_training")["accepted"])
        self.assertEqual((t.status()["individual_recommendations"], t.status()["not_recorded"]), ([a], []))
        self.assertNotIn("not_recorded", self.t.status())                                          # tanpa blok: sesi tanya dan revisi HC2

    def test_next_levels_fall_back_to_other_positions_in_the_department(self):
        ladder = {"Sales|Sales Executive": {1: 3, 2: 2}, "Sales|Manager": {3: 1, 4: 2}, "Human Resources|Manager": {5: 1}}
        t = DP.IndividualTools(D.DevelopmentData(table=self.table, ladder=ladder))
        top = pd.Series({"JobLevel": 2, G.POSITION: "Sales|Sales Executive", "Department": "Sales"})
        self.assertEqual(t._next_levels(top), {"within_position": [], "other_positions_in_department": {"Sales|Manager": [3, 4]}})
        self.assertEqual(t._next_levels({**top, "JobLevel": 1}), {"within_position": [2]})

    def test_actions_stay_at_current_level(self):
        """HC2-003 (2026-12-01): rotasi ke 'level 5' atau ke posisi yang mulai di atas level karyawan adalah naik jabatan terselubung."""
        ladder = {"Sales|Sales Executive": {1: 3, 2: 2}, "Sales|Manager": {3: 1, 4: 2}, "Human Resources|Manager": {5: 1}}
        t = DP.IndividualTools(D.DevelopmentData(table=self.table, ladder=ladder))
        b, act = {"JobLevel": 2}, lambda a, **k: [item(["x"], action=a, **k)]
        for text, target in [("Jalankan job rotation ke level 3", "level 3"), ("Rotasi pada jenjang 2-4", "level 4"), ("Stretch untuk Lv 2 dan 3", "level 3"),
                             ("Rotasi ke posisi Sales|Manager", "Sales|Manager"), ("Rotasi ke JobLevel 5", "level 5")]:
            with self.subTest(text):
                problems = t._level_problems(b, act(text), "targeted_training", "job_rotation")
                self.assertEqual(len(problems), 1, problems)
                self.assertIn(target, problems[0])
                self.assertIn("JobLevel 2", problems[0])
        for text in ["Jalankan job rotation pada level 2", "Rotasi ke posisi Sales|Sales Executive", "Pelatihan untuk level 1 (3 karyawan)"]:
            self.assertEqual(t._level_problems(b, act(text), "targeted_training", "job_rotation"), [], text)
        self.assertEqual(t._level_problems({"JobLevel": 3}, act("Rotasi ke posisi Sales|Manager"), "targeted_training", "job_rotation"), [])  # mulai di level 3
        self.assertEqual(t._level_problems(b, act("Tinjau kesiapan level 3"), "targeted_training", "promotion_readiness"), [])
        self.assertEqual(t._level_problems(b, act("Tinjau kesiapan level 3"), "promotion_readiness", None), [])
        self.assertEqual(t._level_problems(b, act("Rotasi", reason="Level berikutnya 3 di Sales|Manager."), "targeted_training", None), [])
        self.assertEqual(t._level_problems(b, None, "targeted_training", None), [])
        two = t._level_problems(b, act("Rotasi") + act("Stretch ke level 4"), "targeted_training", "stretch_assignment")
        self.assertEqual(len(two), 1)
        self.assertIn("recommendation 2", two[0])

    def test_individual_limit(self):
        t = DP.IndividualTools(self.t.d, individual_limit=1)
        ids = high_ids(t)[:2]
        for eid in ids:
            t.employee_evidence(eid)
        self.assertIn("call employee_evidence", DP.IndividualTools(self.t.d).record_individual_recommendation(ids[0], "s", [item(["training_gap"])], "l")["problems"][0])
        self.assertTrue(t.record_individual_recommendation(ids[0], "Ringkas.", [item(["training_gap"])], "Satu proksi.", program="targeted_training")["accepted"])
        self.assertTrue(t.record_individual_recommendation(ids[0], "Ringkas lagi.", [item(["training_gap"])], "Satu proksi.", program="targeted_training")["accepted"])  # ganti, bukan tambah
        self.assertIn("at most 1", t.record_individual_recommendation(ids[1], "Ringkas.", [item(["training_gap"])], "Satu proksi.", program="targeted_training")["problems"][0])
        self.assertIn("must be a number", t.record_individual_recommendation("x", "s", [], "l")["problems"][0])

    def test_number_and_promise_checks_shared_with_positions(self):
        eid = high_ids(self.t)[0]
        self.t.employee_evidence(eid)
        for recs, text in [([item(["training_gap"], reason="Pelatihan 42 kali.")], "number 42 is not in the evidence"),
                           ([item(["training_gap"], reason="Karyawan akan dipromosikan.")], "no promotion can be promised"),
                           ([item(["Attrition"])], "not in this evidence")]:
            with self.subTest(text):
                r = self.t.record_individual_recommendation(eid, "Ringkas.", recs, "Asosiasi.", program="targeted_training")
                self.assertTrue(any(text in p for p in r["problems"]), r)
        self.assertEqual(self.t.individual_recommendations, {})


class TestTrainingContent(unittest.TestCase):
    """Keputusan peneliti 2026-12-04: isi pelatihan terarah diambil dari kompetensi kunci O*NET posisi karyawan."""
    def setUp(self):
        table = D.prepare_data(NODES, RELS).table.copy()
        hr = table[G.POSITION] == "Human Resources|Human Resources"
        table.loc[hr, "key_competencies"] = "Personnel and Human Resources; Administrative"
        table.loc[hr, "training_types"] = "leadership; regulatory_compliance"
        self.t = DP.IndividualTools(D.DevelopmentData(table=table, ladder=D.prepare_data(NODES, RELS).ladder))
        self.sales, self.hr = high_ids(self.t, "Sales|Sales Executive")[0], high_ids(self.t, "Human Resources|Human Resources")[0]
        self.other = high_ids(self.t, "Research & Development|Research Scientist")[0]       # posisi tanpa konteks O*NET
        for eid in (self.sales, self.hr, self.other):
            self.t.employee_evidence(eid)

    def record(self, eid, action, program="targeted_training", supporting=None, reason="Sesuai bukti."):
        return self.t.record_individual_recommendation(eid, "Ringkas.", [item(["training_gap"], action=action, reason=reason)], "Asosiasi.",
                                                       program=program, supporting_program=supporting)

    def test_targeted_training_names_a_key_competency_of_the_position(self):
        r = self.record(self.sales, "Ikutkan pelatihan terarah")
        self.assertEqual(len(r["problems"]), 1, r)
        self.assertIn("targeted_training needs its content", r["problems"][0])
        self.assertIn("Sales and Marketing", r["problems"][0])
        r = self.record(self.sales, "Ikutkan pelatihan terarah", reason="Kompetensi Sales and Marketing.")
        self.assertIn("needs its content", r["problems"][0])                                          # alasan saja tidak cukup
        r = self.record(self.sales, "Ikutkan pelatihan terarah sales and marketing dan Customer and Personal Service")
        self.assertTrue(r["accepted"], r)
        self.assertEqual(self.t.individual_recommendations[self.sales]["training_focus"], ["Sales and Marketing", "Customer and Personal Service"])
        frame = DP.recommendations_frame(self.t.d, [self.sales], self.t.individual_recommendations)
        self.assertEqual(frame["training_focus"].iloc[0], "Sales and Marketing; Customer and Personal Service")

    def test_supporting_targeted_training_also_needs_content(self):
        eligible = self.t.evidence[("individual", self.sales)]["eligible_programs"]
        main = next(p for p in eligible if p != "targeted_training")
        r = self.record(self.sales, "Ikutkan pelatihan terarah", program=main, supporting="targeted_training")
        self.assertTrue(any("needs its content" in p for p in r["problems"]), r)
        r = self.record(self.sales, "Ikutkan pelatihan terarah Sales and Marketing", program=main, supporting="targeted_training")
        self.assertTrue(r["accepted"], r)
        self.assertEqual(self.t.individual_recommendations[self.sales]["training_focus"], ["Sales and Marketing"])

    def test_other_positions_competencies_and_training_types_are_rejected(self):
        for action, wrong in [("Pelatihan terarah Sales and Marketing dan Administrative", "competency 'Sales and Marketing'"),
                              ("Pelatihan terarah Administrative jenis data_digital", "training type 'data_digital'"),
                              ("Pelatihan terarah Administrative jenis sales customer", "training type 'sales_customer'")]:
            with self.subTest(action):
                r = self.record(self.hr, action)
                self.assertEqual(len(r["problems"]), 1, r)
                self.assertIn(wrong, r["problems"][0])
        self.assertTrue(self.record(self.hr, "Pelatihan terarah Administrative jenis regulatory compliance dan leadership")["accepted"])
        r = self.record(self.other, "Pelatihan terarah Sales and Marketing")                         # posisi tanpa konteks tetap tak boleh meminjam
        self.assertIn("competency 'Sales and Marketing'", r["problems"][0])

    def test_position_without_context_and_other_programs_need_no_competency(self):
        r = self.record(self.other, "Ikutkan pelatihan terarah jenis data_digital")
        self.assertTrue(r["accepted"], r)                                                             # tanpa daftar jenis pelatihan posisi
        self.assertEqual(self.t.individual_recommendations[self.other]["training_focus"], [])
        eligible = self.t.evidence[("individual", self.sales)]["eligible_programs"]
        main = next(p for p in eligible if p != "targeted_training")
        action = {"promotion_readiness": "Tinjau kesiapan", "job_rotation": "Jadwalkan rotasi", "mentoring": "Pasangkan dengan mentor",
                  "stretch_assignment": "Beri stretch", "certification_support": "Dukungan sertifikasi"}[main]
        self.assertTrue(self.record(self.sales, action + " Sales and Marketing", program=main)["accepted"])
        self.assertEqual(self.t.individual_recommendations[self.sales]["training_focus"], [])         # hanya untuk pelatihan terarah

    def test_context_items(self):
        self.assertEqual(DP.context_items("A; B ;; C"), ["A", "B", "C"])
        self.assertEqual([DP.context_items(v) for v in (None, float("nan"), "")], [[], [], []])


class TestPrograms(unittest.TestCase):
    """Program pengembangan (S7): syarat dihitung kode, agen hanya memilih program yang memenuhi syarat."""

    def setUp(self):
        base = D.prepare_data(NODES, RELS)
        ladder = {"Sales|Sales Executive": {1: 5, 2: 5, 3: 5}, "Sales|Manager": {3: 2}, "Human Resources|Human Resources": {1: 4}}
        self.t = DP.IndividualTools(D.DevelopmentData(table=base.table, ladder=ladder))
        self.row = pd.Series({G.POSITION: "Sales|Sales Executive", "Department": "Sales", "training_gap": 1.0, "TrainingTimesLastYear": 1,
                              "YearsSinceLastPromotion": 3, "YearsInCurrentRole": 7, "JobLevel": 3, "TotalWorkingYears": 30, "PerformanceRating": 4,
                              "Education": 2, "occupation_code": "41-4011.00", "typical_education": "Bachelor’s degree required",
                              "training_types": "technical; certification"})

    def eligible(self, **changes):
        return self.t.eligible_programs(pd.Series({**self.row.to_dict(), **changes}))

    def test_education_level(self):
        cases = {"Bachelor’s degree required": 3, "Master's degree required": 4, "Doctoral degree required": 5, "Post-master's certificate": 4,
                 "Associate's degree": 2, "High school diploma or equivalent required": 1, "Bachelor's degree for some jobs; High school diploma": 3,
                 "High school diploma for some jobs; Bachelor's degree": 1, None: None, "unknown": None}
        for text, level in cases.items():
            self.assertEqual(DP.education_level(text), level, text)

    def test_each_rule(self):
        e_all = self.eligible()
        self.assertEqual(set(e_all), {"targeted_training", "job_rotation", "stretch_assignment", "certification_support"})   # level 3 = puncak tangga
        self.assertEqual(e_all["certification_support"], ["Education", "typical_education", "training_types"])
        self.assertEqual(self.eligible(JobLevel=2)["promotion_readiness"], ["YearsSinceLastPromotion", "JobLevel", "job_level_ladder"])
        self.assertNotIn("promotion_readiness", self.eligible(JobLevel=2, YearsSinceLastPromotion=2))
        self.assertNotIn("targeted_training", self.eligible(training_gap=0.0))
        self.assertNotIn("job_rotation", self.eligible(YearsInCurrentRole=6))
        self.assertNotIn("job_rotation", self.eligible(**{G.POSITION: "Human Resources|Human Resources", "Department": "Human Resources"}))  # tanpa posisi lain
        self.assertNotIn("job_rotation", self.eligible(JobLevel=2))                                  # Sales|Manager mulai di level 3, di atas karyawan
        self.t.d.ladder["Sales|Manager"] = {2: 1, 3: 2}
        self.assertIn("job_rotation", self.eligible(JobLevel=2))                                     # kini ada level 2 di Manager
        self.t.d.ladder["Sales|Manager"] = {1: 1, 2: 1}
        self.assertNotIn("job_rotation", self.eligible())                                            # level 3 ke posisi yang paling tinggi 2: turun
        self.assertEqual(self.eligible(JobLevel=2)["mentoring"], ["JobLevel"])
        self.assertEqual(self.t.junior_years, 7.0)                                                    # kuartil bawah data uji (median 9,5)
        self.assertEqual(self.eligible(TotalWorkingYears=self.t.junior_years)["mentoring"], ["TotalWorkingYears"])
        self.assertNotIn("mentoring", self.eligible(TotalWorkingYears=self.t.junior_years + 1))
        self.assertEqual(self.eligible(YearsInCurrentRole=0)["stretch_assignment"], ["PerformanceRating", "YearsSinceLastPromotion"])
        self.assertNotIn("stretch_assignment", self.eligible(PerformanceRating=3))
        self.assertNotIn("stretch_assignment", self.eligible(YearsSinceLastPromotion=2, YearsInCurrentRole=6))
        self.assertEqual(self.eligible(Education=3)["certification_support"], ["training_types"])
        self.assertEqual(self.eligible(training_types="technical")["certification_support"], ["Education", "typical_education"])
        self.assertNotIn("certification_support", self.eligible(Education=3, training_types="technical"))
        self.assertNotIn("certification_support", self.eligible(occupation_code=float("nan")))            # tanpa konteks O*NET

    def test_record_checks_program(self):
        t = DP.IndividualTools(D.prepare_data(NODES, RELS))
        eid = high_ids(t)[0]
        b = t.employee_evidence(eid)
        eligible = sorted(b["eligible_programs"])
        self.assertIn("targeted_training", eligible)
        self.assertIn(b["PerformanceRating"], (3, 4))                                                 # bukti stretch_assignment
        missing = [p for p in DP.PROGRAMS if p not in eligible][0]
        args = (eid, "Ringkas.", [item(["training_gap"])], "Satu proksi.")
        for program, supporting, text in [(None, None, "not in the catalogue"), ("bonus", None, "not in the catalogue"),
                                          (missing, None, "not eligible"), ("none", None, "instead of none"),
                                          ("targeted_training", "targeted_training", "must differ"), ("targeted_training", missing, "not eligible")]:
            with self.subTest(program=program, supporting=supporting):
                r = t.record_individual_recommendation(*args, program=program, supporting_program=supporting)
                self.assertTrue(any(text in x for x in r["problems"]), r)
        self.assertEqual(t.individual_recommendations, {})
        self.assertTrue(t.record_individual_recommendation(*args, program="targeted_training", supporting_program="")["accepted"])
        stored = t.individual_recommendations[eid]
        self.assertEqual((stored["program"], stored["supporting_program"], stored["program_basis"], stored["supporting_program_basis"]),
                         ("targeted_training", None, ["training_gap", "TrainingTimesLastYear"], []))
        self.assertEqual(DP.recommendations(t)[0]["program"], "targeted_training")
        self.assertEqual(DP.recommendations(t, {("position", "Sales|Sales Executive")}), [])                 # kunci membatasi individu juga
        self.assertEqual([r["subject"] for r in DP.recommendations(t, {("individual", eid)})], [eid])
        tool = {x.name: x for x in DP.individual_tools(t)}["record_individual_recommendation"]
        self.assertIn("program", tool.parameters["required"])

    def test_html_entities_stored_as_text(self):
        t = DP.IndividualTools(D.prepare_data(NODES, RELS))
        eid = high_ids(t)[0]
        t.employee_evidence(eid)
        r = t.record_individual_recommendation(eid, "Ringkas &amp; jelas.", [item(["training_gap"], action="Rencanakan pelatihan R&amp;D")],
                                               "Satu proksi &amp; asosiasi.", program="targeted_training")
        self.assertTrue(r["accepted"], r)
        stored = t.individual_recommendations[eid]
        self.assertEqual((stored["summary"], stored["recommendations"][0]["action"], stored["limits"]),
                         ("Ringkas & jelas.", "Rencanakan pelatihan R&D", "Satu proksi & asosiasi."))

    def test_text_mentions_only_recorded_programs(self):
        """HC2-002 (2026-12-01): teks menyarankan rotasi/sertifikasi tanpa mencatatnya sebagai program."""
        check = DP.IndividualTools._text_program_problems
        phrases = {"targeted_training": ["Ikutkan Pelatihan Terarah", "targeted training"], "promotion_readiness": ["Tinjau kesiapan jenjang", "promotion_readiness"],
                   "job_rotation": ["Jadwalkan rotasi kerja", "job rotation"], "mentoring": ["Pasangkan dengan mentor senior"],
                   "stretch_assignment": ["Beri stretch assignment", "Berikan penugasan tambahan"],
                   "certification_support": ["Dukungan sertifikasi", "pendidikan lanjutan", "certification_support"]}
        self.assertEqual(set(phrases), set(DP.PROGRAMS))
        for pid, texts in phrases.items():
            for text in texts:
                with self.subTest(text):
                    flagged = [p for p in check("Ringkas.", [item(["x"], action=text)], "none", None) if "mentions program" in p]
                    self.assertEqual(len(flagged), 1, flagged)
                    self.assertIn(f"program {pid} ", flagged[0])
                    self.assertEqual(check("Ringkas.", [item(["x"], action=text)], pid, None), [])           # program utama
                    self.assertEqual(check("Ringkas.", [item(["x"], action=text)], "none", pid), [])         # pendamping
        rotation = "Jadwalkan rotasi kerja."
        for summary, items in [(rotation, [item(["x"], action="Ikutkan pelatihan terarah")]),
                               ("Ringkas.", [item(["x"], action="Ikutkan pelatihan terarah", reason=rotation)]),
                               ("Ringkas.", [item(["x"], action="Ikutkan pelatihan terarah"), item(["x"], action=rotation)])]:
            self.assertTrue(any("job_rotation" in p for p in check(summary, items, "targeted_training", None)))
        for odd in ("bukan list", None):
            self.assertEqual(check("Ringkas.", odd, "targeted_training", None), [])

        t = DP.IndividualTools(D.prepare_data(NODES, RELS))
        eid = high_ids(t)[0]
        t.employee_evidence(eid)
        recs = [item(["training_gap"], action="Ikutkan pelatihan terarah dan dukungan sertifikasi")]
        r = t.record_individual_recommendation(eid, "Ringkas.", recs, "Tanpa rotasi; asosiasi.", program="targeted_training")
        self.assertTrue(any("certification_support" in p for p in r["problems"]), r)
        self.assertFalse(any("job_rotation" in p for p in r["problems"]), r)                          # limits tidak diperiksa
        r = t.record_individual_recommendation(eid, "Ringkas.", [item(["training_gap"], action="Ikutkan pelatihan terarah sampai level 9")], "Asosiasi.",
                                               program="targeted_training")
        self.assertTrue(any("above the employee's JobLevel" in p for p in r["problems"]), r)
        self.assertEqual(t.individual_recommendations, {})


class TestLoop(unittest.TestCase):
    """Loop per blok, seperti program retensi: blok disimpan dan dilanjutkan, batas token total diperiksa sebelum tiap blok."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data = D.prepare_data(NODES, RELS)

    def tearDown(self):
        self.tmp.cleanup()

    def record_script(self, eid):
        return [call("employee_evidence", employee_id=eid),
                call("record_individual_recommendation", employee_id=eid, summary="Ringkas.",
                     recommendations=[item(["training_gap"], reason="Bukti.", action=training_action(self.data, eid))], limits="Asosiasi.", program="targeted_training")]

    def test_one_block_records_only_its_employees(self):
        a, b = DP.select_employees(self.data, 2)
        script = self.record_script(a) + [call("employee_evidence", employee_id=b), call("finish", summary="Selesai.")]
        client = FakeProvider(script)
        t, meta = DP.run_agent("blk", self.data, [a], client, self.root, pause=0)
        self.assertEqual((meta["status"], sorted(t.individual_recommendations), len(t.rejections)), ("finished", [a], 1))
        self.assertIn(f"(EmployeeNumber): {a}.\n", str(client.prompts[0]))                          # tugas memuat karyawan blok ini saja
        self.assertNotIn("record_position_recommendation", [x.name for x in DP.individual_tools(t)])

    def test_blocks_are_saved_resumed_and_capped(self):
        ids = DP.select_employees(self.data, 3)
        made = []

        def factory(block, block_name):
            made.append((block_name, list(block)))
            script = [s for eid in block for s in self.record_script(eid)] + [call("finish", summary="Selesai.")]
            return FakeProvider([Response(tool_calls=s.tool_calls, input_tokens=10) for s in script])
        out = self.root / "programs"
        p = DP.run_blocks("r1", self.data, ids, factory, out, block_size=2, pause=0)
        self.assertEqual([m[0] for m in made], ["r1_b00", "r1_b01"])
        self.assertEqual([m[1] for m in made], [ids[:2], ids[2:]])
        self.assertEqual((p["status"], sorted(p["recommendations"]), p["steps"] > 0), ("finished", sorted(ids), True))
        self.assertEqual(p["tokens"], sum(json.loads((out / f"result_r1_b0{k}.json").read_text(encoding="utf-8"))["meta"]["tokens"] for k in (0, 1)))
        made.clear()
        again = DP.run_blocks("r1", self.data, ids, factory, out, block_size=2, pause=0)                # lanjut: blok tersimpan dilewati
        self.assertEqual((made, again["recommendations"], [m.get("skipped") for m in again["blocks"]]), ([], p["recommendations"], [True, True]))
        silent = DP.run_blocks("r3", self.data, ids, lambda block, name: FakeProvider([Response(text="diam")] * 2), self.root / "p3", block_size=2, pause=0)
        self.assertEqual(silent["status"], "stopped: no tool call")                                  # blok yang tidak selesai menentukan status
        capped = DP.run_blocks("r2", self.data, ids, factory, self.root / "p2", block_size=2, token_total_limit=1, pause=0)
        self.assertEqual((capped["status"], len(capped["blocks"])), ("stopped: total token limit", 1))
        frame = DP.recommendations_frame(self.data, ids, p["recommendations"])
        self.assertEqual(list(frame.columns), DP.PROGRAM_FILE_COLUMNS)
        self.assertEqual((list(frame[e.ID]), set(frame["development_program"]), set(frame["review_status"])), (ids, {"targeted_training"}, {"not_reviewed"}))
        self.assertEqual(frame["program_basis"].iloc[0], "training_gap,TrainingTimesLastYear")
        self.assertEqual(len(DP.recommendations_frame(self.data, ids, {})), 0)

    def test_memory_counts_rules_applied_in_blocks_but_not_the_threshold_twice(self):
        from agentic_ds.common.memory import Memory
        memory = Memory(self.root / "m.jsonl")
        write = lambda kind, value, column=None: memory.write(agent="analytics", dataset="development", category=D.MEMORY_KINDS[kind][0],
                                                              rule={"kind": kind, "value": value, **({"column": column} if column else {})}, description="d",
                                                              decision=D.MEMORY_KINDS[kind][1], reason="HC2", author="human", check=D.memory_check(memory))
        write("stagnation_threshold", 3, "YearsSinceLastPromotion")
        write("program_excluded", "mentoring")
        data = D.prepare_data(NODES, RELS, memory=memory)
        ids = DP.select_employees(data, 1)
        p = DP.run_blocks("m", data, ids, lambda block, name: FakeProvider([call("employee_evidence", employee_id=ids[0]),
                                                                            call("record_observation", text="posisi kecil"), call("finish", summary="s")]),
                          self.root / "pm", memory=memory, pause=0)
        self.assertEqual(p["observations"], ["M-003"])                                                # observasi blok ikut hasil
        saved = json.loads((self.root / "pm" / "result_m_b00.json").read_text(encoding="utf-8"))
        self.assertEqual([x["tool"] for x in saved["memory_log"]].count("prepare_data"), 1)
        self.assertEqual(p["memory_applied"], sum(x["tool"] != "prepare_data" for x in saved["memory_log"]))

    def test_system_prompt_carries_memory(self):
        from agentic_ds.common.memory import Memory
        memory = Memory(self.root / "m.jsonl")
        memory.write(agent="analytics", dataset="development", category=D.MEMORY_KINDS["forbidden_phrase"][0],
                     rule={"kind": "forbidden_phrase", "value": "rencanakan pelatihan terarah"}, description="d",
                     decision=D.MEMORY_KINDS["forbidden_phrase"][1], reason="HC2", author="human", check=D.memory_check(memory))
        client = FakeProvider([call("finish", summary="Selesai.")])
        t, _ = DP.run_agent("x", D.prepare_data(NODES, RELS), DP.select_employees(D.prepare_data(NODES, RELS), 1), client, self.root, memory=memory, pause=0)
        self.assertIn("[M-001]", client.systems[0])
        self.assertEqual(DP.system_prompt(DP.IndividualTools(D.prepare_data(NODES, RELS))), DP.SYSTEM)
        eid = DP.select_employees(t.d, 1)[0]
        t.employee_evidence(eid)
        r = t.record_individual_recommendation(eid, "Ringkas.", [item(["training_gap"])], "Asosiasi.", program="targeted_training")   # aksi bawaan memakai frasa itu
        self.assertTrue(any("MEMORY M-001" in x for x in r["problems"]), r)


class TestMemory(unittest.TestCase):
    def setUp(self):
        from agentic_ds.common.memory import Memory
        self.tmp = tempfile.TemporaryDirectory()
        self.memory = Memory(Path(self.tmp.name) / "m.jsonl")

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, kind, value):
        return self.memory.write(agent="analytics", dataset="development", category=D.MEMORY_KINDS[kind][0], rule={"kind": kind, "value": value},
                                 description="d", decision=D.MEMORY_KINDS[kind][1], reason="HC2", author="human", check=D.memory_check(self.memory))

    def test_at_least_one_program_stays(self):
        programs = list(DP.PROGRAMS)
        for p in programs[:-1]:
            self.assertTrue(self.write("program_excluded", p)["accepted"], p)
        self.assertIn("at least one development program", self.write("program_excluded", programs[-1])["reason"])
        self.assertIn("must be one of", D.memory_check()({"rule": {"kind": "program_excluded", "value": "bonus"}, "category": "development_program",
                                                          "decision": "rejected"}))

    def test_excluded_program_is_not_eligible(self):
        t0 = DP.IndividualTools(D.prepare_data(NODES, RELS))
        eid = high_ids(t0)[0]
        self.assertIn("targeted_training", t0.employee_evidence(eid)["eligible_programs"])
        self.write("program_excluded", "targeted_training")
        t = DP.IndividualTools(D.prepare_data(NODES, RELS), memory=self.memory)
        self.assertNotIn("targeted_training", t.employee_evidence(eid)["eligible_programs"])
        self.assertEqual(t.memory_log, [{"tool": "eligible_programs", "memory_entry": "M-001", "effect": "left out targeted_training"}])
        r = t.record_individual_recommendation(eid, "Ringkas.", [item(["training_gap"])], "Satu proksi.", program="targeted_training")
        self.assertTrue(any("not eligible" in p for p in r["problems"]), r)

    def test_record_observation_only_with_memory(self):
        names = lambda t: [x.name for x in DP.individual_tools(t)]
        self.assertNotIn("record_observation", names(DP.IndividualTools(D.prepare_data(NODES, RELS))))
        self.assertEqual(names(DP.IndividualTools(D.prepare_data(NODES, RELS), memory=self.memory))[-2:], ["record_observation", "finish"])


class TestQuestions(unittest.TestCase):
    """Tanya dan revisi di HC2 untuk fase Development memakai alat kedua loop dan pemeriksa yang sama."""

    def setUp(self):
        from agentic_ds.orchestrator import questions as qs
        self.qs = qs
        self.tmp = tempfile.TemporaryDirectory()
        self.t = DP.IndividualTools(D.prepare_data(NODES, RELS))
        result = {"status": "finished", "calls": 1, "tokens": 100, "summary": "s", "recommendations": []}
        self.state = {"output_dir": self.tmp.name, "round": 1, "limits": {"analytics": {"max_calls": 20, "max_tokens": 50_000}},
                      "agent_results": {"analytics": {"agent": "analytics", "status": "finished", "phases": {"development": result}}}}

    def tearDown(self):
        self.tmp.cleanup()

    def settings(self, script):
        from agentic_ds.orchestrator import agents as ag
        return ag.AgentSettings(client_factory=lambda name, d, limits: FakeProvider(script), pause=0, sleep=lambda s: None)

    def test_tools_restored_with_recorded_threshold_and_memory(self):
        root = Path(self.tmp.name)
        DF.to_csv(root / "data.csv", index=False)
        (root / "graph.json").write_text(json.dumps({"config": G.REFERENCE_CONFIG, "namespace": "x"}), encoding="utf-8")
        recorded = {"YearsSinceLastPromotion": 5, "YearsInCurrentRole": 9}            # bukan bawaan, mis. dari memori saat fase berjalan
        self.state["agent_results"]["analytics"]["phases"]["development"]["stagnation_threshold"] = recorded
        state = {**self.state, "files": {"data": str(root / "data.csv")}, "graph": {"config_file": str(root / "graph.json")},
                 "memory_path": str(root / "m.jsonl")}
        fake_neo4j.store_graph_of(state)                                                     # sesi HC2 membaca graf dari Neo4j
        t = self.qs.development_tools(state)
        self.assertEqual((type(t), t.d.stagnation, t.memory is not None, t.batch), (DP.IndividualTools, recorded, True, None))
        self.assertIsNone(self.qs.development_tools({**state, "memory_path": None}).memory)

    def test_question_tools_and_promise_check(self):
        names = {t.name for t in self.qs.QuestionSession(self.state, "development", "x", self.t).tool_list()}
        self.assertEqual(names, {"data_profile", "position_evidence", "priority_list", "employee_evidence", "status", "agent_report", "answer"})
        promise = call("answer", text="Karyawan ini akan dipromosikan.")
        r = self.qs.ask(self.state, "development", "Bagaimana prioritasnya?", self.settings([promise] * 3), tools=self.t)
        self.assertEqual(r["status"], "rejected")
        self.assertTrue(any("no promotion can be promised" in p for p in r["problems"]))

    def test_revision_records_position_and_individual(self):
        pos = "Sales|Sales Executive"
        eid = high_ids(self.t, pos)[0]
        median = self.t.position_evidence(pos)["medians"]["TrainingTimesLastYear"]
        self.t.position_recommendations["Human Resources|Human Resources"] = {"summary": "lama", "recommendations": [], "limits": ""}   # bukan dari sesi ini
        script = [call("position_evidence", position=pos),
                  call("record_position_recommendation", position=pos, summary=f"Median {median:g} kali.", recommendations=[item(["training_gap"])], limits="Asosiasi."),
                  call("employee_evidence", employee_id=eid),
                  call("record_individual_recommendation", employee_id=eid, summary="Kesenjangan.", recommendations=[item(["training_gap"], action=training_action(self.t.d, eid))],
                       limits="Satu proksi.", program="targeted_training"),
                  call("finish_revision", summary="Direvisi.")]
        names = {t.name for t in self.qs.RevisionSession(self.state, "development", "x", self.t).tool_list()}
        self.assertTrue({"record_position_recommendation", "record_individual_recommendation"} <= names)
        r = self.qs.ask(self.state, "development", "Perbaiki Sales.", self.settings(script), tools=self.t, kind="revision")
        self.assertEqual((r["status"], [(x["level"], x["subject"]) for x in r["recommendations"]]), ("revised", [("position", pos), ("individual", eid)]))
        self.state["agent_results"]["analytics"]["phases"]["development"]["recommendations"] = [{"level": "position", "subject": pos, "summary": "asli"},
                                                                                              {"level": "individual", "subject": 7, "summary": "tetap"}]
        merged = self.qs.apply_revisions(self.state, [r["id"]])["analytics"]["phases"]["development"]
        self.assertEqual([(x["subject"], x.get("revision")) for x in merged["recommendations"]], [(pos, r["id"]), (7, None), (eid, r["id"])])


class TestOrchestratorRunner(unittest.TestCase):
    """`agents.development_analytics`: loop posisi, lalu blok individu; hasil digabung dalam satu ringkasan fase."""

    def test_two_loops_merged_into_one_phase_result(self):
        from agentic_ds.orchestrator import agents as ag
        data = D.prepare_data(NODES, RELS)
        ids = DP.select_employees(data, DP.INDIVIDUAL_LIMIT)
        pos = "Sales|Sales Executive"
        median = D.DevelopmentTools(data).position_evidence(pos)["medians"]["TrainingTimesLastYear"]
        seen = []

        def factory(name, d, limits):
            seen.append((name, limits))
            if name == "dev":
                return FakeProvider([call("position_evidence", position=pos),
                                     call("record_position_recommendation", position=pos, summary=f"Median {median:g} kali.",
                                          recommendations=[item(["training_gap"])], limits="Asosiasi."),
                                     call("finish", summary="Posisi selesai.")])
            first = ids[0] if name.endswith("b00") else None
            script = ([call("employee_evidence", employee_id=first), call("record_individual_recommendation", employee_id=first, summary="Ringkas.",
                                                                          recommendations=[item(["training_gap"], reason="Bukti.")], limits="Asosiasi.",
                                                                          program="targeted_training")] if first else [])
            return FakeProvider(script + [call("finish", summary="Blok selesai.")])
        limits = {"max_calls": 9, "max_tokens": 1000}
        with tempfile.TemporaryDirectory() as tmp:
            s = ag.development_analytics(ag.AgentSettings(client_factory=factory, pause=0), data, limits, Path(tmp), "dev")
            blocks = -(-len(ids) // DP.BLOCK_SIZE)
            self.assertEqual([n for n, _ in seen], ["dev"] + [f"dev_programs_b{k:02d}" for k in range(blocks)])
            self.assertTrue(all(lim == limits for _, lim in seen))                                    # batas per loop
            self.assertEqual((s["status"], s["program_status"], s["position_recommendations"], s["individual_recommendations"], s["individual_requested"]),
                             ("finished", "finished", 1, 1, len(ids)))
            self.assertEqual([(r["level"], r["subject"]) for r in s["recommendations"]], [("position", pos), ("individual", ids[0])])
            self.assertEqual(s["recommendations"][1]["program"], "targeted_training")
            self.assertEqual(list(pd.read_csv(s["program_file"])[e.ID]), [ids[0]])
            self.assertEqual(s["program_counts"], {"targeted_training": 1})
            self.assertEqual(s["summary"], "Posisi selesai.")
            self.assertIsNone(s["memory_applied"])

    def test_block_status_and_memory_reach_the_phase_result(self):
        from agentic_ds.common.memory import Memory
        from agentic_ds.orchestrator import agents as ag
        with tempfile.TemporaryDirectory() as tmp:
            memory = Memory(Path(tmp) / "m.jsonl")
            memory.write(agent="analytics", dataset="development", category=D.MEMORY_KINDS["program_excluded"][0],
                         rule={"kind": "program_excluded", "value": "targeted_training"}, description="d",
                         decision=D.MEMORY_KINDS["program_excluded"][1], reason="HC2", author="human", check=D.memory_check(memory))
            data = D.prepare_data(NODES, RELS, memory=memory)
            first = DP.select_employees(data, 1)[0]

            def factory(name, d, limits):
                if name == "dev":
                    return FakeProvider([call("finish", summary="Posisi selesai.")])
                return FakeProvider(([call("employee_evidence", employee_id=first)] if name.endswith("b00") else []) + [Response(text="diam")] * 2)
            s = ag.development_analytics(ag.AgentSettings(client_factory=factory, pause=0), data, ag.DEFAULT_LIMITS, Path(tmp) / "o", "dev", memory)
        self.assertEqual((s["status"], s["program_status"]), ("stopped: no tool call", "stopped: no tool call"))   # loop posisi selesai, blok tidak
        self.assertEqual(s["memory_applied"], 1)                                                       # program dikecualikan di blok individu

    def test_total_token_ceiling_is_limit_times_blocks(self):
        from agentic_ds.orchestrator import agents as ag
        data = D.prepare_data(NODES, RELS)
        seen = []

        def factory(name, d, limits):
            seen.append(name)
            return FakeProvider([Response(text="diam", input_tokens=10)] * 2)
        with tempfile.TemporaryDirectory() as tmp:
            s = ag.development_analytics(ag.AgentSettings(client_factory=factory, pause=0), data, {"max_calls": 5, "max_tokens": 20}, Path(tmp), "dev")
        self.assertEqual(seen, ["dev", "dev_programs_b00", "dev_programs_b01"])                      # blok kedua tetap jalan: plafon = batas x blok
        self.assertEqual(s["tokens"], 60)

    def test_no_high_priority_skips_the_individual_loop(self):
        from agentic_ds.orchestrator import agents as ag
        base = D.prepare_data(NODES, RELS)
        data = D.DevelopmentData(table=base.table.assign(priority="low"), ladder=base.ladder)
        seen = []
        factory = lambda name, d, limits: seen.append(name) or FakeProvider([call("finish", summary="s")])
        with tempfile.TemporaryDirectory() as tmp:
            s = ag.development_analytics(ag.AgentSettings(client_factory=factory, pause=0), data, ag.DEFAULT_LIMITS, Path(tmp), "dev")
        self.assertEqual((seen, s["status"], s["program_status"], s["individual_recommendations"], s["program_file"]),
                         (["dev"], "finished", "skipped: no high-priority employee", 0, None))


if __name__ == "__main__":
    unittest.main()
