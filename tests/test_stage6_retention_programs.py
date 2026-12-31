"""Uji agen program retensi di Analytics fase Retention (S7; dipindah dari uji tahap 3): pemilihan karyawan B+C, pemeriksa, loop, dan
tabel program (klien palsu, data sintetis)."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from agentic_ds.common.llm import Response
from tests.fake_llm import FakeProvider
from agentic_ds.stages.stage3_enrichment import enrichment as e
from agentic_ds.stages.stage6_analytics import retention_programs as rp
from tests.test_stage3_enrichment import call, frame


def config():
    d = e.enrich_rules(frame())
    return rp.ProgramConfig(frame=d.set_index(rp.ID, drop=False), thresholds={"DistanceFromHome": 20},
                            median_pay_by_level={2: 5000})


class TestSelection(unittest.TestCase):
    def test_top_risk_of_clusters_b_and_c_in_risk_order(self):
        risk = pd.DataFrame({rp.ID: [5, 9, 2, 7, 4], "cluster": ["C", "A", "B", "D", "B"], "risk_score": [0.9, 0.8, 0.7, 0.6, 0.5]})
        self.assertEqual(rp.select_employees(risk, 2), [5, 2])
        self.assertEqual(rp.select_employees(risk, 10), [5, 2, 4])
        with self.assertRaises(ValueError):
            rp.select_employees(risk, 0)

    def test_catalogue_without_internal_promotion(self):
        self.assertNotIn("internal_promotion_development", rp.PROGRAMS)                  # S2-2
        self.assertFalse({"YearsSinceLastPromotion", "TrainingTimesLastYear"} & set(rp.PROFILE_COLUMNS))

    def test_config_computes_indices_when_missing(self):
        """Tabel karyawan dari graf tidak memuat kedua indeks (bukan bahan graf); konfigurasi menghitungnya dengan aturan Enrichment."""
        d = e.enrich_rules(frame()).drop(columns=e.INDEX_COLUMNS)
        k = rp.prepare_program_config(d)
        self.assertEqual(list(k.frame["performance_achievement_index"]), [e.performance_index(x) for _, x in d.iterrows()])
        self.assertEqual(list(k.frame["work_flexibility_index"]), ["medium", "high", "high"])            # karyawan 1 lembur
        with self.assertRaises(ValueError):
            rp.prepare_program_config(d.drop(columns=["OverTime"]))


class TestProgramTable(unittest.TestCase):
    def test_frame_keeps_order_and_basis(self):
        t = rp.ProgramTools(config(), [1, 3])
        t.view_profile(3), t.view_profile(1)
        self.assertTrue(t.record_recommendation(3, "culture_strengthening", "EnvironmentSatisfaction bernilai 1, perbaiki lingkungan kerja; performance_achievement_index high.",
                                                ["EnvironmentSatisfaction"], "achievement_recognition")["accepted"])
        self.assertTrue(t.record_recommendation(1, "workload_review", "OverTime bernilai Yes, BusinessTravel Travel_Frequently, dan StockOptionLevel bernilai 0; kurangi lembur.",
                                                ["OverTime", "BusinessTravel"], "transparent_compensation")["accepted"])
        f = rp.recommendations_frame(t.recommendations)
        self.assertEqual(list(f.columns), [rp.ID, *rp.PROGRAM_COLUMNS, *rp.BASIS_COLUMNS, rp.FOCUS_COLUMN])
        self.assertEqual(list(f[rp.ID]), [3, 1])
        row = f.set_index(rp.ID).loc[1]
        self.assertEqual((row["evidence_columns"], row["main_program_basis"], row["supporting_program_basis"]),
                         ("OverTime,BusinessTravel", "OverTime = Yes; BusinessTravel = Travel_Frequently", "StockOptionLevel = 0"))
        self.assertEqual(f.set_index(rp.ID).loc[3, "supporting_program_basis"], "performance_achievement_index = high")

    def test_supporting_basis_leaves_out_shared_main_evidence(self):
        k = config()
        k.frame.loc[1, "WorkLifeBalance"] = 2                     # workload_review dan individual_flexible_work berbagi WorkLifeBalance
        k.frame.loc[1, "work_flexibility_index"] = "low"
        t = rp.ProgramTools(k, [1])
        t.view_profile(1)
        r = t.record_recommendation(1, "workload_review", "OverTime Yes, WorkLifeBalance 2, dan work_flexibility_index low; kurangi lembur.",
                                    ["OverTime", "WorkLifeBalance"], "individual_flexible_work")
        self.assertTrue(r["accepted"], r)
        self.assertEqual((t.recommendations[1]["main_program_basis"], t.recommendations[1]["supporting_program_basis"]),
                         ("OverTime = Yes; WorkLifeBalance = 2", "work_flexibility_index = low"))


class TestProgramChecker(unittest.TestCase):
    def tools(self, *ids):
        t = rp.ProgramTools(config(), ids or (1, 2, 3))
        for n in ids or (1, 2, 3):
            t.view_profile(n)
        return t

    def test_supported_programs(self):
        k = config()
        self.assertEqual(rp.supported_programs(k, k.frame.loc[1]), {"transparent_compensation": ["StockOptionLevel"], "workload_review": ["OverTime", "BusinessTravel"]})
        self.assertEqual(rp.supported_programs(k, k.frame.loc[2]), {"achievement_recognition": ["performance_achievement_index"]})
        self.assertFalse(rp.signals(k, {**k.frame.loc[2], "MonthlyIncome": 5000})["MonthlyIncome"])        # sama dengan median: bukan sinyal
        self.assertTrue(rp.signals(k, {**k.frame.loc[2], "MonthlyIncome": 4999})["MonthlyIncome"])
        low_hike = {**k.frame.loc[2], "PercentSalaryHike": 11}                                    # kenaikan rendah saja bukan sinyal kompensasi
        self.assertNotIn("transparent_compensation", rp.supported_programs(k, low_hike))
        self.assertNotIn("PercentSalaryHike", rp.signals(k, low_hike))
        self.assertNotIn("PercentSalaryHike", rp.PROFILE_COLUMNS)

    def test_profile_has_no_forbidden_columns(self):
        p = self.tools(1).viewed[1]
        for c in rp.PROGRAM_FORBIDDEN:
            self.assertNotIn(c, p)
        self.assertEqual(set(p), {rp.ID, *rp.PROFILE_COLUMNS})

    def test_profile_outside_batch_is_guardrail(self):
        t = rp.ProgramTools(config(), [1])
        self.assertIn("GUARDRAIL", t.view_profile(2)["error"])
        self.assertEqual(len(t.guardrail_rejections), 1)
        self.assertIn("integer", t.view_profile("abc")["error"])

    def test_valid_recommendation_with_supporting_program(self):
        t = self.tools(1)
        res = t.record_recommendation(1, "workload_review", "OverTime bernilai Yes, BusinessTravel Travel_Frequently, dan StockOptionLevel bernilai 0; kurangi lembur.",
                                      ["OverTime", "BusinessTravel"], "transparent_compensation")
        self.assertTrue(res["accepted"], res)
        self.assertEqual(t.recommendations[1]["review_status"], rp.NOT_REVIEWED)
        again = t.record_recommendation(1, "workload_review", "OverTime bernilai Yes, BusinessTravel Travel_Frequently, dan StockOptionLevel bernilai 0; kurangi lembur.",
                                        ["OverTime", "BusinessTravel"], "transparent_compensation")
        self.assertIn("already recorded", again["problems"][0])

    def test_reason_must_be_indonesian(self):
        ollama = ("Employee 478 has OverTime signal of Yes and BusinessTravel signal of Travel_Frequently, both indicating workload-related problems. "
                  "EnvironmentSatisfaction is 1 showing environment problem.")                                  # uji Ollama 2026-11-30
        self.assertEqual(sorted(set(rp.english_words(ollama))), ["and", "both", "employee", "has", "indicating", "is", "of", "problem", "problems", "showing", "signal"])
        deepseek = "Karyawan lembur (OverTime Yes) dan sering bepergian dinas (BusinessTravel Travel_Frequently) sehingga beban kerja perlu ditinjau."
        self.assertEqual(rp.english_words(deepseek), [])
        self.assertEqual(rp.english_words("WorkLifeBalance work_flexibility_index low Yes Non-Travel MonthlyIncome"), [])  # nama dan nilai kolom tidak dihitung
        self.assertEqual(rp.english_words("the and of dan yang"), ["the", "and", "of"])                       # 3 Inggris > 2 Indonesia
        self.assertEqual(rp.english_words("the and of dan yang juga"), [])                                    # seri: tidak ditolak
        self.assertEqual(rp.english_words("the and"), [])                                                    # di bawah minimum
        t = self.tools(1)
        res = t.record_recommendation(1, "workload_review", "OverTime is Yes and BusinessTravel is Travel_Frequently, both showing heavy workload; StockOptionLevel 0.",
                                      ["OverTime", "BusinessTravel"], "transparent_compensation")
        self.assertFalse(res["accepted"])
        self.assertIn("reason must be written in Indonesian (English words: and, both, is, showing)", " ".join(res["problems"]))

    def test_html_entities_in_reason_stored_as_text(self):
        t = self.tools(1)
        res = t.record_recommendation(1, "workload_review", "OverTime bernilai Yes &amp; BusinessTravel Travel_Frequently, dan StockOptionLevel bernilai 0; kurangi lembur.",
                                      ["OverTime", "BusinessTravel"], "transparent_compensation")
        self.assertTrue(res["accepted"], res)
        self.assertIn("Yes & BusinessTravel", str(t.recommendations[1]))
        self.assertNotIn("&amp;", str(t.recommendations[1]))

    def test_profile_must_be_viewed_first(self):
        t = rp.ProgramTools(config(), [1])
        res = t.record_recommendation(1, "workload_review", "OverTime bernilai Yes dan seterusnya.", ["OverTime"])
        self.assertIn("view_profile", res["problems"][0])
        self.assertEqual(len(t.checker_rejections), 1)

    def assert_problem(self, res, text):
        self.assertFalse(res["accepted"])
        self.assertTrue(any(text in p for p in res["problems"]), res["problems"])

    def test_rejections(self):
        t = self.tools()
        ok_reason = "OverTime bernilai Yes, BusinessTravel Travel_Frequently, dan StockOptionLevel bernilai 0; kurangi lembur."
        self.assert_problem(t.record_recommendation(1, "unknown", ok_reason, ["OverTime"]), "not in the catalogue")
        self.assert_problem(t.record_recommendation(1, "workload_review", ok_reason, ["OverTime", "BusinessTravel"]), "supporting_program is required")
        self.assert_problem(t.record_recommendation(1, "culture_strengthening", "EnvironmentSatisfaction bernilai 3 saja.", ["EnvironmentSatisfaction"]),
                            "not supported by this employee's data")
        self.assert_problem(t.record_recommendation(1, "workload_review", ok_reason, [], "transparent_compensation"), "evidence_columns is required")
        self.assert_problem(t.record_recommendation(1, "workload_review", ok_reason + " Attrition", ["Attrition"], "transparent_compensation"), "GUARDRAIL")
        self.assert_problem(t.record_recommendation(1, "workload_review", ok_reason, ["MonthlyIncome"], "transparent_compensation"), "not a supporting column")
        self.assert_problem(t.record_recommendation(1, "workload_review", ok_reason + " WorkLifeBalance 3.", ["WorkLifeBalance"], "transparent_compensation"),
                            "column 'WorkLifeBalance' is not a signal for this employee; signalling columns")
        self.assert_problem(t.record_recommendation(1, "workload_review", "OverTime bernilai Yes dan StockOptionLevel 0.", ["OverTime", "BusinessTravel"],
                                                    "transparent_compensation"), "does not mention evidence column 'BusinessTravel'")
        self.assert_problem(t.record_recommendation(1, "workload_review", ok_reason, ["OverTime", "BusinessTravel"], "workload_review"), "must differ")
        self.assert_problem(t.record_recommendation(1, "workload_review", ok_reason, ["OverTime", "BusinessTravel"], "culture_strengthening"),
                            "is not supported by this employee's data")
        self.assert_problem(t.record_recommendation(1, "workload_review", "OverTime bernilai Yes dan BusinessTravel Travel_Frequently.",
                                                    ["OverTime", "BusinessTravel"], "transparent_compensation"), "must mention a signal of the supporting_program")
        self.assert_problem(t.record_recommendation(1, "workload_review", ok_reason + " JobSatisfaction juga dibahas.", ["OverTime", "BusinessTravel"],
                                                    "transparent_compensation"), "mentions column 'JobSatisfaction'")
        self.assert_problem(t.record_recommendation(1, "workload_review", "OverTime Yes.", ["OverTime"], "transparent_compensation"), "15 to 260")
        self.assert_problem(t.record_recommendation(1, "workload_review", ok_reason + " " + "a" * (260 - len(ok_reason)), ["OverTime", "BusinessTravel"],
                                                    "transparent_compensation"), "15 to 260")          # 261 karakter
        self.assert_problem(t.record_recommendation(1, "workload_review", ok_reason + " Risiko karyawan keluar.", ["OverTime", "BusinessTravel"],
                                                    "transparent_compensation"), "forbidden term")
        self.assert_problem(t.record_recommendation(1, "workload_review", ok_reason + " Lembur 45 jam.", ["OverTime", "BusinessTravel"],
                                                    "transparent_compensation"), "number 45")
        self.assertEqual(t.recommendations, {})

    def test_reason_length_limit_inclusive(self):
        ok_reason = "OverTime bernilai Yes, BusinessTravel Travel_Frequently, dan StockOptionLevel bernilai 0; kurangi lembur."
        reason = ok_reason + " " + "a" * (259 - len(ok_reason))
        self.assertEqual(len(reason), 260)
        res = self.tools().record_recommendation(1, "workload_review", reason, ["OverTime", "BusinessTravel"], "transparent_compensation")
        self.assertTrue(res["accepted"], res)

    def test_supporting_only_program_rules(self):
        t = self.tools()
        self.assert_problem(t.record_recommendation(2, "achievement_recognition", "performance_achievement_index bernilai high.", ["performance_achievement_index"]),
                            "may only be a supporting_program")
        self.assertTrue(t.record_recommendation(2, "none", "Tidak ada sinyal masalah pada profil.", [])["accepted"])
        res = t.record_recommendation(3, "culture_strengthening", "EnvironmentSatisfaction bernilai 1, perbaiki lingkungan kerja; performance_achievement_index high.",
                                      ["EnvironmentSatisfaction"], "achievement_recognition")
        self.assertTrue(res["accepted"], res)
        t1 = self.tools(1)
        self.assert_problem(t1.record_recommendation(1, "none", "Tidak ada program yang cocok.", []), "a main program is still supported")

    def test_achievement_recognition_rejected_when_other_candidate_exists(self):
        k = config()
        k.frame.loc[1, "performance_achievement_index"] = "high"
        t = rp.ProgramTools(k, [1]); t.view_profile(1)
        res = t.record_recommendation(1, "workload_review", "OverTime Yes, BusinessTravel Travel_Frequently, performance_achievement_index high.",
                                      ["OverTime", "BusinessTravel"], "achievement_recognition")
        self.assert_problem(res, "used only when no other supporting program fits")

    def test_supporting_program_needs_own_signal(self):
        k = config()
        k.frame.loc[1, "WorkLifeBalance"] = 2               # workload_review dan individual_flexible_work berbagi WorkLifeBalance
        k.frame.loc[1, "work_flexibility_index"] = "medium"
        t = rp.ProgramTools(k, [1]); t.view_profile(1)
        res = t.record_recommendation(1, "workload_review", "OverTime Yes, BusinessTravel Travel_Frequently, WorkLifeBalance 2, StockOptionLevel 0.",
                                      ["OverTime", "BusinessTravel", "WorkLifeBalance"], "individual_flexible_work")
        self.assert_problem(res, "has no signal of its own")


class TestProgramAgent(unittest.TestCase):
    def test_agent_records_and_finishes(self):
        script = [Response(tool_calls=[call("list_programs"), call("view_profile", employee_number=3)]),
                  Response(tool_calls=[call("record_recommendation", employee_number=3, program="culture_strengthening",
                                            reason="EnvironmentSatisfaction bernilai 1, perbaiki lingkungan kerja.", evidence_columns=["EnvironmentSatisfaction"], reason_extra="x")]),
                  Response(tool_calls=[call("finish", summary="1 dicatat")])]
        with tempfile.TemporaryDirectory() as out:
            client = FakeProvider(script)
            t, meta = rp.run_program_agent("b", [3], config(), client, out)
            self.assertEqual((meta["status"], meta["steps"]), ("finished", 3))
            self.assertIn(3, t.recommendations)
            self.assertIn("EVERY employee below (EmployeeNumber): 3", client.prompts[0])
            self.assertIn("written in Indonesian", client.systems[0])
            self.assertIn("Retention phase of the Analytics Agent", client.systems[0])               # bukan lagi Enrichment Agent
            self.assertTrue((Path(out) / "trace_agent_b.jsonl").exists())

    def test_program_agent_keeps_last_40_history_lines(self):
        from unittest import mock
        with mock.patch.object(rp, "run_agent_loop", return_value={}) as loop:
            rp.run_program_agent("b", [3], config(), FakeProvider([]), "unused")
        self.assertEqual(loop.call_args.kwargs["history_window"], 40)

    def test_blocks_are_saved_and_resumed(self):
        made = []

        def factory(ids, name):
            made.append(name)
            return FakeProvider([Response(tool_calls=[call("finish", summary="kosong")])])
        with tempfile.TemporaryDirectory() as out:
            res = rp.run_program_blocks("run", [1, 2, 3], config(), factory, out, block_size=2)
            self.assertEqual((res["status"], made), ("finished", ["run_b00", "run_b01"]))
            self.assertEqual(sorted(p.name for p in Path(out).glob("result_*.json")), ["result_run_b00.json", "result_run_b01.json"])
            res2 = rp.run_program_blocks("run", [1, 2, 3], config(), factory, out, block_size=2)
            self.assertEqual(len(made), 2)
            self.assertTrue(all(b["skipped"] for b in res2["blocks"]))

    def test_blocks_stop_at_token_limit(self):
        def factory(ids, name):
            return FakeProvider([Response(tool_calls=[call("finish", summary="x")], input_tokens=60, output_tokens=0)])
        with tempfile.TemporaryDirectory() as out:
            res = rp.run_program_blocks("run", [1, 2, 3], config(), factory, out, block_size=1, token_total_limit=100)
            self.assertEqual((res["status"], len(res["blocks"]), res["tokens"]), ("stopped: total token limit", 2, 120))


class TestLevers(unittest.TestCase):
    """Keputusan peneliti 2026-12-04 (opsi A): alasan menyebut tuas program, disamakan dengan isi pelatihan terarah Development."""
    def tools(self):
        t = rp.ProgramTools(config(), [1, 3])
        t.view_profile(1), t.view_profile(3)
        return t

    def record(self, t, reason, evidence=("OverTime", "BusinessTravel"), supporting="transparent_compensation"):
        return t.record_recommendation(1, "workload_review", reason, list(evidence), supporting)

    def test_catalogue_and_profile_show_levers(self):
        programs = {p["id"]: p["levers"] for p in rp.ProgramTools(config(), [1]).list_programs()["programs"]}
        self.assertEqual(programs["workload_review"], {"OverTime": "kurangi lembur", "BusinessTravel": "kurangi perjalanan dinas",
                                                       "WorkLifeBalance": "tinjau beban kerja harian"})
        shown = rp.ProgramTools(config(), [1]).view_profile(1)
        self.assertEqual(shown["levers"], {"transparent_compensation": ["tawarkan opsi saham"], "workload_review": ["kurangi lembur", "kurangi perjalanan dinas"]})
        t = self.tools()
        self.assertNotIn("levers", t.viewed[1])                                                    # angka sah tetap dari profil saja

    def test_main_lever_required_and_recorded(self):
        base = "OverTime bernilai Yes, BusinessTravel Travel_Frequently, dan StockOptionLevel bernilai 0"
        t = self.tools()
        r = self.record(t, base + ".")
        self.assertEqual(r["problems"], ["reason must name at least one lever of the main program for its evidence columns, written exactly: "
                                         "['kurangi lembur', 'kurangi perjalanan dinas']"])
        r = self.record(t, base + "; tawarkan opsi saham.")                                         # tuas pendamping saja tidak cukup
        self.assertIn("at least one lever of the main program", r["problems"][0])
        r = self.record(t, base + "; Kurangi Perjalanan Dinas dan tawarkan opsi saham.")
        self.assertTrue(r["accepted"], r)
        self.assertEqual(t.recommendations[1][rp.FOCUS_COLUMN], "kurangi perjalanan dinas; tawarkan opsi saham")
        f = rp.recommendations_frame(t.recommendations)
        self.assertEqual(f[rp.FOCUS_COLUMN].iloc[0], "kurangi perjalanan dinas; tawarkan opsi saham")

    def test_lever_without_signal_is_rejected(self):
        base = "OverTime bernilai Yes, BusinessTravel Travel_Frequently, dan StockOptionLevel bernilai 0; kurangi lembur"
        for extra, lever in [("tinjau gaji terhadap median level", "tinjau gaji terhadap median level"),      # MonthlyIncome tidak bersinyal
                             ("perbaiki lingkungan kerja", "perbaiki lingkungan kerja"),                      # program lain, tidak bersinyal
                             ("tinjau beban kerja harian", "tinjau beban kerja harian")]:                     # program utama, kolom tidak bersinyal
            with self.subTest(extra):
                r = self.record(self.tools(), f"{base}, {extra}.")
                self.assertEqual(len(r["problems"]), 1, r)
                self.assertIn(f"lever '{lever}'", r["problems"][0])
        r = self.record(self.tools(), "OverTime bernilai Yes dan StockOptionLevel bernilai 0; kurangi lembur, kurangi perjalanan dinas.", evidence=("OverTime",))
        self.assertIn("lever 'kurangi perjalanan dinas'", " ".join(r["problems"]))                  # bersinyal, tetapi bukan kolom bukti utama

    def test_supporting_lever_only_for_its_own_signal(self):
        k = config()
        k.frame.loc[1, "WorkLifeBalance"] = 2                     # WorkLifeBalance: bukti utama workload_review, juga kolom individual_flexible_work
        k.frame.loc[1, "work_flexibility_index"] = "low"
        reason = "OverTime Yes, WorkLifeBalance 2, dan work_flexibility_index low; kurangi lembur, {}."
        for lever, accepted in [("atur jadwal kerja fleksibel", True), ("atur keseimbangan kerja-hidup", False)]:
            with self.subTest(lever):
                t = rp.ProgramTools(k, [1]); t.view_profile(1)
                r = t.record_recommendation(1, "workload_review", reason.format(lever), ["OverTime", "WorkLifeBalance"], "individual_flexible_work")
                self.assertEqual(r["accepted"], accepted, r)

    def test_no_program_needs_no_lever(self):
        t = rp.ProgramTools(config(), [2]); t.view_profile(2)
        self.assertTrue(t.record_recommendation(2, "none", "Tidak ada sinyal masalah pada profil.", [])["accepted"])
        self.assertIsNone(t.recommendations[2][rp.FOCUS_COLUMN])

    def test_levers_for_and_mentions(self):
        self.assertEqual(rp.levers_for("workload_review", ["BusinessTravel", "OverTime"]), ["kurangi lembur", "kurangi perjalanan dinas"])
        self.assertEqual((rp.levers_for(None, ["OverTime"]), rp.levers_for("none", ["OverTime"])), ([], []))
        self.assertEqual(rp.mentioned_levers("KURANGI LEMBUR lalu kurangi lembur"), ["kurangi lembur"])
