from __future__ import annotations

import math

from ccbench.energy import integrate as I


def test_union_and_subtract():
    assert I.union([(0, 2), (1, 3), (5, 6), (6, 7)]) == [(0, 3), (5, 7)]
    assert I.subtract([(0, 10)], [(2, 3), (5, 6)]) == [(0, 2), (3, 5), (6, 10)]


def _const_power(watts):
    return lambda intervals: [watts * (b - a) for a, b in intervals]


RECS = [
    {"kind": "agent", "t_recv": 100, "compress_start": 100, "compress_end": 102,
     "infer_start": 102, "infer_end": 110, "first_token": 103, "cpu_compress_j": 4.0, "cpu_infer_j": 16.0,
     "usage": {"prompt_tokens": 1000, "completion_tokens": 50}, "orig_prompt_tokens": 2000,
     "sub_events": [{"kind": "taco_gen", "t0": 100.5, "t1": 101.5, "prompt_tokens": 7}]},
    {"kind": "agent", "t_recv": 120, "compress_start": 120, "compress_end": 120,
     "infer_start": 120, "infer_end": 125, "first_token": 121, "cpu_compress_j": 0.0, "cpu_infer_j": 10.0,
     "usage": {"prompt_tokens": 1100, "completion_tokens": 30}, "orig_prompt_tokens": 1100,
     "sub_events": []},
]


def test_phases_are_exclusive_and_cover_window():
    overlapping = RECS + [{"kind": "aux_call", "t_recv": 101, "compress_start": 101, "compress_end": 101,
                           "infer_start": 101, "infer_end": 104, "usage": {}, "sub_events": []}]
    p = I.phase_intervals(overlapping, (100, 125))
    total = sum(I.duration(p[k]) for k in ("compress", "infer", "other"))
    assert math.isclose(total, 25)
    assert I.subtract(p["infer"], p["compress"]) == p["infer"]


def test_summarise_trial():
    out = I.summarise_trial(RECS, _const_power(20.0), (100, 125), idle_w=10.0, cpu_idle_w=1.0)
    g = out["gpu"]
    assert math.isclose(g["compress"]["seconds"], 2) and math.isclose(g["infer"]["seconds"], 13)
    assert math.isclose(g["infer"]["gross_j"], 260) and math.isclose(g["infer"]["net_j"], 130)
    assert math.isclose(g["taco_gen"]["seconds"], 1)
    assert math.isclose(g["compress"]["gross_j"] + g["infer"]["gross_j"] + g["other"]["gross_j"],
                        g["trial"]["gross_j"])
    assert out["turns"] == 2 and out["input_tokens"] == 2100 and out["orig_input_tokens"] == 3100
    assert math.isclose(out["compression_ratio"], 3100 / 2100)
    assert out["ttft_median_s"] == 1
    assert out["cpu"]["compress_j"] == 4.0 and out["cpu"]["infer_j"] == 26.0
    assert math.isclose(out["cpu"]["infer_net_j"], 13.0)


def test_missing_orig_tokens_disables_ratio():
    recs = [dict(RECS[0], orig_prompt_tokens=None)]
    out = I.summarise_trial(recs, _const_power(1.0), (100, 110), idle_w=None)
    assert out["orig_tokens_missing"] == 1 and out["compression_ratio"] is None


def test_retried_attempts_are_their_own_phase():
    recs = [dict(RECS[1], upstream_retries=[{"start": 115.0, "end": 119.0, "error": "x", "cpu_j": 1.0}])]
    ph = I.phase_intervals(recs, (110.0, 130.0))
    assert ph["retry"] == [(115.0, 119.0)] and ph["infer"] == [(120, 125)]
    assert I.duration(ph["compress"] + ph["infer"] + ph["retry"] + ph["other"]) == 20.0
    assert I.subtract(ph["retry"], ph["other"]) == ph["retry"]  # disjoint from "other"
