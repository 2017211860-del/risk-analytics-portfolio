"""Offline LangGraph analysis. Only the two development cohorts enter this graph."""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from domain import Application, aggregate, changed, check, cross_tab, decompose, mine


class State(TypedDict, total=False):
    base: list[Application]
    dev: list[Application]
    floor_bp: int
    cap_bp: int
    trace: list[str]
    quality: dict
    metrics: dict
    channel: str
    cells: list
    policies: list
    choice: str | None
    knowledge: dict
    report: str


def supervisor(s):
    check(0 <= s["floor_bp"] <= 10000 and 0 <= s["cap_bp"] <= 10000, "目标超出范围")
    return {}


def quality(s):
    result = {}
    for name in ("base", "dev"):
        a = aggregate(s[name])
        check(a["passed"] == a["mature"] > 0, "需先等待全部通过样本成熟")
        result[name] = a
    return {"quality": result}


def diagnose(s):
    top = max(s["metrics"]["parts"], key=lambda x: x["within"])
    return {"channel": top["channel"], "cells": cross_tab(s["dev"], top["channel"])}


def verify(s):
    for item in s["policies"]:
        hits = {x.key for x in changed(s["dev"], [item["name"]])}
        kept = [r for r in s["dev"] if r.passed and r.key not in hits]
        check(len(kept) == item["passed"] and sum(r.y for r in kept) == item["bad"],
              "逐笔结果与汇总不一致")
    return {"choice": next((p["name"] for p in s["policies"] if p["eligible"]), None)}


def facts(s):
    return {"knowledge": {
        "METRIC_FPD7_V1": "应还日后第 7 日结束仍未还清首期。仅统计成熟放款件。",
        "POLICY_V0": "评分至少 600 分。历史拒绝件无表现，候选仅能收紧。",
        "REVIEW_GATE_V1": f"通过率 ≥ {s['floor_bp']/100:g}%，FPD7 ≤ {s['cap_bp']/100:g}%。"
    }}


def report(s):
    v = s["metrics"]
    check(v["after"] == s["quality"]["dev"], "指标证据不一致")
    intro = f"2 月首逾率较 1 月变化 {v['change']*100:+.2f} 个百分点。"
    if s["choice"]:
        p = next(x for x in s["policies"] if x["name"] == s["choice"])
        text = (f"建议验证 {p['name']}。少通过 {p['removed']} 笔，其中 "
                f"{p['removed_bad']} 笔首逾，{p['removed']-p['removed_bad']} 笔未首逾。")
    else:
        text = "没有同时满足约束和样本要求的方案。请查看未入选原因。"
    return {"report": intro + text}


def build_graph():
    flow = StateGraph(State)
    nodes = [
        ("调度", supervisor), ("质检", quality),
        ("监控", lambda s: {"metrics": decompose(s["base"], s["dev"])}),
        ("诊断", diagnose), ("口径", facts),
        ("策略", lambda s: {"policies": mine(s["dev"], s["floor_bp"], s["cap_bp"])}),
        ("回测", verify), ("报告", report)
    ]

    def traced(name, fn):
        def call(s):
            return {**fn(s), "trace": [*s.get("trace", []), name]}
        return call

    prev = START
    for name, fn in nodes:
        flow.add_node(name, traced(name, fn))
        flow.add_edge(prev, name)
        prev = name
    flow.add_edge(prev, END)
    return flow.compile()


GRAPH = build_graph()


def analyze(base, dev, floor_bp, cap_bp):
    output = GRAPH.invoke(dict(base=base, dev=dev, floor_bp=floor_bp, cap_bp=cap_bp))
    return {k: v for k, v in output.items() if k not in ("base", "dev")}
