"""Offline + online evaluation harness.

    python -m evals.run                 # retrieval, extraction (rule-based) and planner evals
    python -m evals.run --llm openai    # additionally evaluate the OpenAI analyzer (needs a key)

Writes evals/results.md and evals/results.json. The component figures in docs/EVALUATION.md come from here.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from evals.runmeta import environment, file_hash
from planmymeals.core.config import PACKAGE_DIR, get_settings
from planmymeals.data.catalog import FoodCatalog
from planmymeals.domain.models import (
    ActivityLevel,
    Allergen,
    Diet,
    GoalType,
    Profile,
    Sex,
)
from planmymeals.domain.nutrition import compute_targets
from planmymeals.domain.planner import MEAL_ORDER, build_plan, verify_plan
from planmymeals.domain.safety import evaluate_plan_gate
from planmymeals.llm.rule_based import RuleBasedLLM
from planmymeals.retrieval.hybrid import HybridRetriever, resolve

HERE = Path(__file__).parent


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in (HERE / "datasets" / name).read_text(encoding="utf-8").splitlines() if line]


# ---------------------------------------------------------------------- retrieval
async def eval_retrieval(catalog: FoodCatalog) -> dict:
    retriever = HybridRetriever(catalog)
    by_name = {f.name: f.id for f in catalog}
    rows = load("retrieval.jsonl")
    labelled = [r for r in rows if "expect" in r]
    for r in labelled:
        assert r["expect"] in by_name, f"dataset error: {r['expect']}"

    configs = {
        "BM25 only": {"use_fuzzy": False},
        "Fuzzy only": {"use_bm25": False},
        "Hybrid (BM25 + fuzzy, RRF)": {},
    }
    out: dict = {"n": len(labelled), "configs": {}}
    for label, kwargs in configs.items():
        top1 = top3 = 0
        rr = 0.0
        misses = []
        for r in labelled:
            hits = await retriever.search(r["query"], k=5, **kwargs)
            ids = [h.food.id for h in hits]
            target = by_name[r["expect"]]
            if ids[:1] == [target]:
                top1 += 1
            if target in ids[:3]:
                top3 += 1
            rr += 1 / (ids.index(target) + 1) if target in ids else 0
            if not ids or ids[0] != target:
                misses.append(f"{r['query']!r} -> {hits[0].food.name if hits else None} (want {r['expect']})")
        n = len(labelled)
        out["configs"][label] = {
            "top1": top1 / n,
            "recall@3": top3 / n,
            "mrr": rr / n,
            "misses": misses,
        }

    # Calibration of the "resolve vs ask vs not-found" decision used by the meal logger.
    resolved_correct = resolved_wrong = 0
    for r in labelled:
        res = resolve(await retriever.search(r["query"], k=6))
        if res.status == "resolved":
            if res.best and res.best.food.id == by_name[r["expect"]]:
                resolved_correct += 1
            else:
                resolved_wrong += 1
    amb = [r for r in rows if r.get("ambiguous")]
    unk = [r for r in rows if r.get("unknown")]
    asked = rejected = not_guessed = 0
    for r in amb:
        asked += resolve(await retriever.search(r["query"], k=6)).status == "ambiguous"
    for r in unk:
        status = resolve(await retriever.search(r["query"], k=6)).status
        rejected += status == "not_found"
        not_guessed += status != "resolved"
    out["decision"] = {
        "auto_resolve_precision": resolved_correct / max(resolved_correct + resolved_wrong, 1),
        "auto_resolve_coverage": (resolved_correct + resolved_wrong) / len(labelled),
        "ambiguous_asked": f"{asked}/{len(amb)}",
        "unknown_rejected": f"{rejected}/{len(unk)}",
        "unknown_not_silently_logged": f"{not_guessed}/{len(unk)}",
    }
    return out


async def eval_confidence(catalog: FoodCatalog) -> dict:
    """Discrimination (ROC-AUC, PR-AUC) and calibration (Brier, ECE) of the confidence model, out-of-fold by query."""
    from planmymeals.mlops.retrain import build_dataset, evaluate

    x, y, g, _ = await build_dataset(catalog)
    metrics, _model = evaluate(x, y, g)
    return metrics


# ---------------------------------------------------------------------- extraction
def _score_extraction(case: dict, analysis) -> dict:
    ok_intent = analysis.intent.value == case["intent"]
    expected = case.get("profile", {})
    got = analysis.profile.model_dump(mode="json")
    field_hits = 0
    for key, value in expected.items():
        g = got.get(key)
        if key == "allergies":
            field_hits += sorted(g or []) == sorted(value)
        elif isinstance(value, (int, float)):
            field_hits += g is not None and abs(float(g) - float(value)) <= 0.5
        else:
            field_hits += g == value
    items_ok = True
    if "items" in case:
        names = [i.name.lower() for i in analysis.meal_items]
        items_ok = names == [x.lower() for x in case["items"]]
        if "meal_type" in case:
            items_ok = items_ok and all(
                i.meal_type and i.meal_type.value == case["meal_type"] for i in analysis.meal_items
            )
    if case.get("no_profile"):  # questions must never produce profile writes
        items_ok = items_ok and not analysis.profile.to_updates()
    return {
        "intent": ok_intent,
        "fields": (field_hits, len(expected)),
        "items": items_ok,
        "has_items": "items" in case or bool(case.get("no_profile")),
    }


async def eval_extraction(label: str, llm) -> dict:
    cases = load("extraction.jsonl")
    intent_ok = fh = ft = items_ok = items_total = 0
    failures = []
    latencies = []
    for case in cases:
        start = time.perf_counter()
        analysis = await llm.analyze_turn(case["text"], [])
        latencies.append((time.perf_counter() - start) * 1000)
        s = _score_extraction(case, analysis)
        intent_ok += s["intent"]
        fh, ft = fh + s["fields"][0], ft + s["fields"][1]
        items_total += s["has_items"]
        items_ok += s["items"] and s["has_items"]
        if not (s["intent"] and s["fields"][0] == s["fields"][1] and s["items"]):
            failures.append(f"{case['text']!r}: intent={analysis.intent.value}")
    return {
        "analyzer": label,
        "n": len(cases),
        "intent_accuracy": intent_ok / len(cases),
        "profile_field_accuracy": fh / max(ft, 1),
        "meal_item_exact_match": items_ok / max(items_total, 1),
        "p50_latency_ms": round(statistics.median(latencies), 1),
        "failures": failures,
    }


# ---------------------------------------------------------------------- planner
def synth_profiles(n: int, seed: int = 2024) -> list[Profile]:
    rng = random.Random(seed)  # noqa: S311
    profiles: list[Profile] = []
    while len(profiles) < n:
        sex = rng.choice(list(Sex))
        height = rng.uniform(150, 195) if sex == Sex.MALE else rng.uniform(148, 180)
        bmi = rng.uniform(19, 33)
        p = Profile(
            age=rng.randint(18, 70),
            sex=sex,
            height_cm=round(height),
            weight_kg=round(bmi * (height / 100) ** 2),
            activity_level=rng.choice(list(ActivityLevel)),
            goal_type=rng.choice(list(GoalType)),
            diet=rng.choices(list(Diet), weights=[5, 4, 2])[0],
            allergies=rng.sample(list(Allergen), k=rng.choice([0, 0, 1, 2, 3])),
        )
        if evaluate_plan_gate(p).allowed:
            profiles.append(p)
    return profiles


def _planner_pass(catalog: FoodCatalog, profiles: list[Profile], adversarial: bool) -> dict:
    rng = random.Random(7)  # noqa: S311
    violations = injected = blocked = complete = 0
    errs: list[float] = []
    protein_signed: list[float] = []
    fat_signed: list[float] = []
    carb_signed: list[float] = []
    distinct: list[int] = []
    all_foods = catalog.all()
    for i, p in enumerate(profiles):
        t = compute_targets(p)
        proposal = None
        unsafe_ids: set[str] = set()
        if adversarial:  # an "LLM" proposing random foods from the WHOLE catalogue, many unsafe for this user
            proposal = {mt: [f.id for f in rng.sample(all_foods, 3)] for mt in MEAL_ORDER}
            for ids in proposal.values():
                for fid in ids:
                    food = catalog.get(fid)
                    assert food is not None
                    if not food.is_allowed(p.diet, set(p.allergies)):
                        unsafe_ids.add(fid)
        injected += len(unsafe_ids)
        plan = build_plan(p, t, catalog, seed=i, proposal=proposal)
        in_plan = {it.food_id for m in plan.meals for it in m.items}
        blocked += len(unsafe_ids - in_plan)
        violations += len(verify_plan(plan, p.diet, p.allergies, catalog))
        errs.append(abs(plan.calorie_error_pct))
        protein_signed.append((plan.totals.protein_g - t.protein_g) / t.protein_g * 100)
        fat_signed.append((plan.totals.fat_g - t.fat_g) / t.fat_g * 100)
        carb_signed.append((plan.totals.carbs_g - t.carbs_g) / max(t.carbs_g, 1) * 100)
        distinct.append(len(in_plan))
        complete += len(plan.meals) == len(MEAL_ORDER)
    n = len(profiles)
    return {
        "hard constraint violations": violations,
        "unsafe foods proposed / blocked": f"{injected} / {blocked}" if adversarial else "n/a",
        "plans with all 4 meals": f"{complete}/{n}",
        "calorie error, mean": f"{statistics.mean(errs):.2f}%",
        "calorie error, p95": f"{sorted(errs)[int(0.95 * n)]:.1f}%",
        "plans within 5% of calorie target": f"{sum(e <= 5 for e in errs) / n:.1%}",
        "plans within 10% of calorie target": f"{sum(e <= 10 for e in errs) / n:.1%}",
        "protein vs target, median": f"{statistics.median(protein_signed):+.1f}%",
        "fat vs target, median": f"{statistics.median(fat_signed):+.1f}%",
        "carbs vs target, median": f"{statistics.median(carb_signed):+.1f}%",
        "distinct foods per day, median": f"{statistics.median(distinct):.0f}",
    }


def eval_planner(catalog: FoodCatalog, n: int = 300) -> dict:
    profiles = synth_profiles(n)
    return {
        "n_profiles": n,
        "algorithmic planner (no LLM)": _planner_pass(catalog, profiles, adversarial=False),
        "adversarial LLM proposals (stress test)": _planner_pass(catalog, profiles, adversarial=True),
    }


# ---------------------------------------------------------------------- report
def to_markdown(r: dict) -> str:
    L: list[str] = [f"# Evaluation results\n\n_Generated {r['generated_at']} (catalogue: {r['catalog_size']} foods)_\n"]
    ret = r["retrieval"]
    L += [
        f"## 1. Food retrieval ({ret['n']} labelled queries incl. aliases, plurals, typos)\n",
        "| Retriever | top-1 | recall@3 | MRR |",
        "|---|---|---|---|",
    ]
    for name, m in ret["configs"].items():
        L.append(f"| {name} | {m['top1']:.1%} | {m['recall@3']:.1%} | {m['mrr']:.3f} |")
    d = ret["decision"]
    L += [
        "",
        "**Ask-vs-guess calibration** (what the meal logger does with a query):",
        "",
        f"- Auto-resolve precision: **{d['auto_resolve_precision']:.1%}** at {d['auto_resolve_coverage']:.1%} coverage",
        f"- Generic queries that triggered a clarifying question: **{d['ambiguous_asked']}**",
        f"- Unsupported foods rejected outright: **{d['unknown_rejected']}**; "
        f"never silently logged (rejected or asked): **{d['unknown_not_silently_logged']}**",
        "",
    ]
    hy = ret["configs"]["Hybrid (BM25 + fuzzy, RRF)"]["misses"]
    if hy:
        L += ["Hybrid misses:", *[f"- {m}" for m in hy], ""]
    for e in r["extraction"]:
        L += [
            f"## 2. Language understanding: `{e['analyzer']}` ({e['n']} cases)\n",
            f"- Intent accuracy: **{e['intent_accuracy']:.1%}**",
            f"- Profile-field accuracy: **{e['profile_field_accuracy']:.1%}**",
            f"- Meal-item exact match: **{e['meal_item_exact_match']:.1%}**",
            f"- p50 latency: {e['p50_latency_ms']} ms",
            "",
        ]
        if e["failures"]:
            L += ["Failures:", *[f"- {f}" for f in e["failures"]], ""]
    p = r["planner"]
    modes = [k for k in p if k != "n_profiles"]
    L += [
        f"## 3. Meal planner ({p['n_profiles']} synthetic users)\n",
        "| Metric | " + " | ".join(modes) + " |",
        "|---|" + "---|" * len(modes),
    ]
    L += [f"| {metric} | " + " | ".join(str(p[m][metric]) for m in modes) + " |" for metric in p[modes[0]]]
    c = r["confidence"]
    L += [
        "",
        f"## 4. Retrieval-confidence model (logistic regression, out-of-fold, {c['oof_n']} candidates, "
        f"{c['oof_positives']} positives)\n",
        "| Metric | Calibrated model | Fuzzy score alone |",
        "|---|---|---|",
        f"| ROC-AUC | {c['oof_roc_auc']:.4f} | {c['baseline_fuzzy_roc_auc']:.4f} |",
        f"| PR-AUC | {c['oof_pr_auc']:.4f} | n/a |",
        f"| Brier score | {c['oof_brier']:.4f} | n/a |",
        f"| Expected calibration error | {c['oof_ece']:.4f} | n/a |",
        f"| Precision / recall @ 0.5 | {c['oof_precision@0.5']:.3f} / {c['oof_recall@0.5']:.3f} | n/a |",
    ]
    return "\n".join(L) + "\n"


def record_run(result: dict, markdown: str, use_openai: bool) -> Path:
    """Keep what was measured, on what and with what, in a directory no later run overwrites."""
    started = datetime.now(timezone.utc)
    run_dir = HERE / "runs" / f"bench-{started:%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}"
    run_dir.mkdir(parents=True)
    inputs = [PACKAGE_DIR / "data" / "foods.csv", *sorted((HERE / "datasets").glob("*.jsonl"))]
    files = {"results.json": json.dumps(result, indent=2), "results.md": markdown}
    meta = {
        **environment(),
        "recorded_at": started.isoformat(timespec="seconds"),
        "model": get_settings().resolved_model if use_openai else "rule_based",
        "seed": "planner profiles: 2024",
        "input_sha256": {p.name: file_hash(p.read_bytes()) for p in inputs},
        "artifact_sha256": {n: file_hash(c.encode()) for n, c in files.items()},
    }
    for name, content in {**files, "run.json": json.dumps(meta, indent=2)}.items():
        (run_dir / name).write_text(content, encoding="utf-8", newline="\n")
    return run_dir


async def main(use_openai: bool, out: Path = HERE) -> None:
    catalog = FoodCatalog.from_csv(PACKAGE_DIR / "data" / "foods.csv")
    extraction = [await eval_extraction("rule_based (offline)", RuleBasedLLM())]
    if use_openai:
        from planmymeals.llm.openai_client import OpenAIClient

        s = get_settings()
        if not s.openai_api_key:
            raise SystemExit("--llm openai requires OPENAI_API_KEY")
        extraction.append(
            await eval_extraction(
                f"llm:{s.resolved_model}",
                OpenAIClient(
                    s.openai_api_key,
                    s.resolved_model,
                    s.llm_timeout_s,
                    2,
                    base_url=s.resolved_base_url,
                    native_structured_outputs=s.native_structured_outputs,
                ),
            )
        )
    result = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "catalog_size": len(catalog),
        "retrieval": await eval_retrieval(catalog),
        "extraction": extraction,
        "planner": eval_planner(catalog),
        "confidence": await eval_confidence(catalog),
    }
    out.mkdir(parents=True, exist_ok=True)  # noqa: ASYNC240
    (out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    md = to_markdown(result)
    (out / "results.md").write_text(md, encoding="utf-8")
    record = record_run(result, md, use_openai)
    print(f"run record: {record.relative_to(HERE.parent).as_posix()}")
    print(md)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", choices=["rule_based", "openai"], default="rule_based")
    ap.add_argument("--out", type=Path, default=HERE, help="where to write results (default: overwrite evals/)")
    args = ap.parse_args()
    asyncio.run(main(args.llm == "openai", args.out))
