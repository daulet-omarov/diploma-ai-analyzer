import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from models import (
    AssigneeRequest, AssigneeResponse, CandidateScore, BoardAnalyticsResponse,
    BurnoutAlert, BurnoutResponse, PromotionCandidate, PromotionResponse, PromotionScores,
    TimeEstimateRequest, TimeEstimateResponse,
)
from database import (
    fetch_board_members,
    fetch_member_workload,
    fetch_member_performance,
    fetch_global_performance,
    fetch_contribution_scores,
    fetch_comment_activity,
    fetch_board_analytics,
    fetch_tester_stats,
    fetch_burnout_data,
    fetch_promotion_data,
    fetch_task_for_estimate,
    fetch_historical_estimates,
)
from ai_service import analyze_best_assignee, analyze_board, analyze_burnout, analyze_promotion, analyze_time_estimate

load_dotenv()

app = FastAPI(title="AI Task Analyzer", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _build_map(rows: list[dict], key: str) -> dict:
    return {r[key]: r for r in rows}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ai/best-assignee", response_model=AssigneeResponse)
def best_assignee(req: AssigneeRequest):
    # 1. Pull all board members
    members = fetch_board_members(req.board_id)
    if not members:
        raise HTTPException(status_code=404, detail="Board not found or has no members")

    user_ids = [m["user_id"] for m in members]
    employee_ids = [m["employee_id"] for m in members if m.get("employee_id")]

    # 2. Gather real data in parallel queries
    workload_map   = _build_map(fetch_member_workload(req.board_id), "user_id")
    performance_map = _build_map(fetch_member_performance(req.board_id), "user_id")
    global_perf_map = _build_map(fetch_global_performance(user_ids), "user_id")
    contribution_map = _build_map(fetch_contribution_scores(employee_ids), "employee_id")
    comment_map    = _build_map(fetch_comment_activity(req.board_id, user_ids), "user_id")

    # 3. Call Claude API
    ai_result = analyze_best_assignee(
        task_title=req.task_title,
        task_description=req.task_description,
        priority=req.priority,
        difficulty=req.difficulty,
        members=members,
        workload_map=workload_map,
        performance_map=performance_map,
        global_perf_map=global_perf_map,
        contribution_map=contribution_map,
        comment_map=comment_map,
    )

    # 4. Merge AI scores with member profile data
    member_by_uid = {m["user_id"]: m for m in members}
    candidates = []
    for c in ai_result.get("candidates", []):
        uid = c["user_id"]
        m = member_by_uid.get(uid, {})
        perf = performance_map.get(uid, {})
        wl = workload_map.get(uid, {})
        contrib = contribution_map.get(m.get("employee_id", 0), {})

        candidates.append(CandidateScore(
            employee_id=m.get("employee_id", 0),
            user_id=uid,
            full_name=m.get("full_name") or "Unknown",
            email=m.get("email") or "",
            photo=m.get("photo") or "",
            rank=c["rank"],
            composite_score=round(c["composite_score"], 3),
            skill_match=round(c["skill_match"], 3),
            workload_score=round(c["workload_score"], 3),
            performance_score=round(c["performance_score"], 3),
            availability_score=round(c["availability_score"], 3),
            growth_score=round(c["growth_score"], 3),
            reasoning=c["reasoning"],
            data_summary={
                "active_tasks": int(wl.get("active_tasks", 0) or 0),
                "completed_tasks": int(perf.get("completed", 0) or 0),
                "total_assigned": int(perf.get("total_assigned", 0) or 0),
                "contribution_score": float(contrib.get("total_score", 0) or 0),
                "active_days": int(contrib.get("active_days", 0) or 0),
            },
        ))

    candidates.sort(key=lambda x: x.rank)

    return AssigneeResponse(
        task_title=req.task_title,
        board_id=req.board_id,
        candidates=candidates,
        analysis_summary=ai_result.get("analysis_summary", ""),
    )


@app.post("/ai/best-tester", response_model=AssigneeResponse)
def best_tester(req: AssigneeRequest):
    """Same logic as best-assignee but optimised for tester role selection."""
    members = fetch_board_members(req.board_id)
    if not members:
        raise HTTPException(status_code=404, detail="Board not found or has no members")

    user_ids = [m["user_id"] for m in members]
    employee_ids = [m["employee_id"] for m in members if m.get("employee_id")]

    workload_map    = _build_map(fetch_member_workload(req.board_id), "user_id")
    performance_map = _build_map(fetch_member_performance(req.board_id), "user_id")
    global_perf_map = _build_map(fetch_global_performance(user_ids), "user_id")
    contribution_map = _build_map(fetch_contribution_scores(employee_ids), "employee_id")
    comment_map     = _build_map(fetch_comment_activity(req.board_id, user_ids), "user_id")
    tester_map      = _build_map(fetch_tester_stats(req.board_id), "user_id")

    # Enrich members with tester history
    for m in members:
        m["tester_stats"] = tester_map.get(m["user_id"], {})

    ai_result = analyze_best_assignee(
        task_title=f"[TESTER ROLE] {req.task_title}",
        task_description=(
            f"Select the best TESTER (QA) for this task. "
            f"Prefer members with more testing history.\n\n{req.task_description}"
        ),
        priority=req.priority,
        difficulty=req.difficulty,
        members=members,
        workload_map=workload_map,
        performance_map=performance_map,
        global_perf_map=global_perf_map,
        contribution_map=contribution_map,
        comment_map=comment_map,
    )

    member_by_uid = {m["user_id"]: m for m in members}
    candidates = []
    for c in ai_result.get("candidates", []):
        uid = c["user_id"]
        m = member_by_uid.get(uid, {})
        perf = performance_map.get(uid, {})
        wl = workload_map.get(uid, {})
        contrib = contribution_map.get(m.get("employee_id", 0), {})
        tester = tester_map.get(uid, {})

        candidates.append(CandidateScore(
            employee_id=m.get("employee_id", 0),
            user_id=uid,
            full_name=m.get("full_name") or "Unknown",
            email=m.get("email") or "",
            photo=m.get("photo") or "",
            rank=c["rank"],
            composite_score=round(c["composite_score"], 3),
            skill_match=round(c["skill_match"], 3),
            workload_score=round(c["workload_score"], 3),
            performance_score=round(c["performance_score"], 3),
            availability_score=round(c["availability_score"], 3),
            growth_score=round(c["growth_score"], 3),
            reasoning=c["reasoning"],
            data_summary={
                "active_tasks": int(wl.get("active_tasks", 0) or 0),
                "completed_tasks": int(perf.get("completed", 0) or 0),
                "total_assigned": int(perf.get("total_assigned", 0) or 0),
                "tests_assigned": int(tester.get("tests_assigned", 0) or 0),
                "contribution_score": float(contrib.get("total_score", 0) or 0),
            },
        ))

    candidates.sort(key=lambda x: x.rank)

    return AssigneeResponse(
        task_title=req.task_title,
        board_id=req.board_id,
        candidates=candidates,
        analysis_summary=ai_result.get("analysis_summary", ""),
    )


@app.get("/ai/board-analytics/{board_id}", response_model=BoardAnalyticsResponse)
def board_analytics(board_id: int):
    stats = fetch_board_analytics(board_id)
    if not stats:
        raise HTTPException(status_code=404, detail="Board not found")

    ai_result = analyze_board(stats)

    return BoardAnalyticsResponse(
        board_id=board_id,
        summary=ai_result.get("summary", ""),
        insights=ai_result.get("insights", []),
        recommendations=ai_result.get("recommendations", []),
        stats=stats,
    )


@app.get("/ai/burnout-alerts/{board_id}", response_model=BurnoutResponse)
def burnout_alerts(board_id: int):
    members_data = fetch_burnout_data(board_id)
    if not members_data:
        raise HTTPException(status_code=404, detail="Board not found or has no members")

    results = analyze_burnout(members_data)

    alerts = [
        BurnoutAlert(
            id=str(r["user_id"]),
            employee_id=r["employee_id"],
            user_id=r["user_id"],
            full_name=r["full_name"],
            risk_level=r["risk_level"],
            risk_score=r["risk_score"],
            signals=r["signals"],
            interventions=r["interventions"],
        )
        for r in results
    ]

    return BurnoutResponse(board_id=board_id, alerts=alerts)


@app.get("/ai/promotion-candidates/{board_id}", response_model=PromotionResponse)
def promotion_candidates(board_id: int):
    members_data = fetch_promotion_data(board_id)
    if not members_data:
        raise HTTPException(status_code=404, detail="Board not found or has no members")

    results = analyze_promotion(members_data)

    candidates = [
        PromotionCandidate(
            id=str(r["user_id"]),
            employee_id=r["employee_id"],
            user_id=r["user_id"],
            full_name=r["full_name"],
            scores=PromotionScores(**r["scores"]),
            total=r["total"],
        )
        for r in results
    ]

    return PromotionResponse(board_id=board_id, candidates=candidates)


@app.post("/ai/estimate-time", response_model=TimeEstimateResponse)
def estimate_time(req: TimeEstimateRequest):
    task = fetch_task_for_estimate(req.task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task {req.task_id} not found")

    historical = fetch_historical_estimates(
        board_id=task["board_id"],
        difficulty_code=task.get("difficulty_code"),
        priority_name=task.get("priority_name"),
    )

    result = analyze_time_estimate(task, historical)

    return TimeEstimateResponse(
        task_id=req.task_id,
        task_title=task.get("title", ""),
        estimated_hours=result["estimated_hours"],
        estimated_label=result["estimated_label"],
        explanation=result["explanation"],
        confidence=result.get("confidence", "medium"),
        source=result.get("source", "algorithmic"),
    )
