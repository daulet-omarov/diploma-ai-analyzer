import os
import json
import logging
from anthropic import Anthropic, APIError, BadRequestError
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))


# ── Algorithmic fallback ──────────────────────────────────────────────────────

def _algorithmic_scores(
    members: list[dict],
    workload_map: dict,
    performance_map: dict,
    global_perf_map: dict,
    contribution_map: dict,
    comment_map: dict,
    for_tester: bool = False,
) -> list[dict]:
    """
    Compute scores from real DB data without Claude API.
    Returns list of candidate dicts sorted by composite desc.
    """
    results = []
    for m in members:
        uid = m["user_id"]
        emp_id = m.get("employee_id", 0)

        wl    = workload_map.get(uid, {})
        perf  = performance_map.get(uid, {})
        gperf = global_perf_map.get(uid, {})
        contrib = contribution_map.get(emp_id, {})
        comments = comment_map.get(uid, {})

        active_tasks = int(wl.get("active_tasks", 0) or 0)
        total_assigned = int(perf.get("total_assigned", 0) or 0)
        completed = int(perf.get("completed", 0) or 0)
        hard_done = int(perf.get("hard_completed", 0) or 0)
        total_global = int(gperf.get("total_assigned_global", 0) or 0)
        completed_global = int(gperf.get("completed_global", 0) or 0)
        hard_global = int(gperf.get("hard_completed_global", 0) or 0)
        contrib_score = float(contrib.get("total_score", 0) or 0)
        active_days = int(contrib.get("active_days", 0) or 0)
        comment_count = int(comments.get("comment_count", 0) or 0)

        # workload_score: 0 tasks = 1.0, each task reduces by 0.12, floor at 0.1
        workload_score = max(0.1, 1.0 - active_tasks * 0.12)

        # performance_score: weighted board + global completion rates
        board_rate  = completed / total_assigned if total_assigned > 0 else 0.5
        global_rate = completed_global / total_global if total_global > 0 else 0.5
        performance_score = min(1.0, 0.6 * board_rate + 0.4 * global_rate)

        # skill_match: based on hard tasks completed and global performance
        hard_ratio = hard_global / max(total_global, 1)
        skill_match = min(1.0, 0.5 * global_rate + 0.3 * min(hard_ratio * 5, 1.0) + 0.2 * performance_score)

        # availability_score: low workload + consistent contributor
        consistency = min(1.0, active_days / 10.0)
        availability_score = min(1.0, 0.7 * workload_score + 0.3 * consistency)

        # growth_score: contribution activity, comments, engagement
        contrib_norm = min(1.0, contrib_score / 100.0)
        comment_norm = min(1.0, comment_count / 10.0)
        growth_score = min(1.0, 0.6 * contrib_norm + 0.4 * comment_norm)

        if for_tester:
            # For tester: skill_match weight goes to workload, performance stays
            composite = (
                0.25 * skill_match +
                0.35 * workload_score +
                0.25 * performance_score +
                0.10 * availability_score +
                0.05 * growth_score
            )
        else:
            composite = (
                0.35 * skill_match +
                0.30 * workload_score +
                0.20 * performance_score +
                0.10 * availability_score +
                0.05 * growth_score
            )

        # Build a data-driven reasoning text
        parts = []
        if active_tasks == 0:
            parts.append("currently has no active tasks (full availability)")
        elif active_tasks <= 2:
            parts.append(f"has {active_tasks} active task(s) (low workload)")
        else:
            parts.append(f"has {active_tasks} active tasks (high workload)")

        if total_assigned > 0:
            pct = round(completed / total_assigned * 100)
            parts.append(f"{pct}% completion rate on this board ({completed}/{total_assigned} tasks done)")
        else:
            parts.append("no tasks assigned on this board yet")

        if hard_done > 0:
            parts.append(f"completed {hard_done} hard task(s) — demonstrates strong skills")

        if contrib_score > 50:
            parts.append(f"high contribution score ({int(contrib_score)} pts across {active_days} active days)")

        reasoning = "; ".join(parts).capitalize() + "."

        results.append({
            "user_id": uid,
            "employee_id": emp_id,
            "skill_match": round(skill_match, 3),
            "workload_score": round(workload_score, 3),
            "performance_score": round(performance_score, 3),
            "availability_score": round(availability_score, 3),
            "growth_score": round(growth_score, 3),
            "composite_score": round(composite, 3),
            "reasoning": reasoning,
        })

    results.sort(key=lambda x: x["composite_score"], reverse=True)
    for i, r in enumerate(results):
        r["rank"] = i + 1

    return results


def _algorithmic_summary(members: list[dict], candidates: list[dict]) -> str:
    if not candidates:
        return "No candidates available."
    best = candidates[0]
    name = next((m["full_name"] for m in members if m["user_id"] == best["user_id"]), "Unknown")
    return (
        f"Analysis based on real team data from the database. "
        f"{name} is the top candidate with a composite score of "
        f"{round(best['composite_score'] * 100)}% based on workload, performance, and contribution metrics."
    )


# ── Claude API analysis ───────────────────────────────────────────────────────

def analyze_best_assignee(
    task_title: str,
    task_description: str,
    priority: str,
    difficulty: str,
    members: list[dict],
    workload_map: dict,
    performance_map: dict,
    global_perf_map: dict,
    contribution_map: dict,
    comment_map: dict,
    for_tester: bool = False,
) -> dict:
    candidates_data = []
    for m in members:
        uid = m["user_id"]
        emp_id = m.get("employee_id", 0)
        wl    = workload_map.get(uid, {})
        perf  = performance_map.get(uid, {})
        gperf = global_perf_map.get(uid, {})
        contrib = contribution_map.get(emp_id, {})
        comments = comment_map.get(uid, {})

        total_assigned = int(perf.get("total_assigned", 0) or 0)
        completed = int(perf.get("completed", 0) or 0)
        total_global = int(gperf.get("total_assigned_global", 0) or 0)
        completed_global = int(gperf.get("completed_global", 0) or 0)

        candidates_data.append({
            "user_id": uid,
            "employee_id": emp_id,
            "full_name": m.get("full_name") or "Unknown",
            "role": m.get("role") or "member",
            "workload": {
                "active_tasks": int(wl.get("active_tasks", 0) or 0),
                "hard_active": int(wl.get("hard_active", 0) or 0),
            },
            "board_performance": {
                "total_assigned": total_assigned,
                "completed": completed,
                "completion_rate": round(completed / total_assigned, 2) if total_assigned > 0 else 0,
                "hard_completed": int(perf.get("hard_completed", 0) or 0),
            },
            "global_performance": {
                "total_assigned": total_global,
                "completed": completed_global,
                "completion_rate": round(completed_global / total_global, 2) if total_global > 0 else 0,
                "hard_completed": int(gperf.get("hard_completed_global", 0) or 0),
            },
            "contributions": {
                "total_score": float(contrib.get("total_score", 0) or 0),
                "active_days": int(contrib.get("active_days", 0) or 0),
            },
            "communication": {
                "comment_count": int(comments.get("comment_count", 0) or 0),
            },
        })

    role_hint = "TESTER (QA)" if for_tester else "DEVELOPER"
    system_prompt = (
        "You are an AI task assignment analyst. Analyze real team data and rank members. "
        "Respond with valid JSON only — no markdown, no explanation outside JSON."
    )
    user_prompt = f"""Rank these team members for the {role_hint} role on this task.

TASK: {task_title}
Description: {task_description or "N/A"}
Priority: {priority} | Difficulty: {difficulty}

TEAM DATA:
{json.dumps(candidates_data, indent=2, ensure_ascii=False)}

Scoring weights: skill_match=35%, workload=30%, performance=20%, availability=10%, growth=5%
{"For TESTER role: reduce skill_match to 25%, increase workload to 35%." if for_tester else ""}

Return ONLY:
{{
  "candidates": [
    {{
      "user_id": <int>,
      "employee_id": <int>,
      "skill_match": <0-1>,
      "workload_score": <0-1>,
      "performance_score": <0-1>,
      "availability_score": <0-1>,
      "growth_score": <0-1>,
      "composite_score": <0-1>,
      "rank": <int>,
      "reasoning": "<2-3 sentences>"
    }}
  ],
  "analysis_summary": "<2-3 sentences>"
}}"""

    try:
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=2000,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        raw = response.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        result = json.loads(raw)
        result["_source"] = "claude"
        return result

    except Exception as e:
        logger.warning(f"Claude API unavailable ({e}), using algorithmic fallback")
        candidates = _algorithmic_scores(
            members, workload_map, performance_map, global_perf_map,
            contribution_map, comment_map, for_tester=for_tester,
        )
        return {
            "candidates": candidates,
            "analysis_summary": _algorithmic_summary(members, candidates),
            "_source": "algorithmic",
        }


def analyze_board(board_stats: dict) -> dict:
    system_prompt = (
        "You are an AI project analytics assistant. Analyze team performance data. "
        "Respond with valid JSON only."
    )
    user_prompt = f"""Analyze this project board.

STATS:
{json.dumps(board_stats, indent=2, ensure_ascii=False)}

Return ONLY:
{{
  "summary": "<2-3 sentences>",
  "insights": ["<insight 1>", "<insight 2>", "<insight 3>"],
  "recommendations": ["<rec 1>", "<rec 2>", "<rec 3>"]
}}"""

    try:
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1000,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        raw = response.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        return json.loads(raw)

    except Exception as e:
        logger.warning(f"Claude API unavailable ({e}), returning algorithmic board analysis")
        stats = board_stats
        total = int(stats.get("total_tasks") or 0)
        done = int(stats.get("done_tasks") or 0)
        in_prog = int(stats.get("in_progress_tasks") or 0)
        rate = round(done / total * 100) if total > 0 else 0
        return {
            "summary": (
                f"Board has {total} tasks total: {done} completed ({rate}%), "
                f"{in_prog} in progress. Analysis based on real database data."
            ),
            "insights": [
                f"Completion rate is {rate}% ({done}/{total} tasks done)",
                f"{in_prog} tasks are currently in progress",
                f"{int(stats.get('todo_tasks') or 0)} tasks are still in backlog",
            ],
            "recommendations": [
                "Focus on completing in-progress tasks before starting new ones" if in_prog > 3 else "Good task flow — keep the momentum",
                "Consider rebalancing workload if some members have many active tasks",
                "Review hard tasks completion rate to identify skill gaps",
            ],
        }


# ── Burnout analysis ─────────────────────────────────────────────────────────

def _burnout_risk_level(score: float) -> str:
    if score >= 0.75: return "critical"
    if score >= 0.55: return "high"
    if score >= 0.35: return "medium"
    return "low"


def analyze_burnout(members_data: list[dict]) -> list[dict]:
    """
    Algorithmic burnout detection from real DB data.
    Tries Claude first, falls back to algorithmic scoring.
    """
    def _algorithmic(members_data: list[dict]) -> list[dict]:
        results = []
        for m in members_data:
            active   = int(m.get("active_tasks", 0) or 0)
            hard_act = int(m.get("hard_active", 0) or 0)
            total    = int(m.get("total_assigned", 0) or 0)
            done     = int(m.get("completed", 0) or 0)
            recent   = int(m.get("recent_tasks", 0) or 0)
            avg_time = float(str(m.get("avg_time_spent", 0) or 0))

            # workload pressure: 0 tasks=0, 5+=1
            workload_pressure = min(1.0, active / 5.0)
            # difficulty pressure
            diff_pressure = min(1.0, hard_act / max(active, 1) * 1.5) if active > 0 else 0
            # completion stress: low rate = high stress
            comp_rate = done / total if total > 0 else 0.5
            comp_stress = max(0.0, 1.0 - comp_rate - 0.2)
            # recent velocity spike
            velocity_spike = min(1.0, recent / 5.0)
            # time overwork signal
            time_pressure = min(1.0, avg_time / 100.0)

            risk_score = (
                0.40 * workload_pressure +
                0.20 * diff_pressure +
                0.15 * comp_stress +
                0.15 * velocity_spike +
                0.10 * time_pressure
            )

            # Build signals list
            signals = []
            if active >= 5:
                signals.append(f"{active} active tasks")
            elif active >= 3:
                signals.append(f"{active} tasks in progress")
            if hard_act >= 2:
                signals.append(f"{hard_act} hard tasks active")
            if comp_rate < 0.4 and total > 3:
                signals.append(f"low completion rate ({round(comp_rate*100)}%)")
            if recent >= 4:
                signals.append(f"{recent} new tasks in 2 weeks")
            if avg_time > 80:
                signals.append("high avg time spent per task")
            if not signals:
                signals.append("workload within normal range")

            # Interventions
            interventions = []
            risk = _burnout_risk_level(risk_score)
            if risk in ("critical", "high"):
                interventions.append(f"Reassign {min(2, active)} in-progress tasks")
                interventions.append("Schedule 1:1 check-in this week")
            elif risk == "medium":
                if hard_act >= 1:
                    interventions.append("Pair with senior on hard tasks")
                interventions.append("Monitor workload next sprint")
            else:
                interventions.append("No action needed — workload healthy")

            results.append({
                "employee_id": m.get("employee_id", 0),
                "user_id": m.get("user_id", 0),
                "full_name": m.get("full_name", "Unknown"),
                "risk_score": round(risk_score, 3),
                "risk_level": risk,
                "signals": signals,
                "interventions": interventions,
            })

        results.sort(key=lambda x: x["risk_score"], reverse=True)
        return results

    # Normalize Decimal fields before JSON serialization
    clean_data = [
        {k: float(v) if hasattr(v, '__round__') and not isinstance(v, (int, float)) else v
         for k, v in m.items()}
        for m in members_data
    ]
    payload = json.dumps(clean_data, indent=2, ensure_ascii=False)
    system_prompt = (
        "You are an AI team health analyst. Detect burnout risk from real workload data. "
        "Respond with valid JSON only."
    )
    user_prompt = f"""Analyze burnout risk for each team member based on their real workload data.

MEMBER DATA:
{payload}

For each member compute risk_score (0-1) and risk_level: "low"|"medium"|"high"|"critical".
Generate 1-3 specific signals (short phrases like "7 active tasks") and 1-2 interventions.

Return ONLY:
{{
  "members": [
    {{
      "user_id": <int>,
      "employee_id": <int>,
      "risk_score": <0-1>,
      "risk_level": "low"|"medium"|"high"|"critical",
      "signals": ["<signal>"],
      "interventions": ["<action>"]
    }}
  ]
}}"""

    try:
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1500,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        raw = response.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        result = json.loads(raw)
        # Merge full_name from original data
        uid_to_name = {m["user_id"]: m.get("full_name", "Unknown") for m in members_data}
        for member in result.get("members", []):
            member["full_name"] = uid_to_name.get(member["user_id"], "Unknown")
            member.setdefault("risk_score", 0.0)
        return result.get("members", [])
    except Exception as e:
        logger.warning(f"Claude API unavailable ({e}), using algorithmic burnout analysis")
        return _algorithmic(members_data)


# ── Promotion analysis ───────────────────────────────────────────────────────

def analyze_time_estimate(task_data: dict, historical: dict) -> dict:
    """
    Estimate task completion time using Claude API with algorithmic fallback.
    Returns: { estimated_hours, estimated_label, explanation, confidence, source }
    """
    def _label(hours: float) -> str:
        if hours <= 1:   return "Quick fix"
        if hours <= 2:   return "~2 hours"
        if hours <= 4:   return "Half day"
        if hours <= 6:   return "~6 hours"
        if hours <= 8:   return "Full day"
        if hours <= 12:  return "1.5 days"
        if hours <= 16:  return "2 days"
        if hours <= 24:  return "3 days"
        return f"{round(hours / 8)} days"

    def _algorithmic() -> dict:
        difficulty = (task_data.get("difficulty_code") or "medium").lower()
        priority   = (task_data.get("priority_name") or "medium").lower()

        # Base hours by difficulty
        base = {"easy": 2.0, "medium": 6.0, "hard": 14.0}.get(difficulty, 6.0)

        # Priority multiplier
        prio_mult = {"low": 0.85, "medium": 1.0, "high": 1.15}.get(priority, 1.0)

        # Blend with historical data if available
        exact  = historical.get("exact_match", {})
        broad  = historical.get("broad", {})

        exact_med  = float(str(exact.get("median_hours") or 0))
        broad_med  = float(str(broad.get("median_hours") or 0))
        exact_cnt  = int(exact.get("sample_count") or 0)
        broad_cnt  = int(broad.get("sample_count") or 0)

        if exact_cnt >= 3:
            estimated = 0.4 * base * prio_mult + 0.6 * exact_med
            confidence = "high"
            basis = f"based on {exact_cnt} similar completed tasks on this board"
        elif broad_cnt >= 5:
            estimated = 0.6 * base * prio_mult + 0.4 * broad_med
            confidence = "medium"
            basis = f"based on {broad_cnt} completed tasks on this board (broad match)"
        else:
            estimated = base * prio_mult
            confidence = "low"
            basis = "based on task difficulty and priority (no sufficient history)"

        estimated = max(1.0, round(estimated, 1))
        label = _label(estimated)

        difficulty_note = {"easy": "low complexity", "medium": "moderate complexity", "hard": "high complexity"}.get(difficulty, "")
        return {
            "estimated_hours": estimated,
            "estimated_label": label,
            "explanation": (
                f"{label} estimate ({difficulty_note}, {priority} priority), {basis}. "
                f"{'Historical median: ' + str(round(exact_med, 1)) + 'h. ' if exact_cnt >= 3 else ''}"
                f"Adjust if the task scope changes significantly."
            ),
            "confidence": confidence,
            "source": "algorithmic",
        }

    # Normalize Decimal values
    def _norm(v):
        if hasattr(v, '__round__') and not isinstance(v, (int, float, bool)):
            return float(str(v))
        return v

    clean_task = {k: _norm(v) for k, v in task_data.items()}
    clean_hist = {
        "exact_match": {k: _norm(v) for k, v in historical.get("exact_match", {}).items()},
        "broad":       {k: _norm(v) for k, v in historical.get("broad", {}).items()},
        "by_difficulty": [
            {k: _norm(v) for k, v in row.items()}
            for row in historical.get("by_difficulty", [])
        ],
    }

    system_prompt = (
        "You are an AI software task estimation specialist. "
        "Estimate task completion time based on real historical data from the team. "
        "Respond with valid JSON only — no markdown, no extra text."
    )
    user_prompt = f"""Estimate how many hours this task will take.

TASK:
{json.dumps(clean_task, indent=2, ensure_ascii=False)}

HISTORICAL DATA from this board (completed tasks with time_spent recorded):
{json.dumps(clean_hist, indent=2, ensure_ascii=False)}

Rules:
- Use historical median as the primary anchor if sample_count >= 3
- Adjust for difficulty: easy ×0.7, medium ×1.0, hard ×1.6
- Adjust for priority: high priority often means more scope
- estimated_hours must be a positive number (min 1)
- confidence: "high" if exact_match.sample_count >= 3, "medium" if broad.sample_count >= 5, else "low"

Return ONLY:
{{
  "estimated_hours": <number>,
  "estimated_label": "<Quick fix|~2 hours|Half day|~6 hours|Full day|1.5 days|2 days|3 days>",
  "explanation": "<2 sentences explaining the estimate>",
  "confidence": "high"|"medium"|"low"
}}"""

    try:
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=500,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        raw = response.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        result = json.loads(raw)
        result["source"] = "claude"
        result["estimated_hours"] = max(1.0, float(result.get("estimated_hours", 4)))
        return result
    except Exception as e:
        logger.warning(f"Claude API unavailable ({e}), using algorithmic time estimate")
        return _algorithmic()


def analyze_promotion(members_data: list[dict]) -> list[dict]:
    """
    Score members for promotion readiness from real DB data.
    """
    def _algorithmic(members_data: list[dict]) -> list[dict]:
        results = []
        for m in members_data:
            total    = int(m.get("total_assigned", 0) or 0)
            done     = int(m.get("completed", 0) or 0)
            hard_done = int(m.get("hard_completed", 0) or 0)
            avg_time = float(str(m.get("avg_time_spent_done", 0) or 0))
            tasks_for_others = int(m.get("tasks_created_for_others", 0) or 0)
            comments = int(m.get("comment_count", 0) or 0)
            chat     = int(m.get("chat_messages", 0) or 0)
            contrib  = float(m.get("contribution_score", 0) or 0)
            act_days = int(m.get("active_days", 0) or 0)

            comp_rate = done / total if total > 0 else 0

            # Performance (0-100): completion rate + consistency
            performance = round(min(100, comp_rate * 70 + min(act_days, 10) * 3))

            # Delivery (0-100): hard tasks + time efficiency
            hard_ratio  = hard_done / max(total, 1)
            time_score  = max(0, 1.0 - avg_time / 200.0) if avg_time > 0 else 0.5
            delivery    = round(min(100, comp_rate * 40 + hard_ratio * 100 * 0.35 + time_score * 25))

            # Collaboration (0-100): reporting, comments, chat
            collab = round(min(100,
                min(tasks_for_others, 10) * 4 +
                min(comments, 20) * 2 +
                min(chat, 30) * 1.5
            ))

            # Impact (0-100): contribution score + hard tasks + activity
            impact = round(min(100,
                min(contrib, 100) * 0.5 +
                min(hard_done * 10, 40) +
                min(act_days * 3, 20)
            ))

            total_score = round(
                0.30 * performance +
                0.25 * delivery +
                0.25 * collab +
                0.20 * impact
            )

            results.append({
                "employee_id": m.get("employee_id", 0),
                "user_id": m.get("user_id", 0),
                "full_name": m.get("full_name", "Unknown"),
                "scores": {
                    "performance": performance,
                    "delivery": delivery,
                    "collaboration": collab,
                    "impact": impact,
                },
                "total": total_score,
            })

        results.sort(key=lambda x: x["total"], reverse=True)
        return results

    clean_data = [
        {k: float(v) if hasattr(v, '__round__') and not isinstance(v, (int, float)) else v
         for k, v in m.items()}
        for m in members_data
    ]
    payload = json.dumps(clean_data, indent=2, ensure_ascii=False)
    system_prompt = (
        "You are an AI HR analyst. Score team members for promotion readiness based on real data. "
        "Respond with valid JSON only."
    )
    user_prompt = f"""Score each team member for promotion readiness.

MEMBER DATA:
{payload}

Score each dimension 0-100:
- performance: task completion rate, consistency, reliability
- delivery: hard tasks completed, time efficiency, quality
- collaboration: tasks created for others, comments, chat engagement
- impact: contribution score, hard tasks, activity days

Compute total = 0.30*performance + 0.25*delivery + 0.25*collaboration + 0.20*impact (round to int).

Return ONLY:
{{
  "members": [
    {{
      "user_id": <int>,
      "employee_id": <int>,
      "scores": {{
        "performance": <0-100>,
        "delivery": <0-100>,
        "collaboration": <0-100>,
        "impact": <0-100>
      }},
      "total": <0-100>
    }}
  ]
}}"""

    try:
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1200,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        raw = response.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        result = json.loads(raw)
        uid_to_name = {m["user_id"]: m.get("full_name", "Unknown") for m in members_data}
        for member in result.get("members", []):
            member["full_name"] = uid_to_name.get(member["user_id"], "Unknown")
        members_sorted = sorted(result.get("members", []), key=lambda x: x["total"], reverse=True)
        return members_sorted
    except Exception as e:
        logger.warning(f"Claude API unavailable ({e}), using algorithmic promotion analysis")
        return _algorithmic(members_data)
