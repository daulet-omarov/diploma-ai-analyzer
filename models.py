from pydantic import BaseModel
from typing import Optional


class AssigneeRequest(BaseModel):
    board_id: int
    task_title: str
    task_description: str = ""
    priority: str = "medium"   # low | medium | high
    difficulty: str = "medium" # easy | medium | hard


class CandidateScore(BaseModel):
    employee_id: int
    user_id: int
    full_name: str
    email: str
    photo: str
    rank: int
    composite_score: float
    skill_match: float
    workload_score: float
    performance_score: float
    availability_score: float
    growth_score: float
    reasoning: str
    data_summary: dict


class AssigneeResponse(BaseModel):
    task_title: str
    board_id: int
    candidates: list[CandidateScore]
    analysis_summary: str


class BoardAnalyticsRequest(BaseModel):
    board_id: int


class BoardAnalyticsResponse(BaseModel):
    board_id: int
    summary: str
    insights: list[str]
    recommendations: list[str]
    stats: dict


class BurnoutAlert(BaseModel):
    id: str
    employee_id: int
    user_id: int
    full_name: str
    risk_level: str  # low | medium | high | critical
    risk_score: float
    signals: list[str]
    interventions: list[str]


class BurnoutResponse(BaseModel):
    board_id: int
    alerts: list[BurnoutAlert]


class PromotionScores(BaseModel):
    performance: int
    delivery: int
    collaboration: int
    impact: int


class PromotionCandidate(BaseModel):
    id: str
    employee_id: int
    user_id: int
    full_name: str
    scores: PromotionScores
    total: int


class PromotionResponse(BaseModel):
    board_id: int
    candidates: list[PromotionCandidate]


class TimeEstimateRequest(BaseModel):
    task_id: int


class TimeEstimateResponse(BaseModel):
    task_id: int
    task_title: str
    estimated_hours: float
    estimated_label: str
    explanation: str
    confidence: str  # high | medium | low
    source: str      # claude | algorithmic
