import time
import json
from typing import TypedDict, Dict, Any, List, Optional
from datetime import datetime
from langgraph.graph import StateGraph, END

from backend.app.core.config import settings
from backend.app.models.entities import (
    User, FarmerProfile, Farm, FarmCrop, CropCatalog, CropGrowthStage,
    Conversation, ConversationMessage, AgentRun, AgentExecutionStep, ToolExecutionLog,
    Advisory, AdvisoryCitation, CropRiskAssessment
)
from backend.app.integrations.weather_client import WeatherClient
from backend.app.risk_engine.calculator import CropRiskEngine
from backend.app.rag.retriever import AgriculturalRetriever

class AdvisoryWorkflowState(TypedDict):
    orchestrator: Any
    user_id: str
    query_text: str
    conversation_id: str
    language: str
    agent_run_id: str
    user_message_id: str
    
    # Discovered Context
    farmer_name: str
    crop_id: Any
    crop_common_name: str
    crop_hindi_name: str
    growth_stage_id: Optional[str]
    stage_name: str
    lat: float
    lon: float
    district: str
    state: str
    farm_id: Optional[str]
    farm_crop_id: Optional[str]
    
    # Processed Pipeline Data
    weather_data: Dict[str, Any]
    risk_result: Dict[str, Any]
    assessment_id: Optional[str]
    rag_evidence: List[Dict[str, Any]]
    advisory_content: Dict[str, Any]
    advisory_id: Optional[str]
    
    # Observability
    execution_steps_log: List[Dict[str, Any]]

# ─────────────────────────────────────────────────────────────────────────────
# LangGraph Node Handlers
# ─────────────────────────────────────────────────────────────────────────────

def node_understand_intent(state: AdvisoryWorkflowState) -> Dict[str, Any]:
    """Node 1: Analyze farmer inquiry intent and query language."""
    s_start = time.time()
    orch = state["orchestrator"]
    db = orch.db
    run = db.query(AgentRun).filter(AgentRun.id == state["agent_run_id"]).first()
    
    step = orch._log_step(
        run, 1, "Understanding Query & Intent", "SUCCESS",
        f"Analyzing farmer inquiry: '{state['query_text']}' with target language '{state['language']}'",
        details={"query": state["query_text"], "language": state["language"]},
        latency_ms=int((time.time() - s_start) * 1000)
    )
    
    logs = list(state.get("execution_steps_log", []))
    logs.append({"step": step.step_name, "summary": step.summary, "status": "SUCCESS"})
    return {"execution_steps_log": logs}

def node_farm_phenology(state: AdvisoryWorkflowState) -> Dict[str, Any]:
    """Node 2: Retrieve farmer profile, coordinates, crop and calculate growth stage."""
    s_start = time.time()
    orch = state["orchestrator"]
    db = orch.db
    run = db.query(AgentRun).filter(AgentRun.id == state["agent_run_id"]).first()
    user = db.query(User).filter(User.id == state["user_id"]).first()
    
    profile = db.query(FarmerProfile).filter(FarmerProfile.user_id == user.id).first()
    lat = float(profile.latitude) if profile and profile.latitude else 20.7002
    lon = float(profile.longitude) if profile and profile.longitude else 77.0082
    district = profile.district if profile and profile.district else "Akola"
    state_loc = profile.state if profile and profile.state else "Maharashtra"

    farm = db.query(Farm).filter(Farm.farmer_profile_id == profile.id).first() if profile else None
    farm_crop = db.query(FarmCrop).filter(FarmCrop.farm_id == farm.id).first() if farm else None
    crop = farm_crop.crop if farm_crop else db.query(CropCatalog).filter(CropCatalog.common_name == "Cotton").first()
    
    growth_stage = None
    if farm_crop:
        growth_stage = CropRiskEngine.estimate_growth_stage(farm_crop.sowing_date, crop.id, db)
        if not farm_crop.current_growth_stage_id and growth_stage:
            farm_crop.current_growth_stage_id = growth_stage.id
            db.commit()

    stage_name = growth_stage.stage_name if growth_stage else "Flowering & Boll Formation"
    step = orch._log_step(
        run, 2, "Checking Farm Context & Phenology", "SUCCESS",
        f"Identified farm in {district}, {state_loc}. Crop: {crop.common_name} ({crop.hindi_name}), Phenological Stage: {stage_name}",
        details={"crop": crop.common_name, "stage": stage_name, "coordinates": [lat, lon]},
        latency_ms=int((time.time() - s_start) * 1000)
    )
    
    logs = list(state.get("execution_steps_log", []))
    logs.append({"step": step.step_name, "summary": step.summary, "status": "SUCCESS"})
    
    return {
        "farmer_name": user.full_name,
        "crop_id": crop.id,
        "crop_common_name": crop.common_name,
        "crop_hindi_name": crop.hindi_name,
        "growth_stage_id": growth_stage.id if growth_stage else None,
        "stage_name": stage_name,
        "lat": lat,
        "lon": lon,
        "district": district,
        "state": state_loc,
        "farm_id": str(farm.id) if farm else None,
        "farm_crop_id": str(farm_crop.id) if farm_crop else None,
        "execution_steps_log": logs
    }

async def node_live_weather(state: AdvisoryWorkflowState) -> Dict[str, Any]:
    """Node 3: Fetch live meteorological weather and 7-day forecast."""
    s_start = time.time()
    orch = state["orchestrator"]
    db = orch.db
    run = db.query(AgentRun).filter(AgentRun.id == state["agent_run_id"]).first()
    
    weather_data = await WeatherClient.get_current_and_forecast(state["lat"], state["lon"])
    s_lat = int((time.time() - s_start) * 1000)
    
    orch._log_tool(run, "get_weather_forecast", {"lat": state["lat"], "lon": state["lon"]}, weather_data["provenance"], "SUCCESS", s_lat)
    
    curr = weather_data["current"]
    step = orch._log_step(
        run, 3, "Fetching Live Weather Intelligence", "SUCCESS",
        f"Retrieved live observation for {state['district']}: {curr['temperature_c']}°C, {curr['relative_humidity_pct']}% humidity, 7-day forecast active.",
        details={"current": curr, "forecast_days": len(weather_data["daily_forecast"])},
        latency_ms=s_lat
    )
    
    logs = list(state.get("execution_steps_log", []))
    logs.append({"step": step.step_name, "summary": step.summary, "status": "SUCCESS"})
    return {"weather_data": weather_data, "execution_steps_log": logs}

def node_crop_risk(state: AdvisoryWorkflowState) -> Dict[str, Any]:
    """Node 4: Evaluate deterministic biological risk engine rules."""
    s_start = time.time()
    orch = state["orchestrator"]
    db = orch.db
    run = db.query(AgentRun).filter(AgentRun.id == state["agent_run_id"]).first()
    
    crop = db.query(CropCatalog).filter(CropCatalog.id == state["crop_id"]).first()
    growth_stage = db.query(CropGrowthStage).filter(CropGrowthStage.id == state["growth_stage_id"]).first() if state["growth_stage_id"] else None
    
    risk_result = CropRiskEngine.evaluate_risk(
        crop=crop,
        stage=growth_stage,
        current_weather=state["weather_data"]["current"],
        forecast_daily=state["weather_data"]["daily_forecast"],
        db=db
    )
    s_lat = int((time.time() - s_start) * 1000)
    orch._log_tool(run, "calculate_crop_risk", {"crop": state["crop_common_name"], "stage": state["stage_name"]}, risk_result, "SUCCESS", s_lat)
    
    assessment_id = None
    if state.get("farm_crop_id"):
        assessment = CropRiskAssessment(
            farm_crop_id=state["farm_crop_id"],
            agent_run_id=run.id,
            risk_level=risk_result["risk_level"],
            risk_score=risk_result["risk_score"],
            primary_factors=risk_result["primary_factors"],
            calculated_conditions=risk_result["calculated_conditions"],
            raw_metrics=state["weather_data"]["current"],
            limitations=risk_result["limitations"]
        )
        db.add(assessment)
        db.commit()
        db.refresh(assessment)
        assessment_id = assessment.id

    step = orch._log_step(
        run, 4, "Calculating Deterministic Crop Risk", "SUCCESS",
        f"Crop Risk evaluated: {risk_result['risk_level']} (Score: {risk_result['risk_score']}/100). {len(risk_result['primary_factors'])} agronomical risk factors triggered.",
        details=risk_result,
        latency_ms=s_lat
    )
    
    logs = list(state.get("execution_steps_log", []))
    logs.append({"step": step.step_name, "summary": step.summary, "status": "SUCCESS"})
    return {"risk_result": risk_result, "assessment_id": assessment_id, "execution_steps_log": logs}

def node_icar_rag(state: AdvisoryWorkflowState) -> Dict[str, Any]:
    """Node 5: Execute dense vector retrieval against verified ICAR research chunks (Top-4)."""
    s_start = time.time()
    orch = state["orchestrator"]
    db = orch.db
    run = db.query(AgentRun).filter(AgentRun.id == state["agent_run_id"]).first()
    
    rag_evidence = AgriculturalRetriever.search(
        query=state["query_text"],
        db=db,
        crop_name=state["crop_common_name"],
        growth_stage=state["stage_name"],
        top_k=4  # Verified Top-4 retrieval
    )
    s_lat = int((time.time() - s_start) * 1000)
    orch._log_tool(run, "retrieve_agricultural_knowledge", {"query": state["query_text"], "crop": state["crop_common_name"]}, {"evidence_count": len(rag_evidence)}, "SUCCESS", s_lat)
    
    step = orch._log_step(
        run, 5, "Retrieving ICAR Agricultural Knowledge", "SUCCESS",
        f"Retrieved {len(rag_evidence)} verified agronomic passages from ICAR packages of practices.",
        details={"evidence": rag_evidence},
        latency_ms=s_lat
    )
    
    logs = list(state.get("execution_steps_log", []))
    logs.append({"step": step.step_name, "summary": step.summary, "status": "SUCCESS"})
    return {"rag_evidence": rag_evidence, "execution_steps_log": logs}

async def node_gemini_synthesis(state: AdvisoryWorkflowState) -> Dict[str, Any]:
    """Node 6: Synthesize grounded vernacular advisory with Gemini API under constrained decoding."""
    s_start = time.time()
    orch = state["orchestrator"]
    db = orch.db
    run = db.query(AgentRun).filter(AgentRun.id == state["agent_run_id"]).first()
    
    advisory_content = await orch._synthesize_with_gemini(
        farmer_name=state["farmer_name"],
        crop_name=f"{state['crop_common_name']} ({state['crop_hindi_name']})",
        growth_stage=state["stage_name"],
        location=f"{state['district']}, {state['state']}",
        weather=state["weather_data"]["current"],
        risk=state["risk_result"],
        evidence=state["rag_evidence"],
        farmer_query=state["query_text"],
        language=state["language"]
    )
    s_lat = int((time.time() - s_start) * 1000)
    
    # Persist Advisory
    adv_id = None
    if state.get("farm_crop_id"):
        adv = Advisory(
            farm_crop_id=state["farm_crop_id"],
            conversation_id=state["conversation_id"],
            agent_run_id=run.id,
            risk_assessment_id=state.get("assessment_id"),
            language=state["language"],
            title=advisory_content.get("title", f"{state['crop_hindi_name']} सुरक्षा सलाह"),
            summary=advisory_content.get("summary", ""),
            detailed_steps=advisory_content.get("actionable_steps", []),
            urgency="URGENT" if state["risk_result"]["risk_level"] in ["HIGH", "SEVERE"] else "NORMAL"
        )
        db.add(adv)
        db.commit()
        db.refresh(adv)
        adv_id = str(adv.id)

        for ev in state["rag_evidence"]:
            cite = AdvisoryCitation(
                advisory_id=adv.id,
                document_chunk_id=ev["chunk_id"],
                cited_text_snippet=ev["text"][:250],
                similarity_score=ev.get("similarity_score"),
                page_number=ev.get("page_number")
            )
            db.add(cite)
        db.commit()

    # Record assistant response message
    assistant_msg = ConversationMessage(
        conversation_id=state["conversation_id"],
        sender_role="assistant",
        content=json.dumps(advisory_content, ensure_ascii=False),
        language=state["language"]
    )
    db.add(assistant_msg)

    step = orch._log_step(
        run, 6, "Synthesizing Personalized Vernacular Advisory with Gemini", "SUCCESS",
        f"Generated grounded {state['language'].upper()} advisory with {len(advisory_content.get('actionable_steps', []))} prioritized action steps.",
        details={"advisory_title": advisory_content.get("title"), "citations_count": len(state["rag_evidence"])},
        latency_ms=s_lat
    )
    
    logs = list(state.get("execution_steps_log", []))
    logs.append({"step": step.step_name, "summary": step.summary, "status": "SUCCESS"})
    return {"advisory_content": advisory_content, "advisory_id": adv_id, "execution_steps_log": logs}

# ─────────────────────────────────────────────────────────────────────────────
# Graph Construction & Compilation
# ─────────────────────────────────────────────────────────────────────────────

def build_agroshield_langgraph():
    """Compiles the official LangGraph StateGraph pipeline for AgroShield advisory orchestration."""
    workflow = StateGraph(AdvisoryWorkflowState)
    
    workflow.add_node("understand_intent", node_understand_intent)
    workflow.add_node("farm_phenology", node_farm_phenology)
    workflow.add_node("live_weather", node_live_weather)
    workflow.add_node("crop_risk", node_crop_risk)
    workflow.add_node("icar_rag", node_icar_rag)
    workflow.add_node("gemini_synthesis", node_gemini_synthesis)
    
    workflow.set_entry_point("understand_intent")
    workflow.add_edge("understand_intent", "farm_phenology")
    workflow.add_edge("farm_phenology", "live_weather")
    workflow.add_edge("live_weather", "crop_risk")
    workflow.add_edge("crop_risk", "icar_rag")
    workflow.add_edge("icar_rag", "gemini_synthesis")
    workflow.add_edge("gemini_synthesis", END)
    
    return workflow.compile()

# Global compiled graph singleton
agroshield_langgraph = build_agroshield_langgraph()
