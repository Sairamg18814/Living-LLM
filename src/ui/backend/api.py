"""
FastAPI Backend for Living-LLM Real-time Monitoring Interface.
Provides comprehensive API endpoints for monitoring training, evolution, and web learning.
"""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import json
import os
import psutil
import GPUtil
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
import uvicorn
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Boolean, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.sql import func

from ..websocket.connection_manager import ConnectionManager
from ...core.model.transformer import LivingLLMModel, LivingLLMConfig
from ...evolution.genetic.architecture_evolution import ArchitectureEvolutionManager
from ...web_learning.scraping.intelligent_scraper import IntelligentScraper, ScrapingConfig
from ...training.metrics.training_monitor import TrainingMonitor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Database setup
DATABASE_URL = "sqlite:///./living_llm_monitoring.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


# Database Models
class TrainingSession(Base):
    __tablename__ = "training_sessions"
    
    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String, unique=True, index=True)
    model_config = Column(Text)
    start_time = Column(DateTime, default=func.now())
    end_time = Column(DateTime, nullable=True)
    status = Column(String, default="active")
    total_steps = Column(Integer, default=0)
    current_loss = Column(Float, nullable=True)
    best_loss = Column(Float, nullable=True)
    learning_rate = Column(Float, nullable=True)
    
class EvolutionRecord(Base):
    __tablename__ = "evolution_records"
    
    id = Column(Integer, primary_key=True, index=True)
    generation = Column(Integer)
    best_fitness = Column(Float)
    mean_fitness = Column(Float)
    best_config = Column(Text)
    diversity_score = Column(Float, nullable=True)
    timestamp = Column(DateTime, default=func.now())

class WebLearningRecord(Base):
    __tablename__ = "web_learning_records"
    
    id = Column(Integer, primary_key=True, index=True)
    url = Column(String)
    quality_score = Column(Float)
    content_length = Column(Integer)
    domain = Column(String)
    processing_time = Column(Float)
    timestamp = Column(DateTime, default=func.now())

class SystemMetrics(Base):
    __tablename__ = "system_metrics"
    
    id = Column(Integer, primary_key=True, index=True)
    cpu_usage = Column(Float)
    memory_usage = Column(Float)
    gpu_usage = Column(Float, nullable=True)
    gpu_memory = Column(Float, nullable=True)
    disk_usage = Column(Float)
    network_io = Column(Float, nullable=True)
    timestamp = Column(DateTime, default=func.now())

# Create tables
Base.metadata.create_all(bind=engine)


# Pydantic Models
class TrainingMetrics(BaseModel):
    step: int
    loss: float
    learning_rate: float
    perplexity: float
    throughput: float
    gpu_utilization: float
    memory_usage: float
    timestamp: datetime

class ModelInfo(BaseModel):
    total_parameters: int
    trainable_parameters: int
    model_size_mb: float
    architecture_hash: str
    config: Dict[str, Any]

class EvolutionStatus(BaseModel):
    generation: int
    population_size: int
    best_fitness: float
    mean_fitness: float
    diversity_score: float
    best_config: Dict[str, Any]
    evolution_history: List[Dict[str, Any]]

class WebLearningStatus(BaseModel):
    total_pages_scraped: int
    pages_processed_today: int
    average_quality_score: float
    active_domains: List[str]
    recent_content: List[Dict[str, Any]]
    scraping_rate: float

class SystemStatus(BaseModel):
    cpu_usage: float
    memory_usage: float
    gpu_usage: Optional[float] = None
    gpu_memory: Optional[float] = None
    disk_usage: float
    uptime: float
    active_processes: int


# FastAPI App
app = FastAPI(
    title="Living-LLM Monitoring API",
    description="Comprehensive monitoring and control API for Living-LLM system",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# WebSocket connection manager
connection_manager = ConnectionManager()

# Global state variables
current_model: Optional[LivingLLMModel] = None
training_monitor: Optional[TrainingMonitor] = None
evolution_manager: Optional[ArchitectureEvolutionManager] = None
web_scraper: Optional[IntelligentScraper] = None
system_start_time = datetime.now()


# Dependency to get DB session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# Utility functions
def get_system_metrics() -> SystemStatus:
    """Get current system metrics."""
    # CPU and Memory
    cpu_usage = psutil.cpu_percent(interval=1)
    memory = psutil.virtual_memory()
    disk = psutil.disk_usage('/')
    
    # GPU metrics
    gpu_usage = None
    gpu_memory = None
    try:
        gpus = GPUtil.getGPUs()
        if gpus:
            gpu = gpus[0]  # Use first GPU
            gpu_usage = gpu.load * 100
            gpu_memory = gpu.memoryUtil * 100
    except:
        pass
    
    # Uptime
    uptime = (datetime.now() - system_start_time).total_seconds()
    
    return SystemStatus(
        cpu_usage=cpu_usage,
        memory_usage=memory.percent,
        gpu_usage=gpu_usage,
        gpu_memory=gpu_memory,
        disk_usage=disk.percent,
        uptime=uptime,
        active_processes=len(psutil.pids())
    )


def store_system_metrics(db: Session, metrics: SystemStatus):
    """Store system metrics in database."""
    db_metrics = SystemMetrics(
        cpu_usage=metrics.cpu_usage,
        memory_usage=metrics.memory_usage,
        gpu_usage=metrics.gpu_usage,
        gpu_memory=metrics.gpu_memory,
        disk_usage=metrics.disk_usage,
        network_io=0.0  # TODO: Implement network I/O tracking
    )
    db.add(db_metrics)
    db.commit()


# API Routes

@app.get("/")
async def root():
    return {"message": "Living-LLM Monitoring API", "status": "active", "version": "1.0.0"}


@app.get("/api/status", response_model=Dict[str, Any])
async def get_system_status(db: Session = next(get_db())):
    """Get overall system status."""
    system_metrics = get_system_metrics()
    
    # Store metrics in database
    store_system_metrics(db, system_metrics)
    
    # Get training status
    training_active = training_monitor is not None and training_monitor.is_training()
    
    # Get evolution status
    evolution_active = evolution_manager is not None
    
    # Get web learning status
    web_learning_active = web_scraper is not None
    
    return {
        "system_metrics": system_metrics.dict(),
        "training_active": training_active,
        "evolution_active": evolution_active,
        "web_learning_active": web_learning_active,
        "model_loaded": current_model is not None,
        "timestamp": datetime.now().isoformat()
    }


@app.get("/api/model/info", response_model=ModelInfo)
async def get_model_info():
    """Get information about the current model."""
    if current_model is None:
        raise HTTPException(status_code=404, detail="No model loaded")
    
    total_params = sum(p.numel() for p in current_model.parameters())
    trainable_params = sum(p.numel() for p in current_model.parameters() if p.requires_grad)
    model_size_mb = total_params * 4 / (1024 ** 2)  # Assuming fp32
    
    # Create architecture hash
    import hashlib
    config_str = json.dumps(current_model.config.__dict__, sort_keys=True)
    arch_hash = hashlib.sha256(config_str.encode()).hexdigest()[:16]
    
    return ModelInfo(
        total_parameters=total_params,
        trainable_parameters=trainable_params,
        model_size_mb=model_size_mb,
        architecture_hash=arch_hash,
        config=current_model.config.__dict__
    )


@app.get("/api/training/metrics", response_model=List[TrainingMetrics])
async def get_training_metrics(hours: int = 24, db: Session = next(get_db())):
    """Get training metrics for the specified time period."""
    if training_monitor is None:
        return []
    
    # Get metrics from training monitor
    metrics = training_monitor.get_recent_metrics(hours * 3600)  # Convert to seconds
    
    return [
        TrainingMetrics(
            step=m['step'],
            loss=m['loss'],
            learning_rate=m['learning_rate'],
            perplexity=m.get('perplexity', 0.0),
            throughput=m.get('throughput', 0.0),
            gpu_utilization=m.get('gpu_utilization', 0.0),
            memory_usage=m.get('memory_usage', 0.0),
            timestamp=datetime.fromisoformat(m['timestamp'])
        ) for m in metrics
    ]


@app.get("/api/evolution/status", response_model=EvolutionStatus)
async def get_evolution_status():
    """Get current evolution status."""
    if evolution_manager is None:
        raise HTTPException(status_code=404, detail="Evolution manager not initialized")
    
    stats = evolution_manager.get_evolution_stats()
    
    return EvolutionStatus(
        generation=stats.get('generation', 0),
        population_size=stats.get('population_size', 0),
        best_fitness=stats.get('best_fitness', 0.0),
        mean_fitness=stats.get('mean_fitness', 0.0),
        diversity_score=stats.get('diversity', {}).get('total_diversity', 0.0),
        best_config=stats.get('best_config', {}),
        evolution_history=evolution_manager.evolution.evolution_history[-10:]  # Last 10 generations
    )


@app.get("/api/web_learning/status", response_model=WebLearningStatus)
async def get_web_learning_status():
    """Get web learning status."""
    if web_scraper is None:
        raise HTTPException(status_code=404, detail="Web scraper not initialized")
    
    # Get recent content from database
    recent_content = web_scraper.get_training_batch(10)
    
    # Calculate stats
    total_pages = len(web_scraper.database.get_unprocessed_content(10000))  # Approximate
    today_start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    
    return WebLearningStatus(
        total_pages_scraped=total_pages,
        pages_processed_today=0,  # TODO: Implement
        average_quality_score=sum(c.quality_score for c in recent_content) / max(len(recent_content), 1),
        active_domains=list(set(c.source_domain for c in recent_content)),
        recent_content=[{
            'url': c.url,
            'title': c.title,
            'quality_score': c.quality_score,
            'timestamp': c.timestamp.isoformat()
        } for c in recent_content],
        scraping_rate=0.0  # TODO: Implement
    )


@app.post("/api/training/start")
async def start_training(background_tasks: BackgroundTasks):
    """Start model training."""
    global training_monitor
    
    if current_model is None:
        raise HTTPException(status_code=404, detail="No model loaded")
    
    if training_monitor and training_monitor.is_training():
        raise HTTPException(status_code=400, detail="Training already active")
    
    # Initialize training monitor
    training_monitor = TrainingMonitor(current_model)
    
    # Start training in background
    background_tasks.add_task(run_training_loop)
    
    return {"message": "Training started", "status": "success"}


@app.post("/api/training/stop")
async def stop_training():
    """Stop model training."""
    global training_monitor
    
    if training_monitor is None or not training_monitor.is_training():
        raise HTTPException(status_code=400, detail="Training not active")
    
    training_monitor.stop_training()
    
    return {"message": "Training stopped", "status": "success"}


@app.post("/api/evolution/trigger")
async def trigger_evolution():
    """Manually trigger evolution cycle."""
    if evolution_manager is None:
        raise HTTPException(status_code=404, detail="Evolution manager not initialized")
    
    # Trigger evolution with dummy metrics
    dummy_metrics = {
        'loss': 2.5,
        'perplexity': 15.0,
        'throughput': 200.0
    }
    
    new_config = evolution_manager.evolve_step(dummy_metrics)
    
    if new_config:
        return {"message": "Evolution triggered", "new_config": new_config.__dict__}
    else:
        return {"message": "Evolution not triggered", "reason": "Not time for evolution"}


@app.post("/api/web_learning/start")
async def start_web_learning(background_tasks: BackgroundTasks):
    """Start web learning process."""
    global web_scraper
    
    if web_scraper is not None:
        raise HTTPException(status_code=400, detail="Web learning already active")
    
    # Initialize web scraper
    scraping_config = ScrapingConfig()
    web_scraper = IntelligentScraper(scraping_config)
    
    # Start scraping in background
    background_tasks.add_task(run_web_learning_loop)
    
    return {"message": "Web learning started", "status": "success"}


@app.post("/api/web_learning/stop")
async def stop_web_learning():
    """Stop web learning process."""
    global web_scraper
    
    if web_scraper is None:
        raise HTTPException(status_code=400, detail="Web learning not active")
    
    await web_scraper.close()
    web_scraper = None
    
    return {"message": "Web learning stopped", "status": "success"}


@app.get("/api/logs/{component}")
async def get_logs(component: str, lines: int = 100):
    """Get logs for a specific component."""
    log_file = f"logs/{component}.log"
    
    if not os.path.exists(log_file):
        raise HTTPException(status_code=404, detail="Log file not found")
    
    try:
        with open(log_file, 'r') as f:
            log_lines = f.readlines()
            return {"logs": log_lines[-lines:]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading logs: {str(e)}")


# WebSocket endpoint for real-time updates
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await connection_manager.connect(websocket)
    try:
        while True:
            # Send periodic updates
            await asyncio.sleep(1)
            
            # Collect current data
            system_metrics = get_system_metrics()
            
            update_data = {
                "type": "system_update",
                "timestamp": datetime.now().isoformat(),
                "data": {
                    "system_metrics": system_metrics.dict(),
                    "training_active": training_monitor is not None and training_monitor.is_training(),
                    "evolution_active": evolution_manager is not None,
                    "web_learning_active": web_scraper is not None
                }
            }
            
            await connection_manager.send_json(websocket, update_data)
            
    except WebSocketDisconnect:
        connection_manager.disconnect(websocket)


# Background tasks
async def run_training_loop():
    """Background training loop."""
    global training_monitor
    
    if training_monitor is None:
        return
    
    try:
        while training_monitor.is_training():
            # Simulate training step
            await asyncio.sleep(1)
            
            # Get current metrics
            metrics = training_monitor.get_current_metrics()
            
            # Broadcast to WebSocket clients
            await connection_manager.broadcast({
                "type": "training_update",
                "timestamp": datetime.now().isoformat(),
                "data": metrics
            })
            
    except Exception as e:
        logger.error(f"Error in training loop: {e}")
    finally:
        training_monitor = None


async def run_web_learning_loop():
    """Background web learning loop."""
    global web_scraper
    
    if web_scraper is None:
        return
    
    try:
        async for content_batch in web_scraper.continuous_learning_cycle():
            # Process the content batch
            logger.info(f"Processed {len(content_batch)} web articles")
            
            # Broadcast to WebSocket clients
            await connection_manager.broadcast({
                "type": "web_learning_update",
                "timestamp": datetime.now().isoformat(),
                "data": {
                    "new_articles": len(content_batch),
                    "average_quality": sum(c.quality_score for c in content_batch) / len(content_batch)
                }
            })
            
    except Exception as e:
        logger.error(f"Error in web learning loop: {e}")
    finally:
        if web_scraper:
            await web_scraper.close()
        web_scraper = None


# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize system on startup."""
    logger.info("Starting Living-LLM Monitoring API")
    
    # Load default model if available
    try:
        config = LivingLLMConfig()
        global current_model
        current_model = LivingLLMModel(config)
        logger.info("Default model loaded")
    except Exception as e:
        logger.error(f"Failed to load default model: {e}")


# Shutdown event
@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("Shutting down Living-LLM Monitoring API")
    
    # Close web scraper if active
    global web_scraper
    if web_scraper:
        await web_scraper.close()
    
    # Stop training if active
    global training_monitor
    if training_monitor:
        training_monitor.stop_training()


if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )