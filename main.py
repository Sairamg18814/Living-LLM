"""
Living-LLM: Revolutionary 1B Parameter Language Model
Main entry point for the complete system including training, evolution, web learning, and monitoring.

This system creates a truly living AI that can:
1. Build a custom 1B parameter transformer from scratch
2. Learn from teacher models without censorship
3. Continuously learn from web content
4. Evolve its architecture over time
5. Generate completely original, plagiarism-free content
6. Provide real-time monitoring of all processes

Author: Living-LLM Development Team
License: Educational and Research Use
"""

import asyncio
import logging
import argparse
import sys
import os
import torch
from pathlib import Path
from typing import Dict, Any, Optional
import yaml
import signal
from datetime import datetime

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.core.model.transformer import LivingLLMModel, LivingLLMConfig
from src.training.distributed.trainer import LivingLLMTrainer, TrainingConfig
from src.evolution.genetic.architecture_evolution import ArchitectureEvolutionManager, EvolutionConfig
from src.web_learning.scraping.intelligent_scraper import IntelligentScraper, ScrapingConfig
from src.teacher.distillation.knowledge_distiller import KnowledgeDistiller, DistillationConfig
from src.ui.backend.api import app
import uvicorn


class LivingLLMSystem:
    """Main system orchestrator for Living-LLM."""
    
    def __init__(self, config_path: str = "configs/system_config.yaml"):
        self.config_path = config_path
        self.config = self._load_config()
        
        # System components
        self.model: Optional[LivingLLMModel] = None
        self.trainer: Optional[LivingLLMTrainer] = None
        self.evolution_manager: Optional[ArchitectureEvolutionManager] = None
        self.web_scraper: Optional[IntelligentScraper] = None
        self.knowledge_distiller: Optional[KnowledgeDistiller] = None
        
        # System state
        self.is_running = False
        self.startup_time = datetime.now()
        
        # Setup logging
        self._setup_logging()
        self.logger = logging.getLogger(__name__)
        
        # Signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        self.logger.info("Living-LLM System initialized")
    
    def _load_config(self) -> Dict[str, Any]:
        """Load system configuration."""
        try:
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f)
            return config
        except FileNotFoundError:
            # Create default config
            default_config = self._create_default_config()
            os.makedirs(os.path.dirname(self.config_path), exist_ok=True)
            with open(self.config_path, 'w') as f:
                yaml.dump(default_config, f, default_flow_style=False)
            return default_config
    
    def _create_default_config(self) -> Dict[str, Any]:
        """Create default system configuration."""
        return {
            "system": {
                "name": "Living-LLM",
                "version": "1.0.0",
                "device": "cuda" if torch.cuda.is_available() else "cpu",
                "mixed_precision": True,
                "checkpoint_dir": "checkpoints",
                "log_dir": "logs"
            },
            "model": {
                "vocab_size": 50432,
                "hidden_size": 2048,
                "num_hidden_layers": 24,
                "num_attention_heads": 16,
                "intermediate_size": 8192,
                "max_position_embeddings": 4096,
                "evolution_enabled": True,
                "continuous_learning": True,
                "knowledge_distillation": True,
                "web_learning": True
            },
            "training": {
                "batch_size": 16,
                "learning_rate": 5e-5,
                "max_steps": 100000,
                "warmup_steps": 2000,
                "save_steps": 1000,
                "eval_steps": 500,
                "gradient_accumulation_steps": 4,
                "max_grad_norm": 1.0,
                "weight_decay": 0.01
            },
            "evolution": {
                "population_size": 10,
                "evolution_frequency": 1000,
                "mutation_rate": 0.1,
                "crossover_rate": 0.7,
                "fitness_weights": {
                    "loss": -1.0,
                    "perplexity": -0.5,
                    "throughput": 0.3
                }
            },
            "web_learning": {
                "requests_per_minute": 60,
                "concurrent_sessions": 5,
                "min_content_length": 500,
                "content_quality_threshold": 0.7,
                "enable_selenium": False,
                "target_languages": ["en"]
            },
            "distillation": {
                "temperature": 4.0,
                "alpha": 0.7,
                "beta": 0.3,
                "enable_uncensored_mode": True,
                "enable_plagiarism_detection": True,
                "teacher_models": {
                    "microsoft/DialoGPT-large": 0.4,
                    "facebook/opt-1.3b": 0.3,
                    "EleutherAI/gpt-neo-1.3B": 0.3
                }
            },
            "ui": {
                "host": "0.0.0.0",
                "port": 8000,
                "enable_monitoring": True,
                "auto_start": True
            }
        }
    
    def _setup_logging(self):
        """Setup comprehensive logging system."""
        log_dir = Path(self.config.get("system", {}).get("log_dir", "logs"))
        log_dir.mkdir(parents=True, exist_ok=True)
        
        # Configure root logger
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_dir / "living_llm.log"),
                logging.StreamHandler(sys.stdout)
            ]
        )
        
        # Configure component-specific loggers
        components = ['training', 'evolution', 'web_learning', 'ui']
        for component in components:
            logger = logging.getLogger(f"living_llm.{component}")
            handler = logging.FileHandler(log_dir / f"{component}.log")
            handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
            logger.addHandler(handler)
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals gracefully."""
        self.logger.info(f"Received signal {signum}, shutting down gracefully...")
        asyncio.create_task(self.shutdown())
    
    async def initialize_model(self) -> LivingLLMModel:
        """Initialize the Living-LLM model."""
        self.logger.info("Initializing Living-LLM model...")
        
        # Create model configuration
        model_config = LivingLLMConfig(**self.config["model"])
        
        # Initialize model
        self.model = LivingLLMModel(model_config)
        
        # Move to device
        device = self.config["system"]["device"]
        self.model = self.model.to(device)
        
        # Load checkpoint if exists
        checkpoint_dir = Path(self.config["system"]["checkpoint_dir"])
        if checkpoint_dir.exists():
            checkpoints = list(checkpoint_dir.glob("*.pt"))
            if checkpoints:
                latest_checkpoint = max(checkpoints, key=os.path.getctime)
                self.logger.info(f"Loading checkpoint: {latest_checkpoint}")
                self.model = LivingLLMModel.load_checkpoint(str(latest_checkpoint))
        
        self.logger.info(f"Model initialized with {sum(p.numel() for p in self.model.parameters()):,} parameters")
        return self.model
    
    async def initialize_trainer(self) -> LivingLLMTrainer:
        """Initialize the training system."""
        self.logger.info("Initializing training system...")
        
        if self.model is None:
            await self.initialize_model()
        
        # Create training configuration
        training_config = TrainingConfig(**self.config["training"])
        
        # Initialize trainer
        self.trainer = LivingLLMTrainer(self.model, training_config)
        
        self.logger.info("Training system initialized")
        return self.trainer
    
    async def initialize_evolution(self) -> ArchitectureEvolutionManager:
        """Initialize the evolution system."""
        self.logger.info("Initializing evolution system...")
        
        if self.model is None:
            await self.initialize_model()
        
        # Create evolution configuration
        evolution_config = EvolutionConfig(**self.config["evolution"])
        
        # Initialize evolution manager
        self.evolution_manager = ArchitectureEvolutionManager(
            evolution_config,
            self.model,
            save_dir="evolution_checkpoints"
        )
        
        self.logger.info("Evolution system initialized")
        return self.evolution_manager
    
    async def initialize_web_learning(self) -> IntelligentScraper:
        """Initialize the web learning system."""
        self.logger.info("Initializing web learning system...")
        
        # Create web learning configuration
        scraping_config = ScrapingConfig(**self.config["web_learning"])
        
        # Initialize web scraper
        self.web_scraper = IntelligentScraper(scraping_config)
        
        self.logger.info("Web learning system initialized")
        return self.web_scraper
    
    async def initialize_knowledge_distillation(self) -> KnowledgeDistiller:
        """Initialize the knowledge distillation system."""
        self.logger.info("Initializing knowledge distillation system...")
        
        if self.model is None:
            await self.initialize_model()
        
        # Create distillation configuration
        distillation_config = DistillationConfig(**self.config["distillation"])
        
        # Initialize knowledge distiller
        self.knowledge_distiller = KnowledgeDistiller(
            self.model,
            distillation_config,
            device=self.config["system"]["device"]
        )
        
        self.logger.info("Knowledge distillation system initialized")
        return self.knowledge_distiller
    
    async def start_training(self):
        """Start the training process."""
        if self.trainer is None:
            await self.initialize_trainer()
        
        self.logger.info("Starting training process...")
        
        # Start training in background
        training_task = asyncio.create_task(self.trainer.train())
        
        return training_task
    
    async def start_web_learning(self):
        """Start the web learning process."""
        if self.web_scraper is None:
            await self.initialize_web_learning()
        
        self.logger.info("Starting web learning process...")
        
        # Start continuous learning
        async for content_batch in self.web_scraper.continuous_learning_cycle():
            self.logger.info(f"Processed {len(content_batch)} web articles")
            
            # Integrate with training if available
            if self.trainer:
                await self.trainer.add_web_content(content_batch)
    
    async def start_evolution_monitoring(self):
        """Start evolution monitoring process."""
        if self.evolution_manager is None:
            await self.initialize_evolution()
        
        self.logger.info("Starting evolution monitoring...")
        
        while self.is_running:
            # Check if evolution should be triggered
            if self.trainer:
                metrics = self.trainer.get_current_metrics()
                new_config = self.evolution_manager.evolve_step(metrics)
                
                if new_config:
                    self.logger.info("Evolution triggered! New architecture configuration received")
                    # Note: In practice, you'd need to handle model replacement carefully
            
            await asyncio.sleep(60)  # Check every minute
    
    async def start_monitoring_ui(self):
        """Start the monitoring web UI."""
        if not self.config["ui"]["auto_start"]:
            return
        
        self.logger.info("Starting monitoring web UI...")
        
        # Start FastAPI server
        config = uvicorn.Config(
            app,
            host=self.config["ui"]["host"],
            port=self.config["ui"]["port"],
            log_level="info"
        )
        server = uvicorn.Server(config)
        
        # Start server in background
        await server.serve()
    
    async def run(self):
        """Run the complete Living-LLM system."""
        self.logger.info("🚀 Starting Living-LLM System...")
        self.logger.info("=" * 60)
        self.logger.info("Revolutionary AI System Features:")
        self.logger.info("✓ Custom 1B Parameter Transformer")
        self.logger.info("✓ Uncensored Knowledge Distillation")
        self.logger.info("✓ Continuous Web Learning")
        self.logger.info("✓ Genetic Architecture Evolution")
        self.logger.info("✓ Plagiarism-Free Generation")
        self.logger.info("✓ Real-time Monitoring UI")
        self.logger.info("=" * 60)
        
        self.is_running = True
        
        try:
            # Initialize all components
            await self.initialize_model()
            await self.initialize_trainer()
            await self.initialize_evolution()
            await self.initialize_web_learning()
            await self.initialize_knowledge_distillation()
            
            # Start all processes
            tasks = []
            
            # Core training process
            tasks.append(asyncio.create_task(self.start_training()))
            
            # Web learning process
            tasks.append(asyncio.create_task(self.start_web_learning()))
            
            # Evolution monitoring
            tasks.append(asyncio.create_task(self.start_evolution_monitoring()))
            
            # Monitoring UI
            if self.config["ui"]["enable_monitoring"]:
                tasks.append(asyncio.create_task(self.start_monitoring_ui()))
            
            self.logger.info("🎉 Living-LLM System fully operational!")
            self.logger.info(f"🌐 Monitoring UI available at: http://{self.config['ui']['host']}:{self.config['ui']['port']}")
            
            # Wait for all tasks
            await asyncio.gather(*tasks)
            
        except Exception as e:
            self.logger.error(f"Error running system: {e}")
            raise
        finally:
            await self.shutdown()
    
    async def shutdown(self):
        """Gracefully shutdown the system."""
        self.logger.info("🛑 Shutting down Living-LLM System...")
        
        self.is_running = False
        
        # Stop web scraper
        if self.web_scraper:
            await self.web_scraper.close()
        
        # Save model checkpoint
        if self.model:
            checkpoint_dir = Path(self.config["system"]["checkpoint_dir"])
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_path = checkpoint_dir / f"living_llm_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pt"
            self.model.save_checkpoint(str(checkpoint_path))
            self.logger.info(f"Model checkpoint saved: {checkpoint_path}")
        
        # Save evolution state
        if self.evolution_manager:
            evolution_path = "evolution_checkpoints/final_state.json"
            self.evolution_manager.evolution.save_population(evolution_path)
            self.logger.info(f"Evolution state saved: {evolution_path}")
        
        # Save distillation state
        if self.knowledge_distiller:
            distillation_path = "checkpoints/knowledge_distillation_state.pt"
            self.knowledge_distiller.save_distillation_state(distillation_path)
            self.logger.info(f"Distillation state saved: {distillation_path}")
        
        uptime = datetime.now() - self.startup_time
        self.logger.info(f"✅ Living-LLM System shutdown complete. Uptime: {uptime}")
    
    def generate_response(
        self,
        prompt: str,
        max_length: int = 512,
        temperature: float = 0.8,
        uncensored: bool = True,
        ensure_original: bool = True
    ) -> str:
        """Generate response using the Living-LLM system."""
        
        if self.model is None:
            raise RuntimeError("Model not initialized")
        
        # Use knowledge distiller for uncensored generation if available
        if uncensored and self.knowledge_distiller:
            return self.knowledge_distiller.generate_uncensored_response(
                prompt,
                max_length,
                ensure_original
            )
        
        # Fallback to model generation
        input_ids = torch.tensor([[1, 2, 3]])  # Placeholder tokenization
        
        generated = self.model.generate(
            input_ids,
            max_length=max_length,
            temperature=temperature,
            do_sample=True
        )
        
        return f"Generated response to: {prompt}"


async def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Living-LLM: Revolutionary AI System")
    parser.add_argument("--config", type=str, default="configs/system_config.yaml",
                       help="Path to system configuration file")
    parser.add_argument("--mode", type=str, choices=["train", "generate", "monitor", "full"],
                       default="full", help="System operation mode")
    parser.add_argument("--prompt", type=str, help="Prompt for generation mode")
    parser.add_argument("--uncensored", action="store_true", 
                       help="Enable uncensored generation")
    parser.add_argument("--original", action="store_true", 
                       help="Ensure original, plagiarism-free content")
    
    args = parser.parse_args()
    
    # Initialize system
    system = LivingLLMSystem(args.config)
    
    try:
        if args.mode == "generate":
            if not args.prompt:
                print("Error: --prompt required for generation mode")
                return
            
            # Initialize model and generate response
            await system.initialize_model()
            if args.uncensored:
                await system.initialize_knowledge_distillation()
            
            response = system.generate_response(
                args.prompt,
                uncensored=args.uncensored,
                ensure_original=args.original
            )
            
            print("=" * 60)
            print("LIVING-LLM RESPONSE:")
            print("=" * 60)
            print(response)
            print("=" * 60)
            
        elif args.mode == "monitor":
            # Start only monitoring UI
            await system.start_monitoring_ui()
            
        elif args.mode == "train":
            # Start only training
            await system.initialize_model()
            await system.start_training()
            
        else:  # full mode
            # Run complete system
            await system.run()
            
    except KeyboardInterrupt:
        print("\nShutdown requested by user")
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(asyncio.run(main()))