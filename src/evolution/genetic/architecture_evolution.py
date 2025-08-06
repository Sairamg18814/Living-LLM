"""
Genetic Algorithm for Neural Architecture Evolution in Living-LLM.
Enables the model to evolve its architecture during training.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import random
import json
from copy import deepcopy
import logging

from ...core.model.transformer import LivingLLMModel, LivingLLMConfig


@dataclass
class EvolutionConfig:
    """Configuration for genetic evolution of model architecture."""
    
    # Population parameters
    population_size: int = 10
    elite_size: int = 2
    tournament_size: int = 3
    
    # Mutation parameters
    mutation_rate: float = 0.1
    mutation_strength: float = 0.05
    
    # Crossover parameters
    crossover_rate: float = 0.7
    
    # Evolution cycles
    evolution_frequency: int = 1000  # Steps between evolution cycles
    max_generations: int = 100
    
    # Fitness criteria
    fitness_metrics: List[str] = None
    fitness_weights: Dict[str, float] = None
    
    # Architecture constraints
    min_layers: int = 12
    max_layers: int = 48
    min_hidden_size: int = 1024
    max_hidden_size: int = 4096
    min_heads: int = 8
    max_heads: int = 32
    
    def __post_init__(self):
        if self.fitness_metrics is None:
            self.fitness_metrics = ['loss', 'perplexity', 'throughput']
        if self.fitness_weights is None:
            self.fitness_weights = {'loss': -1.0, 'perplexity': -0.5, 'throughput': 0.3}


class Individual:
    """Represents a single individual in the genetic population."""
    
    def __init__(self, config: LivingLLMConfig, fitness: float = 0.0):
        self.config = config
        self.fitness = fitness
        self.age = 0
        self.performance_history = []
        self.mutations_history = []
        
    def mutate(self, mutation_rate: float, mutation_strength: float) -> 'Individual':
        """Create a mutated copy of this individual."""
        new_config = deepcopy(self.config)
        mutated = Individual(new_config)
        mutated.age = self.age + 1
        
        mutations = []
        
        # Mutate architecture parameters
        if random.random() < mutation_rate:
            # Mutate number of layers
            if random.random() < 0.3:
                delta = int(np.random.normal(0, 2))
                new_config.num_hidden_layers = max(12, min(48, new_config.num_hidden_layers + delta))
                mutations.append(f"layers: {self.config.num_hidden_layers} -> {new_config.num_hidden_layers}")
            
            # Mutate hidden size
            if random.random() < 0.3:
                multiplier = np.random.normal(1.0, mutation_strength)
                new_size = int(new_config.hidden_size * multiplier)
                new_size = (new_size // 64) * 64  # Keep multiple of 64
                new_config.hidden_size = max(1024, min(4096, new_size))
                mutations.append(f"hidden_size: {self.config.hidden_size} -> {new_config.hidden_size}")
            
            # Mutate attention heads
            if random.random() < 0.3:
                delta = random.choice([-2, -1, 1, 2])
                new_heads = max(8, min(32, new_config.num_attention_heads + delta))
                # Ensure heads divide hidden size
                while new_config.hidden_size % new_heads != 0:
                    new_heads += 1 if new_heads < 32 else -1
                new_config.num_attention_heads = new_heads
                mutations.append(f"attention_heads: {self.config.num_attention_heads} -> {new_config.num_attention_heads}")
            
            # Mutate intermediate size
            if random.random() < 0.2:
                ratio = np.random.normal(4.0, 0.5)
                new_config.intermediate_size = int(new_config.hidden_size * ratio)
                mutations.append(f"intermediate_size: {self.config.intermediate_size} -> {new_config.intermediate_size}")
            
            # Mutate dropout rates
            if random.random() < 0.2:
                new_config.hidden_dropout_prob = max(0.0, min(0.3, 
                    self.config.hidden_dropout_prob + np.random.normal(0, 0.02)))
                new_config.attention_probs_dropout_prob = max(0.0, min(0.3,
                    self.config.attention_probs_dropout_prob + np.random.normal(0, 0.02)))
                mutations.append(f"dropout: {self.config.hidden_dropout_prob:.3f} -> {new_config.hidden_dropout_prob:.3f}")
        
        mutated.mutations_history = self.mutations_history + [mutations]
        return mutated
    
    def crossover(self, other: 'Individual') -> Tuple['Individual', 'Individual']:
        """Create two offspring through crossover."""
        config1 = deepcopy(self.config)
        config2 = deepcopy(other.config)
        
        # Crossover architecture parameters
        if random.random() < 0.5:
            config1.num_hidden_layers, config2.num_hidden_layers = config2.num_hidden_layers, config1.num_hidden_layers
        
        if random.random() < 0.5:
            config1.hidden_size, config2.hidden_size = config2.hidden_size, config1.hidden_size
        
        if random.random() < 0.5:
            config1.num_attention_heads, config2.num_attention_heads = config2.num_attention_heads, config1.num_attention_heads
        
        if random.random() < 0.5:
            config1.intermediate_size, config2.intermediate_size = config2.intermediate_size, config1.intermediate_size
        
        # Ensure consistency
        self._ensure_config_consistency(config1)
        self._ensure_config_consistency(config2)
        
        offspring1 = Individual(config1)
        offspring2 = Individual(config2)
        
        return offspring1, offspring2
    
    def _ensure_config_consistency(self, config: LivingLLMConfig):
        """Ensure configuration parameters are consistent."""
        # Ensure hidden_size is divisible by num_attention_heads
        while config.hidden_size % config.num_attention_heads != 0:
            config.num_attention_heads -= 1
        
        # Ensure reasonable intermediate size
        if config.intermediate_size < config.hidden_size:
            config.intermediate_size = config.hidden_size * 4
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert individual to dictionary for serialization."""
        return {
            'config': self.config.__dict__,
            'fitness': self.fitness,
            'age': self.age,
            'performance_history': self.performance_history,
            'mutations_history': self.mutations_history
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Individual':
        """Create individual from dictionary."""
        config = LivingLLMConfig(**data['config'])
        individual = cls(config, data['fitness'])
        individual.age = data['age']
        individual.performance_history = data['performance_history']
        individual.mutations_history = data['mutations_history']
        return individual


class GeneticEvolution:
    """Genetic algorithm for evolving neural architecture."""
    
    def __init__(self, config: EvolutionConfig):
        self.config = config
        self.population = []
        self.generation = 0
        self.best_individual = None
        self.evolution_history = []
        
        self.logger = logging.getLogger(__name__)
        
        # Initialize population
        self._initialize_population()
    
    def _initialize_population(self):
        """Initialize the genetic population."""
        base_config = LivingLLMConfig()
        
        for _ in range(self.config.population_size):
            # Create varied initial configurations
            config = deepcopy(base_config)
            
            # Randomize architecture parameters within bounds
            config.num_hidden_layers = random.randint(self.config.min_layers, self.config.max_layers)
            config.hidden_size = random.choice([1024, 1536, 2048, 2560, 3072, 4096])
            config.num_attention_heads = random.choice([8, 12, 16, 20, 24, 32])
            
            # Ensure consistency
            while config.hidden_size % config.num_attention_heads != 0:
                config.num_attention_heads = random.choice([8, 12, 16, 20, 24, 32])
            
            config.intermediate_size = config.hidden_size * random.choice([3, 4, 5])
            config.hidden_dropout_prob = random.uniform(0.05, 0.15)
            config.attention_probs_dropout_prob = random.uniform(0.05, 0.15)
            
            individual = Individual(config)
            self.population.append(individual)
        
        self.logger.info(f"Initialized population with {len(self.population)} individuals")
    
    def evaluate_fitness(self, individual: Individual, metrics: Dict[str, float]) -> float:
        """Calculate fitness score for an individual."""
        fitness = 0.0
        
        for metric_name, weight in self.config.fitness_weights.items():
            if metric_name in metrics:
                fitness += weight * metrics[metric_name]
        
        # Add architectural efficiency bonus/penalty
        param_count = self._estimate_parameters(individual.config)
        if param_count > 1.2e9:  # Penalty for being too large
            fitness -= (param_count - 1.2e9) / 1e8
        elif param_count < 0.8e9:  # Penalty for being too small
            fitness -= (0.8e9 - param_count) / 1e8
        
        individual.fitness = fitness
        individual.performance_history.append(metrics)
        
        return fitness
    
    def _estimate_parameters(self, config: LivingLLMConfig) -> int:
        """Estimate number of parameters for a given configuration."""
        # Embedding parameters
        embed_params = config.vocab_size * config.hidden_size
        
        # Transformer layer parameters
        layer_params = (
            # Self-attention
            4 * config.hidden_size * config.hidden_size +  # Q, K, V, O projections
            # Feed-forward
            2 * config.hidden_size * config.intermediate_size +
            # Layer norms
            2 * config.hidden_size
        )
        
        total_params = embed_params + config.num_hidden_layers * layer_params
        return total_params
    
    def select_parents(self) -> List[Individual]:
        """Select parents using tournament selection."""
        parents = []
        
        for _ in range(2):  # Select two parents
            tournament = random.sample(self.population, self.config.tournament_size)
            winner = max(tournament, key=lambda x: x.fitness)
            parents.append(winner)
        
        return parents
    
    def evolve_generation(self) -> List[Individual]:
        """Evolve one generation of the population."""
        new_population = []
        
        # Keep elite individuals
        elite = sorted(self.population, key=lambda x: x.fitness, reverse=True)[:self.config.elite_size]
        new_population.extend(elite)
        
        # Generate offspring
        while len(new_population) < self.config.population_size:
            parents = self.select_parents()
            
            if random.random() < self.config.crossover_rate:
                # Crossover
                offspring1, offspring2 = parents[0].crossover(parents[1])
            else:
                # No crossover, just copy parents
                offspring1, offspring2 = deepcopy(parents[0]), deepcopy(parents[1])
            
            # Mutation
            if random.random() < self.config.mutation_rate:
                offspring1 = offspring1.mutate(self.config.mutation_rate, self.config.mutation_strength)
            if random.random() < self.config.mutation_rate:
                offspring2 = offspring2.mutate(self.config.mutation_rate, self.config.mutation_strength)
            
            new_population.extend([offspring1, offspring2])
        
        # Trim to population size
        self.population = new_population[:self.config.population_size]
        self.generation += 1
        
        # Update best individual
        current_best = max(self.population, key=lambda x: x.fitness)
        if self.best_individual is None or current_best.fitness > self.best_individual.fitness:
            self.best_individual = deepcopy(current_best)
        
        # Log evolution statistics
        fitnesses = [ind.fitness for ind in self.population]
        self.logger.info(f"Generation {self.generation}: "
                        f"Best={max(fitnesses):.4f}, "
                        f"Mean={np.mean(fitnesses):.4f}, "
                        f"Std={np.std(fitnesses):.4f}")
        
        # Store evolution history
        self.evolution_history.append({
            'generation': self.generation,
            'best_fitness': max(fitnesses),
            'mean_fitness': np.mean(fitnesses),
            'std_fitness': np.std(fitnesses),
            'best_config': self.best_individual.config.__dict__
        })
        
        return self.population
    
    def get_best_config(self) -> LivingLLMConfig:
        """Get the best configuration found so far."""
        if self.best_individual is not None:
            return self.best_individual.config
        return LivingLLMConfig()  # Return default if no evolution yet
    
    def save_population(self, path: str):
        """Save current population to file."""
        population_data = {
            'generation': self.generation,
            'population': [ind.to_dict() for ind in self.population],
            'best_individual': self.best_individual.to_dict() if self.best_individual else None,
            'evolution_history': self.evolution_history,
            'config': self.config.__dict__
        }
        
        with open(path, 'w') as f:
            json.dump(population_data, f, indent=2)
    
    def load_population(self, path: str):
        """Load population from file."""
        with open(path, 'r') as f:
            population_data = json.load(f)
        
        self.generation = population_data['generation']
        self.population = [Individual.from_dict(data) for data in population_data['population']]
        
        if population_data['best_individual']:
            self.best_individual = Individual.from_dict(population_data['best_individual'])
        
        self.evolution_history = population_data['evolution_history']
    
    def get_diversity_metrics(self) -> Dict[str, float]:
        """Calculate population diversity metrics."""
        if not self.population:
            return {}
        
        # Collect architecture features
        features = []
        for ind in self.population:
            features.append([
                ind.config.num_hidden_layers,
                ind.config.hidden_size,
                ind.config.num_attention_heads,
                ind.config.intermediate_size,
                ind.config.hidden_dropout_prob,
                ind.config.attention_probs_dropout_prob
            ])
        
        features = np.array(features)
        
        # Calculate diversity metrics
        diversity = {
            'layers_std': np.std(features[:, 0]),
            'hidden_size_std': np.std(features[:, 1]),
            'heads_std': np.std(features[:, 2]),
            'intermediate_std': np.std(features[:, 3]),
            'dropout_std': np.std(features[:, 4:6]),
            'total_diversity': np.mean(np.std(features, axis=0))
        }
        
        return diversity


class ArchitectureEvolutionManager:
    """Manager for coordinating architecture evolution with training."""
    
    def __init__(
        self,
        evolution_config: EvolutionConfig,
        model: LivingLLMModel,
        save_dir: str = "evolution_checkpoints"
    ):
        self.evolution = GeneticEvolution(evolution_config)
        self.current_model = model
        self.save_dir = save_dir
        self.step_count = 0
        
        self.logger = logging.getLogger(__name__)
        
        # Create save directory
        import os
        os.makedirs(save_dir, exist_ok=True)
    
    def should_evolve(self) -> bool:
        """Check if it's time to evolve the architecture."""
        return (self.step_count > 0 and 
                self.step_count % self.evolution.config.evolution_frequency == 0)
    
    def evolve_step(self, training_metrics: Dict[str, float]) -> Optional[LivingLLMConfig]:
        """Perform one evolution step if needed."""
        self.step_count += 1
        
        if not self.should_evolve():
            return None
        
        # Evaluate current model fitness
        current_config = self.current_model.config
        current_individual = Individual(current_config)
        fitness = self.evolution.evaluate_fitness(current_individual, training_metrics)
        
        # Add current individual to population if it's good
        if fitness > np.mean([ind.fitness for ind in self.evolution.population]):
            self.evolution.population[-1] = current_individual
        
        # Evolve population
        self.evolution.evolve_generation()
        
        # Get best configuration
        best_config = self.evolution.get_best_config()
        
        # Save evolution state
        save_path = f"{self.save_dir}/evolution_gen_{self.evolution.generation}.json"
        self.evolution.save_population(save_path)
        
        self.logger.info(f"Evolution step completed. Best config: {best_config}")
        
        return best_config
    
    def get_evolution_stats(self) -> Dict[str, Any]:
        """Get current evolution statistics."""
        if not self.evolution.population:
            return {}
        
        fitnesses = [ind.fitness for ind in self.evolution.population]
        diversity = self.evolution.get_diversity_metrics()
        
        return {
            'generation': self.evolution.generation,
            'population_size': len(self.evolution.population),
            'best_fitness': max(fitnesses) if fitnesses else 0.0,
            'mean_fitness': np.mean(fitnesses) if fitnesses else 0.0,
            'fitness_std': np.std(fitnesses) if fitnesses else 0.0,
            'diversity': diversity,
            'best_config': self.evolution.best_individual.config.__dict__ if self.evolution.best_individual else None
        }


# Example usage and testing
if __name__ == "__main__":
    # Test evolution system
    config = EvolutionConfig()
    evolution = GeneticEvolution(config)
    
    # Simulate evolution
    for gen in range(5):
        # Simulate fitness evaluation
        for ind in evolution.population:
            metrics = {
                'loss': np.random.uniform(2.0, 4.0),
                'perplexity': np.random.uniform(10.0, 50.0),
                'throughput': np.random.uniform(100, 500)
            }
            evolution.evaluate_fitness(ind, metrics)
        
        # Evolve
        evolution.evolve_generation()
    
    print(f"Best configuration after evolution:")
    best_config = evolution.get_best_config()
    print(f"Layers: {best_config.num_hidden_layers}")
    print(f"Hidden size: {best_config.hidden_size}")
    print(f"Attention heads: {best_config.num_attention_heads}")
    print(f"Best fitness: {evolution.best_individual.fitness}")