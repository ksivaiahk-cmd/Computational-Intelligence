"""
Three-Way Algorithm Comparison: GA vs PSO vs Firefly Algorithm
Compares the performance of three different optimization algorithms for meal planning
Author: GitHub Copilot
"""
import random
import numpy as np
import pandas as pd
from deap import base, creator, tools
import time
from scipy.stats import f_oneway, ttest_ind

# ============================================================================
# CONFIGURATION PARAMETERS
# ============================================================================
# Global constraints for food portions
MIN_WEIGHT_KG = 0.02  # Minimum weight of any food item
MAX_WEIGHT_KG = 0.5   # Maximum weight of any food item

# Common parameters for all algorithms
N_POP = 150          # Population size / Number of solutions
N_GEN = 150          # Number of generations/iterations
N_RUNS = 5           # Number of times to run each algorithm for statistical comparison

# Algorithm-specific parameters
GA_PARAMS = {
    'mutation_prob': 0.3,
    'crossover_prob': 0.7,
    'tournament_size': 3
}

PSO_PARAMS = {
    'n_particles': 30,
    'w': 0.7,      # Inertia weight
    'c1': 1.5,     # Cognitive coefficient
    'c2': 1.5      # Social coefficient
}

FA_PARAMS = {
    'n_fireflies': 30,
    'alpha': 0.2,  # Randomization
    'beta0': 1.0,  # Base attractiveness
    'gamma': 1.0   # Light absorption
}

class FoodDB:
    _instance = None
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            df = pd.read_csv('foods_train.csv', index_col=0)
            cls._instance.df = df
            cls._instance.foods = df.columns.tolist()
        return cls._instance

def fitness(individual):
    """Calculate fitness for a meal plan"""
    db = FoodDB()
    weights = np.array(individual) * 10
    totals = db.df.values @ weights
    nutrients = dict(zip(db.df.index, totals))
    
    # Calculate component scores
    cal = nutrients.get('Protein',0)*4 + nutrients.get('Carbohydrates',0)*4 + \
          nutrients.get('Sat_fat',0)*9 + nutrients.get('Unsat_fat',0)*9
    cal_score = 1.0 if 500<=cal<=800 else (0.5 if 400<=cal<=1000 else 0.1)
    
    macro_score = (min(nutrients.get('Protein',0)/50,1.0) + 
                  min(nutrients.get('Carbohydrates',0)/100,1.0) + 
                  max(0,1.0-nutrients.get('Sat_fat',0)/10)) / 3
    
    vit_score = (min(nutrients.get('VitA',0)/900,1.0) + 
                min(nutrients.get('VitC',0)/90,1.0)) / 2
    
    min_score = (min(nutrients.get('Iron',0)/18,1.0) + 
                min(nutrients.get('Magnesium',0)/400,1.0) + 
                min(nutrients.get('Potassium',0)/3500,1.0) + 
                min(nutrients.get('Zinc',0)/11,1.0)) / 4
    
    fiber_score = min(nutrients.get('Fiber',0)/25,1.0)
    
    # Calculate final score
    base = 0.35*cal_score + 0.30*macro_score + 0.15*vit_score + 0.15*min_score + 0.05*fiber_score
    n_foods = sum(1 for w in individual if w > MIN_WEIGHT_KG)
    bonus = 0.05 + (n_foods-7)*0.01 if 7<=n_foods<=10 else 0.0
    
    return base * (1 + bonus)

def init_solution():
    """Initialize a random meal plan"""
    db = FoodDB()
    solution = [0.0] * len(db.foods)
    for i in random.sample(range(len(db.foods)), random.randint(6, 12)):
        solution[i] = random.uniform(MIN_WEIGHT_KG, MAX_WEIGHT_KG * 0.4)
    return solution

def run_ga():
    """Run Genetic Algorithm"""
    if hasattr(creator, "FitnessMax"): del creator.FitnessMax
    if hasattr(creator, "Individual"): del creator.Individual
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)
    
    toolbox = base.Toolbox()
    toolbox.register("individual", tools.initIterate, creator.Individual, init_solution)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", fitness)
    toolbox.register("select", tools.selTournament, tournsize=GA_PARAMS['tournament_size'])
    
    def crossover(ind1, ind2):
        for i in range(len(ind1)):
            if random.random() < 0.5:
                gamma = random.uniform(-0.4, 0.4)
                ind1[i], ind2[i] = ((1-gamma)*ind1[i] + gamma*ind2[i],
                                  gamma*ind1[i] + (1-gamma)*ind2[i])
                ind1[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, ind1[i]))
                ind2[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, ind2[i]))
        return ind1, ind2
    
    def mutate(ind):
        for i in range(len(ind)):
            if random.random() < 0.3:
                if random.random() < 0.4:
                    ind[i] += random.gauss(0, 0.05)
                elif random.random() < 0.7:
                    ind[i] *= random.uniform(0.8, 1.2)
                else:
                    ind[i] = random.uniform(MIN_WEIGHT_KG, MAX_WEIGHT_KG * 0.3)
                ind[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, ind[i]))
        return ind,

    toolbox.register("mate", crossover)
    toolbox.register("mutate", mutate)
    
    pop = toolbox.population(n=N_POP)
    best_solution = None
    best_fitness = float('-inf')
    
    for ind in pop:
        ind.fitness.values = fitness(ind),
        if ind.fitness.values[0] > best_fitness:
            best_fitness = ind.fitness.values[0]
            best_solution = ind[:]
    
    for gen in range(N_GEN):
        offspring = toolbox.select(pop, len(pop))
        offspring = list(map(toolbox.clone, offspring))
        
        for c1, c2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < GA_PARAMS['crossover_prob']:
                toolbox.mate(c1, c2)
                del c1.fitness.values, c2.fitness.values
        
        for mutant in offspring:
            if random.random() < GA_PARAMS['mutation_prob']:
                toolbox.mutate(mutant)
                del mutant.fitness.values
        
        invalid = [ind for ind in offspring if not ind.fitness.valid]
        for ind in invalid:
            ind.fitness.values = fitness(ind),
            if ind.fitness.values[0] > best_fitness:
                best_fitness = ind.fitness.values[0]
                best_solution = ind[:]
        
        pop[:] = offspring
    
    return best_fitness

def run_pso():
    """Run Particle Swarm Optimization"""
    db = FoodDB()
    n_dims = len(db.foods)
    
    class Particle:
        def __init__(self):
            self.position = np.array(init_solution())
            self.velocity = np.random.uniform(-0.01, 0.01, n_dims)
            self.best_position = self.position.copy()
            self.best_fitness = -float('inf')
    
    particles = [Particle() for _ in range(PSO_PARAMS['n_particles'])]
    global_best_position = None
    global_best_fitness = float('-inf')
    
    for p in particles:
        p.best_fitness = fitness(p.position)
        if p.best_fitness > global_best_fitness:
            global_best_fitness = p.best_fitness
            global_best_position = p.position.copy()
    
    for _ in range(N_GEN):
        for p in particles:
            # Update velocity and position
            cognitive = PSO_PARAMS['c1'] * random.random() * (p.best_position - p.position)
            social = PSO_PARAMS['c2'] * random.random() * (global_best_position - p.position)
            p.velocity = PSO_PARAMS['w'] * p.velocity + cognitive + social
            p.position += p.velocity
            p.position = np.clip(p.position, MIN_WEIGHT_KG, MAX_WEIGHT_KG)
            
            # Update best positions
            current_fitness = fitness(p.position)
            if current_fitness > p.best_fitness:
                p.best_fitness = current_fitness
                p.best_position = p.position.copy()
            if current_fitness > global_best_fitness:
                global_best_fitness = current_fitness
                global_best_position = p.position.copy()
    
    return global_best_fitness

def run_firefly():
    """Run Firefly Algorithm"""
    db = FoodDB()
    n_dims = len(db.foods)
    
    class Firefly:
        def __init__(self):
            self.position = np.array(init_solution())
            self.fitness = -float('inf')
    
    # Initialize fireflies
    fireflies = [Firefly() for _ in range(FA_PARAMS['n_fireflies'])]
    best_fitness = float('-inf')
    
    for _ in range(N_GEN):
        # Evaluate and sort fireflies
        for f in fireflies:
            f.fitness = fitness(f.position)
            best_fitness = max(best_fitness, f.fitness)
        
        fireflies.sort(key=lambda x: x.fitness, reverse=True)
        
        # Move fireflies
        for i in range(len(fireflies)):
            for j in range(len(fireflies)):
                if fireflies[j].fitness > fireflies[i].fitness:
                    r = np.sqrt(np.sum((fireflies[i].position - fireflies[j].position) ** 2))
                    beta = FA_PARAMS['beta0'] * np.exp(-FA_PARAMS['gamma'] * r * r)
                    
                    # Movement
                    fireflies[i].position += (beta * (fireflies[j].position - fireflies[i].position) + 
                                           FA_PARAMS['alpha'] * (np.random.rand(n_dims) - 0.5))
                    
                    fireflies[i].position = np.clip(fireflies[i].position, MIN_WEIGHT_KG, MAX_WEIGHT_KG)
    
    return best_fitness

def compare_algorithms():
    """Compare all three algorithms"""
    algorithms = {
        'GA': run_ga,
        'PSO': run_pso,
        'Firefly': run_firefly
    }
    
    results = {name: {'fitness': [], 'time': []} for name in algorithms}
    
    print("\nComparing algorithms...")
    for name, algo in algorithms.items():
        print(f"\nRunning {name}:")
        for run in range(N_RUNS):
            start_time = time.time()
            fitness_value = algo()
            elapsed_time = time.time() - start_time
            
            results[name]['fitness'].append(fitness_value)
            results[name]['time'].append(elapsed_time)
            print(f"Run {run + 1}: Fitness = {fitness_value:.4f}, Time = {elapsed_time:.2f}s")
    
    # Statistical analysis
    print("\nResults Summary:")
    for name in algorithms:
        mean_fitness = np.mean(results[name]['fitness'])
        std_fitness = np.std(results[name]['fitness'])
        mean_time = np.mean(results[name]['time'])
        print(f"\n{name}:")
        print(f"  Fitness: {mean_fitness:.4f} ± {std_fitness:.4f}")
        print(f"  Time: {mean_time:.2f}s")
    
    # Statistical tests
    all_fitness = [results[name]['fitness'] for name in algorithms]
    f_stat, p_value = f_oneway(*all_fitness)
    print(f"\nANOVA test: F={f_stat:.4f}, p={p_value:.4f}")
    
    if p_value < 0.05:
        print("Significant differences found between algorithms")
    else:
        print("No significant differences between algorithms")
    
    return results

if __name__ == "__main__":
    results = compare_algorithms()