"""
Operator Enhancement - Bespoke Nutrient-Aware Crossover
Compares standard genetic algorithm crossover with a nutrition-aware crossover operator

Key Features:
1. Nutrient-aware crossover that understands nutritional balance
2. Standard blend crossover for comparison
3. Statistical analysis of performance differences
4. Fitness calculation incorporating multiple nutritional goals
5. Multi-run comparison for robust results

Author: GitHub Copilot
"""
import random
import numpy as np
import pandas as pd
from deap import base, creator, tools
import time
from scipy.stats import ttest_ind

# ============================================================================
# CONFIGURATION PARAMETERS
# ============================================================================
# Food portion constraints
MIN_WEIGHT_KG = 0.02    # Minimum weight of any food item
MAX_WEIGHT_KG = 0.5     # Maximum weight of any food item

# Genetic Algorithm Parameters
N_POP = 250             # Population size
N_GEN = 50              # Number of generations
MUT_PB = 0.1            # Mutation probability (10% chance per individual)
CX_PB = 0.6             # Crossover probability (60% chance for pair selection)
TOURNAMENT_SIZE = 3     # Number of individuals in tournament selection
N_RUNS = 10             # Number of times to run each algorithm for comparison

# ============================================================================
# NUTRITIONAL TARGETS
# ============================================================================
# Target values for key nutrients (used by nutrient-aware crossover)
NUTRIENT_TARGETS = {
    'Protein': 50,       # Target protein in grams
    'Carbohydrates': 100, # Target carbs in grams
    'VitA': 900,         # Vitamin A in micrograms
    'VitC': 90,          # Vitamin C in milligrams
    'Iron': 18,          # Iron in milligrams
    'Fiber': 25          # Dietary fiber in grams
}

# ============================================================================
# DATA MANAGEMENT
# ============================================================================
class FoodDB:
    """
    Singleton class to manage food database
    Ensures only one instance is loaded and reused throughout the program
    
    Attributes:
        df: DataFrame containing nutrient data
        foods: List of available food names
        nutrient_matrix: Matrix of nutrient values for efficient calculations
        nutrient_names: List of nutrient names
    """
    _instance = None
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            df = pd.read_csv('foods_train.csv', index_col=0)
            cls._instance.df = df
            cls._instance.foods = df.columns.tolist()
            cls._instance.nutrient_matrix = df.values
            cls._instance.nutrient_names = df.index.tolist()
        return cls._instance

def get_nutrient_totals(individual):
    """
    Calculate total nutrients for a meal plan using matrix multiplication
    
    Args:
        individual: List of food weights in kg
    
    Returns:
        numpy.array: Total amount of each nutrient
    """
    db = FoodDB()
    weights = np.array(individual) * 10  # Convert to 10g units
    return db.nutrient_matrix @ weights  # Matrix multiplication for efficiency

# ============================================================================
# FITNESS CALCULATION
# ============================================================================
def fitness(individual):
    """
    Calculate fitness score for a meal plan based on multiple nutritional criteria
    
    Components:
    1. Calorie score (35%): Target range 500-800 kcal
    2. Macronutrient score (30%): Balance of proteins, carbs, and fats
    3. Vitamin score (15%): Vitamins A and C
    4. Mineral score (15%): Iron, Magnesium, Potassium, Zinc
    5. Fiber score (5%): Adequate fiber intake
    Plus: Diversity bonus for using 7-10 different foods
    
    Args:
        individual: List of food weights in kg
    
    Returns:
        tuple: (fitness_value,) - Note: DEAP requires tuple return
    """
    db = FoodDB()
    totals = get_nutrient_totals(individual)
    nutrients = dict(zip(db.nutrient_names, totals))
    
    # Calculate calorie score - optimal between 500-800 kcal
    cal = nutrients.get('Protein',0)*4 + nutrients.get('Carbohydrates',0)*4 + \
          nutrients.get('Sat_fat',0)*9 + nutrients.get('Unsat_fat',0)*9
    cal_score = 1.0 if 500<=cal<=800 else (0.5 if 400<=cal<=1000 else 0.1)
    
    # Calculate macronutrient score - balance proteins, carbs, and fats
    macro_score = (min(nutrients.get('Protein',0)/50,1.0) + 
                  min(nutrients.get('Carbohydrates',0)/100,1.0) + 
                  max(0,1.0-nutrients.get('Sat_fat',0)/10)) / 3
    
    # Calculate vitamin score
    vit_score = (min(nutrients.get('VitA',0)/900,1.0) + 
                min(nutrients.get('VitC',0)/90,1.0)) / 2
    
    # Calculate mineral score
    min_score = (min(nutrients.get('Iron',0)/18,1.0) + 
                min(nutrients.get('Magnesium',0)/400,1.0) + 
                min(nutrients.get('Potassium',0)/3500,1.0) + 
                min(nutrients.get('Zinc',0)/11,1.0)) / 4
    
    # Calculate fiber score
    fiber_score = min(nutrients.get('Fiber',0)/25,1.0)
    
    # Combine all scores with weights
    base = 0.35*cal_score + 0.30*macro_score + 0.15*vit_score + 0.15*min_score + 0.05*fiber_score
    
    # Apply diversity bonus for using optimal number of foods
    n_foods = sum(1 for w in individual if w > MIN_WEIGHT_KG)
    bonus = 0.05 + (n_foods-7)*0.01 if 7<=n_foods<=10 else 0.0
    
    return (base * (1 + bonus),)

def init_individual():
    db = FoodDB()
    ind = [0.0] * len(db.foods)
    for i in random.sample(range(len(db.foods)), random.randint(6, 12)):
        ind[i] = random.uniform(MIN_WEIGHT_KG, MAX_WEIGHT_KG * 0.4)
    return ind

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
    return (ind,)

# ============================================================================
# CROSSOVER OPERATORS
# ============================================================================
def standard_blend_crossover(ind1, ind2):
    """
    Standard blend crossover operator
    - Simple weighted average of parent values
    - No nutritional knowledge used
    - Random blending coefficient for each food
    
    Args:
        ind1, ind2: Parent individuals to cross
        
    Returns:
        tuple: (offspring1, offspring2)
    """
    for i in range(len(ind1)):
        if random.random() < 0.5:  # 50% chance to blend each food
            gamma = (1 + 0.8) * random.random() - 0.4  # Random blend ratio
            new1 = (1 - gamma) * ind1[i] + gamma * ind2[i]
            new2 = gamma * ind1[i] + (1 - gamma) * ind2[i]
            # Enforce weight limits
            ind1[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, new1))
            ind2[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, new2))
    return ind1, ind2

def nutrient_aware_crossover(ind1, ind2):
    """
    Nutrient-aware crossover operator
    
    Key Features:
    1. Analyzes nutrient deficiencies in parents
    2. Identifies foods that contribute to deficient nutrients
    3. Intelligent blending based on nutritional needs
    4. Preserves beneficial nutritional combinations
    
    Strategy:
    - Calculate nutrient profiles of both parents
    - Identify deficiencies relative to targets
    - Blend foods based on their nutrient contributions
    - More likely to take foods from parent with better nutrients
    
    Args:
        ind1, ind2: Parent individuals to cross
        
    Returns:
        tuple: (offspring1, offspring2)
    """
    db = FoodDB()
    nutrients1 = dict(zip(db.nutrient_names, get_nutrient_totals(ind1)))
    nutrients2 = dict(zip(db.nutrient_names, get_nutrient_totals(ind2)))
    
    def get_deficiencies(nutrients):
        return {nutrient: max(0, 1.0 - nutrients[nutrient]/target)
                for nutrient, target in NUTRIENT_TARGETS.items()
                if nutrient in nutrients}
    
    def1 = get_deficiencies(nutrients1)
    def2 = get_deficiencies(nutrients2)
    offspring1 = list(ind1)
    offspring2 = list(ind2)
    
    for food_idx in range(len(ind1)):
        food_nutrients = db.df.iloc[:, food_idx]
        contributions = {n: food_nutrients[n]/NUTRIENT_TARGETS[n] 
                        for n in NUTRIENT_TARGETS if n in food_nutrients.index}
        
        swap_score = sum(def1[n] * (1 if nutrients2[n] > nutrients1[n] else -1)
                        for n, cont in contributions.items() 
                        if cont > 0.1)
        
        swap_prob = 1.0 / (1.0 + np.exp(-swap_score))
        
        if random.random() < swap_prob:
            alpha = random.uniform(0.3, 0.7)
            offspring1[food_idx] = alpha * ind2[food_idx] + (1-alpha) * ind1[food_idx]
            offspring2[food_idx] = alpha * ind1[food_idx] + (1-alpha) * ind2[food_idx]
        elif random.random() < 0.3:
            factor = random.uniform(0.9, 1.1)
            offspring1[food_idx] *= factor
            offspring2[food_idx] *= factor
            
        offspring1[food_idx] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, offspring1[food_idx]))
        offspring2[food_idx] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, offspring2[food_idx]))
    
    return offspring1, offspring2

# ============================================================================
# GENETIC ALGORITHM
# ============================================================================
def run_ga(use_enhanced=False):
    """
    Run genetic algorithm with either standard or enhanced crossover
    
    Features:
    - Tournament selection
    - Choice of crossover operators
    - Multi-strategy mutation
    - Fitness tracking and statistics
    - Hall of Fame for best solution
    
    Args:
        use_enhanced: If True, use nutrient-aware crossover; if False, use standard
        
    Returns:
        dict: Results including best fitness, convergence info, and history
    """
    # Reset DEAP classes to avoid conflicts
    if hasattr(creator, "FitnessMax"): del creator.FitnessMax
    if hasattr(creator, "Individual"): del creator.Individual
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)
    
    toolbox = base.Toolbox()
    toolbox.register("individual", tools.initIterate, creator.Individual, init_individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", fitness)
    toolbox.register("mate", nutrient_aware_crossover if use_enhanced else standard_blend_crossover)
    toolbox.register("mutate", mutate)
    toolbox.register("select", tools.selTournament, tournsize=TOURNAMENT_SIZE)
    
    pop = toolbox.population(n=N_POP)
    hof = tools.HallOfFame(1)
    
    for ind in pop:
        ind.fitness.values = toolbox.evaluate(ind)
    hof.update(pop)
    
    fitness_history = [hof[0].fitness.values[0]]
    avg_fitness_history = [np.mean([ind.fitness.values[0] for ind in pop])]
    
    for gen in range(N_GEN):
        offspring = toolbox.select(pop, len(pop))
        offspring = list(map(toolbox.clone, offspring))
        
        for c1, c2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < CX_PB:
                toolbox.mate(c1, c2)
                del c1.fitness.values, c2.fitness.values
        
        for mutant in offspring:
            if random.random() < MUT_PB:
                toolbox.mutate(mutant)
                del mutant.fitness.values
        
        invalid = [ind for ind in offspring if not ind.fitness.valid]
        for ind in invalid:
            ind.fitness.values = toolbox.evaluate(ind)
        
        pop[:] = offspring
        hof.update(pop)
        
        fitness_history.append(hof[0].fitness.values[0])
        avg_fitness_history.append(np.mean([ind.fitness.values[0] for ind in pop]))
    
    return {
        'best_fitness': hof[0].fitness.values[0],
        'best_individual': hof[0],
        'fitness_history': fitness_history,
        'avg_fitness_history': avg_fitness_history,
        'convergence_gen': next((i for i, f in enumerate(fitness_history) if f >= 0.9), N_GEN)
    }

def print_meal_plan(individual):
    db = FoodDB()
    foods = [f"{db.foods[i]}:{weight*1000:.0f}g" 
             for i, weight in enumerate(individual) if weight > MIN_WEIGHT_KG]
    return ", ".join(foods) if foods else "No foods"

def compare_operators():
    print("\nComparing Standard vs Enhanced Crossover Operators...")
    standard_results = {'fitness': [], 'time': [], 'convergence_gen': []}
    enhanced_results = {'fitness': [], 'time': [], 'convergence_gen': []}
    
    for run in range(N_RUNS):
        # Standard GA
        start = time.time()
        result = run_ga(use_enhanced=False)
        standard_results['fitness'].append(result['best_fitness'])
        standard_results['time'].append(time.time() - start)
        standard_results['convergence_gen'].append(result['convergence_gen'])
        
        # Enhanced GA
        start = time.time()
        result = run_ga(use_enhanced=True)
        enhanced_results['fitness'].append(result['best_fitness'])
        enhanced_results['time'].append(time.time() - start)
        enhanced_results['convergence_gen'].append(result['convergence_gen'])
    
    # Print results
    print("\nResults Summary:")
    for metric in ['fitness', 'convergence_gen', 'time']:
        std_mean = np.mean(standard_results[metric])
        enh_mean = np.mean(enhanced_results[metric])
        improvement = ((enh_mean - std_mean) / std_mean * 100)
        
        print(f"\n{metric.title()}:")
        print(f"Standard:    {std_mean:.4f}")
        print(f"Enhanced:    {enh_mean:.4f}")
        print(f"Difference:  {improvement:+.2f}%")
        
        t_stat, p_val = ttest_ind(standard_results[metric], enhanced_results[metric])
        print(f"Significance: p={p_val:.4f}")

if __name__ == "__main__":
    compare_operators()