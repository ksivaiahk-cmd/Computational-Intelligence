"""
Hey! This code helps us find the best settings for our meal planning genetic algorithm.

Think of it like tuning a car - we'll adjust different settings one by one to see
what works best. We'll test things like:
- How many meal plans to look at at once (population size)
- How long to keep trying to improve (number of generations)
- How often to make random changes (mutation)
- How often to mix different meal plans (crossover)
- Whether to always keep our best meal plan (elitism)

We'll run each combination multiple times to make sure our results aren't just lucky!
"""
# Let's get our toolbox ready!
# We'll need these helpers to make everything work
import random               # For making random choices
import numpy as np         # For number crunching
import pandas as pd        # For handling our food data
from deap import base, creator, tools, algorithms  # Our genetic algorithm toolkit
import operator_enhancement as ops          # Our custom operations
import matplotlib.pyplot as plt                    # For making pretty graphs
from itertools import product                     # For trying combinations
import time                                       # For timing our experiments

# Let's set up our testing playground!

# First, some common-sense limits for food portions
# (nobody wants 2 grams or 5 kg of anything in one meal!)
MIN_WEIGHT_KG = 0.02    # Smallest portion we'll consider - about a tablespoon
MAX_WEIGHT_KG = 0.5     # Largest portion - about a regular serving

# How thorough should our testing be?
N_RUNS = 10            # We'll try each combination 10 times to be sure
ELITISM_RUNS = 2       # Elitism takes longer, so we'll do fewer runs here

# What values should we test for each setting?
# Think of these like different difficulty levels in a game
POP_SIZES = [50, 100, 150, 200, 250]         # How many meal plans to look at
GENERATIONS = [50, 100, 150, 200, 250]        # How many rounds of improvement
MUTATION_PROBS = [0.1, 0.2, 0.3, 0.4, 0.5]   # How often to shake things up
CROSSOVER_PROBS = [0.5, 0.6, 0.7, 0.8, 0.9]  # How often to mix meal plans
ELITISM_OPTIONS = [0, 1]                      # Keep the best plan? (yes/no)

BEST_PARAMS = {'pop_size': 150, 'n_gen': 150, 'mut_prob': 0.3, 'cx_prob': 0.7, 'elitism': 1}

# Time to load our food data!
# We'll use two sets: one for training and one for testing
# (like having a practice kitchen and a real kitchen)
train_data = pd.read_csv('foods_train.csv')
test_data = pd.read_csv('foods_test.csv')

# Figure out which columns have nutrient information
# (skipping the basics like ID, Name, and Weight)
nutrient_cols = train_data.columns[3:]  # Everything after the first 3 columns

# Now let's create our food database helper
# This will make working with our food data much easier
class FoodDB:
    """
    Our friendly food database manager!
    
    This is like a smart cookbook that:
    - Loads our food data just once (saves time!)
    - Keeps it handy for whenever we need it
    - Makes sure everyone's using the same food information
    
    It's kind of like having one master chef's notebook that everyone shares!
    """
    _instance = None
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            # Load nutritional data from CSV
            df = pd.read_csv(r'C:\Users\sivai\OneDrive\Documents\Comp Intelligence\DG4COM---Computational-Intelligence\foods.csv', index_col=0)
            cls._instance.df = df
            cls._instance.foods = df.columns.tolist()
        return cls._instance

# Let's define how we judge our meal plans!
def fitness(individual):
    """
    How good is this meal plan? Let's score it!
    
    This is like being a food critic, but for nutrition. We'll look at:
    - Are portion sizes sensible?
    - Does it give us the nutrients we need?
    - Is it balanced and practical?
    
    The better the meal plan meets these criteria, the higher its score!
    1. Calorie score (35%): Target range 500-800 kcal
    2. Macronutrient score (30%): Balance of proteins, carbs, and fats
    3. Vitamin score (15%): Vitamins A and C
    4. Mineral score (15%): Iron, Magnesium, Potassium, Zinc
    5. Fiber score (5%): Adequate fiber intake
    Plus: Diversity bonus for using 7-10 different foods
    """
    db = FoodDB()
    weights = np.array(individual) * 10
    totals = db.df.values @ weights
    nutrients = dict(zip(db.df.index, totals))
    
    cal = nutrients.get('Protein',0)*4 + nutrients.get('Carbohydrates',0)*4 + nutrients.get('Sat_fat',0)*9 + nutrients.get('Unsat_fat',0)*9
    cal_score = 1.0 if 500<=cal<=800 else (0.5 if 400<=cal<=1000 else 0.1)
    
    macro_score = (min(nutrients.get('Protein',0)/50,1.0) + min(nutrients.get('Carbohydrates',0)/100,1.0) + max(0,1.0-nutrients.get('Sat_fat',0)/10)) / 3
    vit_score = (min(nutrients.get('VitA',0)/900,1.0) + min(nutrients.get('VitC',0)/90,1.0)) / 2
    min_score = (min(nutrients.get('Iron',0)/18,1.0) + min(nutrients.get('Magnesium',0)/400,1.0) + min(nutrients.get('Potassium',0)/3500,1.0) + min(nutrients.get('Zinc',0)/11,1.0)) / 4
    fiber_score = min(nutrients.get('Fiber',0)/25,1.0)
    
    base = 0.35*cal_score + 0.30*macro_score + 0.15*vit_score + 0.15*min_score + 0.05*fiber_score
    n_foods = sum(1 for w in individual if w > MIN_WEIGHT_KG)
    bonus = 0.05 + (n_foods-7)*0.01 if 7<=n_foods<=10 else 0.0
    
    return (base * (1 + bonus),)

# ============================================================================
# GENETIC ALGORITHM IMPLEMENTATION
# ============================================================================
def run_meal_planner(pop_size, n_gen, mut_prob, cx_prob, elitism):
    """
    Run genetic algorithm with specified parameters
    
    Args:
        pop_size: Number of individuals in population
        n_gen: Number of generations to evolve
        mut_prob: Probability of mutation
        cx_prob: Probability of crossover
        elitism: Whether to preserve best solution (0/1)
    
    Returns:
        float: Best fitness achieved
    """
    # Reset DEAP classes to avoid conflicts
    if hasattr(creator, "FitnessMax"): del creator.FitnessMax
    if hasattr(creator, "Individual"): del creator.Individual
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)
    
    toolbox = base.Toolbox()
    
    def init_ind():
        """
        Initialize a random meal plan
        - Selects 6-12 random foods
        - Assigns moderate portion sizes
        - All other foods get zero portions
        """
        db = FoodDB()
        ind = [0.0] * len(db.foods)
        for i in random.sample(range(len(db.foods)), random.randint(6,12)):
            ind[i] = random.uniform(MIN_WEIGHT_KG, MAX_WEIGHT_KG*0.4)
        return ind
    
    def crossover(ind1, ind2):
        """
        Blend crossover operator
        - Weighted average of parent values
        - Random blending coefficient for each food
        - Enforces portion size constraints
        """
        for i in range(len(ind1)):
            if random.random() < 0.5:  # 50% chance to blend each food
                gamma = (1+0.8)*random.random()-0.4  # Random blend ratio
                ind1[i], ind2[i] = ((1-gamma)*ind1[i] + gamma*ind2[i]), (gamma*ind1[i] + (1-gamma)*ind2[i])
                # Enforce weight limits
                ind1[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, ind1[i]))
                ind2[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, ind2[i]))
        return ind1, ind2
    
    def mutate(ind):
        """
        Multi-strategy mutation operator
        
        Strategies:
        1. Gaussian perturbation (40% of mutations)
        2. Multiplicative change (30% of mutations)
        3. Random reset (30% of mutations)
        """
        for i in range(len(ind)):
            if random.random() < 0.3:
                ind[i] = (ind[i] + random.gauss(0, 0.05) if random.random() < 0.4 else
                         ind[i] * random.uniform(0.8, 1.2) if random.random() < 0.7 else
                         random.uniform(MIN_WEIGHT_KG, MAX_WEIGHT_KG*0.3))
                ind[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, ind[i]))
        return (ind,)
    
    toolbox.register("individual", tools.initIterate, creator.Individual, init_ind)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", fitness)
    toolbox.register("mate", crossover)
    toolbox.register("mutate", mutate)
    toolbox.register("select", tools.selTournament, tournsize=3)
    
    pop = toolbox.population(n=pop_size)
    hof = tools.HallOfFame(1)
    
    for ind in pop:
        ind.fitness.values = toolbox.evaluate(ind)
    hof.update(pop)
    
    for gen in range(n_gen):
        offspring = list(map(toolbox.clone, toolbox.select(pop, len(pop))))
        
        for c1, c2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < cx_prob:
                toolbox.mate(c1, c2)
                del c1.fitness.values, c2.fitness.values
        
        for mutant in offspring:
            if random.random() < mut_prob:
                toolbox.mutate(mutant)
                del mutant.fitness.values
        
        for ind in [ind for ind in offspring if not ind.fitness.valid]:
            ind.fitness.values = toolbox.evaluate(ind)
        
        if elitism:
            worst_idx = offspring.index(min(offspring, key=lambda x: x.fitness.values[0]))
            offspring[worst_idx] = toolbox.clone(hof[0])
        
        pop[:] = offspring
        hof.update(pop)
    
    return hof[0].fitness.values[0]

# ============================================================================
# PARAMETER TUNING
# ============================================================================
def tune_parameter(param_name, values, n_runs, fixed_params):
    """
    Test different values for a single parameter while keeping others fixed
    
    Strategy:
    1. Try each value multiple times to account for randomness
    2. Calculate mean fitness for each value
    3. Select value with best average performance
    
    Args:
        param_name: Name of parameter being tuned
        values: List of values to test
        n_runs: Number of runs per value
        fixed_params: Dictionary of other parameters to keep constant
    
    Returns:
        tuple: (best_value, results_dictionary)
    """
    print(f"\nTuning {param_name}:")
    results = {}
    
    for val in values:
        params = fixed_params.copy()
        params[param_name] = val
        print(f"\n{param_name}={val}:", end=" ", flush=True)
        
        fitness_vals = []
        for _ in range(n_runs):
            fit = run_meal_planner(**params)
            fitness_vals.append(fit)
            print(f"{fit:.4f}", end=" ", flush=True)
        
        mean_fit = np.mean(fitness_vals)
        results[val] = {'mean': mean_fit, 'std': np.std(fitness_vals), 'all': fitness_vals}
        print(f"→ {mean_fit:.4f}")
    
    best_val = max(results.keys(), key=lambda k: results[k]['mean'])
    print(f"\n✓ Best {param_name}: {best_val} (fitness: {results[best_val]['mean']:.4f})")
    return best_val, results

def tune_parameters():
    """
    Systematic parameter tuning process
    
    Procedure:
    1. Start with baseline parameters
    2. Tune each parameter independently:
       - Population size
       - Number of generations
       - Mutation probability
       - Crossover probability
       - Elitism
    3. Use best value found before moving to next parameter
    
    Returns:
        tuple: (optimal_parameters, tuning_results)
    """
    results = {}
    params = BEST_PARAMS.copy()
    
    print("\nGA PARAMETER TUNING")
    print("="*50)
    
    # Population Size
    params['pop_size'], results['pop_size'] = tune_parameter('pop_size', POP_SIZES, N_RUNS, params)
    
    # Generations
    params['n_gen'], results['n_gen'] = tune_parameter('n_gen', GENERATIONS, N_RUNS, params)
    
    # Mutation Probability
    params['mut_prob'], results['mut_prob'] = tune_parameter('mut_prob', MUTATION_PROBS, N_RUNS, params)
    
    # Crossover Probability
    params['cx_prob'], results['cx_prob'] = tune_parameter('cx_prob', CROSSOVER_PROBS, N_RUNS, params)
    
    # Elitism
    params['elitism'], results['elitism'] = tune_parameter('elitism', ELITISM_OPTIONS, ELITISM_RUNS, params)
    
    print("\nOPTIMAL PARAMETERS:")
    print("="*50)
    for param, value in params.items():
        print(f"{param}: {value}")
    
    return params, results

if __name__ == "__main__":
    best_params, _ = tune_parameters()
    print("\nAdd to meal_planner.py:")
    print(f"N_POP = {best_params['pop_size']}")
    print(f"N_GEN = {best_params['n_gen']}")
    print(f"MUT_PB = {best_params['mut_prob']}")
    print(f"CX_PB = {best_params['cx_prob']}")
    print(f"ELITISM = {best_params['elitism']}")