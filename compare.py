"""
Hey there! This is our meal planner comparison program.
We're going to pit two different approaches against each other:
1. Genetic Algorithm (GA) - like breeding the best recipes together
2. Particle Swarm Optimization (PSO) - like birds flocking to find the best food spots

We'll run both multiple times and see which one does better at creating balanced meal plans!
"""

# First, let's get all our helpful tools ready
import time         # To track how long each method takes
import random      # For making random choices
import numpy as np  # For number crunching
import pandas as pd # For handling our food data
from scipy import stats  # For comparing our results
from deap import base, creator, tools  # Our genetic algorithm toolkit

# Let's set up our experiment settings
N_RUNS = 5         # How many times we'll test each method
N_POP = 150        # For GA: How many meal plans to work with at once
N_GEN = 150        # For GA: How many generations to evolve

# GA settings (like recipe mixing rules)
CX_PB = 0.7       # Chance to mix two meal plans (70%)
MUT_PB = 0.3      # Chance to make random tweaks (30%)

# PSO settings (like bird flock behavior)
PSO_PARTICLES = 30    # How many "birds" looking for good meal plans
PSO_ITERATIONS = 150  # How many times they'll move around

# Food portion limits (nobody wants tiny bites or huge portions!)
MIN_WEIGHT_KG = 0.02  # Minimum: about a tablespoon
MAX_WEIGHT_KG = 0.5   # Maximum: about a regular serving

# Our smart recipe book that remembers all our food information
class FoodDB:
    _instance = None  # We only need one copy of our recipe book
    def __new__(cls):
        # If we haven't created our recipe book yet, let's make one
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            # Load all our food information from our CSV file
            df = pd.read_csv(r'C:\Users\sivai\OneDrive\Documents\Comp Intelligence\DG4COM---Computational-Intelligence\foods.csv', index_col=0)
            cls._instance.df = df  # Store all the nutritional info
            cls._instance.foods = df.columns.tolist()  # Keep a list of all foods
        return cls._instance  # Hand over our recipe book

# A shortcut to get our recipe book
def get_db(): return FoodDB()

# How do we score a meal plan? Let's break it down!
def fitness(individual):
    # Get our food database and calculate total nutrients
    db = get_db()
    weights = np.array(individual) * 10  # Convert portions to grams
    totals = db.df.values @ weights      # Calculate total nutrients
    nutrients = dict(zip(db.df.index, totals))  # Make it easy to look up nutrients
    
    # First, let's check the calories
    # Protein and carbs = 4 calories per gram
    # Fats = 9 calories per gram
    cal = nutrients.get('Protein',0)*4 + nutrients.get('Carbohydrates',0)*4 + nutrients.get('Sat_fat',0)*9 + nutrients.get('Unsat_fat',0)*9
    # Score the calories (like Goldilocks - not too much, not too little!)
    # Perfect: 500-800 calories
    # Okay: 400-1000 calories
    # Not great: outside these ranges
    cal_score = 1.0 if 500<=cal<=800 else (0.5 if 400<=cal<=1000 else 0.1)
    
    # Check our macronutrients (proteins, carbs, and fats)
    macro_score = (
        min(nutrients.get('Protein',0)/50,1.0) +          # Want about 50g protein
        min(nutrients.get('Carbohydrates',0)/100,1.0) +   # About 100g carbs
        max(0,1.0-nutrients.get('Sat_fat',0)/10)) / 3     # Not too much saturated fat!
    
    # How are we doing on vitamins?
    vit_score = (
        min(nutrients.get('VitA',0)/900,1.0) +  # Vitamin A (900 mcg)
        min(nutrients.get('VitC',0)/90,1.0)      # Vitamin C (90 mg)
    ) / 2
    
    # Check our minerals (like a nutrient treasure hunt!)
    min_score = (
        min(nutrients.get('Iron',0)/18,1.0) +         # Iron (18 mg)
        min(nutrients.get('Magnesium',0)/400,1.0) +   # Magnesium (400 mg)
        min(nutrients.get('Potassium',0)/3500,1.0) +  # Potassium (3500 mg)
        min(nutrients.get('Zinc',0)/11,1.0)           # Zinc (11 mg)
    ) / 4
    
    # Don't forget fiber! (keeps things moving 😉)
    fiber_score = min(nutrients.get('Fiber',0)/25,1.0)  # Aiming for 25g
    
    # Put it all together (each part matters differently)
    base = (
        0.35*cal_score +     # Calories are super important
        0.30*macro_score +   # Macronutrients also key
        0.15*vit_score +     # Vitamins matter
        0.15*min_score +     # Minerals too
        0.05*fiber_score     # And some fiber
    )
    
    # Bonus points for using a good number of foods!
    # (Not just one super-food or too many tiny portions)
    n_foods = sum(1 for w in individual if w > MIN_WEIGHT_KG)
    bonus = 0.05 + (n_foods-7)*0.01 if 7<=n_foods<=10 else 0.0  # Best: 7-10 foods
    
    return (base * (1 + bonus),)

# Let's set up our Genetic Algorithm (like breeding recipes!)
def run_ga():
    # Clean up any old settings (just to be safe)
    if hasattr(creator, "FitnessMax"): del creator.FitnessMax
    if hasattr(creator, "Individual"): del creator.Individual
    
    # Tell our GA what "good" means (higher scores are better!)
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    # Create our recipe template (a list of food portions)
    creator.create("Individual", list, fitness=creator.FitnessMax)
    
    # Get our GA toolkit ready
    toolbox = base.Toolbox()
    
    # How do we create a random meal plan?
    def init_ind():
        db = get_db()
        # Start with empty portions for all foods
        ind = [0.0] * len(db.foods)
        # Pick 6-12 random foods and give them reasonable portions
        for i in random.sample(range(len(db.foods)), random.randint(6,12)):
            ind[i] = random.uniform(MIN_WEIGHT_KG, MAX_WEIGHT_KG*0.4)
        return ind
    
    # How do we mix two good meal plans? (like combining family recipes)
    def crossover(ind1, ind2):
        for i in range(len(ind1)):
            # 50% chance to mix each food portion
            if random.random() < 0.5:
                # Create a smooth blend between the two portions
                gamma = (1+0.8)*random.random()-0.4  # Mix ratio
                # Blend the portions (like mixing ingredients)
                ind1[i], ind2[i] = ((1-gamma)*ind1[i] + gamma*ind2[i]), (gamma*ind1[i] + (1-gamma)*ind2[i])
                # Make sure portions stay within reasonable limits
                ind1[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, ind1[i]))
                ind2[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, ind2[i]))
        return ind1, ind2
    
    # How do we make small tweaks to a meal plan? (like adjusting seasoning)
    def mutate(ind):
        for i in range(len(ind)):
            # 30% chance to change each portion
            if random.random() < 0.3:
                # Three types of changes:
                # 1. Small adjustment (40% chance) - like a pinch more or less
                # 2. Scale up/down (30% chance) - like doubling or halving
                # 3. Complete change (30% chance) - like trying a new amount
                ind[i] = (ind[i] + random.gauss(0, 0.05) if random.random() < 0.4 else
                         ind[i] * random.uniform(0.8, 1.2) if random.random() < 0.7 else
                         random.uniform(MIN_WEIGHT_KG, MAX_WEIGHT_KG*0.3))
                # Keep portions within reasonable limits
                ind[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, ind[i]))
        return (ind,)
    
    toolbox.register("individual", tools.initIterate, creator.Individual, init_ind)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", fitness)
    toolbox.register("mate", crossover)
    toolbox.register("mutate", mutate)
    toolbox.register("select", tools.selTournament, tournsize=3)
    
    pop = toolbox.population(n=N_POP)
    hof = tools.HallOfFame(1)
    
    for ind in pop: ind.fitness.values = toolbox.evaluate(ind)
    
    for gen in range(N_GEN):
        offspring = list(map(toolbox.clone, toolbox.select(pop, len(pop))))
        
        for c1, c2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < CX_PB:
                toolbox.mate(c1, c2)
                del c1.fitness.values, c2.fitness.values
        
        for mutant in offspring:
            if random.random() < MUT_PB:
                toolbox.mutate(mutant)
                del mutant.fitness.values
        
        for ind in [ind for ind in offspring if not ind.fitness.valid]:
            ind.fitness.values = toolbox.evaluate(ind)
        
        pop[:] = offspring
        hof.update(pop)
    
    return hof[0].fitness.values[0]

class Particle:
    def __init__(self, n_foods):
        self.pos = np.zeros(n_foods)
        for i in random.sample(range(n_foods), random.randint(6,12)):
            self.pos[i] = random.uniform(0.02, MAX_WEIGHT_KG*0.5)
        self.vel = np.random.uniform(-0.1, 0.1, n_foods)
        self.best_pos = self.pos.copy()
        self.best_fit = self.fit = float('-inf')
    
    def evaluate(self):
        self.fit = fitness(self.pos.tolist())[0]
        if self.fit > self.best_fit:
            self.best_fit = self.fit
            self.best_pos = self.pos.copy()
    
    def update(self, gbest_pos, w=0.7, c1=1.5, c2=1.5):
        r1, r2 = np.random.random(len(self.pos)), np.random.random(len(self.pos))
        self.vel = w*self.vel + c1*r1*(self.best_pos-self.pos) + c2*r2*(gbest_pos-self.pos)
        self.vel = np.clip(self.vel, -0.2, 0.2)
        self.pos = np.clip(self.pos + self.vel, MIN_WEIGHT_KG, MAX_WEIGHT_KG)

def run_pso():
    db = get_db()
    particles = [Particle(len(db.foods)) for _ in range(PSO_PARTICLES)]
    gbest_pos, gbest_fit = None, float('-inf')
    
    for p in particles:
        p.evaluate()
        if p.fit > gbest_fit:
            gbest_fit = p.fit
            gbest_pos = p.pos.copy()
    
    for _ in range(PSO_ITERATIONS):
        for p in particles:
            p.update(gbest_pos)
            p.evaluate()
            if p.fit > gbest_fit:
                gbest_fit = p.fit
                gbest_pos = p.pos.copy()
    
    return gbest_fit

if __name__ == "__main__":
    print("\nGA vs PSO COMPARISON\n" + "="*50)
    print(f"\nRunning {N_RUNS} experiments per algorithm...")
    
    print(f"\nGA ({N_POP} pop, {N_GEN} gen):", end=" ", flush=True)
    ga_fitness, ga_times = [], []
    for _ in range(N_RUNS):
        start = time.time()
        fit = run_ga()
        ga_fitness.append(fit)
        ga_times.append(time.time() - start)
        print(f"{fit:.4f}", end=" ", flush=True)
    
    print(f"\n\nPSO ({PSO_PARTICLES} particles, {PSO_ITERATIONS} iter):", end=" ", flush=True)
    pso_fitness, pso_times = [], []
    for _ in range(N_RUNS):
        start = time.time()
        fit = run_pso()
        pso_fitness.append(fit)
        pso_times.append(time.time() - start)
        print(f"{fit:.4f}", end=" ", flush=True)
    
    print("\n\nRESULTS\n" + "="*50)
    print(f"\n{'Metric':<15} {'GA':>12} {'PSO':>12} {'Diff':>12}")
    print("-"*50)
    print(f"{'Mean Fitness':<15} {np.mean(ga_fitness):>12.4f} {np.mean(pso_fitness):>12.4f} {np.mean(ga_fitness)-np.mean(pso_fitness):>+12.4f}")
    print(f"{'Std Dev':<15} {np.std(ga_fitness):>12.4f} {np.std(pso_fitness):>12.4f}")
    print(f"{'Best':<15} {np.max(ga_fitness):>12.4f} {np.max(pso_fitness):>12.4f}")
    print(f"{'Time (s)':<15} {np.mean(ga_times):>12.2f} {np.mean(pso_times):>12.2f}")
    print(f"{'Speed':<15} {'':>12} {'':>12} {'PSO '+str(np.mean(ga_times)/np.mean(pso_times))[:4]+'x':>12}")
    
    t_stat, p_val = stats.ttest_ind(ga_fitness, pso_fitness, equal_var=False)
    cohens_d = (np.mean(ga_fitness) - np.mean(pso_fitness)) / np.sqrt((np.var(ga_fitness, ddof=1) + np.var(pso_fitness, ddof=1)) / 2)
    
    print("\nSTATISTICS\n" + "="*50)
    print(f"t-stat: {t_stat:>8.4f}")
    print(f"p-value: {p_val:>8.6f}")
    effect = ['negligible','small','medium','large'][min(3,int(abs(cohens_d)/0.3))]
    print(f"Cohen's d: {cohens_d:>8.4f} ({effect})")
    
    if p_val < 0.05:
        better = "GA" if np.mean(ga_fitness) > np.mean(pso_fitness) else "PSO"
        diff = abs(np.mean(ga_fitness)-np.mean(pso_fitness))/min(np.mean(ga_fitness),np.mean(pso_fitness))*100
        print(f"\n✓ {better} significantly better (+{diff:.1f}%)")
    else:
        print(f"\n≈ No significant difference")