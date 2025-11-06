import random
import numpy as np
import pandas as pd
from deap import base, creator, tools
import time
from scipy.stats import ttest_ind

MIN_WEIGHT_KG, MAX_WEIGHT_KG = 0.02, 0.5
N_POP, N_GEN = 250, 50
MUT_PB, CX_PB = 0.1, 0.6
TOURNAMENT_SIZE = 3
SHARING_RADIUS, ALPHA = 0.3, 1.0
N_RUNS = 10

class FoodDB:
    _instance = None
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            df = pd.read_csv(r'C:\Users\sivai\OneDrive\Documents\Comp Intelligence\DG4COM---Computational-Intelligence\foods.csv', index_col=0)
            cls._instance.df = df
            cls._instance.foods = df.columns.tolist()
        return cls._instance

def fitness(individual):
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

def euclidean_distance(ind1, ind2):
    return np.sqrt(sum((a - b)**2 for a, b in zip(ind1, ind2)))

def calculate_diversity(population):
    if len(population) < 2: return 0.0
    distances = [euclidean_distance(population[i], population[j]) 
                for i in range(len(population)) 
                for j in range(i+1, len(population))]
    return np.mean(distances) if distances else 0.0

def sharing_function(distance, sigma_share, alpha):
    return 1.0 - (distance / sigma_share) ** alpha if distance < sigma_share else 0.0

def apply_fitness_sharing(population, sigma_share=SHARING_RADIUS, alpha=ALPHA):
    n = len(population)
    niche_counts = []
    for i in range(n):
        niche_count = sum(sharing_function(euclidean_distance(population[i], population[j]), 
                                         sigma_share, alpha) for j in range(n))
        niche_counts.append(niche_count)
    
    for i, ind in enumerate(population):
        if niche_counts[i] > 0:
            ind.fitness.values = (ind.fitness.values[0] / niche_counts[i],)

def init_individual():
    db = FoodDB()
    ind = [0.0] * len(db.foods)
    for i in random.sample(range(len(db.foods)), random.randint(6, 12)):
        ind[i] = random.uniform(MIN_WEIGHT_KG, MAX_WEIGHT_KG * 0.4)
    return ind

def crossover(ind1, ind2):
    for i in range(len(ind1)):
        if random.random() < 0.5:
            gamma = (1 + 0.8) * random.random() - 0.4
            ind1[i], ind2[i] = ((1-gamma)*ind1[i] + gamma*ind2[i]), (gamma*ind1[i] + (1-gamma)*ind2[i])
            ind1[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, ind1[i]))
            ind2[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, ind2[i]))
    return ind1, ind2

def mutate(ind):
    for i in range(len(ind)):
        if random.random() < 0.3:
            ind[i] = (ind[i] + random.gauss(0, 0.05) if random.random() < 0.4 else
                     ind[i] * random.uniform(0.8, 1.2) if random.random() < 0.7 else
                     random.uniform(MIN_WEIGHT_KG, MAX_WEIGHT_KG * 0.3))
            ind[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, ind[i]))
    return (ind,)

def setup_ga():
    if hasattr(creator, "FitnessMax"): del creator.FitnessMax
    if hasattr(creator, "Individual"): del creator.Individual
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)
    
    toolbox = base.Toolbox()
    toolbox.register("individual", tools.initIterate, creator.Individual, init_individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", fitness)
    toolbox.register("mate", crossover)
    toolbox.register("mutate", mutate)
    toolbox.register("select", tools.selTournament, tournsize=TOURNAMENT_SIZE)
    
    return toolbox

def run_ga(use_sharing=False):
    toolbox = setup_ga()
    pop = toolbox.population(n=N_POP)
    hof = tools.HallOfFame(1)
    
    for ind in pop:
        ind.fitness.values = toolbox.evaluate(ind)
    
    if use_sharing:
        original_best = max(ind.fitness.values[0] for ind in pop)
        apply_fitness_sharing(pop)
    else:
        original_best = pop[0].fitness.values[0]
    
    hof.update(pop)
    diversity_history = [calculate_diversity(pop)]
    fitness_history = [original_best]
    
    for _ in range(N_GEN):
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
        
        if use_sharing:
            original_best = max(ind.fitness.values[0] for ind in offspring)
            apply_fitness_sharing(offspring)
        
        pop[:] = offspring
        
        diversity_history.append(calculate_diversity(pop))
        fitness_history.append(original_best)
    
    if use_sharing:
        for ind in pop:
            ind.fitness.values = toolbox.evaluate(ind)
    
    hof.update(pop)
    return {'best_fitness': hof[0].fitness.values[0],
            'diversity_history': diversity_history,
            'fitness_history': fitness_history,
            'final_diversity': diversity_history[-1]}

def compare_algorithms():
    print("\nDIVERSITY ANALYSIS - FITNESS SHARING")
    print(f"\nParameters: pop={N_POP}, gen={N_GEN}, mut={MUT_PB}, cx={CX_PB}")
    print(f"Sharing: radius={SHARING_RADIUS}, alpha={ALPHA}")
    
    results = {'original': {'fitness': [], 'diversity': [], 'time': []},
              'sharing': {'fitness': [], 'diversity': [], 'time': []}}
    
    for alg in ['original', 'sharing']:
        print(f"\nRunning {alg.upper()} GA ({N_RUNS} runs)")
        for run in range(N_RUNS):
            start = time.time()
            result = run_ga(use_sharing=(alg == 'sharing'))
            elapsed = time.time() - start
            
            results[alg]['fitness'].append(result['best_fitness'])
            results[alg]['diversity'].append(result['final_diversity'])
            results[alg]['time'].append(elapsed)
            print(f"Run {run+1}: fit={result['best_fitness']:.4f}, div={result['final_diversity']:.4f}, t={elapsed:.2f}s")
    
    print("\nRESULTS")
    for metric in ['fitness', 'diversity']:
        orig_mean = np.mean(results['original'][metric])
        shar_mean = np.mean(results['sharing'][metric])
        t_stat, p_val = ttest_ind(results['original'][metric], results['sharing'][metric])
        diff = ((shar_mean - orig_mean) / orig_mean * 100)
        
        print(f"\n{metric.upper()}")
        print(f"Original: {orig_mean:.4f} ± {np.std(results['original'][metric]):.4f}")
        print(f"Sharing:  {shar_mean:.4f} ± {np.std(results['sharing'][metric]):.4f}")
        print(f"Change:   {diff:+.1f}% ({'significant' if p_val < 0.05 else 'not significant'})")
    
    time_overhead = ((np.mean(results['sharing']['time']) - np.mean(results['original']['time'])) / 
                    np.mean(results['original']['time']) * 100)
    print(f"\nTime overhead: +{time_overhead:.1f}%")
    
    return results

if __name__ == "__main__":
    compare_algorithms()