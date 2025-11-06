"""
Meal Planner using Genetic Algorithm
Optimizes meal composition based on nutritional requirements and preferences
Author: GitHub Copilot

Key Features:
- Multi-objective optimization for balanced nutrition
- Diversity bonus for varied meals
- Sophisticated mutation operators for meal refinement
- Real-time health profile reporting
"""
import random
import numpy as np
import pandas as pd
from deap import base, creator, tools, algorithms

# ============================================================================
# CONFIGURATION
# ============================================================================
# Data source and algorithm parameters
TRAIN_CSV = r"C:\Users\sivai\OneDrive\Documents\Comp Intelligence\DG4COM---Computational-Intelligence\foods.csv"
N_POP = 150         # Population size
N_GEN = 150         # Number of generations
CX_PB = 0.7         # Crossover probability
MUT_PB = 0.3        # Mutation probability
MAX_WEIGHT_KG = 0.5  # Maximum weight per food item
MIN_WEIGHT_KG = 0.0  # Minimum weight per food item

# Nutritional components to track
NUTRIENT_COLS = [
    "Calories",                              # Energy content
    "Complex_carbs", "Simple_carbs",         # Carbohydrate types
    "Protein",                               # Protein content
    "Sat_fat", "Unsat_fat",                 # Fat types
    "VitA", "VitB", "VitC",                 # Vitamins
    "Iron", "Magnesium", "Phosphorus",       # Minerals
    "Potassium", "Sodium", "Zinc",           # Electrolytes and minerals
    "Manganese", "Selenium",                 # Trace minerals
    "Fiber"                                  # Dietary fiber
]

df = pd.read_csv(TRAIN_CSV, index_col=0).T
missing = [c for c in NUTRIENT_COLS if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

foods = df.index.tolist()
n_foods = len(foods)
PER100_TO_KG_MULT = 10.0

def meal_totals_from_weights(weights):
    arr = np.array(weights)
    totals = (df.values.T * (arr * PER100_TO_KG_MULT)).sum(axis=1)
    return pd.Series(totals, index=df.columns)

def calories_from_macros(meal_totals):
    protein_g = meal_totals["Protein"]
    carbs_g = meal_totals["Complex_carbs"] + meal_totals["Simple_carbs"]
    fat_g = meal_totals["Sat_fat"] + meal_totals["Unsat_fat"]
    return protein_g * 4.0 + carbs_g * 4.0 + fat_g * 9.0

def fitness_components(meal_totals):
    cal = calories_from_macros(meal_totals)
    
    cal_score = 1.0 if 500 <= cal <= 800 else (cal / 500.0 if cal < 500 else max(0.0, 1.0 - (cal - 800.0) / 800.0))
    
    macro_good = meal_totals["Protein"] + meal_totals["Complex_carbs"] + meal_totals["Unsat_fat"]
    macro_bad = meal_totals["Simple_carbs"] + meal_totals["Sat_fat"]
    macro_score = np.tanh((macro_good + 1.0) / (macro_bad + 1.0) / 60.0)
    
    vit_score = np.tanh((meal_totals["VitB"] + meal_totals["VitC"]) / 100.0) - 0.5 * np.tanh(meal_totals["VitA"] / 500.0)
    
    minerals_good = sum(meal_totals[m] for m in ["Iron", "Magnesium", "Phosphorus", "Potassium", "Zinc", "Manganese", "Selenium"])
    mineral_score = np.tanh(minerals_good / 300.0) - np.tanh(meal_totals["Sodium"] / 300.0)
    
    fiber_score = np.tanh(meal_totals["Fiber"] / 10.0)
    
    return cal_score, macro_score, vit_score, mineral_score, fiber_score

def overall_fitness(weights):
    meal_totals = meal_totals_from_weights(weights)
    scores = fitness_components(meal_totals)
    fitness = 0.35 * scores[0] + 0.30 * scores[1] + 0.15 * scores[2] + 0.15 * scores[3] + 0.05 * scores[4]
    
    food_diversity = np.count_nonzero(np.array(weights) > 0.02)
    diversity_bonus = 1.08 if food_diversity >= 10 else (1.05 if food_diversity >= 7 else (1.00 if food_diversity >= 5 else 0.95))
    fitness *= diversity_bonus
    
    cal = calories_from_macros(meal_totals)
    if cal < 500 or cal > 800:
        fitness *= 0.1 if cal < 400 or cal > 1000 else 0.5
        
    return (fitness if not np.isnan(fitness) else -1.0,)

if hasattr(creator, "FitnessMax"): del creator.FitnessMax
if hasattr(creator, "Individual"): del creator.Individual
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

toolbox = base.Toolbox()

def init_diverse_individual():
    individual = [0.0] * n_foods
    for idx in random.sample(range(n_foods), random.randint(6, 12)):
        individual[idx] = random.uniform(0.02, MAX_WEIGHT_KG * 0.5)
    return creator.Individual(individual)

toolbox.register("individual", init_diverse_individual)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("evaluate", overall_fitness)

def cxBlend_clamped(ind1, ind2, alpha=0.5):
    tools.cxBlend(ind1, ind2, alpha)
    for i in range(len(ind1)):
        ind1[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, ind1[i]))
        ind2[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, ind2[i]))
    return ind1, ind2

toolbox.register("mate", cxBlend_clamped, alpha=0.4)

def mut_weights(individual):
    for i in range(len(individual)):
        if random.random() < 0.2:
            individual[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, individual[i] + random.gauss(0, 0.08)))
        if random.random() < 0.05 and individual[i] < 0.03:
            individual[i] = 0.0
        if random.random() < 0.05 and individual[i] > 0.03:
            j = random.randint(0, len(individual) - 1)
            if j != i:
                transfer = individual[i] * random.uniform(0.4, 0.8)
                individual[i] -= transfer
                individual[j] = min(MAX_WEIGHT_KG, individual[j] + transfer)
    
    if random.random() < 0.08:
        unused_idx = [i for i, w in enumerate(individual) if w < 0.01]
        if unused_idx:
            individual[random.choice(unused_idx)] = random.uniform(0.02, 0.1)
    return (individual,)

toolbox.register("mutate", mut_weights)
toolbox.register("select", tools.selTournament, tournsize=3)

def evolve_and_report():
    pop = toolbox.population(n=N_POP)
    hof = tools.HallOfFame(1)
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("max", np.max)
    
    pop, log = algorithms.eaSimple(pop, toolbox, CX_PB, MUT_PB, N_GEN, stats=stats, halloffame=hof, verbose=False)
    
    best = hof[0]
    best_totals = meal_totals_from_weights(best)
    best_cal = calories_from_macros(best_totals)
    
    weights = np.array(best)
    meal_items = [(foods[i], round(float(weights[i]), 3)) for i in np.where(weights > 0.02)[0]]
    if not meal_items:
        top_idx = np.argsort(weights)[-2:]
        meal_items = [(foods[i], round(float(weights[i]), 3)) for i in top_idx]
    
    print("\n=== OPTIMAL MEAL ===")
    print("\nMeal items:")
    for name, w in meal_items:
        print(f"  ({name}, {w})")
    
    print(f"\nTotal: {best_cal:.0f} kcal")
    print("\nHealth Profile:")
    print(f"  {'✓' if best_totals['Protein'] > 30 else '•'} Protein: {best_totals['Protein']:.1f}g")
    print(f"  {'✓' if best_totals['Complex_carbs'] > 80 else '•'} Complex carbs: {best_totals['Complex_carbs']:.1f}g")
    print(f"  {'✓' if best_totals['Unsat_fat'] > 5 else '•'} Unsaturated fat: {best_totals['Unsat_fat']:.1f}g")
    print(f"  {'✓' if best_totals['Sat_fat'] < 5 else '⚠'} Saturated fat: {best_totals['Sat_fat']:.1f}g")
    print(f"  {'✓' if best_totals['Simple_carbs'] < 15 else '⚠'} Simple carbs: {best_totals['Simple_carbs']:.1f}g")
    print(f"  • Vitamins B&C: {best_totals['VitB']:.1f} + {best_totals['VitC']:.1f}")
    print(f"  • Sodium: {best_totals['Sodium']:.1f}mg")
    print(f"  • Fiber: {best_totals['Fiber']:.1f}g")
    print(f"\nFitness: {best.fitness.values[0]:.2f}")
    print(f"{'✓' if 500 <= best_cal <= 800 else '⚠'} Calories: {best_cal:.0f} kcal (target: 500-800)")

if __name__ == "__main__":
    evolve_and_report()