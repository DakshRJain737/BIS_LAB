import numpy as np

# Synthetic objective function
# This is an illustrative optimization landscape,
# not a biological prediction model.

def fitness(chromosome):
    x1, x2, x3, x4 = chromosome

    target = np.array([0.75, 0.60, 0.80, 0.50])

    error = np.sum((chromosome - target) ** 2)

    # Synthetic interaction term
    interaction = 0.1 * (x1 * x3 + x2 * x4)

    return -error + interaction


def gep_optimize(population_size=50, generations=100):

    dimensions = 4

    # Random chromosome initialization
    population = np.random.rand(
        population_size, dimensions
    )

    best = None
    best_score = -float("inf")

    for generation in range(generations):

        scores = np.array([
            fitness(chromosome)
            for chromosome in population
        ])

        # Find current best chromosome
        best_idx = np.argmax(scores)

        if scores[best_idx] > best_score:
            best_score = scores[best_idx]
            best = population[best_idx].copy()

        new_population = []

        # Elitism
        new_population.append(best.copy())

        while len(new_population) < population_size:

            # Tournament selection
            idx = np.random.choice(
                population_size, 3, replace=False
            )

            parent1 = population[
                idx[np.argmax(scores[idx])]
            ]

            idx = np.random.choice(
                population_size, 3, replace=False
            )

            parent2 = population[
                idx[np.argmax(scores[idx])]
            ]

            # Crossover
            mask = np.random.rand(dimensions) < 0.5

            child = np.where(mask, parent1, parent2)

            # Mutation
            mutation_mask = np.random.rand(
                dimensions
            ) < 0.2

            child[mutation_mask] += np.random.normal(
                0, 0.1, mutation_mask.sum()
            )

            child = np.clip(child, 0, 1)

            new_population.append(child)

        population = np.array(new_population)

        if (generation + 1) % 20 == 0:
            print(
                f"Generation {generation + 1}: "
                f"Fitness = {best_score:.6f}"
            )

    return best, best_score


if __name__ == "__main__":

    np.random.seed(42)

    best_parameters, best_fitness = gep_optimize()

    print("\nOptimization Complete")
    print("Best Parameters:", best_parameters)
    print("Best Fitness:", best_fitness)

    labels = [
        "Transcriptional strength",
        "mRNA stability",
        "Translation efficiency",
        "Protein stability"
    ]

    for label, value in zip(labels, best_parameters):
        print(f"{label}: {value:.4f}")
