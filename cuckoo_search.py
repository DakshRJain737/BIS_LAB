import numpy as np

# Multi-area hybrid power grid optimization (toy model)
# Cuckoo Search minimizes a synthetic objective representing
# generation cost, losses and inter-area imbalance.

def objective(x):
    n = len(x) // 3

    generation = x[:n]
    renewable = x[n:2*n]
    tie_line = x[2*n:]

    generation_cost = np.sum(0.01 * generation**2 + 2 * generation)
    renewable_penalty = np.sum((renewable - 50)**2 * 0.02)
    tie_line_penalty = np.sum(tie_line**2 * 0.05)

    total_generation = np.sum(generation + renewable)
    imbalance_penalty = (total_generation - 300)**2 * 0.1

    return (
        generation_cost
        + renewable_penalty
        + tie_line_penalty
        + imbalance_penalty
    )


def levy_flight(size):
    beta = 1.5
    sigma = (
        np.math.gamma(1 + beta) * np.sin(np.pi * beta / 2)
        / (
            np.math.gamma((1 + beta) / 2)
            * beta * 2**((beta - 1) / 2)
        )
    ) ** (1 / beta)

    u = np.random.normal(0, sigma, size)
    v = np.random.normal(0, 1, size)

    return u / np.abs(v)**(1 / beta)


def cuckoo_search(
    dimensions,
    nests=25,
    iterations=100,
    pa=0.25,
    lower=0,
    upper=100
):

    population = np.random.uniform(
        lower, upper, (nests, dimensions)
    )

    fitness = np.array([objective(x) for x in population])

    best_idx = np.argmin(fitness)
    best_nest = population[best_idx].copy()
    best_score = fitness[best_idx]

    for iteration in range(iterations):

        # Levy flight exploration
        for i in range(nests):
            step = levy_flight(dimensions)

            new_nest = population[i] + 0.01 * step * (
                population[i] - best_nest
            )

            new_nest = np.clip(new_nest, lower, upper)
            new_score = objective(new_nest)

            j = np.random.randint(nests)

            if new_score < fitness[j]:
                population[j] = new_nest
                fitness[j] = new_score

        # Abandon worst nests
        abandon = int(pa * nests)

        worst_indices = np.argsort(fitness)[-abandon:]

        for idx in worst_indices:
            population[idx] = np.random.uniform(
                lower, upper, dimensions
            )
            fitness[idx] = objective(population[idx])

        # Update global best
        best_idx = np.argmin(fitness)

        if fitness[best_idx] < best_score:
            best_score = fitness[best_idx]
            best_nest = population[best_idx].copy()

        if (iteration + 1) % 20 == 0:
            print(
                f"Iteration {iteration + 1}: "
                f"Best Cost = {best_score:.4f}"
            )

    return best_nest, best_score


if __name__ == "__main__":
    np.random.seed(42)

    # 3 areas:
    # Generation, renewable generation, tie-line variables
    dimensions = 9

    solution, cost = cuckoo_search(dimensions)

    print("\nOptimal Solution:")
    print("Best Cost:", cost)

    print("Area Generation:", solution[:3])
    print("Renewable Output:", solution[3:6])
    print("Tie-Line Flow:", solution[6:9])
