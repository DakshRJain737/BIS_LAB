import numpy as np
from concurrent.futures import ThreadPoolExecutor

# Simulated laboratory objective
# Goal: discover parameters that maximize the score

TARGET = np.array([2.0, -1.0, 3.0])

def experiment(candidate):
    error = np.sum((candidate - TARGET) ** 2)
    return -error


def parallel_cellular_algorithm(
    grid_size=4,
    generations=100,
    dimensions=3
):

    bounds = (-5, 5)

    # Initialize cellular grid
    grid = np.random.uniform(
        bounds[0], bounds[1],
        (grid_size, grid_size, dimensions)
    )

    fitness = np.zeros((grid_size, grid_size))

    # Evaluate all cells in parallel
    def evaluate_grid(grid):
        candidates = grid.reshape(-1, dimensions)

        with ThreadPoolExecutor() as executor:
            results = list(executor.map(experiment, candidates))

        return np.array(results).reshape(grid_size, grid_size)

    fitness = evaluate_grid(grid)

    best_idx = np.unravel_index(
        np.argmax(fitness), fitness.shape
    )

    best = grid[best_idx].copy()
    best_score = fitness[best_idx]

    for generation in range(generations):

        new_grid = grid.copy()

        # Process every cell
        for i in range(grid_size):
            for j in range(grid_size):

                # Cellular neighbourhood
                neighbors = [
                    ((i - 1) % grid_size, j),
                    ((i + 1) % grid_size, j),
                    (i, (j - 1) % grid_size),
                    (i, (j + 1) % grid_size)
                ]

                local_best_idx = max(
                    neighbors + [(i, j)],
                    key=lambda p: fitness[p]
                )

                local_best = grid[local_best_idx]

                # AI-inspired guided search
                candidate = (
                    grid[i, j]
                    + 0.5 * (local_best - grid[i, j])
                    + 0.2 * (best - grid[i, j])
                    + np.random.normal(0, 0.3, dimensions)
                )

                # Keep parameters within bounds
                candidate = np.clip(
                    candidate, bounds[0], bounds[1]
                )

                new_grid[i, j] = candidate

        # Parallel experiment evaluation
        new_fitness = evaluate_grid(new_grid)

        # Greedy cell replacement
        improved = new_fitness >= fitness

        grid = np.where(
            improved[:, :, None],
            new_grid,
            grid
        )

        fitness = np.where(
            improved, new_fitness, fitness
        )

        # Update global best
        current_idx = np.unravel_index(
            np.argmax(fitness), fitness.shape
        )

        if fitness[current_idx] > best_score:
            best = grid[current_idx].copy()
            best_score = fitness[current_idx]

        if (generation + 1) % 10 == 0:
            print(
                f"Generation {generation + 1}: "
                f"Best score = {best_score:.6f}"
            )

    return best, best_score


if __name__ == "__main__":
    np.random.seed(42)

    best_candidate, score = parallel_cellular_algorithm()

    print("\nDiscovery completed")
    print("Best parameters:", best_candidate)
    print("Best score:", score)
