import numpy as np

def ant_colony_tsp(distances, n_ants=20, iterations=100,
                    alpha=1, beta=2, evaporation=0.5, Q=100):

    n = len(distances)
    pheromone = np.ones((n, n))
    best_path, best_cost = None, float("inf")

    for _ in range(iterations):
        paths, costs = [], []

        for _ in range(n_ants):
            start = np.random.randint(n)
            path = [start]
            visited = set(path)

            while len(path) < n:
                current = path[-1]
                candidates = [c for c in range(n) if c not in visited]

                probabilities = np.array([
                    pheromone[current, c] ** alpha *
                    (1 / distances[current, c]) ** beta
                    for c in candidates
                ])

                probabilities /= probabilities.sum()
                next_city = np.random.choice(candidates, p=probabilities)

                path.append(next_city)
                visited.add(next_city)

            path.append(start)

            cost = sum(
                distances[path[i]][path[i + 1]]
                for i in range(n)
            )

            paths.append(path)
            costs.append(cost)

            if cost < best_cost:
                best_cost = cost
                best_path = path.copy()

        # Pheromone evaporation
        pheromone *= (1 - evaporation)

        # Pheromone deposition
        for path, cost in zip(paths, costs):
            for i in range(n):
                a, b = path[i], path[i + 1]
                pheromone[a, b] += Q / cost
                pheromone[b, a] += Q / cost

    return best_path, best_cost


if __name__ == "__main__":
    np.random.seed(42)

    distances = np.array([
        [0, 10, 15, 20],
        [10, 0, 35, 25],
        [15, 35, 0, 30],
        [20, 25, 30, 0]
    ])

    path, cost = ant_colony_tsp(distances)

    print("Best Path:", path)
    print("Minimum Cost:", cost)
