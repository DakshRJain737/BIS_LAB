import numpy as np

# Grey Wolf Optimization (GWO)
# Manufacturing operation sequencing using a permutation-based
# representation and a simulated production scheduling objective.

# Processing time matrix:
# Rows = jobs, Columns = machines
processing_time = np.array([
    [3, 2, 4],
    [2, 5, 3],
    [4, 3, 2],
    [5, 2, 3],
    [3, 4, 2]
])

n_jobs, n_machines = processing_time.shape


def fitness(sequence):
    """Calculate makespan using a flow-shop scheduling model."""
    completion = np.zeros((n_jobs, n_machines))

    for i, job in enumerate(sequence):
        for machine in range(n_machines):
            job_time = processing_time[job, machine]

            if machine == 0:
                completion[i, machine] = (
                    completion[i - 1, machine] + job_time
                    if i > 0 else job_time
                )
            elif i == 0:
                completion[i, machine] = (
                    completion[i, machine - 1] + job_time
                )
            else:
                completion[i, machine] = (
                    max(
                        completion[i - 1, machine],
                        completion[i, machine - 1]
                    ) + job_time
                )

    return completion[-1, -1]


def gwo(population_size=20, iterations=100):
    n = n_jobs

    # Initialize wolves as job permutations
    wolves = np.array([
        np.random.permutation(n)
        for _ in range(population_size)
    ])

    scores = np.array([fitness(w) for w in wolves])

    alpha = wolves[np.argmin(scores)].copy()
    alpha_score = np.min(scores)

    beta_idx = np.argsort(scores)[1]
    beta = wolves[beta_idx].copy()

    delta_idx = np.argsort(scores)[2]
    delta = wolves[delta_idx].copy()

    for iteration in range(iterations):

        a = 2 - 2 * iteration / iterations

        for i in range(population_size):

            # Continuous GWO-inspired updates
            r1, r2 = np.random.rand(n), np.random.rand(n)
            A1 = 2 * a * r1 - a
            C1 = 2 * r2

            D_alpha = np.abs(C1 * alpha - wolves[i])
            X1 = alpha - A1 * D_alpha

            r1, r2 = np.random.rand(n), np.random.rand(n)
            A2 = 2 * a * r1 - a
            C2 = 2 * r2

            D_beta = np.abs(C2 * beta - wolves[i])
            X2 = beta - A2 * D_beta

            r1, r2 = np.random.rand(n), np.random.rand(n)
            A3 = 2 * a * r1 - a
            C3 = 2 * r2

            D_delta = np.abs(C3 * delta - wolves[i])
            X3 = delta - A3 * D_delta

            # Combine wolf positions
            new_position = (X1 + X2 + X3) / 3

            # Convert position into a job permutation
            new_sequence = np.argsort(new_position)

            new_score = fitness(new_sequence)

            if new_score < scores[i]:
                wolves[i] = new_sequence
                scores[i] = new_score

        # Update alpha, beta and delta
        sorted_indices = np.argsort(scores)

        alpha = wolves[sorted_indices[0]].copy()
        alpha_score = scores[sorted_indices[0]]

        beta = wolves[sorted_indices[1]].copy()
        delta = wolves[sorted_indices[2]].copy()

        if (iteration + 1) % 10 == 0:
            print(
                f"Iteration {iteration + 1}: "
                f"Best Makespan = {alpha_score}"
            )

    return alpha, alpha_score


if __name__ == "__main__":
    np.random.seed(42)

    best_sequence, best_makespan = gwo()

    print("\nOptimal Operation Sequence:", best_sequence)
    print("Minimum Makespan:", best_makespan)
