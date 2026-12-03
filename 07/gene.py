
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ==========================================
# 1. LOAD ENGINEERING DESIGN DATA
# ==========================================

df = pd.read_csv("beam_data.csv")

features = ["hw", "tw", "a1", "a3", "tau_y"]

# Use rho when it is available
if "rho" in df.columns:
    features.append("rho")

X = df[features].values
y = df["Vu"].values

# Remove missing values
valid = np.isfinite(X).all(axis=1) & np.isfinite(y)
X, y = X[valid], y[valid]

# Split: 70% training, 15% validation, 15% testing
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42
)

# Normalize the data
sx = StandardScaler()
sy = StandardScaler()

X_train = sx.fit_transform(X_train)
X_val = sx.transform(X_val)
X_test = sx.transform(X_test)

y_train = sy.fit_transform(y_train.reshape(-1, 1)).ravel()
y_val_scaled = sy.transform(y_val.reshape(-1, 1)).ravel()

# ==========================================
# 2. GEP PARAMETERS
# ==========================================

POP_SIZE = 150
HEAD_SIZE = 12
NUM_GENES = 4
GENERATIONS = 200

MUTATION_RATE = 0.03
CROSSOVER_RATE = 0.70
ELITE_SIZE = 2

random.seed(42)
np.random.seed(42)

FUNCTIONS = ["+", "-", "*", "/"]
TERMINALS = [f"x{i}" for i in range(X.shape[1])]

# Binary functions: tail length = head size + 1
TAIL_SIZE = HEAD_SIZE + 1
GENE_LENGTH = HEAD_SIZE + TAIL_SIZE

# ==========================================
# 3. CREATE RANDOM GENE
# ==========================================

def create_gene():

    head = [
        random.choice(FUNCTIONS + TERMINALS)
        for _ in range(HEAD_SIZE)
    ]

    tail = [
        random.choice(TERMINALS)
        for _ in range(TAIL_SIZE)
    ]

    return head + tail


def create_chromosome():

    return [
        create_gene()
        for _ in range(NUM_GENES)
    ]


# ==========================================
# 4. GENE EXPRESSION
# Karva-style breadth-first decoding
# ==========================================

def express_gene(gene):

    root = [gene[0], []]
    queue = [root]
    position = 1

    while queue and position < len(gene):

        node = queue.pop(0)

        if node[0] in FUNCTIONS:

            for _ in range(2):

                child = [gene[position], []]
                position += 1

                node[1].append(child)

                if child[0] in FUNCTIONS:
                    queue.append(child)

    return root


# ==========================================
# 5. EVALUATE EXPRESSION TREE
# ==========================================

def evaluate_tree(node, X):

    symbol, children = node

    if symbol.startswith("x"):

        index = int(symbol[1:])
        return X[:, index]

    left = evaluate_tree(children[0], X)
    right = evaluate_tree(children[1], X)

    with np.errstate(all="ignore"):

        if symbol == "+":
            result = left + right

        elif symbol == "-":
            result = left - right

        elif symbol == "*":
            result = left * right

        elif symbol == "/":
            result = np.divide(
                left,
                right,
                out=np.ones_like(left),
                where=np.abs(right) > 1e-6
            )

    return np.nan_to_num(
        np.clip(result, -1e4, 1e4),
        nan=0.0,
        posinf=1e4,
        neginf=-1e4
    )


# ==========================================
# 6. CHROMOSOME EXPRESSION
# Four genes linked by multiplication
# ==========================================

def predict(chromosome, X):

    gene_outputs = []

    for gene in chromosome:

        tree = express_gene(gene)
        output = evaluate_tree(tree, X)

        gene_outputs.append(output)

    result = np.ones(len(X))

    for output in gene_outputs:

        result = result * output
        result = np.clip(result, -1e4, 1e4)

    return np.nan_to_num(
        result,
        nan=0.0,
        posinf=1e4,
        neginf=-1e4
    )


# ==========================================
# 7. FITNESS EVALUATION
# ==========================================

def fitness(chromosome):

    prediction = predict(chromosome, X_train)

    error = np.sqrt(
        np.mean((y_train - prediction) ** 2)
    )

    return error if np.isfinite(error) else 1e10


# ==========================================
# 8. TOURNAMENT SELECTION
# ==========================================

def selection(population):

    candidates = random.sample(
        population,
        3
    )

    return min(
        candidates,
        key=fitness
    )


# ==========================================
# 9. CROSSOVER
# ==========================================

def crossover(parent1, parent2):

    child1 = [
        gene.copy() for gene in parent1
    ]

    child2 = [
        gene.copy() for gene in parent2
    ]

    if random.random() < CROSSOVER_RATE:

        for g in range(NUM_GENES):

            point = random.randint(
                1, GENE_LENGTH - 1
            )

            child1[g] = (
                parent1[g][:point]
                + parent2[g][point:]
            )

            child2[g] = (
                parent2[g][:point]
                + parent1[g][point:]
            )

    return child1, child2


# ==========================================
# 10. MUTATION
# ==========================================

def mutation(chromosome):

    for gene in chromosome:

        for i in range(GENE_LENGTH):

            if random.random() < MUTATION_RATE:

                if i < HEAD_SIZE:

                    gene[i] = random.choice(
                        FUNCTIONS + TERMINALS
                    )

                else:

                    gene[i] = random.choice(
                        TERMINALS
                    )

    return chromosome


# ==========================================
# 11. INITIAL POPULATION
# ==========================================

population = [
    create_chromosome()
    for _ in range(POP_SIZE)
]

best_model = None
best_val_error = float("inf")

history = []


# ==========================================
# 12. MAIN GEP OPTIMIZATION
# ==========================================

for generation in range(GENERATIONS):

    scores = [
        fitness(individual)
        for individual in population
    ]

    # Preserve elite chromosomes
    elite_indices = np.argsort(scores)[:ELITE_SIZE]

    new_population = [
        [
            gene.copy()
            for gene in population[i]
        ]
        for i in elite_indices
    ]

    # Generate offspring
    while len(new_population) < POP_SIZE:

        parent1 = selection(population)
        parent2 = selection(population)

        child1, child2 = crossover(
            parent1, parent2
        )

        child1 = mutation(child1)
        child2 = mutation(child2)

        new_population.append(child1)

        if len(new_population) < POP_SIZE:
            new_population.append(child2)

    population = new_population

    # Find best training chromosome
    current_best = min(
        population,
        key=fitness
    )

    # Validation-based model selection
    val_prediction = predict(current_best, X_val)

    val_error = np.sqrt(
        np.mean(
            (y_val_scaled - val_prediction) ** 2
        )
    )

    if val_error < best_val_error:

        best_val_error = val_error

        best_model = [
            gene.copy()
            for gene in current_best
        ]

    history.append(best_val_error)

    if generation % 20 == 0:

        print(
            "Generation:", generation,
            "Validation RMSE:", round(best_val_error, 4)
        )


# ==========================================
# 13. FINAL TESTING
# ==========================================

test_prediction_scaled = predict(
    best_model, X_test
)

test_prediction = sy.inverse_transform(
    test_prediction_scaled.reshape(-1, 1)
).ravel()

# Actual output is in kN
rmse = np.sqrt(
    mean_squared_error(y_test, test_prediction)
)

mae = mean_absolute_error(
    y_test, test_prediction
)

r2 = r2_score(
    y_test, test_prediction
)

print("\n===== GEP OPTIMIZATION RESULTS =====")

print("Number of chromosomes:", POP_SIZE)
print("Head size:", HEAD_SIZE)
print("Number of genes:", NUM_GENES)

print("R2 Score:", round(r2, 4))
print("RMSE:", round(rmse, 2), "kN")
print("MAE:", round(mae, 2), "kN")


# ==========================================
# 14. PREDICTION COMPARISON
# ==========================================

comparison = pd.DataFrame({
    "Actual Shear Capacity (kN)": y_test,
    "Predicted Shear Capacity (kN)": test_prediction
})

print("\nPrediction comparison:")
print(comparison.to_string(index=False))


# ==========================================
# 15. CONVERGENCE GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(history, color="blue")

plt.xlabel("Generation")
plt.ylabel("Best Validation RMSE")

plt.title("GEP Optimization Convergence")

plt.grid(True)
plt.show()


# ==========================================
# 16. ACTUAL VS PREDICTED GRAPH
# ==========================================

plt.figure(figsize=(7, 5))

plt.scatter(
    y_test,
    test_prediction,
    color="green"
)

minimum = min(y_test.min(), test_prediction.min())
maximum = max(y_test.max(), test_prediction.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    "r--"
)

plt.xlabel("Actual Shear Capacity (kN)")
plt.ylabel("Predicted Shear Capacity (kN)")

plt.title("Actual vs Predicted Shear Capacity")

plt.grid(True)
plt.show()
