
import copy
import json
import math
import random
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import fbeta_score


# ============================================================
# 1. CONFIGURATION: DATASET
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "02_standard_scaling"
OUTPUT_DIR = BASE_DIR / "03_genetic_algorithm"

N_FOLDS = 5

# Percentage of each training fold reserved for validation.
# Range: 0.1 - 0.4
VALIDATION_SIZE = 0.20

# Random seed for reproducibility.
RANDOM_STATE = 42

# Device: "cuda" if available, otherwise "cpu".
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Dataset columns after encoding.
COLUMN_NAMES = [
    "age",
    "sex",
    "cp_1.0",
    "cp_2.0",
    "cp_3.0",
    "cp_4.0",
    "trestbps",
    "chol",
    "fbs",
    "restecg_0.0",
    "restecg_1.0",
    "restecg_2.0",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal_3.0",
    "thal_6.0",
    "thal_7.0",
    "num"
]

TARGET_COLUMN = "num"

FEATURE_COLUMNS = [
    column for column in COLUMN_NAMES
    if column != TARGET_COLUMN
]

INPUT_SIZE = len(FEATURE_COLUMNS)


# ============================================================
# 2. CONFIGURATION: GENETIC ALGORITHM PARAMETERS
# ============================================================

# Population size.
# Range to consider: 10 - 100
POPULATION_SIZE = 15

# Maximum number of generations.
# Range to consider: 10 - 100
MAX_GENERATIONS = 30

# Probability of crossover between two selected parents.
# Range: 0.0 - 1.0
CROSSOVER_PROBABILITY = 0.5

# Probability of mutating each gene independently.
# Range: 0.0 - 1.0
MUTATION_PROBABILITY = 0.3

# Number of best individuals copied to the next generation.
# Range: 1 - POPULATION_SIZE - 1
ELITISM = 2

# Tournament selection size.
# Range: 2 - POPULATION_SIZE
TOURNAMENT_SIZE = 3


# ============================================================
# 3. CONFIGURATION: TRAINING PARAMETERS
# ============================================================

# Maximum training epochs for each individual.
# Default: 100
# Range to consider: 50 - 300
MAX_EPOCHS = 50

# Stop training if validation loss does not improve.
# Range to consider: 5 - 30
EARLY_STOPPING_PATIENCE = 5

# Minimum required improvement in validation loss.
# Range to consider: 0.00001 - 0.01
MIN_DELTA = 0.001

# F2-score beta.
# Fixed at 2 as requested.
F_BETA = 2.0


# ============================================================
# 4. CONFIGURATION: GENES / HYPERPARAMETER SEARCH SPACE
# ============================================================

# ------------------------------------------------------------
# Gene 1: Number of hidden layers
# ------------------------------------------------------------

# Minimum hidden layers: 1
# Maximum hidden layers: 5
MIN_HIDDEN_LAYERS = 1
MAX_HIDDEN_LAYERS = 5


# ------------------------------------------------------------
# Gene 2: Number of neurons in each hidden layer
# ------------------------------------------------------------

# First hidden layer:
# Minimum: 16
# Maximum: 256
FIRST_LAYER_MIN_NEURONS = 20
FIRST_LAYER_MAX_NEURONS = 64

# Subsequent hidden layers:
# Minimum: 8
# Maximum: 256
OTHER_LAYER_MIN_NEURONS = 1
OTHER_LAYER_MAX_NEURONS = 32

# Constraint:
# Every hidden layer after the first must have no more
# neurons than the preceding hidden layer.


# ------------------------------------------------------------
# Gene 3: Activation function
# ------------------------------------------------------------

# Available options:
# "ReLU", "LeakyReLU", "ELU", "Tanh"
ACTIVATION_OPTIONS = [
    "ReLU",
    "Tanh"
]


# ------------------------------------------------------------
# Gene 4: Dropout rate
# ------------------------------------------------------------

# Minimum: 0.0
# Maximum: 0.5
DROPOUT_MIN = 0.1
DROPOUT_MAX = 0.5


# ------------------------------------------------------------
# Gene 5: Learning rate
# ------------------------------------------------------------

# Minimum: 0.00001
# Maximum: 0.01
# Sampling: Logarithmic
LEARNING_RATE_MIN = 0.00001
LEARNING_RATE_MAX = 0.001


# ------------------------------------------------------------
# Gene 6: Weight decay
# ------------------------------------------------------------

# Minimum: 0.000001
# Maximum: 0.01
# Sampling: Logarithmic
WEIGHT_DECAY_MIN = 0.000001
WEIGHT_DECAY_MAX = 0.01


# ------------------------------------------------------------
# Gene 7: Batch size
# ------------------------------------------------------------

# Available options:
BATCH_SIZE_OPTIONS = [
    16,
    32
]


# ------------------------------------------------------------
# Gene 8: F2-score threshold
# ------------------------------------------------------------

# Minimum: 0.1
# Maximum: 0.9
THRESHOLD_MIN = 0.1
THRESHOLD_MAX = 0.9


# ============================================================
# 5. CONFIGURATION VALIDATION
# ============================================================

if POPULATION_SIZE < 2:
    raise ValueError("Population size must be at least 2.")

if not 1 <= ELITISM < POPULATION_SIZE:
    raise ValueError("Elitism must be between 1 and population size - 1.")

if not 0 <= CROSSOVER_PROBABILITY <= 1:
    raise ValueError("Invalid crossover probability.")

if not 0 <= MUTATION_PROBABILITY <= 1:
    raise ValueError("Invalid mutation probability.")

if TOURNAMENT_SIZE < 2 or TOURNAMENT_SIZE > POPULATION_SIZE:
    raise ValueError("Invalid tournament size.")

if MIN_HIDDEN_LAYERS < 1 or MIN_HIDDEN_LAYERS > MAX_HIDDEN_LAYERS:
    raise ValueError("Invalid hidden layer range.")

if FIRST_LAYER_MIN_NEURONS > FIRST_LAYER_MAX_NEURONS:
    raise ValueError("Invalid first-layer neuron range.")

if OTHER_LAYER_MIN_NEURONS > OTHER_LAYER_MAX_NEURONS:
    raise ValueError("Invalid subsequent-layer neuron range.")

if OTHER_LAYER_MIN_NEURONS > FIRST_LAYER_MAX_NEURONS:
    raise ValueError(
        "Subsequent-layer minimum cannot exceed the first-layer maximum."
    )

if LEARNING_RATE_MIN <= 0 or LEARNING_RATE_MIN > LEARNING_RATE_MAX:
    raise ValueError("Invalid learning rate range.")

if WEIGHT_DECAY_MIN <= 0 or WEIGHT_DECAY_MIN > WEIGHT_DECAY_MAX:
    raise ValueError("Invalid weight decay range.")

if not 0 <= DROPOUT_MIN <= DROPOUT_MAX < 1:
    raise ValueError("Invalid dropout range.")

if not 0 < THRESHOLD_MIN < THRESHOLD_MAX < 1:
    raise ValueError("Invalid threshold range.")

if not BATCH_SIZE_OPTIONS or any(b <= 0 for b in BATCH_SIZE_OPTIONS):
    raise ValueError("Invalid batch size options.")

if EARLY_STOPPING_PATIENCE < 1 or MAX_EPOCHS < 1:
    raise ValueError("Invalid training configuration.")

if MIN_DELTA < 0:
    raise ValueError("Minimum delta cannot be negative.")


# ============================================================
# 6. OUTPUT DIRECTORY AND EXPERIMENT IDENTIFICATION
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
date = datetime.now().strftime("%Y-%m-%d %H-%M-%S")
EXPERIMENT_NAME = (
    f"{date}"
    f"GA_P{POPULATION_SIZE}"
    f"_G{MAX_GENERATIONS}"
    f"_CR{CROSSOVER_PROBABILITY}"
    f"_MR{MUTATION_PROBABILITY}"
    f"_EL{ELITISM}"
    f"_E{MAX_EPOCHS}"
    f"_ES{EARLY_STOPPING_PATIENCE}"
    f"_MD{MIN_DELTA}"
)


# ============================================================
# 7. REPRODUCIBILITY
# ============================================================

def set_torch_seed(seed):

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 8. MLP MODEL
# ============================================================

class MLP(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_layers,
        activation,
        dropout_rate
    ):

        super().__init__()

        layers = []

        previous_size = input_size

        for neurons in hidden_layers:

            layers.append(
                nn.Linear(previous_size, neurons)
            )

            if activation == "ReLU":
                layers.append(nn.ReLU())

            elif activation == "LeakyReLU":
                layers.append(nn.LeakyReLU(0.01))

            elif activation == "ELU":
                layers.append(nn.ELU())

            elif activation == "Tanh":
                layers.append(nn.Tanh())

            else:
                raise ValueError(
                    f"Unknown activation: {activation}"
                )

            if dropout_rate > 0:
                layers.append(
                    nn.Dropout(dropout_rate)
                )

            previous_size = neurons

        # One output neuron for binary classification.
        # Output is a logit, not a probability.
        layers.append(
            nn.Linear(previous_size, 1)
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# ============================================================
# 9. INDIVIDUAL / CHROMOSOME GENERATION
# ============================================================

def random_log_value(rng, minimum, maximum):

    return math.exp(
        rng.uniform(
            math.log(minimum),
            math.log(maximum)
        )
    )


def generate_architecture(rng, number_of_layers):

    architecture = []

    # First hidden layer
    previous_neurons = rng.randint(
        FIRST_LAYER_MIN_NEURONS,
        FIRST_LAYER_MAX_NEURONS
    )

    architecture.append(previous_neurons)

    # Remaining hidden layers
    for _ in range(number_of_layers - 1):

        maximum_neurons = min(
            OTHER_LAYER_MAX_NEURONS,
            previous_neurons
        )

        neurons = rng.randint(
            OTHER_LAYER_MIN_NEURONS,
            maximum_neurons
        )

        architecture.append(neurons)

        previous_neurons = neurons

    return architecture


def create_random_individual(rng):

    number_of_layers = rng.randint(
        MIN_HIDDEN_LAYERS,
        MAX_HIDDEN_LAYERS
    )

    return {
        "hidden_layers": generate_architecture(
            rng,
            number_of_layers
        ),

        "activation": rng.choice(ACTIVATION_OPTIONS),

        "dropout": rng.uniform(
            DROPOUT_MIN,
            DROPOUT_MAX
        ),

        "learning_rate": random_log_value(
            rng,
            LEARNING_RATE_MIN,
            LEARNING_RATE_MAX
        ),

        "weight_decay": random_log_value(
            rng,
            WEIGHT_DECAY_MIN,
            WEIGHT_DECAY_MAX
        ),

        "batch_size": rng.choice(BATCH_SIZE_OPTIONS),

        "threshold": rng.uniform(
            THRESHOLD_MIN,
            THRESHOLD_MAX
        )
    }


# ============================================================
# 10. CHROMOSOME VALIDATION / REPAIR
# ============================================================

def repair_individual(individual, rng):

    individual = copy.deepcopy(individual)

    # Validate number of layers
    number_of_layers = max(
        MIN_HIDDEN_LAYERS,
        min(
            MAX_HIDDEN_LAYERS,
            len(individual["hidden_layers"])
        )
    )

    old_architecture = individual["hidden_layers"][:number_of_layers]

    architecture = []

    # Repair first layer
    first_neurons = int(old_architecture[0])

    first_neurons = max(
        FIRST_LAYER_MIN_NEURONS,
        min(FIRST_LAYER_MAX_NEURONS, first_neurons)
    )

    architecture.append(first_neurons)

    # Repair remaining layers
    for old_neurons in old_architecture[1:]:

        maximum_neurons = min(
            OTHER_LAYER_MAX_NEURONS,
            architecture[-1]
        )

        neurons = max(
            OTHER_LAYER_MIN_NEURONS,
            min(maximum_neurons, int(old_neurons))
        )

        architecture.append(neurons)

    individual["hidden_layers"] = architecture

    # Repair activation
    if individual["activation"] not in ACTIVATION_OPTIONS:
        individual["activation"] = rng.choice(ACTIVATION_OPTIONS)

    # Repair dropout
    individual["dropout"] = max(
        DROPOUT_MIN,
        min(DROPOUT_MAX, individual["dropout"])
    )

    # Repair learning rate
    individual["learning_rate"] = max(
        LEARNING_RATE_MIN,
        min(LEARNING_RATE_MAX, individual["learning_rate"])
    )

    # Repair weight decay
    individual["weight_decay"] = max(
        WEIGHT_DECAY_MIN,
        min(WEIGHT_DECAY_MAX, individual["weight_decay"])
    )

    # Repair batch size
    if individual["batch_size"] not in BATCH_SIZE_OPTIONS:
        individual["batch_size"] = rng.choice(BATCH_SIZE_OPTIONS)

    # Repair threshold
    individual["threshold"] = max(
        THRESHOLD_MIN,
        min(THRESHOLD_MAX, individual["threshold"])
    )

    return individual


# ============================================================
# 11. CROSSOVER
# ============================================================

def crossover(parent1, parent2, rng):

    if rng.random() > CROSSOVER_PROBABILITY:
        return (
            copy.deepcopy(parent1),
            copy.deepcopy(parent2)
        )

    def create_child(p1, p2):

        # Select the number of hidden layers from one parent
        layer_count = rng.choice([
            len(p1["hidden_layers"]),
            len(p2["hidden_layers"])
        ])

        child_architecture = []

        for index in range(layer_count):

            available = []

            if index < len(p1["hidden_layers"]):
                available.append(p1["hidden_layers"][index])

            if index < len(p2["hidden_layers"]):
                available.append(p2["hidden_layers"][index])

            if available:
                neurons = rng.choice(available)
            else:
                neurons = FIRST_LAYER_MIN_NEURONS

            child_architecture.append(neurons)

        child = {
            "hidden_layers": child_architecture,

            "activation": rng.choice([
                p1["activation"],
                p2["activation"]
            ]),

            "dropout": rng.choice([
                p1["dropout"],
                p2["dropout"]
            ]),

            "learning_rate": rng.choice([
                p1["learning_rate"],
                p2["learning_rate"]
            ]),

            "weight_decay": rng.choice([
                p1["weight_decay"],
                p2["weight_decay"]
            ]),

            "batch_size": rng.choice([
                p1["batch_size"],
                p2["batch_size"]
            ]),

            "threshold": rng.choice([
                p1["threshold"],
                p2["threshold"]
            ])
        }

        return repair_individual(child, rng)

    return (
        create_child(parent1, parent2),
        create_child(parent2, parent1)
    )


# ============================================================
# 12. MUTATION
# ============================================================

def mutate_individual(individual, rng):

    individual = copy.deepcopy(individual)

    # Mutate number of hidden layers
    if rng.random() < MUTATION_PROBABILITY:

        new_layer_count = rng.randint(
            MIN_HIDDEN_LAYERS,
            MAX_HIDDEN_LAYERS
        )

        current = individual["hidden_layers"]

        if new_layer_count < len(current):

            current = current[:new_layer_count]

        else:

            while len(current) < new_layer_count:

                previous = current[-1]

                maximum = min(
                    OTHER_LAYER_MAX_NEURONS,
                    previous
                )

                current.append(
                    rng.randint(
                        OTHER_LAYER_MIN_NEURONS,
                        maximum
                    )
                )

        individual["hidden_layers"] = current

    # Mutate each hidden layer's neuron count
    for index in range(len(individual["hidden_layers"])):

        if rng.random() < MUTATION_PROBABILITY:

            if index == 0:

                individual["hidden_layers"][index] = rng.randint(
                    FIRST_LAYER_MIN_NEURONS,
                    FIRST_LAYER_MAX_NEURONS
                )

            else:

                maximum = min(
                    OTHER_LAYER_MAX_NEURONS,
                    individual["hidden_layers"][index - 1]
                )

                individual["hidden_layers"][index] = rng.randint(
                    OTHER_LAYER_MIN_NEURONS,
                    maximum
                )

    # Mutate activation
    if rng.random() < MUTATION_PROBABILITY:
        individual["activation"] = rng.choice(ACTIVATION_OPTIONS)

    # Mutate dropout
    if rng.random() < MUTATION_PROBABILITY:
        individual["dropout"] = rng.uniform(
            DROPOUT_MIN,
            DROPOUT_MAX
        )

    # Mutate learning rate using logarithmic sampling
    if rng.random() < MUTATION_PROBABILITY:
        individual["learning_rate"] = random_log_value(
            rng,
            LEARNING_RATE_MIN,
            LEARNING_RATE_MAX
        )

    # Mutate weight decay using logarithmic sampling
    if rng.random() < MUTATION_PROBABILITY:
        individual["weight_decay"] = random_log_value(
            rng,
            WEIGHT_DECAY_MIN,
            WEIGHT_DECAY_MAX
        )

    # Mutate batch size
    if rng.random() < MUTATION_PROBABILITY:
        individual["batch_size"] = rng.choice(BATCH_SIZE_OPTIONS)

    # Mutate F2 threshold
    if rng.random() < MUTATION_PROBABILITY:
        individual["threshold"] = rng.uniform(
            THRESHOLD_MIN,
            THRESHOLD_MAX
        )

    return repair_individual(individual, rng)


# ============================================================
# 13. FITNESS FUNCTION / MODEL TRAINING
# ============================================================

def evaluate_individual(
    individual,
    X_train,
    y_train,
    X_val,
    y_val,
    fold_number
):

    # Same initialization seed for fairer candidate comparison.
    model_seed = RANDOM_STATE + fold_number * 1000
    set_torch_seed(model_seed)

    model = MLP(
        input_size=INPUT_SIZE,
        hidden_layers=individual["hidden_layers"],
        activation=individual["activation"],
        dropout_rate=individual["dropout"]
    ).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=individual["learning_rate"],
        weight_decay=individual["weight_decay"]
    )

    generator = torch.Generator()
    generator.manual_seed(model_seed)

    dataset = TensorDataset(X_train, y_train)

    loader = DataLoader(
        dataset,
        batch_size=individual["batch_size"],
        shuffle=True,
        generator=generator
    )

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0

    # --------------------------------------------------------
    # Training loop with early stopping
    # --------------------------------------------------------

    for epoch in range(MAX_EPOCHS):

        model.train()

        for batch_X, batch_y in loader:

            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()

            logits = model(batch_X)

            loss = criterion(logits, batch_y)

            loss.backward()

            optimizer.step()

        # ----------------------------------------------------
        # Validation loss
        # ----------------------------------------------------

        model.eval()

        with torch.no_grad():

            val_logits = model(X_val.to(DEVICE))

            val_loss = criterion(
                val_logits,
                y_val.to(DEVICE)
            ).item()

        # Early stopping monitors validation loss.
        if val_loss < best_val_loss - MIN_DELTA:

            best_val_loss = val_loss
            best_epoch = epoch + 1

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= EARLY_STOPPING_PATIENCE:
            break

    # --------------------------------------------------------
    # Restore best validation-loss checkpoint
    # --------------------------------------------------------

    if best_state is None:
        raise RuntimeError("No valid model checkpoint was produced.")

    model.load_state_dict(best_state)
    model.eval()

    # --------------------------------------------------------
    # Calculate validation F2-score
    # --------------------------------------------------------

    with torch.no_grad():

        logits = model(X_val.to(DEVICE))

        probabilities = torch.sigmoid(logits).cpu().numpy().flatten()

    predictions = (
        probabilities >= individual["threshold"]
    ).astype(int)

    true_labels = y_val.cpu().numpy().flatten().astype(int)

    f2 = fbeta_score(
        true_labels,
        predictions,
        beta=F_BETA,
        zero_division=0
    )

    result = {
        "fitness": float(f2),
        "validation_loss": float(best_val_loss),
        "best_epoch": int(best_epoch),
        "threshold": float(individual["threshold"])
    }

    return result, best_state


# ============================================================
# 14. GENETIC ALGORITHM SELECTION
# ============================================================

def tournament_selection(population, fitnesses, rng):

    candidates = rng.sample(
        range(len(population)),
        TOURNAMENT_SIZE
    )

    winner = max(
        candidates,
        key=lambda index: fitnesses[index]
    )

    return copy.deepcopy(population[winner])


# ============================================================
# 15. DATA LOADING AND VALIDATION SPLIT
# ============================================================

def load_fold_data(fold_number):

    fold_dir = INPUT_DIR / f"fold_{fold_number}"

    train_path = fold_dir / f"train_fold_{fold_number}.csv"

    if not train_path.exists():
        raise FileNotFoundError(
            f"Training file not found: {train_path}"
        )

    # IMPORTANT:
    # Only the training dataset is loaded.
    # No test dataset is read anywhere in this script.

    df = pd.read_csv(
        train_path,
        header=None,
        names=COLUMN_NAMES
    )

    if df.isna().any().any():
        raise ValueError(
            f"Missing values detected in fold {fold_number}."
        )

    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)

    y = df[TARGET_COLUMN].to_numpy(dtype=np.int64)

    if not np.isin(y, [0, 1]).all():
        raise ValueError(
            f"Target column in fold {fold_number} is not binary."
        )

    if len(np.unique(y)) != 2:
        raise ValueError(
            f"Fold {fold_number} must contain both target classes."
        )

    indices = np.arange(len(y))

    train_indices, val_indices = train_test_split(
        indices,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE + fold_number,
        stratify=y
    )

    X_train = torch.tensor(
        X[train_indices],
        dtype=torch.float32
    )

    y_train = torch.tensor(
        y[train_indices].reshape(-1, 1),
        dtype=torch.float32
    )

    X_val = torch.tensor(
        X[val_indices],
        dtype=torch.float32
    )

    y_val = torch.tensor(
        y[val_indices].reshape(-1, 1),
        dtype=torch.float32
    )

    information = {
        "total_samples": len(df),
        "training_samples": len(train_indices),
        "validation_samples": len(val_indices),
        "class_0": int((y == 0).sum()),
        "class_1": int((y == 1).sum()),
        "training_class_0": int((y[train_indices] == 0).sum()),
        "training_class_1": int((y[train_indices] == 1).sum()),
        "validation_class_0": int((y[val_indices] == 0).sum()),
        "validation_class_1": int((y[val_indices] == 1).sum())
    }

    return X_train, y_train, X_val, y_val, information


# ============================================================
# 16. RUN GENETIC ALGORITHM FOR ONE FOLD
# ============================================================

def run_genetic_algorithm(fold_number):

    print("\n" + "=" * 65)
    print(f"STARTING GENETIC ALGORITHM: FOLD {fold_number}")
    print("=" * 65)

    rng = random.Random(
        RANDOM_STATE + fold_number
    )

    # Load only this fold's training dataset.
    X_train, y_train, X_val, y_val, data_info = load_fold_data(
        fold_number
    )

    fold_output = OUTPUT_DIR / f"fold_{fold_number}" / EXPERIMENT_NAME

    fold_output.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Initial population
    # --------------------------------------------------------

    population = [
        create_random_individual(rng)
        for _ in range(POPULATION_SIZE)
    ]

    # Cache avoids retraining identical chromosomes.
    fitness_cache = {}

    best_individual = None
    best_fitness = -1.0
    best_result = None
    best_model_state = None

    generation_history = []

    # --------------------------------------------------------
    # Generational loop
    # --------------------------------------------------------

    for generation in range(MAX_GENERATIONS):

        print(
            f"\nFold {fold_number} | "
            f"Generation {generation + 1}/{MAX_GENERATIONS}"
        )

        fitnesses = []

        for individual_index, individual in enumerate(population):

            cache_key = json.dumps(
                individual,
                sort_keys=True
            )

            if cache_key in fitness_cache:

                result = fitness_cache[cache_key]

            else:

                result, model_state = evaluate_individual(
                    individual,
                    X_train,
                    y_train,
                    X_val,
                    y_val,
                    fold_number
                )

                fitness_cache[cache_key] = result

                # Update global best.
                if result["fitness"] > best_fitness:

                    best_fitness = result["fitness"]

                    best_individual = copy.deepcopy(individual)

                    best_result = copy.deepcopy(result)

                    best_model_state = copy.deepcopy(model_state)

            fitnesses.append(result["fitness"])

            print(
                f"  Individual {individual_index + 1:02d}/"
                f"{POPULATION_SIZE} | "
                f"F2 = {result['fitness']:.4f}"
            )

        # ----------------------------------------------------
        # Generation statistics
        # ----------------------------------------------------

        generation_best = max(fitnesses)
        generation_average = float(np.mean(fitnesses))

        generation_history.append({
            "Generation": generation + 1,
            "Best_F2": generation_best,
            "Average_F2": generation_average,
            "Global_Best_F2": best_fitness
        })

        print(f"  Generation best F2: {generation_best:.4f}")
        print(f"  Average F2: {generation_average:.4f}")
        print(f"  Global best F2: {best_fitness:.4f}")

        # No need to generate another population after final generation.
        if generation == MAX_GENERATIONS - 1:
            break

        # ----------------------------------------------------
        # Elitism
        # ----------------------------------------------------

        sorted_indices = sorted(
            range(len(population)),
            key=lambda index: fitnesses[index],
            reverse=True
        )

        new_population = [
            copy.deepcopy(population[index])
            for index in sorted_indices[:ELITISM]
        ]

        # ----------------------------------------------------
        # Selection, crossover and mutation
        # ----------------------------------------------------

        while len(new_population) < POPULATION_SIZE:

            parent1 = tournament_selection(
                population,
                fitnesses,
                rng
            )

            parent2 = tournament_selection(
                population,
                fitnesses,
                rng
            )

            child1, child2 = crossover(
                parent1,
                parent2,
                rng
            )

            child1 = mutate_individual(child1, rng)
            child2 = mutate_individual(child2, rng)

            new_population.append(child1)

            if len(new_population) < POPULATION_SIZE:
                new_population.append(child2)

        population = new_population

    # ========================================================
    # 17. SAVE BEST MODEL AND RESULTS
    # ========================================================

    if best_model_state is None:
        raise RuntimeError(
            f"No best model found for fold {fold_number}."
        )

    best_model = MLP(
        input_size=INPUT_SIZE,
        hidden_layers=best_individual["hidden_layers"],
        activation=best_individual["activation"],
        dropout_rate=best_individual["dropout"]
    )

    best_model.load_state_dict(best_model_state)
    best_model.eval()

    # Save complete checkpoint.
    torch.save(
        {
            "model_state_dict": best_model_state,
            "architecture": best_individual,
            "input_size": INPUT_SIZE,
            "feature_columns": FEATURE_COLUMNS,
            "target_column": TARGET_COLUMN,
            "threshold": best_individual["threshold"],
            "validation_f2": best_fitness,
            "validation_loss": best_result["validation_loss"],
            "best_epoch": best_result["best_epoch"],
            "fold": fold_number
        },
        fold_output / "best_model.pth"
    )

    # Save best hyperparameters.
    with open(
        fold_output / "best_hyperparameters.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                "fold": fold_number,
                "fitness_f2": best_fitness,
                **best_individual,
                "best_epoch": best_result["best_epoch"],
                "validation_loss": best_result["validation_loss"]
            },
            file,
            indent=4
        )

    # Save generation history.
    history_df = pd.DataFrame(generation_history)

    history_df.to_csv(
        fold_output / "generation_history.csv",
        index=False
    )

    # ========================================================
    # 18. EXPERIMENT REPORT
    # ========================================================

    report_path = fold_output / f"{EXPERIMENT_NAME}.txt"

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("GENETIC ALGORITHM - MLP EXPERIMENT REPORT\n")
        file.write("=" * 65 + "\n\n")

        file.write(f"Fold: {fold_number}\n")
        file.write(f"Experiment: {EXPERIMENT_NAME}\n")
        file.write(f"Device: {DEVICE}\n\n")

        file.write("1. DATASET INFORMATION\n")
        file.write("-" * 40 + "\n")

        for key, value in data_info.items():
            file.write(f"{key}: {value}\n")

        file.write("\nInput features:\n")
        file.write(", ".join(FEATURE_COLUMNS) + "\n")

        file.write("\nTarget: num\n")
        file.write("Target classes: 0 = No disease, 1 = Disease\n")

        file.write("\n2. GENETIC ALGORITHM PARAMETERS\n")
        file.write("-" * 40 + "\n")

        ga_parameters = {
            "Population size": POPULATION_SIZE,
            "Maximum generations": MAX_GENERATIONS,
            "Crossover probability": CROSSOVER_PROBABILITY,
            "Mutation probability": MUTATION_PROBABILITY,
            "Elitism": ELITISM,
            "Tournament size": TOURNAMENT_SIZE,
            "Random state": RANDOM_STATE
        }

        for key, value in ga_parameters.items():
            file.write(f"{key}: {value}\n")

        file.write("\n3. TRAINING PARAMETERS\n")
        file.write("-" * 40 + "\n")

        training_parameters = {
            "Loss function": "BCEWithLogitsLoss",
            "Evaluation metric": "F2-score",
            "F-beta": F_BETA,
            "Maximum epochs": MAX_EPOCHS,
            "Early stopping patience": EARLY_STOPPING_PATIENCE,
            "Minimum delta": MIN_DELTA,
            "Validation percentage": VALIDATION_SIZE,
            "Early stopping monitor": "Validation loss"
        }

        for key, value in training_parameters.items():
            file.write(f"{key}: {value}\n")

        file.write("\n4. GENE SEARCH RANGES\n")
        file.write("-" * 40 + "\n")

        gene_ranges = {
            "Hidden layers": (
                MIN_HIDDEN_LAYERS,
                MAX_HIDDEN_LAYERS
            ),
            "First hidden layer neurons": (
                FIRST_LAYER_MIN_NEURONS,
                FIRST_LAYER_MAX_NEURONS
            ),
            "Other hidden layer neurons": (
                OTHER_LAYER_MIN_NEURONS,
                OTHER_LAYER_MAX_NEURONS
            ),
            "Activation functions": ACTIVATION_OPTIONS,
            "Dropout": (DROPOUT_MIN, DROPOUT_MAX),
            "Learning rate": (
                LEARNING_RATE_MIN,
                LEARNING_RATE_MAX
            ),
            "Weight decay": (
                WEIGHT_DECAY_MIN,
                WEIGHT_DECAY_MAX
            ),
            "Batch sizes": BATCH_SIZE_OPTIONS,
            "F2 threshold": (THRESHOLD_MIN, THRESHOLD_MAX)
        }

        for key, value in gene_ranges.items():
            file.write(f"{key}: {value}\n")

        file.write(
            "\nNeuron constraint: Each hidden layer after the first "
            "has no more neurons than its preceding hidden layer.\n"
        )

        file.write(
            "Learning rate and weight decay use logarithmic sampling.\n"
        )

        file.write("\n5. BEST INDIVIDUAL\n")
        file.write("-" * 40 + "\n")

        for key, value in best_individual.items():
            file.write(f"{key}: {value}\n")

        file.write("\n6. BEST MODEL RESULTS\n")
        file.write("-" * 40 + "\n")

        file.write(f"Best validation F2-score: {best_fitness:.6f}\n")
        file.write(
            f"Best validation loss: "
            f"{best_result['validation_loss']:.6f}\n"
        )
        file.write(
            f"Best checkpoint epoch: "
            f"{best_result['best_epoch']}\n"
        )

        file.write("\n7. GENERATION PROGRESSION\n")
        file.write("-" * 40 + "\n")

        file.write(
            history_df.to_string(index=False)
        )

        file.write("\n\n8. SAVED FILES\n")
        file.write("-" * 40 + "\n")

        file.write("best_model.pth\n")
        file.write("best_hyperparameters.json\n")
        file.write("generation_history.csv\n")
        file.write(f"{EXPERIMENT_NAME}.txt\n")

        file.write("\n9. METHODOLOGICAL NOTES\n")
        file.write("-" * 40 + "\n")

        file.write(
            "The corresponding test dataset was not loaded or used "
            "during hyperparameter optimization.\n"
        )

        file.write(
            "The training dataset was divided into training and "
            "validation subsets using stratified sampling.\n"
        )

        file.write(
            "Fitness was calculated using validation F2-score "
            "and the individual's threshold.\n"
        )

        file.write(
            "Early stopping monitored validation loss.\n"
        )

        file.write(
            "The saved model contains the best validation-loss "
            "checkpoint of the best GA individual.\n"
        )

    # Return fold summary.
    fold_result = {
        "Fold": fold_number,
        "Best_F2": best_fitness,
        "Best_Validation_Loss": best_result["validation_loss"],
        "Best_Epoch": best_result["best_epoch"],
        "Threshold": best_individual["threshold"],
        "Hidden_Layers": str(best_individual["hidden_layers"]),
        "Activation": best_individual["activation"],
        "Dropout": best_individual["dropout"],
        "Learning_Rate": best_individual["learning_rate"],
        "Weight_Decay": best_individual["weight_decay"],
        "Batch_Size": best_individual["batch_size"],
        "Experiment": EXPERIMENT_NAME
    }

    print("\n" + "=" * 65)
    print(f"FOLD {fold_number} COMPLETED")
    print(f"Best validation F2: {best_fitness:.6f}")
    print(f"Best architecture: {best_individual['hidden_layers']}")
    print(f"Best threshold: {best_individual['threshold']:.4f}")
    print(f"Results: {fold_output}")
    print("=" * 65)

    return fold_result


# ============================================================
# 19. RUN GA FOR ALL FIVE FOLDS
# ============================================================

def main():

    print("=" * 65)
    print("MLP HYPERPARAMETER OPTIMIZATION USING GENETIC ALGORITHM")
    print("=" * 65)

    print(f"Device: {DEVICE}")
    print(f"Input features: {INPUT_SIZE}")
    print(f"Folds: {N_FOLDS}")
    print(f"Experiment: {EXPERIMENT_NAME}")

    results = []

    for fold in range(1, N_FOLDS + 1):

        result = run_genetic_algorithm(fold)

        results.append(result)

    # --------------------------------------------------------
    # Overall results
    # --------------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / f"{EXPERIMENT_NAME}_overall_results.csv",
        index=False
    )

    mean_f2 = results_df["Best_F2"].mean()
    std_f2 = results_df["Best_F2"].std()

    with open(
        OUTPUT_DIR / f"{EXPERIMENT_NAME}_overall_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write("OVERALL GENETIC ALGORITHM RESULTS\n")
        file.write("=" * 65 + "\n\n")

        file.write(f"Experiment: {EXPERIMENT_NAME}\n")
        file.write(f"Number of folds: {N_FOLDS}\n\n")

        file.write(results_df.to_string(index=False))

        file.write("\n\nOVERALL PERFORMANCE\n")
        file.write("-" * 40 + "\n")

        file.write(f"Mean validation F2-score: {mean_f2:.6f}\n")
        file.write(f"Standard deviation: {std_f2:.6f}\n")

        file.write(
            "\nThese are validation results from independently "
            "optimized folds, not final test-set performance.\n"
        )

    print("\n" + "=" * 65)
    print("ALL FIVE GA RUNS COMPLETED")
    print("=" * 65)

    print(results_df.to_string(index=False))

    print(f"\nMean validation F2: {mean_f2:.6f}")
    print(f"Standard deviation: {std_f2:.6f}")

    print(f"\nOverall results: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
