import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping
import string
import os

# -----------------------------
# 1. Load and preprocess data
# -----------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "shakespeare.txt")

with open(DATA_PATH, "r", encoding="utf-8") as f:
    text = f.read().lower()


text = text[:200_000]  # limit text size

chars = sorted(list(set(text)))
vocab_size = len(chars)

char_to_idx = {c: i for i, c in enumerate(chars)}
idx_to_char = {i: c for i, c in enumerate(chars)}

encoded_text = np.array([char_to_idx[c] for c in text])

# -----------------------------
# 2. Create sequences
# -----------------------------
seq_length = 25
step = 3

sequences = []
next_chars = []

for i in range(0, len(encoded_text) - seq_length, step):
    sequences.append(encoded_text[i:i + seq_length])
    next_chars.append(encoded_text[i + seq_length])

X = np.array(sequences)
y = np.array(next_chars)

# -----------------------------
# 3. Build model
# -----------------------------
model = Sequential([
    Embedding(vocab_size, 64, input_length=seq_length),
    LSTM(128),
    Dense(vocab_size, activation="softmax")
])

model.compile(
    loss="sparse_categorical_crossentropy",
    optimizer="adam"
)

model.summary()

# -----------------------------
# 4. Train model
# -----------------------------
early_stop = EarlyStopping(monitor="loss", patience=3)

model.fit(
    X, y,
    batch_size=256,
    epochs=3,
    callbacks=[early_stop]
)

# -----------------------------
# 5. Text generation
# -----------------------------
def sample_with_temperature(preds, temperature=1.0):
    preds = np.asarray(preds).astype("float64")
    preds = np.log(preds + 1e-8) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    return np.random.choice(len(preds), p=preds)

def generate_text(seed_text, length=300, temperature=0.8):
    result = seed_text.lower()

    for _ in range(length):
        encoded_seed = [char_to_idx.get(c, 0) for c in result[-seq_length:]]
        encoded_seed = np.pad(
            encoded_seed,
            (seq_length - len(encoded_seed), 0)
        )
        encoded_seed = np.array(encoded_seed).reshape(1, -1)

        preds = model.predict(encoded_seed, verbose=0)[0]
        next_idx = sample_with_temperature(preds, temperature)
        next_char = idx_to_char[next_idx]

        result += next_char

    return result

# -----------------------------
# 6. Run example
# -----------------------------
if __name__ == "__main__":
    seed_text = "to be or not to be "
    print(generate_text(seed_text))
