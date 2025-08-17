import numpy as np
import tensorflow as tf
import random
import os
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics.pairwise import cosine_similarity
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LayerNormalization, Dropout, MultiHeadAttention
from tensorflow.keras.optimizers import Adam

# Set seeds for reproducibility
seed = 42
np.random.seed(seed)
tf.random.set_seed(seed)
random.seed(seed)
os.environ['PYTHONHASHSEED'] = str(seed)

# Optional: force deterministic behavior (TF 2.9+)
# tf.config.experimental.enable_op_determinism()

ticker = 'AAPL'
data = yf.download(ticker, start="2015-01-01", end="2025-01-01")
df = data[['Open', 'High', 'Low', 'Close', 'Volume']].copy()

# pad features to 6 dimensions by adding a zero dummy column
zero_col = np.zeros((df.shape[0], 1))
df_padded = np.hstack([df.values, zero_col])  # shape is now (num_rows, 6)

# scale all features between 0 and 1
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df_padded)

# create training sequences
def create_sequences(data, window_size=60):
    X, y = [], []
    for i in range(window_size, len(data)):
        X.append(data[i-window_size:i])
        y.append(data[i, 3])  # use the close price as target
    return np.array(X), np.array(y)

window_size = 60
X, y = create_sequences(scaled_data, window_size)

# train/test split
split_index = int(len(X) * 0.8)
X_train, y_train = X[:split_index], y[:split_index]
X_test, y_test = X[split_index:], y[split_index:]

# positional encoding function
def positional_encoding(seq_len, d_model):
    position = np.arange(seq_len)[:, np.newaxis]
    div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
    pe = np.zeros((seq_len, d_model))
    pe[:, 0::2] = np.sin(position * div_term)
    pe[:, 1::2] = np.cos(position * div_term)
    return tf.cast(pe, dtype=tf.float32)

# transformer block
def transformer_block(inputs, num_heads, ff_dim, dropout=0.1):
    attn_output = MultiHeadAttention(num_heads=num_heads, key_dim=inputs.shape[-1])(inputs, inputs)
    attn_output = Dropout(dropout)(attn_output)
    out1 = LayerNormalization(epsilon=1e-6)(inputs + attn_output)

    ffn = Dense(ff_dim, activation="relu")(out1)
    ffn = Dense(inputs.shape[-1])(ffn)
    ffn = Dropout(dropout)(ffn)
    return LayerNormalization(epsilon=1e-6)(out1 + ffn)

# build transformer model
def build_model(input_shape):
    inputs = Input(shape=input_shape)
    pos_encoding = positional_encoding(input_shape[0], input_shape[1])
    x = inputs + pos_encoding

    x = transformer_block(x, num_heads=8, ff_dim=128)
    x = transformer_block(x, num_heads=8, ff_dim=128)
    x = transformer_block(x, num_heads=8, ff_dim=128)

    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(1)(x)

    model = Model(inputs, outputs)
    model.compile(optimizer=Adam(learning_rate=0.001), loss="mse")
    return model

model = build_model((window_size, X.shape[2]))
model.summary()

# train the model and predict
model.fit(X_train, y_train, epochs=100, batch_size=32, validation_split=0.1)
y_pred = model.predict(X_test)

# reverse the scaling from earlier (back to dollar amount)
def inverse_transform_close(y_scaled, scaler):
    dummy = np.zeros((len(y_scaled), df_padded.shape[1]))
    dummy[:, 3] = y_scaled[:, 0]
    inv = scaler.inverse_transform(dummy)
    return inv[:, 3]

y_pred_actual = inverse_transform_close(y_pred, scaler)
y_test_actual = inverse_transform_close(y_test.reshape(-1, 1), scaler)

# evaluation metrics
mae = mean_absolute_error(y_test_actual, y_pred_actual)
rmse = mean_squared_error(y_test_actual, y_pred_actual, squared=False)
r2 = r2_score(y_test_actual, y_pred_actual)
cos_sim = cosine_similarity(y_test_actual.reshape(1, -1), y_pred_actual.reshape(1, -1))[0][0]

print(f"Test MAE: {mae:.4f}")
print(f"Test RMSE: {rmse:.4f}")
print(f"R² Score: {r2:.4f}")
print(f"Cosine Similarity: {cos_sim:.4f}")

# plot actual vs predictions
plt.figure(figsize=(12, 5))
plt.plot(y_test_actual, label='Actual', linewidth=2)
plt.plot(y_pred_actual, label='Predicted', linestyle='dashed')
plt.title("AAPL Close Price Prediction with Multiple Features (Padded)")
plt.xlabel("Time Steps")
plt.ylabel("Price (USD)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
