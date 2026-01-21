import numpy as np
from tensorflow import keras
from keras.datasets import imdb
from matplotlib import pyplot as plt

# ---------------------------------------------------------
# 1) Load the IMDB dataset (pre-tokenized movie reviews)
# ---------------------------------------------------------

# We only keep the top `num_words` most frequent words in the vocabulary.
# All reviews will be encoded using word indices in [1, num_words].
num_words = 10_000

# x_train, x_test: lists of integer sequences (each sequence = one review)
# y_train, y_test: labels (0 = negative, 1 = positive)
(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=num_words)

print("x_train length:", len(x_train))
print("x_test length: ", len(x_test))
print("Example encoded review:", x_train[0][:20])  # show first 20 tokens of first review
print("Example label:", y_train[0])

# ---------------------------------------------------------
# 2) Vectorization: list of integers  →  10,000-dimensional bag-of-words
# ---------------------------------------------------------

def vectorize(sequences, dimension=num_words):
    """
    Convert a list of tokenized reviews (lists of integers)
    into a 2D NumPy array of shape (num_samples, dimension).

    Each review becomes a binary vector:
        - length = `dimension` (e.g., 10,000)
        - result[i, j] = 1 if word j appears in review i, else 0

    Notes:
    - Keras IMDB uses some reserved indices:
          0 = padding
          1 = start-of-sequence
          2 = unknown
      So the "real" word IDs start from 3.
      That is why we use (word - 3) as the column index.
    """

    # Create a matrix of zeros:
    #   rows    = number of reviews
    #   columns = vocabulary size (dimension)
    result = np.zeros((len(sequences), dimension), dtype="float32")

    # Loop over all reviews
    for row, review in enumerate(sequences):

        # Loop over all token IDs in the current review
        for word in review:

            # Skip reserved tokens (0, 1, 2) which are not real words
            if word > 2 and word < dimension + 3:
                # Convert shifted ID (word) → real ID (word - 3)
                # and mark presence of this word in the review.
                result[row, word - 3] = 1.0

    return result


# Apply vectorization to training and test data
x_train_vectorized = vectorize(x_train)
x_test_vectorized  = vectorize(x_test)

print("x_train_vectorized shape:", x_train_vectorized.shape)
print("x_test_vectorized shape: ", x_test_vectorized.shape)

# ---------------------------------------------------------
# 3) Prepare labels (y) as float column vectors
# ---------------------------------------------------------

# Original y_train and y_test are 1D integer arrays of shape (25000,)
# We convert them to float32 and reshape to (25000, 1) for clarity.
y_train_vector = y_train.astype("float32").reshape(-1, 1)
y_test_vector  = y_test.astype("float32").reshape(-1, 1)

print("y_train_vector shape:", y_train_vector.shape)
print("y_test_vector shape: ", y_test_vector.shape)

# ---------------------------------------------------------
# 4) Build the neural network model
# ---------------------------------------------------------

# We use a simple feed-forward fully-connected network (Dense layers):
# Input → Dense(32, ReLU) → Dense(8, ReLU) → Dense(1, Sigmoid)

model = keras.models.Sequential(name="imdb_bow_ffnn")

# Input layer: each sample is a 10,000-dimensional vector
model.add(keras.layers.InputLayer(shape=(num_words,), name="input"))

# First hidden layer with 32 units and ReLU activation
model.add(keras.layers.Dense(
    units=32,
    activation=keras.activations.relu,
    name="hidden1"
))

# Second hidden layer with 8 units and ReLU activation
model.add(keras.layers.Dense(
    units=8,
    activation=keras.activations.relu,
    name="hidden2"
))

# Output layer:
# 1 unit + sigmoid → output is in (0, 1),
# interpreted as the probability that the review is positive.
model.add(keras.layers.Dense(
    units=1,
    activation=keras.activations.sigmoid,
    name="output"
))

# Print a summary of layers, shapes, and number of parameters
model.summary()

# ---------------------------------------------------------
# 5) Compile the model (define loss, optimizer, metrics)
# ---------------------------------------------------------

# - BinaryCrossentropy is the standard loss for binary classification.
# - SGD (Stochastic Gradient Descent) updates weights using mini-batches.
# - BinaryAccuracy measures the percentage of correct 0/1 predictions.
model.compile(
    loss=keras.losses.BinaryCrossentropy(),
    optimizer=keras.optimizers.SGD(),
    metrics=[keras.metrics.BinaryAccuracy()]
)

# ---------------------------------------------------------
# 6) Train the model
# ---------------------------------------------------------

# We train for 10 epochs with batch_size = 50.
# validation_data tells Keras to also evaluate on the test set each epoch.
history = model.fit(
    x_train_vectorized,
    y_train_vector,
    epochs=10,
    batch_size=50,
    validation_data=(x_test_vectorized, y_test_vector)
)

# ---------------------------------------------------------
# 7) Inspect the training history (accuracy and loss curves)
# ---------------------------------------------------------

# history.history is a dictionary:
#   - "binary_accuracy"      : training accuracy per epoch
#   - "val_binary_accuracy"  : validation accuracy per epoch
#   - "loss"                 : training loss per epoch
#   - "val_loss"             : validation loss per epoch

epochs = range(len(history.history["binary_accuracy"]))

# Plot training vs validation accuracy
plt.figure()
plt.plot(epochs, history.history["binary_accuracy"], ".-", label="train_accuracy")
plt.plot(epochs, history.history["val_binary_accuracy"], ".-", label="val_accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.title("Training vs Validation Accuracy")
plt.show()

# Plot training vs validation loss
plt.figure()
plt.plot(epochs, history.history["loss"], ".-", label="train_loss")
plt.plot(epochs, history.history["val_loss"], ".-", label="val_loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.title("Training vs Validation Loss")
plt.show()

# ---------------------------------------------------------
# 8) Make predictions on the test set
# ---------------------------------------------------------

# y_pred will be a (25000, 1) array of probabilities between 0 and 1.
y_pred = model.predict(x_test_vectorized)

# Show the first 20 predicted probabilities
print("First 20 predicted probabilities:")
print(y_pred[:20].flatten())

# If you want hard class labels (0 or 1), you can threshold at 0.5:
y_pred_labels = (y_pred >= 0.5).astype("int32")
print("First 20 predicted labels (0/1):")
print(y_pred_labels[:20].flatten())
