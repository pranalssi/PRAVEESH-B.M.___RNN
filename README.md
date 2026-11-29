# Minor Project
# Sentiment Analysis using RNN, LSTM and GRU
# Name: Praveesh BM

import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, SimpleRNN, LSTM, GRU, Dropout
from sklearn.metrics import accuracy_score

# -------------------------------
# Loading IMDb Dataset
# -------------------------------

vocab_size = 10000
max_review_length = 200

print("Loading dataset...")

(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=vocab_size)

# Making all reviews equal length

X_train = pad_sequences(X_train, maxlen=max_review_length)
X_test = pad_sequences(X_test, maxlen=max_review_length)

print("Training data shape :", X_train.shape)
print("Testing data shape  :", X_test.shape)

# -------------------------------
# RNN MODEL
# -------------------------------

rnn_model = Sequential()

rnn_model.add(Embedding(vocab_size, 128,
                        input_length=max_review_length))

rnn_model.add(SimpleRNN(64))

rnn_model.add(Dense(1, activation='sigmoid'))

rnn_model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("\nTraining RNN Model...")

rnn_model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.2
)

rnn_pred = rnn_model.predict(X_test)
rnn_pred = (rnn_pred > 0.5).astype(int)

rnn_acc = accuracy_score(y_test, rnn_pred)

print("RNN Accuracy =", rnn_acc)

# -------------------------------
# LSTM MODEL
# -------------------------------

lstm_model = Sequential()

lstm_model.add(
    Embedding(vocab_size, 128,
              input_length=max_review_length)
)

lstm_model.add(LSTM(64))

lstm_model.add(Dropout(0.3))

lstm_model.add(Dense(1, activation='sigmoid'))

lstm_model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("\nTraining LSTM Model...")

lstm_model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.2
)

lstm_pred = lstm_model.predict(X_test)
lstm_pred = (lstm_pred > 0.5).astype(int)

lstm_acc = accuracy_score(y_test, lstm_pred)

print("LSTM Accuracy =", lstm_acc)

# -------------------------------
# GRU MODEL
# -------------------------------

gru_model = Sequential()

gru_model.add(
    Embedding(vocab_size, 128,
              input_length=max_review_length)
)

gru_model.add(GRU(64))

gru_model.add(Dropout(0.3))

gru_model.add(Dense(1, activation='sigmoid'))

gru_model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("\nTraining GRU Model...")

gru_model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.2
)

gru_pred = gru_model.predict(X_test)
gru_pred = (gru_pred > 0.5).astype(int)

gru_acc = accuracy_score(y_test, gru_pred)

print("GRU Accuracy =", gru_acc)

# -------------------------------
# Comparing Results
# -------------------------------

print("\n--------- FINAL RESULTS ---------")
print("RNN Accuracy  :", round(rnn_acc, 4))
print("LSTM Accuracy :", round(lstm_acc, 4))
print("GRU Accuracy  :", round(gru_acc, 4))

best_score = max(rnn_acc, lstm_acc, gru_acc)

if best_score == rnn_acc:
    print("Best Model : RNN")

elif best_score == lstm_acc:
    print("Best Model : LSTM")

else:
    print("Best Model : GRU")
