"""训练 LSTM 模型。"""

from pathlib import Path
import argparse

from tensorflow.keras.callbacks import EarlyStopping

from src.models.lstm import build_lstm
from src.preprocessing import create_sequences, load_eeg_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/eeg_brainwaves_1hour.csv")
    parser.add_argument("--seq-len", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", default="saved_models/lstm_model.h5")
    args = parser.parse_args()

    _, _, scaled = load_eeg_csv(args.data)
    X, y = create_sequences(scaled, seq_len=args.seq_len)
    split = int(len(X) * 0.8)
    X_train, X_test, y_train, y_test = X[:split], X[split:], y[:split], y[split:]

    model = build_lstm((args.seq_len, X.shape[2]), output_dim=y.shape[1])
    model.fit(
        X_train, y_train, validation_data=(X_test, y_test),
        epochs=args.epochs, batch_size=args.batch_size,
        callbacks=[EarlyStopping(patience=5, restore_best_weights=True)],
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)


if __name__ == "__main__":
    main()
