"""训练 Gated Attention Transformer 模型。"""

from pathlib import Path
import argparse

from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from src.models.transformer import build_transformer
from src.preprocessing import create_sequences, load_eeg_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/eeg_brainwaves_1hour.csv")
    parser.add_argument("--seq-len", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", default="saved_models/transformer_optimized_model.h5")
    args = parser.parse_args()

    _, _, scaled = load_eeg_csv(args.data)
    X, y = create_sequences(scaled, seq_len=args.seq_len)
    split = int(len(X) * 0.8)
    X_train, X_test, y_train, y_test = X[:split], X[split:], y[:split], y[split:]

    model = build_transformer((args.seq_len, X.shape[2]))
    model.fit(
        X_train, y_train, validation_data=(X_test, y_test),
        epochs=args.epochs, batch_size=args.batch_size,
        callbacks=[
            EarlyStopping(patience=10, restore_best_weights=True),
            ReduceLROnPlateau(patience=5, factor=0.5, min_lr=1e-6),
        ],
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)


if __name__ == "__main__":
    main()
