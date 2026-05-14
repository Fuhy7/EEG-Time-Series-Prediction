"""训练 ESN 模型。"""

from pathlib import Path
import argparse
import joblib

from src.models.esn import build_esn
from src.preprocessing import create_sequences, load_eeg_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/eeg_brainwaves_1hour.csv")
    parser.add_argument("--seq-len", type=int, default=10)
    parser.add_argument("--units", type=int, default=300)
    parser.add_argument("--sr", type=float, default=1.1)
    parser.add_argument("--input-scaling", type=float, default=0.7)
    parser.add_argument("--ridge", type=float, default=1e-5)
    parser.add_argument("--output-dir", default="saved_models")
    args = parser.parse_args()

    _, _, scaled = load_eeg_csv(args.data)
    X, y = create_sequences(scaled, seq_len=args.seq_len, flatten=True)
    split = int(len(X) * 0.8)
    X_train, y_train = X[:split], y[:split]

    reservoir, readout = build_esn(args.units, args.sr, args.input_scaling, args.ridge)
    states_train = reservoir.run(X_train)
    readout.fit(states_train, y_train)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(reservoir, output_dir / "esn_reservoir.pkl")
    joblib.dump(readout, output_dir / "esn_readout.pkl")


if __name__ == "__main__":
    main()
