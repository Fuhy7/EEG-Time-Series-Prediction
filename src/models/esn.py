"""ESN 模型训练工具。"""

from reservoirpy.nodes import Reservoir, Ridge


def build_esn(units: int = 300, sr: float = 1.1, input_scaling: float = 0.7, ridge: float = 1e-5):
    reservoir = Reservoir(units=units, sr=sr, input_scaling=input_scaling)
    readout = Ridge(ridge=ridge)
    return reservoir, readout
