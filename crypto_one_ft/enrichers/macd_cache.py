from collections import defaultdict
from typing import Tuple

FAST, SLOW, SIGNAL = 12, 26, 9
ALPHA_FAST = 2 / (FAST + 1)
ALPHA_SLOW = 2 / (SLOW + 1)
ALPHA_SIG = 2 / (SIGNAL + 1)

# state[token_mint] = (ema_fast, ema_slow, signal)
_state = defaultdict(lambda: (0.0, 0.0, 0.0))


def update(mint: str, price: float) -> Tuple[float, float, float]:
    fast, slow, sig = _state[mint]
    fast = price * ALPHA_FAST + fast * (1 - ALPHA_FAST)
    slow = price * ALPHA_SLOW + slow * (1 - ALPHA_SLOW)
    macd = fast - slow
    sig = macd * ALPHA_SIG + sig * (1 - ALPHA_SIG)
    hist = macd - sig
    _state[mint] = (fast, slow, sig)
    return fast, slow, hist 