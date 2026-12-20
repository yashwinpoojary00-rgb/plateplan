"""Translate forecasts into whole portions and measure lunch trade-offs."""
import numpy as np
from schema import CAPACITY
def portions(prediction, preorders, buffer):
	return np.clip(np.ceil(np.asarray(prediction) + buffer),
	               np.asarray(preorders),CAPACITY,).astype(int)
def report(actual, cooked):
	extra = np.maximum(cooked - actual, 0)
	short = np.maximum(actual - cooked, 0)
	return {
		"leftover_portions": int(extra.sum()),
		"short_portions": int(short.sum()),
		"shortage_days": int(np.count_nonzero(short)),
		"at_capacity_days": int(np.count_nonzero(cooked == CAPACITY)),
		"cost": int((extra + 3 * short).sum()),
	}