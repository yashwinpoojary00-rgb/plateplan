import json
from pathlib import Path
from pyexpat import model
import joblib
import numpy as np
import pandas as pd
from pandas import test
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from dataset import partitions
from policy import portions, report
from schema import CATEGORY, FEATURES, NUMERIC, TARGET

def pipeline(estimator):
	encoder = ColumnTransformer([
		("numeric", StandardScaler(), list(NUMERIC)),
			("category",OneHotEncoder(handle_unknown="ignore", 
			                          sparse_output=False),list(CATEGORY)),
		])
	
	return make_pipeline(encoder, estimator)
def main():
	train, valid, test = partitions()
	candidates = {
		"Median baseline": DummyRegressor(strategy="median"),
        "Ridge": Ridge(alpha=1),
        "Random forest": RandomForestRegressor(
			n_estimators=120, min_samples_leaf=5, random_state=42
		),
		"Gradient boosting": HistGradientBoostingRegressor(
			max_iter=120, min_samples_leaf=15, random_state=42
		),
	}
	comparison, models = {}, {}
	for name, estimator in candidates.items():
		model = pipeline(estimator).fit(train[FEATURES], train[TARGET])
		prediction = model.predict(valid[FEATURES])
		comparison[name] = mean_absolute_error(valid[TARGET], prediction)
		models[name] = model
	winner = min(comparison, key=comparison.get)
	model = models[winner]
	
	prediction = model.predict(valid[FEATURES])
	policies = [
		{"buffer": b, **report(valid[TARGET],
		                       portions(prediction, valid.preorders, b))}
		for b in range(0, 41)
	]
	chosen = min(policies, key=lambda row: (row["cost"], row["buffer"]))
	buffer = chosen["buffer"]
	prediction = model.predict(test[FEATURES])
	metrics = {
	"model": winner, "buffer": buffer, "validation_mae": comparison,
    "test_mae": mean_absolute_error(test[TARGET], prediction),
    "test_rmse": root_mean_squared_error(test[TARGET], prediction),
    "test_days": len(test),
    "selected_policy": report(
		test[TARGET], portions(prediction, test.preorders, buffer)
	),
	"zero_buffer": report(
		test[TARGET], portions(prediction, test.preorders, 0)
		),
	}
	Path("artifacts").mkdir(exist_ok=True)
	Path("reports").mkdir(exist_ok=True)
	joblib.dump(model, "artifacts/model.joblib")
	Path("artifacts/metrics.json").write_text(json.dumps(metrics, indent=2))
	pd.DataFrame(policies).to_csv("reports/validation_buffers.csv", index=False)
	print(json.dumps(metrics, indent=2))
if __name__ == "__main__":
	main()