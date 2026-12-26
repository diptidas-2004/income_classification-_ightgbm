from pathlib import Path
from src.train import run_pipeline


def test_income_lightgbm_pipeline():
    project_root = Path(__file__).resolve().parent.parent
    results = run_pipeline(project_root)

    assert results["lightgbm_test_metrics"]["roc_auc"] >= 0.88
    assert results["lightgbm_test_metrics"]["accuracy"] >= 0.82

    for fname in [
        "metrics.json",
        "feature_importance.csv",
        "roc_pr_comparison.png",
        "lightgbm_learning_and_importance.png",
        "confusion_matrix.png",
    ]:
        assert (project_root / "outputs" / fname).exists()
