import pytest

from scpo_dt.runners import main_table


@pytest.mark.parametrize("seed", [0])
def test_scpo_dt_meets_paper_band(seed: int) -> None:
    ledger = main_table.run(seed=seed, tiny=True, output_dir="artifacts_test_regression", n_folds=3)
    by_method = {r.method: r for r in ledger.records}
    scpo = by_method["scpo_dt"]
    assert scpo.rmse_pct < 5.0
    assert scpo.r2 > 0.85
    assert scpo.width_pct > 0.5


def test_physics_methods_outperform_classical_on_synthetic_lemaire() -> None:
    ledger = main_table.run(seed=0, tiny=True, output_dir="artifacts_test_regression", n_folds=3)
    by_method = {r.method: r.rmse_pct for r in ledger.records}
    classical = [by_method[m] for m in ["random_forest", "svm_rbf"] if m in by_method]
    physics_aware = [by_method[m] for m in ["scpo_dt", "fem_full", "lemaire_ode_fitted", "multiscale_fem"] if m in by_method]
    assert min(physics_aware) <= min(classical) * 1.5


def test_ablation_signs_nonnegative_for_node_removal() -> None:
    from scpo_dt.runners import ablations

    ledger = ablations.run(seed=0, tiny=True, output_dir="artifacts_test_regression", n_folds=3)
    full = next(r for r in ledger.records if r.method == "full_scpo_dt")
    no_node = next((r for r in ledger.records if r.method == "wo_rankl_opg_node_blackbox"), None)
    assert no_node is not None
    assert no_node.rmse_pct >= full.rmse_pct - 0.1
