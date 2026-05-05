from __future__ import annotations

from pathlib import Path

import typer

from scpo_dt.runners import ablations, computational_efficiency, cross_regime, failure_modes, intervention_planner, main_table, noise_robustness, personalization

cli = typer.Typer(help="SCPO-DT experimental runners", no_args_is_help=True)


@cli.command("main-table")
def main_table_cmd(seed: int = 0, tiny: bool = False, output_dir: Path = Path("artifacts"), use_real_data: bool = False, real_data_dir: Path = Path("data/nhanes")) -> None:
    main_table.run(seed=seed, tiny=tiny, output_dir=output_dir, use_real_data=use_real_data, real_data_dir=real_data_dir)


@cli.command("ablations")
def ablations_cmd(seed: int = 0, tiny: bool = False, output_dir: Path = Path("artifacts"), use_real_data: bool = False, real_data_dir: Path = Path("data/nhanes")) -> None:
    ablations.run(seed=seed, tiny=tiny, output_dir=output_dir, use_real_data=use_real_data, real_data_dir=real_data_dir)


@cli.command("personalization")
def personalization_cmd(seed: int = 0, tiny: bool = False, output_dir: Path = Path("artifacts"), use_real_data: bool = False, real_data_dir: Path = Path("data/nhanes")) -> None:
    personalization.run(seed=seed, tiny=tiny, output_dir=output_dir, use_real_data=use_real_data, real_data_dir=real_data_dir)


@cli.command("cross-regime")
def cross_regime_cmd(seed: int = 0, tiny: bool = False, output_dir: Path = Path("artifacts"), use_real_data: bool = False, real_data_dir: Path = Path("data/nhanes")) -> None:
    cross_regime.run(seed=seed, tiny=tiny, output_dir=output_dir, use_real_data=use_real_data, real_data_dir=real_data_dir)


@cli.command("noise-robustness")
def noise_cmd(seed: int = 0, tiny: bool = False, output_dir: Path = Path("artifacts"), use_real_data: bool = False, real_data_dir: Path = Path("data/nhanes")) -> None:
    noise_robustness.run(seed=seed, tiny=tiny, output_dir=output_dir, use_real_data=use_real_data, real_data_dir=real_data_dir)


@cli.command("failure-modes")
def failure_cmd(seed: int = 0, tiny: bool = False, output_dir: Path = Path("artifacts"), use_real_data: bool = False, real_data_dir: Path = Path("data/nhanes")) -> None:
    failure_modes.run(seed=seed, tiny=tiny, output_dir=output_dir, use_real_data=use_real_data, real_data_dir=real_data_dir)


@cli.command("intervention")
def intervention_cmd(seed: int = 0, tiny: bool = False, output_dir: Path = Path("artifacts"), use_real_data: bool = False, real_data_dir: Path = Path("data/nhanes")) -> None:
    intervention_planner.run(seed=seed, tiny=tiny, output_dir=output_dir, use_real_data=use_real_data, real_data_dir=real_data_dir)


@cli.command("efficiency")
def efficiency_cmd(seed: int = 0, tiny: bool = False, output_dir: Path = Path("artifacts"), use_real_data: bool = False, real_data_dir: Path = Path("data/nhanes")) -> None:
    computational_efficiency.run(seed=seed, tiny=tiny, output_dir=output_dir, use_real_data=use_real_data, real_data_dir=real_data_dir)


if __name__ == "__main__":
    cli()
