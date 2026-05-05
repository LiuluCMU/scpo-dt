import torch

from scpo_dt.cohorts import generate_reference_trajectory, sample_nhanes_proxy
from scpo_dt.cohorts.stratify import partition_by_stage
from scpo_dt.geometry import build_patient_parameters, sample_alveolar_volume
from scpo_dt.kinetics import biomd0000000278
from scpo_dt.twin import build_twin


def test_stage_one_patient_end_to_end() -> None:
    sample = sample_nhanes_proxy(seed=0, total=64)
    partition = partition_by_stage(sample.stage_index)
    stage_one_idx = partition.indices["I"][:1]
    assert stage_one_idx.numel() == 1

    params = build_patient_parameters(
        probing_depth_mm=sample.probing_depth_mm[stage_one_idx],
        attachment_loss_mm=sample.attachment_loss_mm[stage_one_idx],
        smoking=sample.smoker[stage_one_idx],
        age_years=sample.age_years[stage_one_idx],
        stage_index=sample.stage_index[stage_one_idx],
    )

    mesh = sample_alveolar_volume(n_points=64, rng=torch.Generator().manual_seed(42))
    twin = build_twin(deeponet_kwargs={"hidden": 32, "layers": 3, "latent": 32}, correction_kwargs={"hidden": 16, "layers": 2})

    density = mesh.densities.mean().expand_as(params.k_PDL)
    load = torch.full_like(params.k_PDL, 80.0)
    query = mesh.vertices[:16]
    initial_bvf = params.initial_bvf

    trajectory = twin.forward_patient(
        initial_bvf=initial_bvf,
        rankl_baseline=params.rankl_prod,
        K_OPG=torch.full_like(params.rankl_prod, 100.0),
        epsilon_MES=params.epsilon_MES,
        k_PDL=params.k_PDL,
        density=density,
        load=load,
        query=query,
        horizon_months=12,
    )
    assert trajectory.bvf_series.shape[0] == 1
    assert trajectory.bvf_series.shape[-1] == 13
    assert (trajectory.bvf_series <= initial_bvf.unsqueeze(-1) + 5.0).all()
