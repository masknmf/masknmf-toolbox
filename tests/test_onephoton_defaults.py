"""The 1p calcium pipeline reports its tuned defaults, and cell_radius sets every setting sized by the soma radius."""
from dataclasses import asdict

from masknmf.pipelines import OnePhotonCalciumPipeline


def test_pipeline_reports_the_tuned_settings():
    pipeline = OnePhotonCalciumPipeline()
    assert pipeline.cell_radius == 10
    assert pipeline.min_brightness == 0.5
    assert [p.InitConfig.mad_correlation_threshold for p in pipeline.unfiltered_demixing_config.DemixingConfigs] \
        == [0.8, 0.8, 0.6]
    assert all(p.NMFConfig.deletion_threshold == -1 and p.NMFConfig.merge_threshold == 0.8
               for p in pipeline.demixing_passes())


def test_setting_cell_radius_10_changes_nothing():
    pipeline = OnePhotonCalciumPipeline()
    before = {name: asdict(getattr(pipeline, name)) for name in pipeline.default_configs()}
    pipeline.cell_radius = 10
    assert {name: asdict(getattr(pipeline, name)) for name in pipeline.default_configs()} == before


def test_cell_radius_sets_both_filter_sigmas_and_marks_their_configs_given():
    pipeline = OnePhotonCalciumPipeline()
    pipeline.cell_radius = 25
    assert pipeline.motion_correct_filter_config.reference_highpass_sigma == 25.0
    assert pipeline.spatial_highpass_config.filter_sigma == 25.0
    assert {"motion_correct_filter_config", "spatial_highpass_config"} <= pipeline.configs_given
