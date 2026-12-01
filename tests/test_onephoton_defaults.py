"""The 1p calcium defaults equal the settings tuned on miniscope data (cell_radius 10), built from the old defaults."""
import copy
from dataclasses import asdict, replace

from masknmf.pipelines import OnePhotonCalciumPipeline
from masknmf.pipelines.configs.demixing_configs import (MultipassDemixingConfig, NMFConfig, SinglepassDemixingConfig,
                                                        SuperpixelInitConfig)


def _old_defaults():
    """default_configs() before the miniscope tuning (two filtered + two unfiltered passes, ring radius 50)."""
    sign = "positive"
    filtered = [SinglepassDemixingConfig(
        SuperpixelInitConfig(mad_correlation_threshold=0.8, min_peak_distance=10, mad_threshold=1,
                             residual_threshold=0.3, patch_size=(50, 50), sign=sign),
        NMFConfig(maxiter=40, support_threshold=(0.95, 0.7), ring_model_start_pt=None, sign=sign)) for _ in range(2)]
    first = SinglepassDemixingConfig(
        SuperpixelInitConfig(mad_correlation_threshold=0.8, min_peak_distance=10, patch_size=(50, 50), sign=sign),
        NMFConfig(maxiter=40, support_threshold=(0.95, 0.7), ring_model_start_pt=0, ring_radius=50,
                  background_downsampling_factor=50, sign=sign))
    final = SinglepassDemixingConfig(
        SuperpixelInitConfig(mad_correlation_threshold=0.5, min_peak_distance=10, mad_threshold=1,
                             residual_threshold=0.3, patch_size=(40, 40), carry_background=True, sign=sign),
        NMFConfig(maxiter=40, support_threshold=(0.95, 0.6), ring_model_start_pt=0, ring_radius=50,
                  background_downsampling_factor=50, sign=sign))
    return MultipassDemixingConfig(filtered), MultipassDemixingConfig([first, final])


def _tuned_by_hand(filtered, unfiltered):
    """What run_masknmf_1p_multipass.py did to the old defaults: --cell-radius 10 --min-brightness 0.5
    --unfiltered-corr 0.8 0.6 0.6 0.6 0.6 --merge-threshold 0.8, with deletion_threshold -1."""
    def common(p):
        nmf = replace(p.NMFConfig, min_brightness=0.5, deletion_threshold=-1, merge_threshold=0.8,
                      ring_radius=21, background_downsampling_factor=max(p.NMFConfig.background_downsampling_factor, 20))
        return SinglepassDemixingConfig(p.InitConfig, nmf)
    unf = []
    for i, corr in enumerate((0.8, 0.6, 0.6, 0.6, 0.6)):
        p = copy.deepcopy(unfiltered.DemixingConfigs[min(i, len(unfiltered.DemixingConfigs) - 1)])
        p = SinglepassDemixingConfig(replace(p.InitConfig, mad_correlation_threshold=corr),
                                     replace(p.NMFConfig, support_threshold=(0.95, corr)))
        unf.append(common(p))
    return (MultipassDemixingConfig([common(p) for p in filtered.DemixingConfigs]), MultipassDemixingConfig(unf))


def _with_final_refit(filtered, unfiltered):
    """Every pass ends by growing its supports 3 px and refitting 10 times, so overlapping somata share pixels, and
    its support fraction ends at 0.6 (it was 0.7 in the filtered passes and 0.8 in the first unfiltered pass)."""
    def refit(p):
        return SinglepassDemixingConfig(p.InitConfig, replace(p.NMFConfig, final_refit_radius=3, final_refit_iters=10,
                                                              support_threshold=(0.95, 0.6)))
    return (MultipassDemixingConfig([refit(p) for p in filtered.DemixingConfigs]),
            MultipassDemixingConfig([refit(p) for p in unfiltered.DemixingConfigs]))


def test_defaults_match_the_tuned_settings():
    expected_filtered, expected_unfiltered = _with_final_refit(*_tuned_by_hand(*_old_defaults()))
    cfgs = OnePhotonCalciumPipeline.default_configs()
    assert asdict(cfgs["filtered_demixing_config"]) == asdict(expected_filtered)
    assert asdict(cfgs["unfiltered_demixing_config"]) == asdict(expected_unfiltered)


def test_pipeline_reports_the_tuned_settings():
    pipeline = OnePhotonCalciumPipeline()
    assert pipeline.cell_radius == 10
    assert pipeline.min_brightness == 0.5
    assert len(pipeline.unfiltered_demixing_config.DemixingConfigs) == 5
    assert [p.InitConfig.mad_correlation_threshold for p in pipeline.unfiltered_demixing_config.DemixingConfigs] \
        == [0.8, 0.6, 0.6, 0.6, 0.6]
    assert all(p.NMFConfig.deletion_threshold == -1 and p.NMFConfig.merge_threshold == 0.8
               for p in pipeline.demixing_passes())
    assert all(p.NMFConfig.final_refit_radius == 3 and p.NMFConfig.final_refit_iters == 10
               for p in pipeline.demixing_passes())
    assert all(p.NMFConfig.support_threshold == (0.95, 0.6) for p in pipeline.demixing_passes())


def test_setting_cell_radius_10_changes_nothing():
    from dataclasses import asdict
    pipeline = OnePhotonCalciumPipeline()
    before = [asdict(p) for p in pipeline.demixing_passes()]
    pipeline.cell_radius = 10
    assert [asdict(p) for p in pipeline.demixing_passes()] == before
