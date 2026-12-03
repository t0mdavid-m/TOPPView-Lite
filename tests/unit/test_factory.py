"""Unit tests for src/components/factory.py."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import polars as pl


class TestCreateMsComponents:
    """Tests for create_ms_components function."""

    @patch('src.components.factory.Table')
    @patch('src.components.factory.LinePlot')
    @patch('src.components.factory.Heatmap')
    def test_returns_all_expected_components(self, mock_heatmap, mock_lineplot, mock_table, populated_cache, sample_im_info_none):
        """Test that all MS components are returned."""
        from src.components.factory import create_ms_components

        # Create component input files
        from src.preprocessing.component_inputs import create_component_inputs
        create_component_inputs(populated_cache)

        result = create_ms_components(
            populated_cache,
            sample_im_info_none,
            file_id="test"
        )

        assert "im_table" in result
        assert "spectra_table" in result
        assert "peaks_table" in result
        assert "spectrum_plot" in result
        assert "heatmap" in result

    @patch('src.components.factory.Table')
    @patch('src.components.factory.LinePlot')
    @patch('src.components.factory.Heatmap')
    def test_im_table_is_none_without_im_data(self, mock_heatmap, mock_lineplot, mock_table, populated_cache, sample_im_info_none):
        """Test that im_table is None when no IM data present."""
        from src.components.factory import create_ms_components

        # Create component input files
        from src.preprocessing.component_inputs import create_component_inputs
        create_component_inputs(populated_cache)

        result = create_ms_components(
            populated_cache,
            sample_im_info_none,
            file_id="test"
        )

        assert result["im_table"] is None

    @patch('src.components.factory.Table')
    @patch('src.components.factory.LinePlot')
    @patch('src.components.factory.Heatmap')
    def test_creates_table_with_correct_cache_id(self, mock_heatmap, mock_lineplot, mock_table, populated_cache, sample_im_info_none):
        """Test that Table is created with correct cache_id prefix."""
        from src.components.factory import create_ms_components

        # Create component input files
        from src.preprocessing.component_inputs import create_component_inputs
        create_component_inputs(populated_cache)

        create_ms_components(
            populated_cache,
            sample_im_info_none,
            file_id="myfile"
        )

        # Check that Table was called with cache_id starting with prefix
        table_calls = mock_table.call_args_list
        cache_ids = [call.kwargs.get('cache_id', '') for call in table_calls]

        assert any("myfile_spectra_table" in cid for cid in cache_ids)
        assert any("myfile_peaks_table" in cid for cid in cache_ids)

    @patch('src.components.factory.Table')
    @patch('src.components.factory.LinePlot')
    @patch('src.components.factory.Heatmap')
    def test_heatmap_uses_data_path(self, mock_heatmap, mock_lineplot, mock_table, populated_cache, sample_im_info_none):
        """Test that Heatmap is created with data_path for subprocess preprocessing."""
        from src.components.factory import create_ms_components

        # Create component input files
        from src.preprocessing.component_inputs import create_component_inputs
        create_component_inputs(populated_cache)

        create_ms_components(
            populated_cache,
            sample_im_info_none,
            file_id="test"
        )

        # Check Heatmap was called with data_path
        heatmap_call = mock_heatmap.call_args
        assert 'data_path' in heatmap_call.kwargs


class TestCreateIdComponents:
    """Tests for create_id_components function."""

    @patch('src.components.factory.Table')
    @patch('src.components.factory.SequenceView')
    @patch('src.components.factory.LinePlot')
    def test_returns_all_expected_components(self, mock_lineplot, mock_sv, mock_table, populated_cache, sample_im_info_none):
        """Test that all ID components are returned."""
        from src.components.factory import create_id_components

        # Create required files
        from src.preprocessing.component_inputs import create_component_inputs
        create_component_inputs(populated_cache)

        # Create mock id_paths
        id_dir = populated_cache["component_cache"].parent / "identifications"
        id_dir.mkdir(parents=True, exist_ok=True)

        id_paths = {
            "identifications": id_dir / "identifications.parquet",
            "search_params": id_dir / "search_params.json",
        }

        # Create test ID data
        id_df = pl.DataFrame({
            "id_idx": [0, 1],
            "sequence": ["PEPTIDE", "SEQUENCE"],
            "charge": [2, 3],
            "score": [0.95, 0.88],
            "scan_id": [1, 2],
        })
        id_df.write_parquet(id_paths["identifications"])

        # Mock LinePlot.from_sequence_view
        mock_lineplot.from_sequence_view = MagicMock(return_value=MagicMock())

        result = create_id_components(
            populated_cache,
            id_paths,
            sample_im_info_none,
            file_id="test",
            search_params=None
        )

        assert "spectra_table_with_ids" in result
        assert "id_table" in result
        assert "sequence_view" in result
        assert "annotated_spectrum_plot" in result

    @patch('src.components.factory.Table')
    @patch('src.components.factory.SequenceView')
    @patch('src.components.factory.LinePlot')
    def test_uses_search_params_for_annotation_config(self, mock_lineplot, mock_sv, mock_table, populated_cache, sample_im_info_none):
        """Test that search parameters are used for annotation config."""
        from src.components.factory import create_id_components

        # Create required files
        from src.preprocessing.component_inputs import create_component_inputs
        create_component_inputs(populated_cache)

        id_dir = populated_cache["component_cache"].parent / "identifications"
        id_dir.mkdir(parents=True, exist_ok=True)

        id_paths = {
            "identifications": id_dir / "identifications.parquet",
        }

        id_df = pl.DataFrame({
            "id_idx": [0],
            "sequence": ["PEPTIDE"],
            "charge": [2],
            "score": [0.95],
            "scan_id": [1],
        })
        id_df.write_parquet(id_paths["identifications"])

        mock_lineplot.from_sequence_view = MagicMock(return_value=MagicMock())

        search_params = {
            "fragment_mass_tolerance": 15.0,
            "fragment_mass_tolerance_ppm": True,
        }

        create_id_components(
            populated_cache,
            id_paths,
            sample_im_info_none,
            file_id="test",
            search_params=search_params
        )

        # Check SequenceView was called with annotation_config
        sv_call = mock_sv.call_args
        annotation_config = sv_call.kwargs.get('annotation_config', {})

        assert annotation_config.get('tolerance') == 15.0
        assert annotation_config.get('tolerance_ppm') is True


class TestReconstructMsComponents:
    """Tests for reconstruct_ms_components function."""

    @patch('src.components.factory.Table')
    @patch('src.components.factory.LinePlot')
    @patch('src.components.factory.Heatmap')
    def test_reconstructs_with_cache_only(self, mock_heatmap, mock_lineplot, mock_table):
        """Test that components are reconstructed with only cache_id and cache_path."""
        from src.components.factory import reconstruct_ms_components

        result = reconstruct_ms_components(
            cache_path="/path/to/cache",
            file_id="test",
            num_im_dimensions=0
        )

        assert "spectra_table" in result
        assert "peaks_table" in result
        assert "spectrum_plot" in result
        assert "heatmap" in result
        assert result["im_table"] is None

        # Verify Table was called with only cache_id and cache_path
        table_calls = mock_table.call_args_list
        for call in table_calls:
            kwargs = call.kwargs
            assert 'cache_id' in kwargs
            assert 'cache_path' in kwargs
            # Should NOT have data or data_path (reconstruction mode)
            assert 'data' not in kwargs or kwargs.get('data') is None

    @patch('src.components.factory.Table')
    @patch('src.components.factory.LinePlot')
    @patch('src.components.factory.Heatmap')
    def test_reconstructs_im_table_when_multiple_dimensions(self, mock_heatmap, mock_lineplot, mock_table):
        """Test that IM table is reconstructed when num_im_dimensions > 1."""
        from src.components.factory import reconstruct_ms_components

        result = reconstruct_ms_components(
            cache_path="/path/to/cache",
            file_id="test",
            num_im_dimensions=3
        )

        assert result["im_table"] is not None

    @patch('src.components.factory.Table')
    @patch('src.components.factory.LinePlot')
    @patch('src.components.factory.Heatmap')
    def test_no_im_table_with_single_dimension(self, mock_heatmap, mock_lineplot, mock_table):
        """Test that IM table is not reconstructed when only one dimension."""
        from src.components.factory import reconstruct_ms_components

        result = reconstruct_ms_components(
            cache_path="/path/to/cache",
            file_id="test",
            num_im_dimensions=1
        )

        assert result["im_table"] is None


class TestReconstructIdComponents:
    """Tests for reconstruct_id_components function."""

    @patch('src.components.factory.Table')
    @patch('src.components.factory.SequenceView')
    @patch('src.components.factory.LinePlot')
    def test_reconstructs_all_id_components(self, mock_lineplot, mock_sv, mock_table):
        """Test that all ID components are reconstructed."""
        from src.components.factory import reconstruct_id_components

        result = reconstruct_id_components(
            cache_path="/path/to/cache",
            file_id="test"
        )

        assert "spectra_table_with_ids" in result
        assert "id_table" in result
        assert "sequence_view" in result
        assert "annotated_spectrum_plot" in result

    @patch('src.components.factory.Table')
    @patch('src.components.factory.SequenceView')
    @patch('src.components.factory.LinePlot')
    def test_uses_correct_cache_ids(self, mock_lineplot, mock_sv, mock_table):
        """Test that correct cache IDs are used with prefix."""
        from src.components.factory import reconstruct_id_components

        reconstruct_id_components(
            cache_path="/path/to/cache",
            file_id="myfile"
        )

        # Check Table calls have correct cache_ids
        table_calls = mock_table.call_args_list
        cache_ids = [call.kwargs.get('cache_id', '') for call in table_calls]

        assert any("myfile_spectra_table_with_ids" in cid for cid in cache_ids)
        assert any("myfile_id_table" in cid for cid in cache_ids)

        # Check SequenceView
        sv_call = mock_sv.call_args
        assert "myfile_sequence_view" in sv_call.kwargs.get('cache_id', '')


class TestSpectraTableFilters:
    """Filter options of the spectra tables."""

    def test_presets_keep_ms1_and_fragment_spectra(self):
        from src.components.factory import spectra_table_filters

        options = spectra_table_filters(with_ids=False)
        presets = {p["id"]: p for p in options["filter_presets"]}
        assert presets["ms1"]["column"] == "ms_level"
        assert (presets["ms1"]["op"], presets["ms1"]["value"]) == ("==", 1)
        assert (presets["msn"]["op"], presets["msn"]["value"]) == (">=", 2)
        assert "identified" not in presets
        assert set(options["numeric_filters"]) == {"retention_time", "precursor_mz", "num_peaks"}
        assert options["search"] == ["name"]

    def test_identified_preset_only_with_ids(self):
        from src.components.factory import spectra_table_filters

        options = spectra_table_filters(with_ids=True)
        presets = {p["id"]: p for p in options["filter_presets"]}
        assert (presets["identified"]["column"], presets["identified"]["op"]) == ("num_ids", ">=")
        assert "num_ids" in options["numeric_filters"]

    def test_options_accepted_by_installed_table(self):
        """The installed openms-insight validates the options without error."""
        from openms_insight import Table
        from src.components.factory import _table_accepts, spectra_table_filters

        if not _table_accepts("filter_presets"):
            pytest.skip("openms-insight older than 0.7.6")
        from openms_insight.core.filter_presets import normalize_filter_presets

        normalized = normalize_filter_presets(spectra_table_filters(True)["filter_presets"])
        assert [p["id"] for p in normalized] == ["ms1", "msn", "identified"]

    def test_no_options_for_older_insight(self, monkeypatch):
        from src.components import factory

        monkeypatch.setattr(factory, "_table_accepts", lambda name: False)
        assert factory.spectra_table_filters(True) == {}

    @patch('src.components.factory.Table')
    @patch('src.components.factory.LinePlot')
    @patch('src.components.factory.Heatmap')
    def test_ms_spectra_table_gets_filters_and_new_cache_id(self, mock_heatmap, mock_lineplot, mock_table, populated_cache, sample_im_info_none):
        from src.components.factory import create_ms_components, spectra_table_filters
        from src.preprocessing.component_inputs import create_component_inputs

        create_component_inputs(populated_cache)
        create_ms_components(populated_cache, sample_im_info_none, file_id="f")
        call = next(c for c in mock_table.call_args_list
                    if c.kwargs.get("cache_id") == "f_spectra_table_v4")
        for key, value in spectra_table_filters(False).items():
            assert call.kwargs[key] == value
