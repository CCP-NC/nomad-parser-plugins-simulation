import pytest
from nomad.datamodel import EntryArchive
from nomad.utils import get_logger
from nomad_simulations.schema_packages.numerical_settings import \
    NumericalSettings
from pytest import approx

from nomad_simulation_parsers.parsers.castep.parser import CASTEPParser

LOGGER = get_logger(__name__)


@pytest.fixture
def parser():
    return CASTEPParser()


def _parse(mainfile: str) -> EntryArchive:
    p = CASTEPParser()
    archive = EntryArchive()
    p.parse(mainfile, archive, LOGGER)
    return archive


# ---------------------------------------------------------------------------
# test.castep — single-point Mn system, metadata/structure only (no SCF data)
# ---------------------------------------------------------------------------


def test_structure_only_parses():
    archive = _parse('tests/data/castep/test.castep')
    assert archive.data is not None


def test_structure_only_program():
    archive = _parse('tests/data/castep/test.castep')
    program = archive.data.program
    assert program is not None
    assert program.name == 'CASTEP'
    assert program.version is not None


def test_structure_only_model_system():
    archive = _parse('tests/data/castep/test.castep')
    systems = archive.data.model_system
    assert len(systems) >= 1
    sys0 = systems[0]
    # Mn system has 20 atoms
    assert len(sys0.particle_states) == 20
    assert all(ps.chemical_symbol == 'Mn' for ps in sys0.particle_states)
    # Positions should be set
    assert sys0.positions is not None
    assert sys0.positions.shape == (20, 3)
    # Representation with lattice vectors
    assert len(sys0.representations) == 1
    assert sys0.representations[0].lattice_vectors is not None


def test_structure_only_workflow():
    archive = _parse('tests/data/castep/test.castep')
    # test.castep has no 'type of calculation' in options → defaults to SinglePoint
    assert archive.workflow2 is not None


# ---------------------------------------------------------------------------
# si8-md.castep — MD run, Si8 system, has SCF, energies, forces, MD steps
# ---------------------------------------------------------------------------


def test_md_parses():
    archive = _parse('tests/data/castep/si8-md.castep')
    assert archive.data is not None


def test_md_program():
    archive = _parse('tests/data/castep/si8-md.castep')
    program = archive.data.program
    assert program.name == 'CASTEP'
    assert program.version == '25.1'


def test_md_model_system():
    archive = _parse('tests/data/castep/si8-md.castep')
    systems = archive.data.model_system
    assert len(systems) >= 1
    sys0 = systems[0]
    assert len(sys0.particle_states) == 8
    assert all(ps.chemical_symbol == 'Si' for ps in sys0.particle_states)
    assert sys0.positions is not None
    assert sys0.positions.shape == (8, 3)
    # Lattice should be cubic ~5.43 Å
    lv = sys0.representations[0].lattice_vectors
    assert lv is not None
    assert lv[0][0].to('angstrom').magnitude == approx(5.43, rel=1e-3)


def test_md_method_xc():
    archive = _parse('tests/data/castep/si8-md.castep')
    methods = archive.data.model_method
    assert len(methods) >= 1
    dft = methods[0]
    assert dft.xc is not None
    components = dft.xc.components
    assert len(components) >= 1
    # LDA ('Perdew-Zunger Local Density Approximation')
    labels = {c.canonical_label for c in components}
    assert 'LDA_X_PZ' in labels or 'LDA_C_PZ' in labels


def test_md_outputs():
    archive = _parse('tests/data/castep/si8-md.castep')
    outputs = archive.data.outputs
    # si8-md has 3 MD steps → 3 outputs
    assert len(outputs) == 3


def test_md_outputs_total_energy():
    archive = _parse('tests/data/castep/si8-md.castep')
    out0 = archive.data.outputs[0]
    assert len(out0.total_energies) == 1
    energy = out0.total_energies[0].value
    assert energy is not None
    # potential_energy for step 0 is -855.462566 eV
    assert energy.to('eV').magnitude == approx(-855.462566, rel=1e-5)


def test_md_outputs_forces():
    archive = _parse('tests/data/castep/si8-md.castep')
    out0 = archive.data.outputs[0]
    assert len(out0.total_forces) == 1
    forces = out0.total_forces[0].value
    assert forces is not None
    assert forces.shape == (8, 3)


def test_md_outputs_scf_steps():
    archive = _parse('tests/data/castep/si8-md.castep')
    # First output may have SCF steps (from the initial scf block)
    out0 = archive.data.outputs[0]
    if out0.scf_steps is not None:
        scf = out0.scf_steps
        assert scf.energies_total is not None
        assert len(scf.energies_total) > 0
        # Energies should be negative (eV range for Si8)
        assert scf.energies_total[-1].to('eV').magnitude < 0.0


def test_md_workflow():
    archive = _parse('tests/data/castep/si8-md.castep')
    assert archive.workflow2 is not None
    assert archive.workflow2.m_def.name == 'MolecularDynamics'


# ---------------------------------------------------------------------------
# Auxiliary-file parsing via matching stem test.*
# ---------------------------------------------------------------------------


def test_aux_bands_parsed():
    archive = _parse('tests/data/castep/test.castep')
    out0 = archive.data.outputs[0]
    assert len(out0.electronic_band_structures) >= 1
    bs = out0.electronic_band_structures[0]
    assert bs.value is not None
    assert bs.value.shape[0] >= 1
    assert bs.value.shape[1] >= 1


def test_aux_param_cutoff_energy():
    archive = _parse('tests/data/castep/test.castep')
    dft = archive.data.model_method[0]
    cutoff_settings = [
        setting
        for setting in dft.numerical_settings
        if isinstance(setting, NumericalSettings)
        and isinstance(setting.name, str)
        and setting.name.startswith('cut_off_energy=')
    ]
    assert cutoff_settings
    assert '500' in cutoff_settings[0].name
    assert 'eV' in cutoff_settings[0].name


def test_aux_md_replaces_outputs_with_trajectory():
    archive = _parse('tests/data/castep/test.castep')
    # test.md contains two frames; these should replace sparse .castep outputs.
    assert len(archive.data.outputs) == 2
    out0 = archive.data.outputs[0]
    assert out0.model_system_ref is not None
    assert out0.model_system_ref.positions is not None
    assert out0.model_system_ref.positions.shape[1] == 3


def test_missing_auxiliary_files_do_not_break_base_parsing():
    archive = _parse('tests/data/castep/si8-md.castep')
    # No matching auxiliary files in this directory for si8-md.*, keep base behavior.
    assert len(archive.data.outputs) == 3
