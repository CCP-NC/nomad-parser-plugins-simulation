from pathlib import Path

import pytest
from nomad.client import normalize_all
from nomad.datamodel import EntryArchive, EntryMetadata
from nomad.utils import get_logger
from nomad_simulations.schema_packages.basis_set import (
    BasisSetContainer,
    PlaneWaveBasisSet,
)
from nomad_simulations.schema_packages.numerical_settings import (
    KSpace,
    Pseudopotential,
)
from pytest import approx

from nomad_simulation_parsers.parsers.castep.parser import CASTEPParser
from tests.parsers.common import assert_identity_populated_once

LOGGER = get_logger(__name__)

_NMR_CASTEP_TEMPLATE = """\
 +-------------------------------------------------+
 |                                                 |
 |      CCC   AA    SSS  TTTTT  EEEEE  PPPP        |
 |     C     A  A  S       T    E      P   P       |
 |     C     AAAA   SS     T    EEE    PPPP        |
 |     C     A  A     S    T    E      P           |
 |      CCC  A  A  SSS     T    EEEEE  P           |
 |                                                 |
 +-------------------------------------------------+
 |                                                 |
 | Welcome to Academic Release CASTEP version 24.1 |
 | Ab Initio Total Energy Program                  |
 |                                                 |
 +-------------------------------------------------+

 ***************************** General Parameters ******************************
  
 type of calculation                            : magnetic resonance
  
 *********************** Exchange-Correlation Parameters ***********************
  
 using functional                               : Perdew Burke Ernzerhof
  
 **************************** Basis Set Parameters *****************************
  
 plane wave basis set cut-off                   :   600.0000   eV
  
 **************************** Electronic Parameters ****************************
  
 spin polarized                                 : false
  
 ********************* Electronic Minimization Parameters **********************
  
 total energy / atom convergence tol.           : 0.1000E-05   eV
  
 ********************** Magnetic Resonance Parameters **************************
  
 magres task                                    : NMR
  
 *******************************************************************************

                           -------------------------------
                                      Unit Cell
                           -------------------------------
        Real Lattice(A)                      Reciprocal Lattice(1/A)
     5.4300000     0.0000000     0.0000000      1.1571244   0.0000000   0.0000000
     0.0000000     5.4300000     0.0000000      0.0000000   1.1571244   0.0000000
     0.0000000     0.0000000     5.4300000      0.0000000   0.0000000   1.1571244

                       Lattice parameters(A)       Cell Angles
                    a =      5.430000          alpha =   90.000000
                    b =      5.430000          beta  =   90.000000
                    c =      5.430000          gamma =   90.000000

                       Current cell volume =           160.103007       A**3

                           -------------------------------
                                     Cell Contents
                           -------------------------------
                         Total number of ions in cell =    2
                      Total number of species in cell =    1

            xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
            x  Element    Atom        Fractional coordinates of atoms  x
            x            Number           u          v          w      x
            x----------------------------------------------------------x
            x  Si           1         0.000000   0.000000   0.000000   x
            x  Si           2         0.250000   0.250000   0.250000   x
            xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

                   Mass of species in AMU
                         Si   28.0855000

 Files used for pseudopotentials:
     Si  2|1.8|5|6|7|30:31:32

                           -------------------------------
                              k-Points For BZ Sampling
                           -------------------------------
                       MP grid size for SCF calculation is  4  4  4
                            with an offset of   0.000  0.000  0.000
                       Number of kpoints used =            32

------------------------------------------------------------------------ <-- SCF
SCF loop      Energy           Fermi           Energy gain       Timer   <-- SCF
                               energy          per atom          (sec)   <-- SCF
------------------------------------------------------------------------ <-- SCF
Initial  -1.00000000E+002                  0.00000000E+000       0.10    <-- SCF
     1   -1.05000000E+002  5.12000000E+000 2.50000000E+000       0.20    <-- SCF
     2   -1.05500000E+002  5.12500000E+000 2.50000000E-001       0.30    <-- SCF
------------------------------------------------------------------------ <-- SCF

Final energy, E             =  -105.500000     eV
Final free energy (E-TS)    =  -105.500000     eV
"""

_GEOMOPT_CASTEP_TEMPLATE = """\
 +-------------------------------------------------+
 |                                                 |
 |      CCC   AA    SSS  TTTTT  EEEEE  PPPP        |
 |     C     A  A  S       T    E      P   P       |
 |     C     AAAA   SS     T    EEE    PPPP        |
 |     C     A  A     S    T    E      P           |
 |      CCC  A  A  SSS     T    EEEEE  P           |
 |                                                 |
 +-------------------------------------------------+
 |                                                 |
 | Welcome to Academic Release CASTEP version 24.1 |
 | Ab Initio Total Energy Program                  |
 |                                                 |
 +-------------------------------------------------+

 ***************************** General Parameters ******************************
  
 type of calculation                            : geometry optimization
  
 *********************** Exchange-Correlation Parameters ***********************
  
 using functional                               : Perdew Burke Ernzerhof
  
 **************************** Basis Set Parameters *****************************
  
 plane wave basis set cut-off                   :   600.0000   eV
  
 ********************* Geometry Optimization Parameters ************************
  
 optimization method                            : BFGS
 energy convergence tolerance                   : 0.1000E-04   eV
 max force convergence tolerance                : 0.5000E-01   eV/A
  
 *******************************************************************************

                           -------------------------------
                                      Unit Cell
                           -------------------------------
        Real Lattice(A)                      Reciprocal Lattice(1/A)
     5.5000000     0.0000000     0.0000000      1.1423973   0.0000000   0.0000000
     0.0000000     5.5000000     0.0000000      0.0000000   1.1423973   0.0000000
     0.0000000     0.0000000     5.5000000      0.0000000   0.0000000   1.1423973

                       Lattice parameters(A)       Cell Angles
                    a =      5.500000          alpha =   90.000000
                    b =      5.500000          beta  =   90.000000
                    c =      5.500000          gamma =   90.000000

                       Current cell volume =           166.375000       A**3

                           -------------------------------
                                     Cell Contents
                           -------------------------------
                         Total number of ions in cell =    2
                      Total number of species in cell =    1

            xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
            x  Element    Atom        Fractional coordinates of atoms  x
            x            Number           u          v          w      x
            x----------------------------------------------------------x
            x  Si           1         0.000000   0.000000   0.000000   x
            x  Si           2         0.260000   0.260000   0.260000   x
            xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

BFGS: finished iteration     0 with enthalpy= -1.04000000E+002 eV

Starting BFGS iteration          1 ...

                           -------------------------------
                                      Unit Cell
                           -------------------------------
        Real Lattice(A)                      Reciprocal Lattice(1/A)
     5.4300000     0.0000000     0.0000000      1.1571244   0.0000000   0.0000000
     0.0000000     5.4300000     0.0000000      0.0000000   1.1571244   0.0000000
     0.0000000     0.0000000     5.4300000      0.0000000   0.0000000   1.1571244

                       Lattice parameters(A)       Cell Angles
                    a =      5.430000          alpha =   90.000000
                    b =      5.430000          beta  =   90.000000
                    c =      5.430000          gamma =   90.000000

                       Current cell volume =           160.103007       A**3

                           -------------------------------
                                     Cell Contents
                           -------------------------------
            xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
            x  Element    Atom        Fractional coordinates of atoms  x
            x            Number           u          v          w      x
            x----------------------------------------------------------x
            x  Si           1         0.000000   0.000000   0.000000   x
            x  Si           2         0.250000   0.250000   0.250000   x
            xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

Final energy, E             =  -105.500000     eV
Final free energy (E-TS)    =  -105.500000     eV
BFGS: finished iteration     1 with enthalpy= -1.05500000E+002 eV
Finished BFGS

BFGS: Geometry optimization completed successfully.

===========================
BFGS: Final Configuration:
===========================

                           -------------------------------
                                      Unit Cell
                           -------------------------------
        Real Lattice(A)                      Reciprocal Lattice(1/A)
     5.4300000     0.0000000     0.0000000      1.1571244   0.0000000   0.0000000
     0.0000000     5.4300000     0.0000000      0.0000000   1.1571244   0.0000000
     0.0000000     0.0000000     5.4300000      0.0000000   0.0000000   1.1571244

                       Lattice parameters(A)       Cell Angles
                    a =      5.430000          alpha =   90.000000
                    b =      5.430000          beta  =   90.000000
                    c =      5.430000          gamma =   90.000000

                       Current cell volume =           160.103007       A**3

                           -------------------------------
                                     Cell Contents
                           -------------------------------
            xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
            x  Element    Atom        Fractional coordinates of atoms  x
            x            Number           u          v          w      x
            x----------------------------------------------------------x
            x  Si           1         0.000000   0.000000   0.000000   x
            x  Si           2         0.250000   0.250000   0.250000   x
            xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

BFGS: Final Energy = -105.500000 eV
BFGS: Final Free Energy (E-TS) = -105.500000 eV
"""


@pytest.fixture
def parser():
    return CASTEPParser()


def _parse(mainfile: str) -> EntryArchive:
    p = CASTEPParser()
    archive = EntryArchive(metadata=EntryMetadata(mainfile=mainfile))
    p.parse(mainfile, archive, LOGGER)
    return archive


def _get_plane_wave_settings(dft) -> list[PlaneWaveBasisSet]:
    containers = [
        s for s in dft.numerical_settings if isinstance(s, BasisSetContainer)
    ]
    return [
        c
        for container in containers
        for c in container.basis_set_components
        if isinstance(c, PlaneWaveBasisSet)
    ]


def _get_k_meshes(dft):
    kspaces = [s for s in dft.numerical_settings if isinstance(s, KSpace)]
    return [km for ks in kspaces for km in ks.k_mesh]


# ---------------------------------------------------------------------------
# test.castep — single-point Mn system, metadata/structure only (no SCF data)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_structure_only_parses():
    archive = _parse('tests/data/castep/test.castep')
    assert archive.data is not None


@pytest.mark.integration
def test_structure_only_program():
    archive = _parse('tests/data/castep/test.castep')
    program = archive.data.program
    assert program is not None
    assert program.name == 'CASTEP'
    assert program.version is not None


@pytest.mark.integration
def test_structure_only_model_system():
    archive = _parse('tests/data/castep/test.castep')
    systems = archive.data.model_system
    assert len(systems) >= 1
    sys0 = systems[0]
    assert len(sys0.particle_states) == 20
    assert all(ps.chemical_symbol == 'Mn' for ps in sys0.particle_states)
    assert sys0.positions is not None
    assert sys0.positions.shape == (20, 3)
    assert sys0.lattice_vectors is not None
    assert list(sys0.periodic_boundary_conditions) == [True, True, True]
    assert_identity_populated_once(archive, topology_index=0)


@pytest.mark.integration
def test_structure_only_workflow():
    archive = _parse('tests/data/castep/test.castep')
    assert archive.workflow2 is not None


# ---------------------------------------------------------------------------
# si8-md.castep — MD run, Si8 system, has SCF, energies, forces, MD steps
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_md_parses():
    archive = _parse('tests/data/castep/si8-md.castep')
    assert archive.data is not None


@pytest.mark.integration
def test_md_program():
    archive = _parse('tests/data/castep/si8-md.castep')
    program = archive.data.program
    assert program.name == 'CASTEP'
    assert program.version == '25.1'


@pytest.mark.integration
def test_md_model_system():
    archive = _parse('tests/data/castep/si8-md.castep')
    systems = archive.data.model_system
    assert len(systems) >= 1
    sys0 = systems[0]
    assert len(sys0.particle_states) == 8
    assert all(ps.chemical_symbol == 'Si' for ps in sys0.particle_states)
    assert sys0.positions is not None
    assert sys0.positions.shape == (8, 3)
    lv = sys0.lattice_vectors
    assert lv is not None
    assert lv[0][0].to('angstrom').magnitude == approx(5.43, rel=1e-3)
    assert list(sys0.periodic_boundary_conditions) == [True, True, True]


@pytest.mark.integration
def test_md_method_xc():
    archive = _parse('tests/data/castep/si8-md.castep')
    methods = archive.data.model_method
    assert len(methods) >= 1
    dft = methods[0]
    assert dft.xc is not None
    components = dft.xc.components
    assert len(components) >= 1
    labels = {c.canonical_label for c in components}
    assert 'XC_LDA_X' in labels or 'XC_LDA_C_PZ' in labels


@pytest.mark.integration
def test_md_outputs():
    archive = _parse('tests/data/castep/si8-md.castep')
    outputs = archive.data.outputs
    assert len(outputs) == 3


@pytest.mark.integration
def test_md_outputs_total_energy():
    archive = _parse('tests/data/castep/si8-md.castep')
    out0 = archive.data.outputs[0]
    assert len(out0.total_energies) >= 1
    pot_energy = next(e for e in out0.total_energies if e.type == 'potential')
    assert pot_energy.value is not None
    assert pot_energy.value.to('eV').magnitude == approx(-855.462566, rel=1e-5)


@pytest.mark.integration
def test_md_outputs_forces():
    archive = _parse('tests/data/castep/si8-md.castep')
    out0 = archive.data.outputs[0]
    assert len(out0.total_forces) == 1
    forces = out0.total_forces[0].value
    assert forces is not None
    assert forces.shape == (8, 3)


@pytest.mark.integration
def test_md_outputs_scf_steps():
    archive = _parse('tests/data/castep/si8-md.castep')
    out0 = archive.data.outputs[0]
    if out0.scf_steps is not None:
        scf = out0.scf_steps
        assert scf.energies_total is not None
        assert len(scf.energies_total) > 0
        assert scf.energies_total[-1].to('eV').magnitude < 0.0


@pytest.mark.integration
def test_md_workflow():
    archive = _parse('tests/data/castep/si8-md.castep')
    assert archive.workflow2 is not None
    assert archive.workflow2.m_def.name == 'MolecularDynamics'


# ---------------------------------------------------------------------------
# Auxiliary-file parsing via matching stem test.*
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_aux_bands_parsed():
    archive = _parse('tests/data/castep/test.castep')
    out0 = archive.data.outputs[0]
    assert len(out0.electronic_band_structures) >= 1
    bs = out0.electronic_band_structures[0]
    assert bs.value is not None
    assert bs.value.shape[0] >= 1
    assert bs.value.shape[1] >= 1


@pytest.mark.integration
def test_aux_param_cutoff_energy():
    archive = _parse('tests/data/castep/test.castep')
    dft = archive.data.model_method[0]
    pw_settings = _get_plane_wave_settings(dft)
    assert pw_settings
    assert pw_settings[0].cutoff_energy is not None
    cutoff_ev = pw_settings[0].cutoff_energy.to('eV').magnitude
    assert cutoff_ev == approx(500.0, rel=1e-3)


@pytest.mark.integration
def test_aux_md_replaces_outputs_with_trajectory():
    archive = _parse('tests/data/castep/test.castep')
    assert len(archive.data.outputs) == 2
    out0 = archive.data.outputs[0]
    assert out0.model_system_ref is not None
    assert out0.model_system_ref.positions is not None
    assert out0.model_system_ref.positions.shape[1] == 3
    assert_identity_populated_once(archive, topology_index=0)
    assert archive.data.model_system[-1].is_representative is True


@pytest.mark.integration
def test_missing_auxiliary_files_do_not_break_base_parsing():
    archive = _parse('tests/data/castep/si8-md.castep')
    assert len(archive.data.outputs) == 3


# ---------------------------------------------------------------------------
# Core DFT parity: Fermi energy, K-points, energy types, conv. targets
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_fermi_energy_from_scf():
    archive = _parse('tests/data/castep/si8-md.castep')
    out0 = archive.data.outputs[0]
    eigs = out0.electronic_eigenvalues
    assert eigs, 'Expected at least one ElectronicEigenvalues entry'
    fermi = eigs[0].highest_occupied
    assert fermi is not None
    fermi_ev = fermi.to('eV').magnitude
    assert fermi_ev == approx(6.407, rel=1e-3)


@pytest.mark.integration
def test_kpoint_grid_from_mainfile():
    archive = _parse('tests/data/castep/test.castep')
    dft = archive.data.model_method[0]
    km_settings = _get_k_meshes(dft)
    assert km_settings, 'Expected a KMesh in numerical_settings'
    km = km_settings[0]
    assert list(km.grid) == [4, 4, 4]
    assert km.n_points == 32


@pytest.mark.integration
def test_plane_wave_cutoff_from_mainfile():
    archive = _parse('tests/data/castep/si8-md.castep')
    dft = archive.data.model_method[0]
    pw_settings = _get_plane_wave_settings(dft)
    assert pw_settings, 'Expected a PlaneWaveBasisSet in numerical_settings'
    cutoff_ev = pw_settings[0].cutoff_energy.to('eV').magnitude
    assert cutoff_ev == approx(150.0, rel=1e-3)


@pytest.mark.integration
def test_energy_types_md():
    archive = _parse('tests/data/castep/si8-md.castep')
    out0 = archive.data.outputs[0]
    energy_types = {e.type for e in out0.total_energies}
    assert 'potential' in energy_types
    assert 'kinetic' in energy_types


@pytest.mark.integration
def test_convergence_target_on_workflow():
    archive = _parse('tests/data/castep/test.castep')
    wf = archive.workflow2
    assert wf is not None
    assert wf.method is not None
    targets = wf.method.convergence_targets
    assert targets, 'Expected convergence_targets on SinglePoint.method'
    energy_targets = [t for t in targets if t.m_def.name == 'EnergyConvergenceTarget']
    assert energy_targets
    thr_ev = energy_targets[0].threshold.to('eV').magnitude
    assert thr_ev == approx(0.001, rel=1e-3)


# ---------------------------------------------------------------------------
# NMR / MagRes task (provenance + NMR tag) and Geometry Optimization
# ---------------------------------------------------------------------------


@pytest.mark.pipeline
def test_nmr_task_provenance_and_tag(tmp_path: Path):
    castep_file = tmp_path / 'si_nmr.castep'
    castep_file.write_text(_NMR_CASTEP_TEMPLATE, encoding='utf-8')

    archive = _parse(str(castep_file))
    normalize_all(archive)
    errors, warnings = archive.m_validate()
    assert errors == []
    assert warnings == []

    assert archive.data.program.name == 'CASTEP'
    assert archive.data.program.version == '24.1'

    dft = archive.data.model_method[0]
    assert dft.type == 'NMR'
    assert dft.name == 'NMR'
    assert dft.is_spin_polarized is False
    assert dft.xc.functional_key == 'PBE'

    pw_settings = _get_plane_wave_settings(dft)
    assert pw_settings[0].cutoff_energy.to('eV').magnitude == approx(600.0)

    km_settings = _get_k_meshes(dft)
    assert list(km_settings[0].grid) == [4, 4, 4]
    assert km_settings[0].n_points == 32

    pp_settings = [s for s in dft.numerical_settings if isinstance(s, Pseudopotential)]
    assert len(pp_settings) == 1
    assert pp_settings[0].name == '2|1.8|5|6|7|30:31:32'
    assert {ps.chemical_symbol for ps in pp_settings[0].species_scope} == {'Si'}

    assert archive.workflow2 is not None
    assert archive.workflow2.m_def.name == 'SinglePoint'
    assert archive.workflow2.name == 'NMR'
    assert archive.data.outputs[0].total_energies[0].value.to('eV').magnitude == approx(
        -105.5
    )


@pytest.mark.pipeline
def test_geom_opt_multiframe_and_final_configuration(tmp_path: Path):
    castep_file = tmp_path / 'si_opt.castep'
    castep_file.write_text(_GEOMOPT_CASTEP_TEMPLATE, encoding='utf-8')

    archive = _parse(str(castep_file))
    normalize_all(archive)
    errors, warnings = archive.m_validate()
    assert errors == []
    assert warnings == []

    systems = archive.data.model_system
    assert len(systems) >= 2
    assert_identity_populated_once(archive, topology_index=0)
    assert systems[0].is_representative is False
    assert systems[-1].is_representative is True
    assert systems[0].lattice_vectors[0][0].to('angstrom').magnitude == approx(5.50)
    assert systems[-1].lattice_vectors[0][0].to('angstrom').magnitude == approx(5.43)

    wf = archive.workflow2
    assert wf is not None
    assert wf.m_def.name == 'GeometryOptimization'
    assert wf.method.optimization_method == 'BFGS'
    assert wf.results.is_converged is True
    assert wf.results.n_steps >= 2


@pytest.mark.unit
def test_skip_if_magres_present_only_skips_nmr_with_sibling_magres(tmp_path: Path):
    nmr_file = tmp_path / 'si.castep'
    nmr_file.write_text(_NMR_CASTEP_TEMPLATE, encoding='utf-8')
    magres_file = tmp_path / 'si.magres'
    magres_file.write_text('#$magres-abinitio-v1.0\n', encoding='utf-8')

    opt_file = tmp_path / 'opt.castep'
    opt_file.write_text(_GEOMOPT_CASTEP_TEMPLATE, encoding='utf-8')
    opt_magres = tmp_path / 'opt.magres'
    opt_magres.write_text('#$magres-abinitio-v1.0\n', encoding='utf-8')

    nmr_bytes = _NMR_CASTEP_TEMPLATE.encode('utf-8')
    opt_bytes = _GEOMOPT_CASTEP_TEMPLATE.encode('utf-8')

    default_parser = CASTEPParser(
        mainfile_contents_re=(
            r'\|\s*Welcome to\s+(?:Academic Release|Materials Studio)\s+CASTEP'
        ),
        mainfile_name_re=r'.*\.castep$',
    )
    skip_parser = CASTEPParser(
        skip_if_magres_present=True,
        mainfile_contents_re=(
            r'\|\s*Welcome to\s+(?:Academic Release|Materials Studio)\s+CASTEP'
        ),
        mainfile_name_re=r'.*\.castep$',
    )

    # Default upstream mode always matches
    assert default_parser.is_mainfile(
        str(nmr_file), 'text/plain', nmr_bytes, _NMR_CASTEP_TEMPLATE
    )
    # With skip_if_magres_present=True: NMR .castep + sibling .magres is skipped
    assert not skip_parser.is_mainfile(
        str(nmr_file), 'text/plain', nmr_bytes, _NMR_CASTEP_TEMPLATE
    )
    # GeomOpt .castep is NEVER skipped even if a same-stem .magres exists
    assert skip_parser.is_mainfile(
        str(opt_file), 'text/plain', opt_bytes, _GEOMOPT_CASTEP_TEMPLATE
    )
    # Removing sibling .magres makes NMR .castep match again
    magres_file.unlink()
    assert skip_parser.is_mainfile(
        str(nmr_file), 'text/plain', nmr_bytes, _NMR_CASTEP_TEMPLATE
    )


@pytest.mark.integration
def test_parse_castep_nmr_provenance_helper(tmp_path: Path):
    from nomad_simulation_parsers.parsers.castep.castep_file_parser import (  # noqa: PLC0415
        parse_castep_nmr_provenance,
    )

    castep_file = tmp_path / 'si.castep'
    castep_file.write_text(_NMR_CASTEP_TEMPLATE, encoding='utf-8')
    res = parse_castep_nmr_provenance(str(castep_file), LOGGER)
    assert res is not None
    sim, wf, is_nmr = res
    assert is_nmr is True
    assert wf is not None
    assert wf.name == 'NMR'
    assert sim.program.version == '24.1'
    assert len(sim.outputs) == 1
    assert sim.outputs[0].scf_steps is not None
