import re
import shutil
from pathlib import Path

import numpy as np
import pytest
from nomad.client import normalize_all
from nomad.datamodel import EntryArchive, EntryMetadata
from nomad.units import ureg
from nomad.utils import get_logger
from nomad_simulations.schema_packages.basis_set import (
    BasisSetContainer,
    PlaneWaveBasisSet,
)
from nomad_simulations.schema_packages.general import Simulation
from nomad_simulations.schema_packages.model_method import DFT
from nomad_simulations.schema_packages.model_system import ModelSystem
from nomad_simulations.schema_packages.numerical_settings import (
    KSpace,
    Pseudopotential,
)
from pytest import approx

from nomad_simulation_parsers.parsers.castep import auxiliary_parsers as aux
from nomad_simulation_parsers.parsers.castep import castep_file_parser as cfp
from nomad_simulation_parsers.parsers.castep.parser import (
    CASTEPParser,
    _is_castep_nmr_file,
)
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
    containers = [s for s in dft.numerical_settings if isinstance(s, BasisSetContainer)]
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
def test_aux_phonon_frequencies_never_become_electronic_bands():
    # test.phonon sits next to test.castep; vibrational data must not land in
    # ElectronicBandStructure, and the ragged test.bands is skipped, not guessed.
    archive = _parse('tests/data/castep/test.castep')
    out0 = archive.data.outputs[0]
    assert out0.electronic_band_structures == []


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
def test_aux_md_with_different_composition_leaves_castep_structure_intact():
    # test.md holds 8 Si; test.castep holds 20 Mn. The trajectory must be skipped.
    archive = _parse('tests/data/castep/test.castep')
    systems = archive.data.model_system
    assert len(systems) == 1
    assert len(systems[0].particle_states) == 20
    assert all(ps.chemical_symbol == 'Mn' for ps in systems[0].particle_states)
    assert len(archive.data.outputs) == 1
    assert_identity_populated_once(archive, topology_index=0)
    assert systems[0].is_representative is True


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
    assert out0.electronic_eigenvalues == []
    assert out0.chemical_potentials, 'Expected a ChemicalPotential for the Fermi level'
    fermi_ev = out0.chemical_potentials[0].value.to('eV').magnitude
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


# ---------------------------------------------------------------------------
# Scientific-correctness and security regression tests
# ---------------------------------------------------------------------------

_BANNER = ' Compiled for x86_64 Linux\n\n'
_HARTREE_TO_EV = 27.211386
_RYDBERG_TO_EV = 13.605693
_KJ_PER_MOL_TO_EV = 1.0 / 96.4853321
_KCAL_PER_MOL_TO_EV = 4.184 * _KJ_PER_MOL_TO_EV
_HARTREE_TO_JOULE = 4.3597447222e-18


def _copy_bundle(tmp_path: Path, castep_src: str, **aux_srcs: str) -> str:
    """Copy a fixture .castep and its auxiliary files under the same stem."""
    src = Path(castep_src)
    dst = tmp_path / f'{src.stem}.castep'
    shutil.copy(src, dst)
    for ext, aux_src in aux_srcs.items():
        shutil.copy(aux_src, tmp_path / f'{src.stem}.{ext}')
    return str(dst)


def _dft_simulation() -> Simulation:
    simulation = Simulation()
    simulation.model_method.append(DFT())
    return simulation


def _bands_text(spin_components: int, kpoints: list[list[list[float]]]) -> str:
    """Build a minimal CASTEP .bands file; ``kpoints[k][spin]`` lists eigenvalues."""
    lines = [
        f'Number of k-points    {len(kpoints)}',
        f'Number of spin components {spin_components}',
        'Number of electrons  4',
        f'Number of eigenvalues    {len(kpoints[0][0])}',
        'Fermi energy (in atomic units)     0.300000',
        'Unit cell vectors',
        '   5.000000    0.000000    0.000000',
        '    0.000000   5.000000    0.000000',
        '    0.000000    0.000000   5.000000',
    ]
    for ik, comps in enumerate(kpoints, start=1):
        lines.append(f'K-point {ik:5d} 0.00000000 0.00000000 0.00000000  0.50000000')
        for ic, values in enumerate(comps, start=1):
            lines.append(f'Spin component {ic}')
            lines.extend(f'   {v:.8f}' for v in values)
    return '\n'.join(lines) + '\n'


def _bands_channels(tmp_path: Path, text: str) -> list:
    path = tmp_path / 'run.bands'
    path.write_text(text, encoding='utf-8')
    simulation = Simulation()
    aux._parse_bands(str(path), simulation, LOGGER)
    return list(simulation.outputs[0].electronic_band_structures)


@pytest.mark.unit
def test_bands_eigenvalues_are_hartree_converted_to_joule(tmp_path: Path):
    channels = _bands_channels(tmp_path, _bands_text(1, [[[-0.1, 0.2]], [[-0.3, 0.4]]]))
    assert len(channels) == 1
    bs = channels[0]
    assert bs.spin_channel == 0
    assert bs.n_levels == 2
    joule = bs.value.to('joule').magnitude
    assert joule[0, 0] == approx(-0.1 * _HARTREE_TO_JOULE, rel=1e-6)
    np.testing.assert_allclose(
        bs.value.to('hartree').magnitude, [[-0.1, 0.2], [-0.3, 0.4]]
    )


@pytest.mark.unit
def test_bands_spin_polarised_emits_both_channels(tmp_path: Path):
    text = _bands_text(2, [[[-0.1, 0.2], [0.1, -0.2]], [[-0.3, 0.4], [0.3, -0.4]]])
    channels = _bands_channels(tmp_path, text)
    assert [c.spin_channel for c in channels] == [0, 1]
    np.testing.assert_allclose(
        channels[0].value.to('hartree').magnitude, [[-0.1, 0.2], [-0.3, 0.4]]
    )
    np.testing.assert_allclose(
        channels[1].value.to('hartree').magnitude, [[0.1, -0.2], [0.3, -0.4]]
    )


@pytest.mark.unit
def test_bands_mixed_kpoint_dict_does_not_raise_key_error(tmp_path: Path):
    # k-point 1 is spin-unpolarised (`band`), k-point 2 is polarised (`band_up`).
    text = _bands_text(2, [[[-0.1, 0.2]], [[-0.3, 0.4], [0.3, -0.4]]])
    channels = _bands_channels(tmp_path, text)
    assert [c.spin_channel for c in channels] == [0]
    np.testing.assert_allclose(
        channels[0].value.to('hartree').magnitude, [[-0.1, 0.2], [-0.3, 0.4]]
    )


@pytest.mark.unit
def test_band_rows_skip_empty_and_reject_ragged():
    assert aux._band_rows([None, [], [0.1, 0.2]]).shape == (1, 2)
    assert aux._band_rows([[0.1, 0.2], [0.3]]) is None
    assert aux._band_rows([None, []]) is None


@pytest.mark.integration
def test_ragged_bands_and_phonon_leave_electronic_bands_empty():
    # test.bands is ragged (6 vs 3 eigenvalues per k-point) and test.phonon must
    # never be written as electronic bands.
    archive = _parse('tests/data/castep/test.castep')
    assert archive.data.outputs[0].electronic_band_structures == []


@pytest.mark.unit
def test_md_frame_time_is_atomic_units_converted_to_picoseconds():
    frame = {'ions': {('Si', 1): {'R': (0.0, 0.0, 0.0)}}, 'time': 82.68274668837904}
    built = aux._build_geom_frame(frame, 1, None)
    assert built is not None
    _, sec_out = built
    assert sec_out.time.to('picosecond').magnitude == approx(0.002, rel=1e-3)


@pytest.mark.unit
def test_md_energy_columns_map_to_potential_and_kinetic():
    frame = {
        'ions': {('Si', 1): {'R': (0.0, 0.0, 0.0)}},
        'energy': [[-31.5, -31.4, 0.025]],
    }
    built = aux._build_geom_frame(frame, 0, None)
    assert built is not None
    _, sec_out = built
    by_type = {
        te.type: te.value.to('hartree').magnitude for te in sec_out.total_energies
    }
    assert by_type['potential'] == approx(-31.5)
    assert by_type['kinetic'] == approx(0.025)


@pytest.mark.integration
def test_matching_md_trajectory_replaces_outputs_and_keeps_masses_on_frame0(
    tmp_path: Path,
):
    castep = _copy_bundle(
        tmp_path, 'tests/data/castep/si8-md.castep', md='tests/data/castep/test.md'
    )
    archive = _parse(castep)
    systems = archive.data.model_system
    assert len(systems) == 2
    assert len(archive.data.outputs) == 2
    assert [s.is_representative for s in systems] == [False, True]
    assert_identity_populated_once(archive, topology_index=0)
    assert systems[0].particle_states[0].mass.to('amu').magnitude == approx(
        28.0855, rel=1e-4
    )
    assert archive.data.outputs[1].time.to('picosecond').magnitude == approx(
        0.002, rel=1e-3
    )
    out_types = {te.type for te in archive.data.outputs[0].total_energies}
    assert {'potential', 'kinetic'} <= out_types


def _dft_with_cutoff(cutoff_ev: float) -> DFT:
    container = BasisSetContainer()
    pw = PlaneWaveBasisSet()
    pw.cutoff_energy = cutoff_ev * ureg.eV
    container.basis_set_components.append(pw)
    dft = DFT()
    dft.numerical_settings.append(container)
    return dft


def _apply_param(tmp_path: Path, line: str, simulation: Simulation) -> None:
    path = tmp_path / 'run.param'
    path.write_text(line + '\n', encoding='utf-8')
    aux._parse_param(str(path), simulation, LOGGER)


@pytest.mark.unit
@pytest.mark.parametrize(
    ('line', 'expected_ev'),
    [
        ('cut_off_energy : 500 eV', 500.0),
        ('cut_off_energy : 40 ha', 40 * _HARTREE_TO_EV),
        ('cut_off_energy : 40 au', 40 * _HARTREE_TO_EV),
        ('cut_off_energy : 2 ry', 2 * _RYDBERG_TO_EV),
        ('cut_off_energy : 2 Ry', 2 * _RYDBERG_TO_EV),
        ('cut_off_energy : 1000 kJ/mol', 1000 * _KJ_PER_MOL_TO_EV),
        ('cut_off_energy : 100 kcal/mol', 100 * _KCAL_PER_MOL_TO_EV),
    ],
)
def test_param_cutoff_units_use_explicit_energy_map(
    tmp_path: Path, line: str, expected_ev: float
):
    simulation = _dft_simulation()
    _apply_param(tmp_path, line, simulation)
    (pw,) = _get_plane_wave_settings(simulation.model_method[0])
    assert pw.cutoff_energy.to('eV').magnitude == approx(expected_ev, rel=1e-5)


@pytest.mark.unit
def test_param_unknown_unit_is_ignored(tmp_path: Path):
    simulation = _dft_simulation()
    _apply_param(tmp_path, 'cut_off_energy : 3 furlongs', simulation)
    assert _get_plane_wave_settings(simulation.model_method[0]) == []


@pytest.mark.unit
def test_param_cutoff_does_not_overwrite_castep_provenance(tmp_path: Path):
    simulation = Simulation()
    simulation.model_method.append(_dft_with_cutoff(600.0))
    _apply_param(tmp_path, 'cut_off_energy : 40 ha', simulation)
    (pw,) = _get_plane_wave_settings(simulation.model_method[0])
    assert pw.cutoff_energy.to('eV').magnitude == approx(600.0)


@pytest.mark.unit
def test_symlinked_auxiliary_files_are_skipped(tmp_path: Path):
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    real_param = elsewhere / 'shared.param'
    real_param.write_text('cut_off_energy : 40 ha\n', encoding='utf-8')
    mainfile = tmp_path / 'run.castep'
    mainfile.write_text('', encoding='utf-8')
    (tmp_path / 'run.param').symlink_to(real_param)

    simulation = _dft_simulation()
    parsed = aux.parse_auxiliary_files(str(mainfile), simulation, LOGGER)
    assert 'param' not in parsed
    assert _get_plane_wave_settings(simulation.model_method[0]) == []


@pytest.mark.integration
def test_continuation_file_uses_final_run(tmp_path: Path):
    castep = tmp_path / 'cont.castep'
    castep.write_text(
        _BANNER + _NMR_CASTEP_TEMPLATE + '\n' + _BANNER + _GEOMOPT_CASTEP_TEMPLATE,
        encoding='utf-8',
    )
    archive = _parse(str(castep))
    assert archive.workflow2.m_def.name == 'GeometryOptimization'
    lattice = archive.data.model_system[0].lattice_vectors
    assert lattice[0][0].to('angstrom').magnitude == approx(5.50)


@pytest.mark.unit
def test_select_run_falls_back_to_last_run_with_structure():
    with_structure = {
        'initial_cell': {'real_lattice': [[5.0, 0, 0], [0, 5.0, 0], [0, 0, 5.0]]},
        'initial_positions': {('Si', 1): {'pos': (0.0, 0.0, 0.0)}},
    }
    restart = {'energies': {'final_energy': [-1.0]}}
    assert cfp._select_run([with_structure, restart]) is with_structure
    assert cfp._select_run([with_structure, restart, restart]) is with_structure
    assert cfp._select_run([restart]) is restart


def _spin_castep(tmp_path: Path, treatment: str | None, *, keep_option: bool) -> str:
    text = _NMR_CASTEP_TEMPLATE
    if not keep_option:
        text = re.sub(r'^ spin polarized.*\n', '', text, flags=re.MULTILINE)
    if treatment:
        text = f' {treatment}\n' + text
    path = tmp_path / 'spin.castep'
    path.write_text(text, encoding='utf-8')
    return str(path)


@pytest.mark.unit
@pytest.mark.parametrize(
    ('treatment', 'expected'),
    [
        ('treating system as spin-polarized', True),
        ('treating system as non-collinear spin', True),
        ('treating system as non-spin-polarized', False),
        (None, None),
    ],
)
def test_scan_spin_treatment_reads_run_header(
    tmp_path: Path, treatment: str | None, expected: bool | None
):
    path = _spin_castep(tmp_path, treatment, keep_option=False)
    assert cfp._scan_spin_treatment(path) is expected


@pytest.mark.integration
def test_spin_polarisation_detected_from_header_without_option(tmp_path: Path):
    path = _spin_castep(
        tmp_path, 'treating system as spin-polarized', keep_option=False
    )
    archive = _parse(path)
    assert archive.data.model_method[0].is_spin_polarized is True


@pytest.mark.integration
def test_explicit_spin_option_takes_precedence_over_header(tmp_path: Path):
    path = _spin_castep(tmp_path, 'treating system as spin-polarized', keep_option=True)
    archive = _parse(path)
    assert archive.data.model_method[0].is_spin_polarized is False


@pytest.mark.integration
def test_fermi_energy_is_chemical_potential_not_zero_width_eigenvalues(
    tmp_path: Path,
):
    castep = tmp_path / 'si_nmr.castep'
    castep.write_text(_NMR_CASTEP_TEMPLATE, encoding='utf-8')
    out0 = _parse(str(castep)).data.outputs[0]
    assert out0.electronic_eigenvalues == []
    assert out0.chemical_potentials[0].value.to('eV').magnitude == approx(5.125)


@pytest.mark.integration
def test_enthalpy_stored_in_enthalpies_not_total_energies(tmp_path: Path):
    castep = tmp_path / 'si_enthalpy.castep'
    castep.write_text(
        _NMR_CASTEP_TEMPLATE
        + '\nBFGS: finished iteration     0 with enthalpy= -1.04000000E+002 eV\n',
        encoding='utf-8',
    )
    out0 = _parse(str(castep)).data.outputs[0]
    assert [e.value.to('eV').magnitude for e in out0.enthalpies] == approx([-104.0])
    assert all(
        te.value.to('eV').magnitude != approx(-104.0) for te in out0.total_energies
    )


@pytest.mark.unit
def test_first_not_none_keeps_zero_energy():
    assert cfp._first_not_none(0.0, -1.0) == 0.0
    assert cfp._first_not_none(None, 0.0) == 0.0
    assert cfp._first_not_none(None, None) is None


@pytest.mark.unit
def test_scf_steps_come_from_last_block():
    data = {
        'scf': [
            [{'energy': -1.0, 'fermi_energy': 1.0}],
            [
                {'energy': -2.0, 'fermi_energy': 2.0},
                {'energy': -3.0, 'fermi_energy': 3.5},
            ],
        ]
    }
    out = cfp._build_outputs_single(data, ModelSystem(), DFT())
    energies = [e.to('eV').magnitude for e in out.scf_steps.energies_total]
    assert energies == approx([-2.0, -3.0])
    assert out.chemical_potentials[0].value.to('eV').magnitude == approx(3.5)


@pytest.mark.unit
def test_latest_force_block_is_selected_with_key_precedence():
    old = {('Si', 1): (1.0, 0.0, 0.0)}
    new = {('Si', 1): (2.0, 0.0, 0.0)}
    data = {'forces': {'unconstrained': [old, new]}}
    out = cfp._build_outputs_single(data, ModelSystem(), DFT())
    assert out.total_forces[0].value.to('eV/angstrom').magnitude[0, 0] == approx(2.0)

    data = {
        'forces': {
            'non_descript': [{('Si', 1): (5.0, 0.0, 0.0)}],
            'unconstrained': [{('Si', 1): (9.0, 0.0, 0.0)}],
        }
    }
    out = cfp._build_outputs_single(data, ModelSystem(), DFT())
    assert out.total_forces[0].value.to('eV/angstrom').magnitude[0, 0] == approx(5.0)


@pytest.mark.unit
def test_atom_order_is_preserved_not_sorted_alphabetically():
    positions = {
        ('H', 1): {'pos': (0.0, 0.0, 0.0)},
        ('C', 1): {'pos': (0.5, 0.0, 0.0)},
        ('O', 1): {'pos': (0.0, 0.5, 0.0)},
    }
    system = cfp._build_system(np.eye(3) * 5.0, positions)
    assert system is not None
    assert [ps.chemical_symbol for ps in system.particle_states] == ['H', 'C', 'O']
    np.testing.assert_allclose(
        system.positions.to('angstrom').magnitude[1], [2.5, 0, 0]
    )

    forces = cfp._forces_to_array(
        {
            ('H', 1): (1.0, 0.0, 0.0),
            ('C', 1): (0.0, 1.0, 0.0),
            ('O', 1): (0.0, 0.0, 1.0),
        }
    )
    np.testing.assert_allclose(forces, [[1, 0, 0], [0, 1, 0], [0, 0, 1]])


@pytest.mark.unit
def test_nmr_header_detected_after_large_otfg_block(tmp_path: Path):
    filler = ''.join(f'  Si  OTFG line {i:06d} {"x" * 60}\n' for i in range(5000))
    text = (
        ' ****** General Parameters ******\n'
        + filler
        + ' type of calculation : magnetic resonance\n'
    )
    path = tmp_path / 'big.castep'
    path.write_text(text, encoding='utf-8')
    assert path.stat().st_size > 65536
    assert _is_castep_nmr_file(str(path))


@pytest.mark.unit
def test_nmr_header_scan_stops_at_parameters_closing_bar(tmp_path: Path):
    text = (
        ' ****** General Parameters ******\n'
        + '*' * 80
        + '\n type of calculation : magnetic resonance\n'
    )
    path = tmp_path / 'closed.castep'
    path.write_text(text, encoding='utf-8')
    assert not _is_castep_nmr_file(str(path))


@pytest.mark.unit
def test_symlinked_magres_sibling_does_not_suppress_castep(tmp_path: Path):
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    real_magres = elsewhere / 'si.magres'
    real_magres.write_text('#$magres-abinitio-v1.0\n', encoding='utf-8')
    castep = tmp_path / 'si.castep'
    castep.write_text(_NMR_CASTEP_TEMPLATE, encoding='utf-8')
    (tmp_path / 'si.magres').symlink_to(real_magres)

    skip_parser = CASTEPParser(
        skip_if_magres_present=True,
        mainfile_contents_re=(
            r'\|\s*Welcome to\s+(?:Academic Release|Materials Studio)\s+CASTEP'
        ),
        mainfile_name_re=r'.*\.castep$',
    )
    assert skip_parser.is_mainfile(
        str(castep), 'text/plain', _NMR_CASTEP_TEMPLATE.encode(), _NMR_CASTEP_TEMPLATE
    )
