import re
from typing import Any

import numpy as np
from castep_outputs import parse_castep_file
from castep_outputs.parsers.castep_file_parser import Filters
from nomad.parsing.file_parser import ArchiveWriter
from nomad.units import ureg
from nomad.utils import get_logger
from nomad_simulations.schema_packages.basis_set import (KMesh,
                                                         PlaneWaveBasisSet)
from nomad_simulations.schema_packages.general import Program, Simulation
from nomad_simulations.schema_packages.model_method import (DFT, XCComponent,
                                                            XCFunctional)
from nomad_simulations.schema_packages.model_system import (
    AlternativeRepresentation, AtomsState, ModelSystem)
from nomad_simulations.schema_packages.outputs import (ElectronicEigenvalues,
                                                       Outputs, SCFSteps,
                                                       TotalEnergy, TotalForce)
from nomad_simulations.schema_packages.workflow import (
    EnergyConvergenceTarget, ForceConvergenceTarget, GeometryOptimization,
    MolecularDynamics, SinglePoint)
from nomad_simulations.schema_packages.workflow.geometry_optimization import \
    GeometryOptimizationMethod
from nomad_simulations.schema_packages.workflow.single_point import \
    SinglePointMethod
from structlog.stdlib import BoundLogger

from .auxiliary_parsers import parse_auxiliary_files

LOGGER = get_logger(__name__)

# Maps castep_outputs XC functional name → list of LibXC canonical labels
_XC_FUNCTIONAL_MAP: dict[str, list[str]] = {
    # Full names used by castep_outputs
    'Perdew Burke Ernzerhof': ['GGA_X_PBE', 'GGA_C_PBE'],
    'Local Density Approximation': ['LDA_X_PZ', 'LDA_C_PZ'],
    'Perdew-Zunger Local Density Approximation': ['LDA_X_PZ', 'LDA_C_PZ'],
    'Perdew Wang (1991)': ['GGA_X_PW91', 'GGA_C_PW91'],
    'revised Perdew Burke Ernzerhof': ['GGA_X_RPBE'],
    'PBE for solids (2008)': ['GGA_X_PBE_SOL', 'GGA_C_PBE_SOL'],
    'hybrid B3LYP': ['HYB_GGA_XC_B3LYP5'],
    'Hartree-Fock': ['HF_X'],
    'Hartree-Fock + Local Density Approximation': ['HF_X'],
    'hybrid HSE03': ['HYB_GGA_XC_HSE03'],
    'hybrid HSE06': ['HYB_GGA_XC_HSE06'],
    'hybrid PBE0': ['HYB_GGA_XC_PBEH'],
    'PBE with Wu-Cohen exchange': ['GGA_X_WC', 'GGA_C_PBE'],
    'Optimised Effective Potential': ['HF_X'],
    # Short-form aliases
    'LDA': ['LDA_X_PZ', 'LDA_C_PZ'],
    'PBE': ['GGA_X_PBE', 'GGA_C_PBE'],
    'PW91': ['GGA_X_PW91', 'GGA_C_PW91'],
    'RPBE': ['GGA_X_RPBE'],
    'PBEsol': ['GGA_X_PBE_SOL', 'GGA_C_PBE_SOL'],
    'HF': ['HF_X'],
    'HSE03': ['HYB_GGA_XC_HSE03'],
    'HSE06': ['HYB_GGA_XC_HSE06'],
    'PBE0': ['HYB_GGA_XC_PBEH'],
    'WC': ['GGA_X_WC', 'GGA_C_PBE'],
    'B3LYP': ['HYB_GGA_XC_B3LYP5'],
    'b3lyp': ['HYB_GGA_XC_B3LYP5'],
}

_SAMPLING_METHOD_MAP: dict[str, str] = {
    'single point energy': 'SinglePoint',
    'geometry optimization': 'GeometryOptimization',
    'molecular dynamics': 'MolecularDynamics',
}

# eV/Å → N (Newtons = J/m = kg·m/s²)
_EV_PER_ANG_TO_NEWTON = (1 * ureg.eV / ureg.angstrom).to('N').magnitude


def _extract_version(build_info: dict[str, Any]) -> str | None:
    summary = build_info.get('summary', '')
    # Look for "code version X.X" or "version X.X" in the build summary
    m = re.search(r'version\s+([\d\.]+(?:\.[a-z0-9]+)?)', summary, re.IGNORECASE)
    if m:
        return m.group(1)
    return None


def _extract_version_from_mainfile(mainfile: str) -> str | None:
    """Extract CASTEP version from the banner line in the .castep file."""
    try:
        with open(mainfile, encoding='utf-8', errors='replace') as fh:
            for line in fh:
                m = re.search(
                    r'Welcome to\s+(?:Academic Release|Materials Studio)\s+'
                    r'CASTEP\s+version\s+([\d\.]+)',
                    line,
                )
                if m:
                    return m.group(1)
                # Stop after the header section
                if 'Started' in line or 'Cell Contents' in line:
                    break
    except OSError:
        pass
    return None


def _build_initial_system(data: dict[str, Any]) -> ModelSystem | None:
    cell = data.get('initial_cell', {})
    positions_dict = data.get('initial_positions', {})

    real_lattice = cell.get('real_lattice', [])
    if not real_lattice or not positions_dict:
        return None

    lattice_matrix = np.array([list(row) for row in real_lattice], dtype=float)

    # Sort by atom index to get a stable ordering
    sorted_items = sorted(positions_dict.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    labels = [species for (species, _idx), _frac in sorted_items]
    frac_positions = np.array([list(frac) for _key, frac in sorted_items], dtype=float)

    # Convert fractional → Cartesian (in Angstrom)
    cartesian = frac_positions @ lattice_matrix

    sec_system = ModelSystem()
    sec_system.is_representative = True
    for symbol in labels:
        sec_system.particle_states.append(AtomsState(chemical_symbol=symbol))
    sec_system.positions = cartesian * ureg.angstrom

    sec_rep = AlternativeRepresentation()
    sec_rep.periodic_boundary_conditions = [True, True, True]
    sec_rep.lattice_vectors = lattice_matrix * ureg.angstrom
    sec_system.representations.append(sec_rep)

    return sec_system


def _build_method(data: dict[str, Any]) -> DFT:
    options = data.get('options', {})
    xc_opts = options.get('exchange-correlation', {})

    dft = DFT()
    xc_name = xc_opts.get('using functional', '')
    xc_labels = _XC_FUNCTIONAL_MAP.get(xc_name, [])
    if xc_labels:
        xc_func = XCFunctional()
        for label in xc_labels:
            comp = XCComponent()
            comp.canonical_label = label
            xc_func.components.append(comp)
        dft.xc = xc_func
    elif xc_name:
        LOGGER.warning(f'Unknown CASTEP XC functional: {xc_name!r}')

    # Numerical settings: plane-wave cutoff and k-point mesh
    basis_set = options.get('basis set', {})
    cutoff_pair = basis_set.get('plane wave basis set cut-off')
    if cutoff_pair and isinstance(cutoff_pair, (list, tuple)):
        pw = PlaneWaveBasisSet()
        pw.cutoff_energy = float(cutoff_pair[0]) * ureg.eV
        dft.numerical_settings.append(pw)

    kpoints = data.get('k-points', {})
    mp_grid = kpoints.get('kpoint_mp_grid')
    if mp_grid:
        km = KMesh()
        km.grid = list(mp_grid)
        mp_offset = kpoints.get('kpoint_mp_offset')
        if mp_offset:
            km.offset = list(mp_offset)
        n_kpts = kpoints.get('num_kpoints')
        if n_kpts:
            km.n_points = int(n_kpts)
        dft.numerical_settings.append(km)

    return dft


def _forces_to_array(
    forces_dict: dict[tuple[str, int], tuple[float, float, float]],
) -> np.ndarray | None:
    if not forces_dict:
        return None
    sorted_items = sorted(forces_dict.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    arr = np.array([list(f) for _key, f in sorted_items], dtype=float)
    return arr


def _last_fermi_energy(scf_blocks: list[list[dict[str, Any]]]) -> float | None:
    """Return the Fermi energy (eV) from the last SCF step of the last block."""
    if not scf_blocks:
        return None
    last_block = scf_blocks[-1]
    if not last_block:
        return None
    fermi = last_block[-1].get('fermi_energy')
    if fermi is not None and fermi != 0.0:
        return float(fermi)
    return None


def _build_outputs_single(
    data: dict[str, Any],
    model_system: ModelSystem,
    dft: DFT,
) -> Outputs:
    out = Outputs()
    out.model_system_ref = model_system
    out.model_method_ref = dft

    # SCF steps (first/only SCF block)
    scf_blocks = data.get('scf', [])
    if scf_blocks:
        scf_iterations = scf_blocks[0]
        scf = SCFSteps()
        energies_ev = []
        for step in scf_iterations:
            e = step.get('energy')
            if e is not None:
                energies_ev.append(e * ureg.eV)
        if energies_ev:
            scf.energies_total = energies_ev
            if len(energies_ev) > 1:
                scf.delta_energies_total = [
                    abs(energies_ev[i] - energies_ev[i - 1])
                    for i in range(1, len(energies_ev))
                ]
        out.scf_steps = scf

    # Final total energy (use free_energy as the primary total energy)
    energies = data.get('energies', {}) or {}
    free_energies = energies.get('free_energy', [])
    if free_energies:
        te = TotalEnergy()
        te.value = free_energies[-1] * ureg.eV
        te.type = 'free'
        out.total_energies.append(te)

    # Additional energy types: final_energy (electronic) and est_0K
    final_energies = energies.get('final_energy', [])
    if final_energies:
        te = TotalEnergy()
        te.value = final_energies[-1] * ureg.eV
        te.type = 'electronic'
        out.total_energies.append(te)
    est_0k = energies.get('est_0K', [])
    if est_0k:
        te = TotalEnergy()
        te.value = est_0k[-1] * ureg.eV
        te.type = 'total0'
        out.total_energies.append(te)

    # Fermi energy from last SCF step → ElectronicEigenvalues
    fermi_ev = _last_fermi_energy(scf_blocks)
    if fermi_ev is not None:
        ee = ElectronicEigenvalues()
        ee.value = np.zeros((1, 0)) * ureg.eV  # no per-k eigenvalues from mainfile
        ee.highest_occupied = fermi_ev * ureg.eV
        out.electronic_eigenvalues.append(ee)

    # Forces
    forces = data.get('forces', {})
    non_descript = forces.get('non_descript', [])
    if non_descript:
        force_arr = _forces_to_array(non_descript[0])
        if force_arr is not None:
            tf = TotalForce()
            # eV/Å → convert with pint
            tf.value = (force_arr * ureg.eV / ureg.angstrom).to('N')
            out.total_forces.append(tf)

    return out


def _build_outputs_md_step(
    md_step: dict[str, Any],
    model_system: ModelSystem,
    dft: DFT,
    scf_block: list[dict[str, Any]] | None = None,
) -> Outputs:
    out = Outputs()
    out.model_system_ref = model_system
    out.model_method_ref = dft

    # SCF steps for this MD step (if available)
    if scf_block is not None:
        scf = SCFSteps()
        energies_ev = []
        for step in scf_block:
            e = step.get('energy')
            if e is not None:
                energies_ev.append(e * ureg.eV)
        if energies_ev:
            scf.energies_total = energies_ev
            if len(energies_ev) > 1:
                scf.delta_energies_total = [
                    abs(energies_ev[i] - energies_ev[i - 1])
                    for i in range(1, len(energies_ev))
                ]
        out.scf_steps = scf

    # Total energy from MD step
    pot_e = md_step.get('potential_energy')
    if pot_e is not None:
        te = TotalEnergy()
        te.value = pot_e * ureg.eV
        te.type = 'potential'
        out.total_energies.append(te)

    kin_e = md_step.get('kinetic_energy')
    if kin_e is not None:
        te = TotalEnergy()
        te.value = kin_e * ureg.eV
        te.type = 'kinetic'
        out.total_energies.append(te)

    # Fermi energy from SCF block for this step
    if scf_block:
        fermi_ev = _last_fermi_energy([scf_block])
        if fermi_ev is not None:
            ee = ElectronicEigenvalues()
            ee.value = np.zeros((1, 0)) * ureg.eV
            ee.highest_occupied = fermi_ev * ureg.eV
            out.electronic_eigenvalues.append(ee)

    # Forces for this MD step
    md_forces = md_step.get('forces', {})
    non_descript = md_forces.get('non_descript', [])
    if non_descript:
        force_arr = _forces_to_array(non_descript[0])
        if force_arr is not None:
            tf = TotalForce()
            tf.value = (force_arr * ureg.eV / ureg.angstrom).to('N')
            out.total_forces.append(tf)

    return out


class CastepArchiveWriter(ArchiveWriter):
    def write_to_archive(self) -> None:
        logger: BoundLogger = self.logger

        try:
            results = parse_castep_file(self.mainfile, filters=Filters.ALL)
        except Exception as exc:
            logger.error('castep_outputs failed to parse file', exc_info=exc)
            return

        if not results:
            logger.warning('castep_outputs returned no results')
            return

        data = results[0]

        simulation = Simulation()

        # --- Program ---
        build_info = data.get('build_info', {})
        version = _extract_version(build_info) or _extract_version_from_mainfile(
            self.mainfile
        )
        simulation.program = Program(name='CASTEP', version=version)

        # --- Model System (initial geometry) ---
        model_system = _build_initial_system(data)
        if model_system is None:
            logger.warning('Could not build initial model system for CASTEP entry')
            return
        simulation.model_system.append(model_system)

        # --- Model Method (DFT + XC functional) ---
        dft = _build_method(data)
        simulation.model_method.append(dft)

        # --- Outputs ---
        calc_type = (
            data.get('options', {})
            .get('general', {})
            .get('type of calculation', 'single point energy')
        )

        md_steps = data.get('md', [])
        scf_blocks = data.get('scf', [])

        if calc_type == 'molecular dynamics' and md_steps:
            # One Outputs per MD step; SCF blocks indexed by step (if available)
            for i, md_step in enumerate(md_steps):
                scf_block = scf_blocks[i] if i < len(scf_blocks) else None
                out = _build_outputs_md_step(md_step, model_system, dft, scf_block)
                simulation.outputs.append(out)
        else:
            # Single point or geometry optimization: one Outputs section
            out = _build_outputs_single(data, model_system, dft)
            simulation.outputs.append(out)

        # --- Auxiliary CASTEP files with matching stem (e.g. .bands, .param, .md)
        parse_auxiliary_files(self.mainfile, simulation, logger)

        self.archive.data = simulation

        # --- Workflow ---
        method = _SAMPLING_METHOD_MAP.get(calc_type, 'SinglePoint')
        conv_targets = _build_convergence_targets(data)
        if method == 'SinglePoint':
            sp_method = SinglePointMethod()
            if conv_targets:
                sp_method.convergence_targets = conv_targets
            wf = SinglePoint()
            wf.method = sp_method
            self.archive.workflow2 = wf
        elif method == 'GeometryOptimization':
            go_method = GeometryOptimizationMethod()
            if conv_targets:
                go_method.convergence_targets = conv_targets
            wf = GeometryOptimization()
            wf.method = go_method
            self.archive.workflow2 = wf
        elif method == 'MolecularDynamics':
            self.archive.workflow2 = MolecularDynamics()


def _build_convergence_targets(
    data: dict[str, Any],
) -> list:
    """Extract SCF / geometry convergence thresholds from CASTEP options."""
    targets: list = []
    options = data.get('options', {})
    elec_min = options.get('electronic minimization', {})
    md_opts = options.get('molecular dynamics', {})

    # Energy convergence: "total energy / atom convergence tol." or MD variant
    energy_tol = elec_min.get('total energy / atom convergence tol.') or md_opts.get(
        'MD SCF energy / atom convergence tol.'
    )
    if isinstance(energy_tol, (list, tuple)):
        targets.append(
            EnergyConvergenceTarget(
                threshold=float(energy_tol[0]) * ureg.eV,
                threshold_type='absolute',
            )
        )

    # Force convergence: "max force / atom convergence tol."
    force_tol = elec_min.get('max force / atom convergence tol.')
    if isinstance(force_tol, (list, tuple)):
        targets.append(
            ForceConvergenceTarget(
                threshold=float(force_tol[0]) * ureg.eV / ureg.angstrom,
                threshold_type='maximum',
            )
        )

    return targets
