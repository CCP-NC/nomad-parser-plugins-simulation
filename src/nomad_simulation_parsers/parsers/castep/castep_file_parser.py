import re
from typing import Any

import numpy as np
from castep_outputs import parse_castep_file
from castep_outputs.parsers.castep_file_parser import Filters
from nomad.parsing.file_parser import ArchiveWriter
from nomad.units import ureg
from nomad.utils import get_logger
from nomad_simulations.schema_packages.general import Program, Simulation
from nomad_simulations.schema_packages.model_method import (DFT, XCComponent,
                                                            XCFunctional)
from nomad_simulations.schema_packages.model_system import (
    AlternativeRepresentation, AtomsState, ModelSystem)
from nomad_simulations.schema_packages.outputs import (Outputs, SCFSteps,
                                                       TotalEnergy, TotalForce)
from nomad_simulations.schema_packages.workflow import (GeometryOptimization,
                                                        MolecularDynamics,
                                                        SinglePoint)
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

    return dft


def _forces_to_array(
    forces_dict: dict[tuple[str, int], tuple[float, float, float]],
) -> np.ndarray | None:
    if not forces_dict:
        return None
    sorted_items = sorted(forces_dict.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    arr = np.array([list(f) for _key, f in sorted_items], dtype=float)
    return arr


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
    energies = data.get('energies', {})
    free_energies = energies.get('free_energy', [])
    if free_energies:
        te = TotalEnergy()
        te.value = free_energies[-1] * ureg.eV
        out.total_energies.append(te)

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
        out.total_energies.append(te)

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
        if method == 'SinglePoint':
            self.archive.workflow2 = SinglePoint(method=SinglePointMethod())
        elif method == 'GeometryOptimization':
            self.archive.workflow2 = GeometryOptimization()
        elif method == 'MolecularDynamics':
            self.archive.workflow2 = MolecularDynamics()
