import re
from typing import Any

import numpy as np
from castep_outputs import parse_castep_file
from castep_outputs.parsers.castep_file_parser import Filters
from nomad.units import ureg
from nomad.utils import get_logger
from nomad_file_parser import ArchiveWriter
from nomad_simulations.schema_packages.basis_set import (
    BasisSetContainer,
    KMesh,
    PlaneWaveBasisSet,
)
from nomad_simulations.schema_packages.general import Program, Simulation
from nomad_simulations.schema_packages.model_method import (
    DFT,
    XCComponent,
    XCFunctional,
)
from nomad_simulations.schema_packages.model_system import ModelSystem
from nomad_simulations.schema_packages.numerical_settings import (
    KSpace,
    Pseudopotential,
)
from nomad_simulations.schema_packages.outputs import (
    ChemicalPotential,
    Enthalpy,
    Outputs,
    SCFSteps,
    TotalEnergy,
    TotalForce,
)
from nomad_simulations.schema_packages.particle_state import AtomState
from nomad_simulations.schema_packages.workflow import (
    EnergyConvergenceTarget,
    ForceConvergenceTarget,
    GeometryOptimization,
    MolecularDynamics,
    SinglePoint,
)
from nomad_simulations.schema_packages.workflow.geometry_optimization import (
    GeometryOptimizationMethod,
    GeometryOptimizationResults,
)
from nomad_simulations.schema_packages.workflow.single_point import SinglePointMethod

from nomad_simulation_parsers.parsers.utils.archive import require_archive_inputs

from .auxiliary_parsers import parse_auxiliary_files

LOGGER = get_logger(__name__)

# Maps castep_outputs XC functional name -> (functional_key, canonical LibXC labels)
_XC_FUNCTIONAL_MAP: dict[str, tuple[str, list[str]]] = {
    # Full names used by castep_outputs
    'Perdew Burke Ernzerhof': ('PBE', ['XC_GGA_X_PBE', 'XC_GGA_C_PBE']),
    'Local Density Approximation': ('PZ81', ['XC_LDA_X', 'XC_LDA_C_PZ']),
    'Perdew-Zunger Local Density Approximation': (
        'PZ81',
        ['XC_LDA_X', 'XC_LDA_C_PZ'],
    ),
    'Perdew Wang (1991)': ('PW91', ['XC_GGA_X_PW91', 'XC_GGA_C_PW91']),
    'revised Perdew Burke Ernzerhof': ('RPBE', ['XC_GGA_X_RPBE', 'XC_GGA_C_PBE']),
    'PBE for solids (2008)': ('PBEsol', ['XC_GGA_X_PBE_SOL', 'XC_GGA_C_PBE_SOL']),
    'hybrid B3LYP': ('B3LYP', ['XC_HYB_GGA_XC_B3LYP']),
    'Hartree-Fock': ('HF', ['XC_HF_X']),
    'Hartree-Fock + Local Density Approximation': ('HF', ['XC_HF_X']),
    'hybrid HSE03': ('HSE03', ['XC_HYB_GGA_XC_HSE03']),
    'hybrid HSE06': ('HSE06', ['XC_HYB_GGA_XC_HSE06']),
    'hybrid PBE0': ('PBE0', ['XC_HYB_GGA_XC_PBEH']),
    'PBE with Wu-Cohen exchange': ('WC', ['XC_GGA_X_WC', 'XC_GGA_C_PBE']),
    'Optimised Effective Potential': ('HF', ['XC_HF_X']),
    'Regularized SCAN': ('RSCAN', ['XC_MGGA_X_RSCAN', 'XC_MGGA_C_RSCAN']),
    'r2SCAN': ('r2SCAN', ['XC_MGGA_X_R2SCAN', 'XC_MGGA_C_R2SCAN']),
    # Short-form aliases
    'LDA': ('PZ81', ['XC_LDA_X', 'XC_LDA_C_PZ']),
    'PBE': ('PBE', ['XC_GGA_X_PBE', 'XC_GGA_C_PBE']),
    'PW91': ('PW91', ['XC_GGA_X_PW91', 'XC_GGA_C_PW91']),
    'RPBE': ('RPBE', ['XC_GGA_X_RPBE', 'XC_GGA_C_PBE']),
    'PBEsol': ('PBEsol', ['XC_GGA_X_PBE_SOL', 'XC_GGA_C_PBE_SOL']),
    'HF': ('HF', ['XC_HF_X']),
    'HSE03': ('HSE03', ['XC_HYB_GGA_XC_HSE03']),
    'HSE06': ('HSE06', ['XC_HYB_GGA_XC_HSE06']),
    'PBE0': ('PBE0', ['XC_HYB_GGA_XC_PBEH']),
    'WC': ('WC', ['XC_GGA_X_WC', 'XC_GGA_C_PBE']),
    'B3LYP': ('B3LYP', ['XC_HYB_GGA_XC_B3LYP']),
    'b3lyp': ('B3LYP', ['XC_HYB_GGA_XC_B3LYP']),
    'SCAN': ('SCAN', ['XC_MGGA_X_SCAN', 'XC_MGGA_C_SCAN']),
    'RSCAN': ('RSCAN', ['XC_MGGA_X_RSCAN', 'XC_MGGA_C_RSCAN']),
}

_SAMPLING_METHOD_MAP: dict[str, str] = {
    'single point energy': 'SinglePoint',
    'magnetic resonance': 'SinglePoint',
    'magres': 'SinglePoint',
    'nmr': 'SinglePoint',
    'geometry optimization': 'GeometryOptimization',
    'molecular dynamics': 'MolecularDynamics',
}

_NMR_CALC_KEYWORDS = (
    'magnetic resonance',
    'magres',
    'nmr',
    'chemical shielding',
    'electric field gradient',
    'j-coupling',
)


def _extract_version(build_info: dict[str, Any]) -> str | None:
    summary = build_info.get('summary', '')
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
                if 'Started' in line or 'Cell Contents' in line:
                    break
    except OSError:
        pass
    return None


def _is_nmr_calculation(data: dict[str, Any], calc_type: str) -> bool:
    """Return True if this CASTEP calculation is a MagRes / NMR run."""
    calc_lower = calc_type.lower()
    if any(kw in calc_lower for kw in _NMR_CALC_KEYWORDS):
        return True
    if data.get('magres'):
        return True
    options = data.get('options', {}) or {}
    for key in options:
        key_lower = str(key).lower()
        if 'magnetic resonance' in key_lower or 'magres' in key_lower:
            return True
    return False


def _extract_frac_coord(val: Any) -> list[float]:
    if isinstance(val, dict):
        pos = val.get('pos', val.get('position')) or ()
        return [float(x) for x in pos]
    return [float(x) for x in val]


def _extract_lattice_matrix(cell: dict[str, Any] | None) -> np.ndarray | None:
    if not cell or not isinstance(cell, dict):
        return None
    real_lattice = cell.get('real_lattice')
    if not real_lattice:
        return None
    mat = np.array([list(row) for row in real_lattice], dtype=float)
    return mat if mat.shape == (3, 3) else None


def _build_system(
    lattice_matrix: np.ndarray | None,
    positions_dict: dict[Any, Any] | None,
    *,
    species_properties: dict[str, Any] | None = None,
    include_particle_states: bool = True,
    is_representative: bool = True,
) -> ModelSystem | None:
    if lattice_matrix is None or not positions_dict:
        return None

    # Keep insertion order: it matches the .castep Cell Contents block.
    labels = [str(species) for (species, _idx) in positions_dict]
    frac_positions = np.array(
        [_extract_frac_coord(val) for val in positions_dict.values()], dtype=float
    )
    cartesian = frac_positions @ lattice_matrix

    sec_system = ModelSystem()
    sec_system.is_representative = is_representative
    if include_particle_states:
        species_props = species_properties or {}
        for symbol in labels:
            state = AtomState(chemical_symbol=symbol)
            props = species_props.get(symbol)
            if isinstance(props, dict) and props.get('mass') is not None:
                state.mass = float(props['mass']) * ureg.amu
            sec_system.particle_states.append(state)

    sec_system.positions = cartesian * ureg.angstrom
    sec_system.lattice_vectors = lattice_matrix * ureg.angstrom
    sec_system.periodic_boundary_conditions = [True, True, True]
    return sec_system


def _build_initial_system(data: dict[str, Any]) -> ModelSystem | None:
    lattice_matrix = _extract_lattice_matrix(data.get('initial_cell'))
    positions_dict = data.get('initial_positions', {})
    return _build_system(
        lattice_matrix,
        positions_dict,
        species_properties=data.get('species_properties'),
        include_particle_states=True,
        is_representative=True,
    )


def _systems_equivalent(sys_a: ModelSystem, sys_b: ModelSystem) -> bool:
    if sys_a.positions is None or sys_b.positions is None:
        return False
    if sys_a.positions.shape != sys_b.positions.shape:
        return False
    pos_close = np.allclose(
        sys_a.positions.to('angstrom').magnitude,
        sys_b.positions.to('angstrom').magnitude,
        atol=1e-5,
    )
    if not pos_close:
        return False
    if sys_a.lattice_vectors is not None and sys_b.lattice_vectors is not None:
        return bool(
            np.allclose(
                sys_a.lattice_vectors.to('angstrom').magnitude,
                sys_b.lattice_vectors.to('angstrom').magnitude,
                atol=1e-5,
            )
        )
    return True


def _populate_numerical_settings(
    dft: DFT, data: dict[str, Any], model_system: ModelSystem | None = None
) -> None:
    options = data.get('options', {}) or {}
    basis_set = options.get('basis set', {}) or {}
    cutoff_pair = basis_set.get('plane wave basis set cut-off')
    if cutoff_pair and isinstance(cutoff_pair, list | tuple):
        pw = PlaneWaveBasisSet()
        pw.cutoff_energy = float(cutoff_pair[0]) * ureg.eV
        container = BasisSetContainer()
        container.basis_set_components.append(pw)
        dft.numerical_settings.append(container)

    kpoints = data.get('k-points', {}) or {}
    mp_grid = kpoints.get('kpoint_mp_grid')
    if mp_grid:
        km = KMesh()
        km.grid = [int(x) for x in mp_grid]
        mp_offset = kpoints.get('kpoint_mp_offset')
        if mp_offset:
            km.offset = [float(x) for x in mp_offset]
        n_kpts = kpoints.get('num_kpoints')
        if n_kpts:
            km.n_points = int(n_kpts)
        kspace = KSpace()
        kspace.k_mesh.append(km)
        dft.numerical_settings.append(kspace)

    species_props = data.get('species_properties', {}) or {}
    particle_states = model_system.particle_states if model_system is not None else []
    for symbol, props in sorted(species_props.items()):
        if not isinstance(props, dict):
            continue
        pspot = props.get('pseudopot')
        if not pspot:
            continue
        pspot_name = (
            str(pspot.get('string') or pspot)
            if isinstance(pspot, dict)
            else str(pspot)
        )
        matching_states = [
            ps for ps in particle_states if ps.chemical_symbol == str(symbol)
        ]
        pp = Pseudopotential(name=pspot_name)
        if matching_states:
            pp.species_scope = matching_states
        dft.numerical_settings.append(pp)


def _scan_spin_treatment(mainfile: str) -> bool | None:
    """Return the spin treatment announced in the run header, before the SCF loop."""
    try:
        with open(mainfile, encoding='utf-8', errors='replace') as fh:
            for line in fh:
                lowered = line.lower()
                if 'treating system as non-spin-polarized' in lowered:
                    return False
                if (
                    'treating system as spin-polarized' in lowered
                    or 'treating system as non-collinear spin' in lowered
                ):
                    return True
                if 'SCF loop' in line:
                    break
    except OSError:
        return None
    return None


def _build_method(
    data: dict[str, Any],
    *,
    is_nmr: bool = False,
    model_system: ModelSystem | None = None,
    header_spin_polarized: bool | None = None,
) -> DFT:
    options = data.get('options', {}) or {}
    xc_opts = options.get('exchange-correlation', {}) or {}

    dft = DFT()
    if is_nmr:
        dft.type = 'NMR'
        dft.name = 'NMR'

    xc_name = xc_opts.get('using functional', '')
    xc_entry = _XC_FUNCTIONAL_MAP.get(xc_name)
    if xc_entry is not None:
        func_key, xc_labels = xc_entry
        xc_func = XCFunctional(functional_key=func_key)
        for label in xc_labels:
            comp = XCComponent()
            comp.canonical_label = label
            xc_func.components.append(comp)
        dft.xc = xc_func
    elif xc_name:
        LOGGER.warning(f'Unknown CASTEP XC functional: {xc_name!r}')

    elec_opts = options.get('electronic', {}) or {}
    spin_pol = elec_opts.get('spin polarized')
    if isinstance(spin_pol, bool):
        dft.is_spin_polarized = spin_pol
    elif isinstance(spin_pol, str):
        dft.is_spin_polarized = spin_pol.strip().lower() in {'true', 'on', 'yes'}
    elif header_spin_polarized is not None:
        dft.is_spin_polarized = header_spin_polarized

    _populate_numerical_settings(dft, data, model_system=model_system)
    return dft


def _forces_to_array(
    forces_dict: dict[tuple[str, int], tuple[float, float, float]],
) -> np.ndarray | None:
    if not forces_dict:
        return None
    # Keep insertion order: it matches the .castep atom order.
    arr = np.array([list(f) for f in forces_dict.values()], dtype=float)
    return arr


_FORCE_BLOCK_KEYS = ('non_descript', 'symmetrised', 'unconstrained', 'constrained')


def _latest_force_array(forces: dict[str, Any]) -> np.ndarray | None:
    """Return the most recent force block, preferring the known block keys."""
    keys = [*_FORCE_BLOCK_KEYS, *(k for k in forces if k not in _FORCE_BLOCK_KEYS)]
    for key in keys:
        blocks = forces.get(key)
        if blocks:
            return _forces_to_array(blocks[-1])
    return None


def _first_not_none(*values: Any) -> Any | None:
    return next((v for v in values if v is not None), None)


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


def _append_fermi_energy(out: Outputs, scf_blocks: list[list[dict[str, Any]]]) -> None:
    fermi_ev = _last_fermi_energy(scf_blocks)
    if fermi_ev is not None:
        out.chemical_potentials.append(ChemicalPotential(value=fermi_ev * ureg.eV))


def _populate_scf_steps(
    out: Outputs, scf_iterations: list[dict[str, Any]] | None
) -> None:
    if not scf_iterations:
        return
    scf = SCFSteps()
    energies_ev = [
        float(step['energy']) * ureg.eV
        for step in scf_iterations
        if step.get('energy') is not None
    ]
    if energies_ev:
        scf.energies_total = energies_ev
        if len(energies_ev) > 1:
            scf.delta_energies_total = [
                abs(energies_ev[i] - energies_ev[i - 1])
                for i in range(1, len(energies_ev))
            ]
        out.scf_steps = scf


def _build_outputs_single(
    data: dict[str, Any],
    model_system: ModelSystem,
    dft: DFT,
) -> Outputs:
    out = Outputs()
    out.model_system_ref = model_system
    out.model_method_ref = dft

    scf_blocks = data.get('scf', [])
    if scf_blocks:
        _populate_scf_steps(out, scf_blocks[-1])

    energies = data.get('energies', {}) or {}
    free_energies = energies.get('free_energy', [])
    if free_energies:
        te = TotalEnergy()
        te.value = float(free_energies[-1]) * ureg.eV
        te.type = 'free'
        out.total_energies.append(te)

    final_energies = energies.get('final_energy', [])
    if final_energies:
        te = TotalEnergy()
        te.value = float(final_energies[-1]) * ureg.eV
        te.type = 'electronic'
        out.total_energies.append(te)

    est_0k = energies.get('est_0K', [])
    if est_0k:
        te = TotalEnergy()
        te.value = float(est_0k[-1]) * ureg.eV
        te.type = 'total0'
        out.total_energies.append(te)

    enthalpy = data.get('enthalpy')
    if isinstance(enthalpy, list | tuple):
        enthalpy = enthalpy[-1] if enthalpy else None
    if enthalpy is not None:
        out.enthalpies.append(Enthalpy(value=float(enthalpy) * ureg.eV))

    _append_fermi_energy(out, scf_blocks)

    force_arr = _latest_force_array(data.get('forces', {}) or {})
    if force_arr is not None:
        tf = TotalForce()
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

    if scf_block is not None:
        _populate_scf_steps(out, scf_block)

    pot_e = md_step.get('potential_energy')
    if pot_e is not None:
        te = TotalEnergy()
        te.value = float(pot_e) * ureg.eV
        te.type = 'potential'
        out.total_energies.append(te)

    kin_e = md_step.get('kinetic_energy')
    if kin_e is not None:
        te = TotalEnergy()
        te.value = float(kin_e) * ureg.eV
        te.type = 'kinetic'
        out.total_energies.append(te)

    if scf_block:
        _append_fermi_energy(out, [scf_block])

    force_arr = _latest_force_array(md_step.get('forces', {}) or {})
    if force_arr is not None:
        tf = TotalForce()
        tf.value = (force_arr * ureg.eV / ureg.angstrom).to('N')
        out.total_forces.append(tf)

    return out


def _append_geom_final_config(
    final_config: dict[str, Any],
    simulation: Simulation,
    dft: DFT,
    last_lattice: np.ndarray | None,
) -> None:
    final_lattice = _extract_lattice_matrix(final_config.get('cell'))
    if final_lattice is None:
        final_lattice = last_lattice

    final_atoms = final_config.get('atoms')
    final_system: ModelSystem | None = None
    if final_atoms and final_lattice is not None:
        candidate = _build_system(
            final_lattice,
            final_atoms,
            include_particle_states=False,
            is_representative=True,
        )
        if candidate is not None:
            if not _systems_equivalent(simulation.model_system[-1], candidate):
                simulation.model_system.append(candidate)
                final_system = candidate
            else:
                final_system = simulation.model_system[-1]

    for sys_frame in simulation.model_system[:-1]:
        sys_frame.is_representative = False
    simulation.model_system[-1].is_representative = True

    final_e = _first_not_none(
        final_config.get('final_free_energy'),
        final_config.get('final_energy'),
        final_config.get('final_enthalpy'),
    )
    if final_system is not None and (
        not simulation.outputs
        or simulation.outputs[-1].model_system_ref is not final_system
    ):
        final_out = Outputs(model_system_ref=final_system, model_method_ref=dft)
        if final_e is not None:
            final_out.total_energies.append(
                TotalEnergy(value=float(final_e) * ureg.eV, type='free')
            )
        simulation.outputs.append(final_out)


def _populate_geom_opt(
    data: dict[str, Any],
    simulation: Simulation,
    initial_system: ModelSystem,
    dft: DFT,
) -> tuple[int, bool | None]:
    """Populate multi-step ModelSystem frames & Outputs from CASTEP geom_opt data.

    Returns ``(n_steps, is_converged)``.
    """
    geom_opt = data.get('geom_opt') or {}
    iterations: list[dict[str, Any]] = geom_opt.get('iterations') or []
    final_config: dict[str, Any] = geom_opt.get('final_configuration') or {}

    last_lattice = _extract_lattice_matrix(data.get('initial_cell'))

    for idx, step_data in enumerate(iterations):
        step_lattice = _extract_lattice_matrix(step_data.get('cell'))
        if step_lattice is None:
            step_lattice = last_lattice
        else:
            last_lattice = step_lattice

        step_positions = step_data.get('positions')
        if idx == 0:
            step_system = initial_system
        elif step_positions and step_lattice is not None:
            candidate = _build_system(
                step_lattice,
                step_positions,
                include_particle_states=False,
                is_representative=False,
            )
            if candidate is not None:
                simulation.model_system.append(candidate)
                step_system = candidate
            else:
                step_system = simulation.model_system[-1]
        else:
            step_system = simulation.model_system[-1]

        simulation.outputs.append(_build_outputs_single(step_data, step_system, dft))

    _append_geom_final_config(final_config, simulation, dft, last_lattice)
    if not simulation.outputs:
        simulation.outputs.append(
            _build_outputs_single(data, simulation.model_system[-1], dft)
        )

    is_converged = True if final_config else None
    n_steps = len(iterations) or len(simulation.outputs)
    return n_steps, is_converged


def _build_convergence_targets(data: dict[str, Any]) -> list[Any]:
    """Extract SCF / geometry convergence thresholds from CASTEP options."""
    targets: list[Any] = []
    options = data.get('options', {}) or {}
    elec_min = options.get('electronic minimization', {}) or {}
    geom_opts = options.get('geometry optimization', {}) or {}
    md_opts = options.get('molecular dynamics', {}) or {}

    energy_tol = (
        geom_opts.get('energy convergence tolerance')
        or elec_min.get('total energy / atom convergence tol.')
        or md_opts.get('MD SCF energy / atom convergence tol.')
    )
    if isinstance(energy_tol, list | tuple):
        targets.append(
            EnergyConvergenceTarget(
                threshold=float(energy_tol[0]) * ureg.eV,
                threshold_type='absolute',
            )
        )

    force_tol = geom_opts.get('max force convergence tolerance') or elec_min.get(
        'max force / atom convergence tol.'
    )
    if isinstance(force_tol, list | tuple):
        targets.append(
            ForceConvergenceTarget(
                threshold=float(force_tol[0]) * ureg.eV / ureg.angstrom,
                threshold_type='maximum',
            )
        )

    return targets


def _build_workflow(
    data: dict[str, Any],
    *,
    method: str,
    is_nmr: bool,
    geom_info: tuple[int, bool | None] = (0, None),
) -> SinglePoint | GeometryOptimization | MolecularDynamics | None:
    options = data.get('options', {}) or {}
    conv_targets = _build_convergence_targets(data)
    if method == 'SinglePoint':
        sp_method = SinglePointMethod()
        if conv_targets:
            sp_method.convergence_targets = conv_targets
        wf_sp = SinglePoint(name='NMR' if is_nmr else 'SinglePoint')
        wf_sp.method = sp_method
        return wf_sp
    if method == 'GeometryOptimization':
        go_method = GeometryOptimizationMethod()
        if conv_targets:
            go_method.convergence_targets = conv_targets
        geom_opts = options.get('geometry optimization', {}) or {}
        opt_method = geom_opts.get('optimization method')
        if isinstance(opt_method, str) and opt_method:
            go_method.optimization_method = opt_method
        geom_n_steps, geom_is_converged = geom_info
        go_results = GeometryOptimizationResults()
        if geom_n_steps:
            go_results.n_steps = geom_n_steps
            go_results.steps = list(range(geom_n_steps))
        if geom_is_converged is not None:
            go_results.is_converged = geom_is_converged
        wf_go = GeometryOptimization()
        wf_go.method = go_method
        wf_go.results = go_results
        return wf_go
    if method == 'MolecularDynamics':
        return MolecularDynamics()
    return None


def _has_initial_structure(run: dict[str, Any]) -> bool:
    return bool(run.get('initial_cell') and run.get('initial_positions'))


def _select_run(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the final run of a continuation file that still has its structure."""
    final = results[-1]
    if _has_initial_structure(final):
        return final
    for run in reversed(results[:-1]):
        if _has_initial_structure(run):
            return run
    return final


class CastepArchiveWriter(ArchiveWriter):
    def write_to_archive(self) -> None:
        mainfile, archive = require_archive_inputs(self, 'CASTEP archive writing')
        logger = self.logger

        try:
            results = parse_castep_file(mainfile, filters=Filters.ALL)
        except Exception as exc:
            logger.error('castep_outputs failed to parse file', exc_info=exc)
            return

        if not results:
            logger.warning('castep_outputs returned no results')
            return

        data = _select_run(results)
        simulation = Simulation()

        build_info = data.get('build_info', {}) or {}
        version = _extract_version(build_info) or _extract_version_from_mainfile(
            mainfile
        )
        simulation.program = Program(name='CASTEP', version=version)

        model_system = _build_initial_system(data)
        if model_system is None:
            logger.warning('Could not build initial model system for CASTEP entry')
            return
        simulation.model_system.append(model_system)

        options = data.get('options', {}) or {}
        calc_type = str(
            (options.get('general', {}) or {}).get(
                'type of calculation', 'single point energy'
            )
        )
        is_nmr = _is_nmr_calculation(data, calc_type)

        dft = _build_method(
            data,
            is_nmr=is_nmr,
            model_system=model_system,
            header_spin_polarized=_scan_spin_treatment(mainfile),
        )
        simulation.model_method.append(dft)

        md_steps = data.get('md', [])
        scf_blocks = data.get('scf', [])
        calc_lower = calc_type.lower()
        is_geom_opt = calc_lower == 'geometry optimization' or bool(
            data.get('geom_opt')
        )

        geom_info: tuple[int, bool | None] = (0, None)

        if calc_lower == 'molecular dynamics' and md_steps:
            for i, md_step in enumerate(md_steps):
                scf_block = scf_blocks[i] if i < len(scf_blocks) else None
                out = _build_outputs_md_step(md_step, model_system, dft, scf_block)
                simulation.outputs.append(out)
        elif is_geom_opt and data.get('geom_opt'):
            geom_info = _populate_geom_opt(data, simulation, model_system, dft)
        else:
            simulation.outputs.append(_build_outputs_single(data, model_system, dft))

        parse_auxiliary_files(mainfile, simulation, logger)
        archive.data = simulation

        wf_method = (
            'GeometryOptimization'
            if is_geom_opt
            else _SAMPLING_METHOD_MAP.get(calc_lower, 'SinglePoint')
        )
        wf = _build_workflow(
            data, method=wf_method, is_nmr=is_nmr, geom_info=geom_info
        )
        if wf is not None:
            archive.workflow2 = wf


def parse_castep_nmr_provenance(
    mainfile: str, logger: Any = None
) -> tuple[Simulation, SinglePoint | None, bool] | None:
    """Parse a companion CASTEP `.castep` file into a `Simulation` and return
    `(simulation, workflow, is_nmr)` for merging into a combined NMR entry."""
    from nomad.datamodel import EntryArchive  # noqa: PLC0415

    from nomad_simulation_parsers.parsers.utils.logging import (  # noqa: PLC0415
        as_structured_logger,
    )

    scratch = EntryArchive()
    writer = CastepArchiveWriter()
    writer.write(mainfile, scratch, as_structured_logger(logger), {})
    sim = scratch.data
    if not isinstance(sim, Simulation):
        return None
    wf = scratch.workflow2 if isinstance(scratch.workflow2, SinglePoint) else None
    is_nmr = bool(
        (wf is not None and wf.name == 'NMR')
        or any(
            getattr(m, 'type', None) == 'NMR' or getattr(m, 'name', None) == 'NMR'
            for m in (sim.model_method or [])
        )
    )
    return sim, wf, is_nmr
