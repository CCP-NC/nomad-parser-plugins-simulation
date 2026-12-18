import os
from collections import Counter
from typing import Any

import numpy as np
from castep_outputs import (
    parse_bands_file,
    parse_cell_param_file,
    parse_elastic_file,
    parse_md_geom_file,
)
from nomad.units import ureg
from nomad_file_parser.logging import StructuredLogger
from nomad_simulations.schema_packages.basis_set import (
    BasisSetContainer,
    PlaneWaveBasisSet,
)
from nomad_simulations.schema_packages.general import Simulation
from nomad_simulations.schema_packages.model_method import DFT
from nomad_simulations.schema_packages.model_system import ModelSystem
from nomad_simulations.schema_packages.outputs import (
    Outputs,
    TotalEnergy,
    TotalForce,
    TrajectoryOutputs,
)
from nomad_simulations.schema_packages.particle_state import AtomState
from nomad_simulations.schema_packages.properties import (
    ElectronicBandStructure,
    Permittivity,
    Temperature,
)
from structlog.stdlib import BoundLogger

_AU_TEMP_TO_K = 315775.024804
_VALUE_UNIT_PAIR_LENGTH = 2
# .md/.geom energy columns are (potential, total, kinetic) in Hartree.
_MD_ENERGY_COLUMNS_WITH_KINETIC = 3
_ATOM_STATE_FIELDS = ('chemical_symbol', 'mass', 'charge', 'spin')

# Explicit map: raw `ureg(unit)` reads `au` as a mass and `ha` as a hectare.
# Per-mole energies are divided by N_A so the cutoff is a per-particle energy.
_ENERGY_UNITS: dict[str, Any] = {
    'ev': ureg.eV,
    'ry': ureg.rydberg,
    'ryd': ureg.rydberg,
    'ha': ureg.hartree,
    'hartree': ureg.hartree,
    'au': ureg.hartree,
    'eh': ureg.hartree,
    'j': ureg.joule,
    'kj/mol': ureg('kJ/mol') / ureg.avogadro_constant,
    'kcal/mol': ureg('kcal/mol') / ureg.avogadro_constant,
}

_Logger = StructuredLogger | BoundLogger


def _flatten_first(value: Any) -> Any:
    current = value
    while isinstance(current, list | tuple) and len(current) == 1:
        current = current[0]
    return current


def _ensure_output(simulation: Simulation) -> Outputs:
    if not simulation.outputs:
        simulation.outputs.append(Outputs())
    return simulation.outputs[0]


def _get_primary_dft(simulation: Simulation) -> DFT | None:
    if not simulation.model_method:
        return None
    method = simulation.model_method[0]
    return method if isinstance(method, DFT) else None


def _band_rows(rows: list[Any]) -> np.ndarray | None:
    arrays = [np.asarray(row, dtype=float).ravel() for row in rows if row is not None]
    arrays = [arr for arr in arrays if arr.size]
    if not arrays or any(arr.shape != arrays[0].shape for arr in arrays):
        return None
    return np.vstack(arrays)


def _parse_bands(path: str, simulation: Simulation, logger: _Logger) -> None:
    bands = parse_bands_file(path).get('bands', [])
    if not bands:
        return

    out = _ensure_output(simulation)
    if all('band_up' in b and 'band_down' in b for b in bands):
        channels = [
            (0, [b['band_up'] for b in bands]),
            (1, [b['band_down'] for b in bands]),
        ]
    else:
        channels = [
            (
                0,
                [
                    b.get('band') if b.get('band') is not None else b.get('band_up')
                    for b in bands
                ],
            )
        ]

    for spin_channel, rows in channels:
        values = _band_rows(rows)
        if values is None:
            logger.warning(
                'Skipping CASTEP .bands spin channel with empty or ragged rows',
                spin_channel=spin_channel,
            )
            continue
        sec_bs = ElectronicBandStructure()
        sec_bs.spin_channel = spin_channel
        sec_bs.n_levels = values.shape[-1]
        # CASTEP .bands eigenvalues are in Hartree (atomic units).
        sec_bs.value = (values * ureg.hartree).to('joule')
        out.electronic_band_structures.append(sec_bs)


def _parse_cell(path: str, simulation: Simulation, logger: _Logger) -> None:
    data = parse_cell_param_file(path)
    if not data:
        return
    cell = data[0]

    if not simulation.model_system:
        return

    model_system = simulation.model_system[0]
    lattice = cell.get('lattice_cart', {})
    lattice_data = np.array(lattice.get('data', []), dtype=float)
    positions = cell.get('positions_frac', {})

    if lattice_data.size and positions:
        frac = np.array([item['pos'] for item in positions.values()], dtype=float)
        labels = [species for species, _idx in positions]
        cart = frac @ lattice_data

        if model_system.positions is None:
            model_system.positions = cart * ureg.angstrom
        if model_system.lattice_vectors is None:
            model_system.lattice_vectors = lattice_data * ureg.angstrom
            model_system.periodic_boundary_conditions = [True, True, True]
        if not model_system.particle_states:
            for label in labels:
                model_system.particle_states.append(AtomState(chemical_symbol=label))


def _energy_quantity(value: Any, unit: Any) -> Any | None:
    factor = _ENERGY_UNITS.get(str(unit).strip().lower())
    if factor is None:
        return None
    return float(value) * factor


def _parse_param(path: str, simulation: Simulation, logger: _Logger) -> None:
    data = parse_cell_param_file(path)
    if not data:
        return
    param = data[0]
    dft = _get_primary_dft(simulation)
    if dft is None:
        return

    cutoff = param.get('cut_off_energy')
    if not (isinstance(cutoff, tuple) and len(cutoff) == _VALUE_UNIT_PAIR_LENGTH):
        return
    value, unit = cutoff
    cutoff_energy = _energy_quantity(value, unit)
    if cutoff_energy is None:
        logger.warning('Unrecognised energy unit in CASTEP .param', unit=str(unit))
        return

    container = next(
        (s for s in dft.numerical_settings if isinstance(s, BasisSetContainer)),
        None,
    )
    pw = None
    if container is not None:
        pw = next(
            (
                c
                for c in container.basis_set_components
                if isinstance(c, PlaneWaveBasisSet)
            ),
            None,
        )
    if pw is not None and pw.cutoff_energy is not None:
        # The .castep run already reports its cutoff; never overwrite provenance.
        return
    if pw is None:
        pw = PlaneWaveBasisSet()
        if container is None:
            container = BasisSetContainer()
            dft.numerical_settings.append(container)
        container.basis_set_components.append(pw)
    pw.cutoff_energy = cutoff_energy


def _frame_labels(frame: dict[str, Any]) -> list[str]:
    return [str(atom_key[0]) for atom_key in frame.get('ions', {}) or {}]


def _copy_atom_state(state: AtomState) -> AtomState:
    copy = AtomState()
    for name in _ATOM_STATE_FIELDS:
        value = getattr(state, name, None)
        if value is not None:
            setattr(copy, name, value)
    return copy


def _build_geom_frame(
    frame: dict[str, Any],
    step: int,
    dft: DFT | None,
    *,
    particle_states: list[AtomState] | None = None,
) -> tuple[ModelSystem, TrajectoryOutputs] | None:
    ions = frame.get('ions', {})
    if not ions:
        return None

    atoms = list(ions.values())
    raw_positions = [
        atom_data.get('position', atom_data.get('R')) for atom_data in atoms
    ]
    if any(p is None for p in raw_positions):
        return None
    positions = np.array(raw_positions, dtype=float)

    raw_forces = [atom_data.get('force', atom_data.get('F')) for atom_data in atoms]
    forces = (
        np.array(raw_forces, dtype=float)
        if raw_forces and all(f is not None for f in raw_forces)
        else np.empty((0, 3), dtype=float)
    )

    raw_velocities = [
        atom_data.get('velocity', atom_data.get('V')) for atom_data in atoms
    ]
    velocities = (
        np.array(raw_velocities, dtype=float)
        if raw_velocities and all(v is not None for v in raw_velocities)
        else np.empty((0, 3), dtype=float)
    )

    sec_system = ModelSystem(is_representative=False)
    for state in particle_states or []:
        sec_system.particle_states.append(state)

    sec_system.positions = positions * ureg.bohr
    if velocities.size:
        sec_system.velocities = velocities * (ureg.bohr / ureg.atomic_unit_of_time)
    lattice = _flatten_first(frame.get('lattice_vectors', []))
    if lattice:
        sec_system.lattice_vectors = np.array(lattice, dtype=float) * ureg.bohr
        sec_system.periodic_boundary_conditions = [True, True, True]

    sec_out = TrajectoryOutputs(step=step, model_system_ref=sec_system)
    if dft is not None:
        sec_out.model_method_ref = dft

    time = frame.get('time')
    if time is not None:
        # .md/.geom store time in atomic units, not picoseconds.
        sec_out.time = (float(time) * ureg.atomic_unit_of_time).to('picosecond')

    energy_tuple = _flatten_first(frame.get('energy', []))
    if isinstance(energy_tuple, list | tuple) and energy_tuple:
        sec_out.total_energies.append(
            TotalEnergy(
                value=(float(energy_tuple[0]) * ureg.hartree).to('joule'),
                type='potential',
            )
        )
        if len(energy_tuple) >= _MD_ENERGY_COLUMNS_WITH_KINETIC:
            sec_out.total_energies.append(
                TotalEnergy(
                    value=(float(energy_tuple[2]) * ureg.hartree).to('joule'),
                    type='kinetic',
                )
            )

    if forces.size:
        sec_out.total_forces.append(
            TotalForce(value=(forces * ureg.hartree / ureg.bohr).to('N'))
        )

    temperature = _flatten_first(frame.get('temperature', []))
    if isinstance(temperature, list | tuple) and temperature:
        sec_out.temperatures.append(
            Temperature(value=float(temperature[0]) * _AU_TEMP_TO_K * ureg.kelvin)
        )

    return sec_system, sec_out


def _parse_geom(path: str, simulation: Simulation, logger: _Logger) -> None:
    frames = parse_md_geom_file(path)
    labelled = [(step, frame) for step, frame in enumerate(frames) if frame.get('ions')]
    if not labelled:
        return
    labels = _frame_labels(labelled[0][1])

    dft = _get_primary_dft(simulation)
    if simulation.model_system:
        reference = simulation.model_system[0]
        ref_symbols = [ps.chemical_symbol for ps in reference.particle_states]
        if Counter(ref_symbols) != Counter(labels):
            logger.warning(
                'Skipping CASTEP trajectory: atom composition does not match the '
                'structure already parsed from the .castep file',
                trajectory_atoms=len(labels),
                castep_atoms=len(ref_symbols),
            )
            return
        frame0_states = [_copy_atom_state(ps) for ps in reference.particle_states]
    else:
        frame0_states = [AtomState(chemical_symbol=label) for label in labels]

    built_frames: list[tuple[ModelSystem, TrajectoryOutputs]] = []
    pending_states: list[AtomState] | None = frame0_states
    for step, frame in labelled:
        if _frame_labels(frame) != labels:
            logger.warning(
                'Skipping CASTEP trajectory frame with a different atom list',
                step=step,
            )
            continue
        built = _build_geom_frame(frame, step, dft, particle_states=pending_states)
        if built is None:
            continue
        pending_states = None
        built_frames.append(built)

    if not built_frames:
        return

    simulation.model_system = []
    simulation.outputs = []
    for sec_system, sec_out in built_frames:
        simulation.model_system.append(sec_system)
        simulation.outputs.append(sec_out)
    simulation.model_system[-1].is_representative = True


def _parse_elastic(path: str, simulation: Simulation, logger: _Logger) -> None:
    elastic = parse_elastic_file(path)
    out = _ensure_output(simulation)

    for key in ('optical_permittivity', 'static_permittivity', 'permittivity'):
        data = elastic.get(key)
        if not isinstance(data, dict):
            continue
        tensor = np.array(data.get('val', []), dtype=float)
        if tensor.shape == (3, 3):
            sec_perm = Permittivity()
            sec_perm.value = tensor
            out.permittivities.append(sec_perm)


# Order matters: `.geom`/`.md` replace the trajectory outputs, so they must run
# before `.bands`/`.elastic` attach their data. `.phonon` is deliberately not
# parsed here: vibrational bands are not electronic bands and belong in a
# phonon schema, not in `ElectronicBandStructure`.
_AUX_PARSERS = (
    ('cell', _parse_cell),
    ('param', _parse_param),
    ('geom', _parse_geom),
    ('md', _parse_geom),
    ('bands', _parse_bands),
    ('elastic', _parse_elastic),
)


def parse_auxiliary_files(
    mainfile: str, simulation: Simulation, logger: _Logger
) -> set[str]:
    stem, _ = os.path.splitext(mainfile)
    parsed: set[str] = set()

    has_geom = False
    for ext, parser in _AUX_PARSERS:
        if ext == 'md' and has_geom:
            continue

        aux_path = f'{stem}.{ext}'
        if os.path.islink(aux_path):
            logger.warning(
                'Ignoring symlinked CASTEP auxiliary file', auxiliary_file=aux_path
            )
            continue
        if not os.path.isfile(aux_path):
            continue

        try:
            parser(aux_path, simulation, logger)
            parsed.add(ext)
            if ext == 'geom':
                has_geom = True
        except Exception as exc:
            logger.warning(
                'Failed to parse CASTEP auxiliary file',
                auxiliary_file=aux_path,
                exc_info=exc,
            )

    return parsed
