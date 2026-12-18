import os
import re
from collections.abc import Iterable

from nomad.datamodel import EntryArchive
from nomad.parsing import MatchingParser
from nomad_file_parser.logging import StructuredLogger
from structlog.stdlib import BoundLogger

from nomad_simulation_parsers.parsers.utils.logging import as_structured_logger

from .castep_file_parser import CastepArchiveWriter

_NMR_HEADER_RE = re.compile(
    r'type of calculation\s*:\s*(?:magnetic resonance|magres|nmr)'
    r'|^\s*magres\s+task\s*:',
    re.IGNORECASE,
)
_HEADER_MAX_LINES = 50000
_PARAMETERS_CLOSE_RE = re.compile(r'^\s*\*{5,}\s*$')


def _is_castep_nmr_file(filename: str) -> bool:
    """Fast header check for whether a .castep file is an NMR/MagRes run.

    Streams line by line so large multi-element OTFG headers are not truncated.
    Stops at the closing bar of the Parameters block once General Parameters
    has been seen.
    """
    try:
        with open(filename, encoding='utf-8', errors='replace') as fh:
            seen_general = False
            for lineno, line in enumerate(fh):
                if lineno >= _HEADER_MAX_LINES:
                    break
                if _NMR_HEADER_RE.search(line):
                    return True
                if 'General Parameters' in line:
                    seen_general = True
                elif seen_general and _PARAMETERS_CLOSE_RE.match(line):
                    break
    except OSError:
        return False
    return False


class CASTEPParser(MatchingParser):
    archive_writer = CastepArchiveWriter()

    def __init__(self, skip_if_magres_present: bool = False, **kwargs) -> None:
        super().__init__(**kwargs)
        self.skip_if_magres_present = skip_if_magres_present

    def is_mainfile(
        self,
        filename: str,
        mime: str,
        buffer: bytes,
        decoded_buffer: str,
        compression: str | None = None,
    ) -> bool | Iterable[str]:
        matched = super().is_mainfile(
            filename, mime, buffer, decoded_buffer, compression
        )
        if not matched:
            return False

        if self.skip_if_magres_present:
            stem, _ = os.path.splitext(filename)
            magres_path = f'{stem}.magres'
            if (
                not os.path.islink(filename)
                and not os.path.islink(magres_path)
                and os.path.isfile(magres_path)
                and _is_castep_nmr_file(filename)
            ):
                return False

        return matched

    def parse(
        self,
        mainfile: str,
        archive: EntryArchive,
        logger: StructuredLogger | BoundLogger | None = None,
        child_archives: dict[str, EntryArchive] | None = None,
    ) -> None:
        self.archive_writer.write(
            mainfile, archive, as_structured_logger(logger), child_archives or {}
        )
