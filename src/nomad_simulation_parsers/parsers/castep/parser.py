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
    re.IGNORECASE | re.MULTILINE,
)
_HEADER_SCAN_BYTES = 65536


def _is_castep_nmr_file(filename: str) -> bool:
    """Fast header check for whether a .castep file is an NMR/MagRes run."""
    try:
        with open(filename, encoding='utf-8', errors='replace') as fh:
            head = fh.read(_HEADER_SCAN_BYTES)
    except OSError:
        return False
    return bool(_NMR_HEADER_RE.search(head))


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
            if os.path.isfile(f'{stem}.magres') and _is_castep_nmr_file(filename):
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
