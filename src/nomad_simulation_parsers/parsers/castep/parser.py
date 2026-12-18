from nomad.datamodel import EntryArchive
from nomad.parsing import MatchingParser
from nomad_file_parser.logging import StructuredLogger
from structlog.stdlib import BoundLogger

from nomad_simulation_parsers.parsers.utils.logging import as_structured_logger

from .castep_file_parser import CastepArchiveWriter


class CASTEPParser(MatchingParser):
    archive_writer = CastepArchiveWriter()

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
