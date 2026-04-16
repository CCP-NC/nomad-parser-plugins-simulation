from nomad.parsing import MatchingParser

from .castep_file_parser import CastepArchiveWriter


class CASTEPParser(MatchingParser):
    def parse(self, mainfile: str, archive, logger, child_archives: dict = {}) -> None:
        CastepArchiveWriter().write(mainfile, archive, logger, child_archives)
