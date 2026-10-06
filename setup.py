"""Bundle the separately attributed context engine sources for offline builds."""
from pathlib import Path
import shutil

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildWithContextEngine(build_py):
    def run(self):
        super().run()
        source = Path(__file__).parent / "engines/contextfish-stockfish"
        destination = Path(self.build_lib) / "contextfish/_stockfish"
        shutil.copytree(source, destination, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns(".DS_Store", "*.building", "*.o", "__pycache__"))


setup(cmdclass={"build_py": BuildWithContextEngine})
