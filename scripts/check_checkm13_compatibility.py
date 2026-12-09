"""Probe the CheckM APIs used by Binferno; run in an isolated candidate environment."""
from importlib.metadata import version
from pathlib import Path
from subprocess import run
from checkm.markerSets import MarkerSetParser
from checkm.defaultValues import DefaultValues

def main():
    print("CheckM:", version("checkm-genome"))
    run(["checkm", "--version"], check=True)
    assert DefaultValues.BIN_STATS_EXT_OUT
    root = Path(__file__).resolve().parents[1]
    marker_dir = root / "binferno/postprocessing/scripts/checkm_ms"
    for name in ("bacteria", "archaea", "plastid"):
        marker = MarkerSetParser().parseTaxonomicMarkerSetFile(
            str(marker_dir / f"{name}.ms")
        ).mostSpecificMarkerSet()
        for individual in (True, False):
            assert tuple(marker.genomeCheck({}, individual)) == (0, 0)
        print(name, "marker parsing and empty-bin scoring OK")

if __name__ == "__main__":
    main()
