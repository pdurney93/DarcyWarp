"""Collect full field and package records from copies of official examples."""

import argparse
import re
import shutil
import subprocess
from pathlib import Path


def collect(source, target, exe, tight=False):
    shutil.copytree(source, target)
    for extension in ("lak", "uzf", "sfr", "mvr"):
        for path in target.glob("*." + extension):
            text = path.read_text()
            additions = []
            if "BUDGET  FILEOUT" not in text.upper():
                additions.append(f"BUDGET FILEOUT {path.name}.bud")
            if extension in ("lak", "sfr"):
                additions.append(f"STAGE FILEOUT {path.name}.stage")
            if extension == "uzf":
                additions.append(f"WATER_CONTENT FILEOUT {path.name}.wc")
            if additions:
                path.write_text(
                    re.sub(
                        r"(?im)^END options",
                        "\n".join(additions) + "\nEND options",
                        text,
                    )
                )
    path = next(target.glob("*.oc"))
    path.write_text("""BEGIN options
  HEAD FILEOUT stock.hds
  BUDGET FILEOUT stock.cbc
END options
BEGIN period 1
  SAVE HEAD ALL
  SAVE BUDGET ALL
END period 1
""")
    if tight:
        path = next(target.glob("*.ims"))
        text = path.read_text()
        for setting, value in (
            ("outer_dvclose", "1e-8"),
            ("inner_dvclose", "1e-10"),
            ("outer_maximum", "2000"),
            ("inner_maximum", "500"),
            ("inner_rclose", "1e-6 strict"),
        ):
            text = re.sub(
                r"(?im)^ *" + setting + r" +.*$", "  " + setting + " " + value, text
            )
        path.write_text(text)
    with (target / "stock.log").open("w") as log:
        subprocess.run(
            [exe], cwd=target, stdout=log, stderr=subprocess.STDOUT, check=True
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("examples", nargs="+")
    parser.add_argument("--exe", default="mf6")
    parser.add_argument("--tight", action="store_true")
    args = parser.parse_args()
    for name in args.examples:
        collect(args.source / name, args.target / name, args.exe, args.tight)


if __name__ == "__main__":
    main()
