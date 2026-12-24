# Adapted from verihook, Copyright (c) 2026 verihook contributors (MIT, see ../LICENSE).
"""Install source archives at the revisions pinned by the Lean packages."""
import json
import os
import subprocess
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

config = tomllib.loads(Path("lakefile.toml").read_text())
backend, library = config["require"]
cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
root = cache / "hax/tools/aeneas" / backend["rev"] / backend["subDir"]
manifest = json.loads((root / "lake-manifest.json").read_text())
manifest["name"] = f'«{config["name"]}»'
packages = manifest["packages"]
packages.append(dict(name=library["name"], url=library["git"], rev=library["rev"],
                     configFile="lakefile.toml", manifestFile="lake-manifest.json", scope=""))


def install(pkg):
    path = Path(".lake/packages") / pkg["name"]
    path.mkdir(parents=True, exist_ok=True)
    repo = pkg.pop("url").removesuffix(".git").removeprefix("https://github.com/")
    url = f'https://codeload.github.com/{repo}/tar.gz/{pkg.pop("rev")}'
    archive = subprocess.check_output(["curl", "-fsSL", "--retry", "3", url])
    subprocess.run(["tar", "-xz", "--strip-components=1", "-C", path], input=archive, check=True)
    pkg.update(type="path", dir=str(path), inherited=pkg["name"] != library["name"])


with ThreadPoolExecutor(4) as pool:
    list(pool.map(install, packages))
packages.append(dict(name=backend["name"], type="path", dir=str(root), scope="",
                     configFile="lakefile.lean", manifestFile="lake-manifest.json", inherited=False))
# Lake checks direct dependencies against their declared source kind.
# Keep the two archive installations in its path override file.
overrides = [p for p in packages if p["name"] in (library["name"], backend["name"])]
manifest["packages"] = [p for p in packages if p not in overrides]
Path(".lake/package-overrides.json").write_text(json.dumps(
    dict(schemaVersion=manifest["version"], packages=overrides)))
Path("lake-manifest.json").write_text(json.dumps(manifest))

# Lean 4.36 retired this no-op option in the pinned library.
clone = Path(".lake/packages/hax/CoreModels/Spec/Core/Clone.lean")
clone.write_text(clone.read_text().replace("set_option mvcgen.warning false\n", ""))
