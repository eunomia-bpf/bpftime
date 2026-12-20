"""Install source archives at the revisions pinned by the Lean packages."""
import json
import subprocess
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

config = tomllib.loads(Path("lakefile.toml").read_text())
backend, library = config["require"]
root = Path.home() / ".cache/hax/tools/aeneas" / backend["rev"] / backend["subDir"]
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
Path("lake-manifest.json").write_text(json.dumps(manifest))
