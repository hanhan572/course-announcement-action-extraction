"""Download GloVe 6B and extract the 100-d vectors to data/embeddings/ (git-ignored).

GloVe (Pennington, Socher & Manning, 2014) is distributed by Stanford NLP under the
Open Data Commons Public Domain Dedication and License (PDDL) v1.0.

Usage (from the repository root):
    python -m scripts.neural.prepare_embeddings                 # download (~860 MB zip) and extract
    python -m scripts.neural.prepare_embeddings --zip PATH      # use an already downloaded glove.6B.zip
"""

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/neural.yaml'


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--zip', type=Path, help='Existing glove.6B.zip')
    args = parser.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))['embeddings']
    target = ROOT / cfg['local_path']
    if target.exists():
        print(f'Already present: {target.relative_to(ROOT)} (sha256 {sha256(target)})')
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = args.zip
        if archive is None:
            archive = Path(tmp) / 'glove.6B.zip'
            for url in (cfg['url'], cfg['fallback_url']):
                try:
                    print(f'Downloading {url} ...')
                    with urllib.request.urlopen(url, timeout=60) as response, open(archive, 'wb') as out:
                        shutil.copyfileobj(response, out)
                    break
                except OSError as exc:
                    print(f'  failed: {exc}')
            else:
                raise SystemExit('Could not download GloVe; pass --zip with a local copy.')
        with zipfile.ZipFile(archive) as z, z.open(cfg['zip_member']) as src, open(target, 'wb') as dst:
            shutil.copyfileobj(src, dst)
    print(f'Wrote {target.relative_to(ROOT)} (sha256 {sha256(target)})')


if __name__ == '__main__':
    main()
