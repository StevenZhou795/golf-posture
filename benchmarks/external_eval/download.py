"""Download public GolfDB assets. Never bypass GolfSwing author authorization."""
import argparse
import hashlib
import json
import re
import urllib.parse
import urllib.request
import http.cookiejar
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'datasets/external'
SOURCES = {
    'golfdb/golfDB.mat': 'https://raw.githubusercontent.com/wmcnally/golfdb/master/data/golfDB.mat',
    'golfdb/README.upstream.md': 'https://raw.githubusercontent.com/wmcnally/golfdb/master/README.md',
    'golfdb/preprocess_videos.upstream.py': 'https://raw.githubusercontent.com/wmcnally/golfdb/master/data/preprocess_videos.py',
    'golfswing/README.upstream.md': 'https://raw.githubusercontent.com/MingHanLee/GolfPose/main/README.md',
    'golfswing/golfpose_3d.upstream.py': 'https://raw.githubusercontent.com/MingHanLee/GolfPose/main/golfpose_3d.py',
}


def download(url, path, opener):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + '.part')
    with opener.open(url, timeout=45) as response:
        if 'text/html' in response.headers.get('Content-Type', '') and path.suffix == '.zip':
            html = response.read().decode('utf-8', errors='replace')
            # Google's public virus-scan confirmation, not a sign-in/access bypass.
            import html as html_module
            action = re.search(r'<form[^>]*action="([^"]+)"', html)
            fields = dict(re.findall(r'name="([^"]+)"\s+value="([^"]*)"', html))
            if not action or 'confirm' not in fields:
                raise RuntimeError('Public download returned HTML; sign-in or owner access may be required')
            return download(html_module.unescape(action[1]) + '?' + urllib.parse.urlencode(fields), path, opener)
        with partial.open('wb') as out:
            while block := response.read(1024 * 1024):
                out.write(block)
    if path.suffix == '.zip' and not zipfile.is_zipfile(partial):
        raise RuntimeError('Response was not a ZIP archive')
    partial.replace(path)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--videos', action='store_true')
    parser.add_argument('--extract', action='store_true')
    args = parser.parse_args()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    sources = dict(SOURCES)
    if args.videos:
        sources['golfdb/videos_160.zip'] = ('https://drive.google.com/uc?export=download&id='
                                         '1uBwRxFxW04EqG87VCoX3l6vXeV5T5JYJ')
    rows = []
    for name, url in sources.items():
        path = BASE / name
        row = dict(path=str(path.relative_to(ROOT)), url=url)
        try:
            if not path.exists():
                download(url, path, opener)
            row.update(status='downloaded', bytes=path.stat().st_size,
                       sha256=hashlib.file_digest(path.open('rb'), 'sha256').hexdigest())
            if args.extract and path.suffix == '.zip':
                with zipfile.ZipFile(path) as archive:
                    for member in archive.infolist():
                        target = (path.parent / member.filename).resolve()
                        if not target.is_relative_to(path.parent.resolve()):
                            raise ValueError('Unsafe archive path')
                    archive.extractall(path.parent)
        except Exception as exc:
            row.update(status='blocked', error=str(exc))
        rows.append(row)
        print(json.dumps(row), flush=True)
        BASE.mkdir(parents=True, exist_ok=True)
        (BASE / 'download_status.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    rows.append(dict(dataset='GolfSwing (GolfPose)', status='author_authorization_required',
                     url='https://gofile.me/4RvCV/LoqF43SeV', contact='mhlee.cs09@nycu.edu.tw',
                     required=['RGB sequences/images', 'data_2d_golf_gt.npz', 'data_3d_golf_gt.npz',
                               'camera calibration and synchronization', 'subject/sequence metadata']))
    (BASE / 'download_status.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
