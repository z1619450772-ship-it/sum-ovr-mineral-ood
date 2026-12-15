#!/usr/bin/env python3
"""Check the curated artifact for size, sensitive files and checksum integrity."""
import argparse
import hashlib
from pathlib import Path
import re
ROOT=Path(__file__).resolve().parents[1]
SKIP={'.git','__pycache__','.pytest_cache','outputs','.venv','venv','env','build','dist'}
PRIVATE={'.claude','.codex','.ssh','.aws'}
PATTERNS=[re.compile(r'(?:sk-|ghp_|github_pat_|sk-ant-)[A-Za-z0-9_-]{20,}'),
          re.compile(r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----'),
          re.compile(r'https?://[^\s/:]+:[^\s/@]+@'),
          re.compile(r'(?:/(?:root|home)/[A-Za-z0-9_.-]+/|[A-Za-z]:\\Users\\)')]


def files():
    return sorted(p for p in ROOT.rglob('*') if p.is_file() and not any(x in SKIP or x.endswith('.egg-info') for x in p.relative_to(ROOT).parts))


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def scan():
    findings=[];total=0
    for p in files():
        rel=p.relative_to(ROOT);size=p.stat().st_size;total+=size
        if p.is_symlink():findings.append((str(rel),'symlink'))
        if any(x in PRIVATE for x in rel.parts) or p.name.startswith('.env') or p.suffix in ('.pem','.key','.pth'):
            findings.append((str(rel),'private/config/base-weight file'))
        if size>20*1024*1024:findings.append((str(rel),'over local20MiB policy'))
        if p.suffix in ('.jpg','.jpeg','.png','.tiff','.webp','.pdf','.docx'):
            findings.append((str(rel),'unreviewed image/paper/manuscript'))
        if p.suffix=='.pt' and rel.parts[:2]!=('checkpoints','adapters'):findings.append((str(rel),'unapproved checkpoint'))
        if p.suffix=='.npz' and rel.parts[:2]!=('results','scores'):findings.append((str(rel),'unapproved numeric cache'))
        if p.suffix in ('.py','.sh','.md','.json','.toml','.txt','.csv','.yml','.cff','.tex') or p.name in ('.gitignore','.gitattributes'):
            text=p.read_text(encoding='utf-8-sig')
            if any(pattern.search(text) for pattern in PATTERNS):findings.append((str(rel),'possible secret/private host path; content withheld'))
            if '\ufffd' in text:findings.append((str(rel),'replacement character'))
    if findings:raise RuntimeError('Release scan failed (values suppressed): '+repr(findings))
    return total


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seal',action='store_true')
    p.add_argument('--refresh',action='store_true',help='Explicitly archive an older checksum list before resealing a reviewed edit')
    a=p.parse_args()
    if a.refresh and not a.seal:raise ValueError('--refresh requires --seal')
    total=scan();lock=ROOT/'release/SHA256SUMS'
    if a.seal:
        if lock.exists():
            if not a.refresh:raise FileExistsError('Already sealed; review edits before explicit --seal --refresh')
            backup=ROOT/'release/history'/('SHA256SUMS_'+sha(lock)[:16]+'.txt')
            backup.parent.mkdir(parents=True,exist_ok=True)
            if not backup.exists():backup.write_bytes(lock.read_bytes())
        lock.parent.mkdir(parents=True,exist_ok=True)
        lock.write_text(''.join(sha(f)+'  '+str(f.relative_to(ROOT))+'\n' for f in files() if f!=lock),encoding='utf-8')
    if not lock.exists():raise FileNotFoundError('No package checksum manifest; finish preparation before upload')
    known={}
    for line in lock.read_text().splitlines():
        h,rel=line.split('  ',1);path=ROOT/rel
        if Path(rel).is_absolute() or '..' in Path(rel).parts or not path.resolve().is_relative_to(ROOT):raise ValueError('Unsafe checksum path')
        if not path.is_file() or sha(path)!=h:raise ValueError('Checksum differs: '+rel)
        known[rel]=h
    actual={str(f.relative_to(ROOT)) for f in files() if f!=lock}
    if actual!=set(known):raise ValueError('Unsealed/missing release files: '+repr(sorted(actual^set(known))))
    print(f'RELEASE VERIFIED: {len(known)} files, {total/1024/1024:.2f} MiB; no known secret/private-path pattern found')
    print('Pattern scanning is not a guarantee of data ownership, consent, or complete secret detection.')


if __name__=='__main__':main()
