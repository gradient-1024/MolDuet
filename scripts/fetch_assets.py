"""Download and extract the data assets selected by this repository version."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import urllib.parse
import urllib.request
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OWNER="gradient-1024"
REPOSITORY="MolDuet"


def sha256_file(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4<<20), b''):digest.update(block)
    return digest.hexdigest()


def verify_asset(path, item, remote_digest=None):
    """Check downloaded bytes against the live GitHub response and ZIP CRC."""
    if not remote_digest:
        raise RuntimeError('GitHub asset digest is unavailable: '+item['name'])
    if Path(path).stat().st_size!=item['bytes']:
        raise RuntimeError('Asset size mismatch: '+item['name'])
    if remote_digest:
        algorithm, separator, digest = remote_digest.partition(':')
        if algorithm!='sha256' or not separator or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Unsupported GitHub asset digest: '+item['name'])
        if sha256_file(path)!=digest:
            raise RuntimeError('Asset SHA256 mismatch: '+item['name'])
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('Unreadable archive member: '+item['name'])


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        parsed=urllib.parse.urlparse(newurl)
        if parsed.scheme!="https" or parsed.hostname not in {
            "api.github.com","release-assets.githubusercontent.com",
            "objects.githubusercontent.com","github.com"}:
            raise RuntimeError("Unexpected asset redirect host")
        result=super().redirect_request(req,fp,code,msg,headers,newurl)
        if parsed.hostname!="api.github.com":
            result.remove_header("Authorization")
        return result


def token(required=True):
    value=os.environ.get("GITHUB_TOKEN")
    if value:return value
    proc=subprocess.run(["git","credential","fill"],
        input="protocol=https\nhost=github.com\n\n",text=True,capture_output=True,
        env=dict(os.environ,GIT_TERMINAL_PROMPT="0",GCM_INTERACTIVE="Never"),timeout=30)
    fields=dict(line.split("=",1) for line in proc.stdout.splitlines() if "=" in line)
    if proc.returncode or not fields.get("password"):
        if required:raise RuntimeError("Authenticate GitHub locally or set GITHUB_TOKEN; never commit it")
        return None
    return fields["password"]


def extract_archive(archive_path, target, replace_existing=False):
    """Extract selected scientific assets; replacement is explicit and path-bounded."""
    target=Path(target).resolve();target.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        members=[];seen=set()
        # Preflight every member before any scientific file is changed.
        for info in archive.infolist():
            member=(target/info.filename).resolve()
            if not member.is_relative_to(target) or member==target:raise RuntimeError('Unsafe archive path')
            if member in seen:raise RuntimeError('Duplicate archive path: '+info.filename)
            seen.add(member)
            if info.is_dir():continue
            if member.exists() and not member.is_file():raise RuntimeError('File/directory collision: '+str(member))
            if member.exists() and not replace_existing and member.read_bytes()!=archive.read(info):
                raise RuntimeError('Existing file differs: '+str(member)+'; use --replace-existing to update selected asset members')
            members.append((info,member))
        for info,member in members:
            data=archive.read(info)
            if member.exists() and member.read_bytes()==data:continue
            member.parent.mkdir(parents=True,exist_ok=True)
            partial=member.with_name(member.name+'.extracting')
            if partial.exists():raise RuntimeError('Pending extraction file already exists: '+str(partial))
            try:
                partial.write_bytes(data);partial.replace(member)
            finally:
                if partial.exists():partial.unlink()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--list",action="store_true")
    p.add_argument("--asset",action="append")
    p.add_argument("--all",action="store_true")
    p.add_argument("--extract",action="store_true")
    p.add_argument("--replace-existing",action="store_true",help="With --extract, replace differing files belonging to selected scientific assets; unrelated files are retained")
    args=p.parse_args()
    if args.replace_existing and not args.extract:p.error("--replace-existing requires --extract")
    manifest=json.loads((ROOT/"release_assets.json").read_text(encoding="utf-8"))
    known={a['name'] for a in manifest['assets']}
    unknown=set(args.asset or [])-known
    if unknown:p.error('Unknown asset(s): '+', '.join(sorted(unknown)))
    if args.list:
        for item in manifest["assets"]:
            print(item["name"],item["bytes"],"->",item["extract_to"],
                  "["+item.get("release_tag",manifest["tag"])+"]")
        return
    selected=[a for a in manifest["assets"] if args.all or a["name"] in (args.asset or [])]
    if not selected:raise SystemExit("Select --asset NAME or --all")
    headers={"User-Agent":"MolDuet-download","Accept":"application/vnd.github+json"}
    credential=os.environ.get("GITHUB_TOKEN")
    if credential:headers['Authorization']='Bearer '+credential
    opener=urllib.request.build_opener(SafeRedirect())
    def get(path):
        req=urllib.request.Request("https://api.github.com"+path,headers=headers)
        with opener.open(req,timeout=60) as r:return json.load(r)
    repo=get(f"/repos/{OWNER}/{REPOSITORY}")
    if repo["owner"]["login"]!=OWNER:
        raise RuntimeError("Unexpected repository owner")
    releases={}
    for item in selected:
        tag=item.get("release_tag",manifest["tag"])
        if tag not in releases:
            release=get(f"/repos/{OWNER}/{REPOSITORY}/releases/tags/"+tag)
            releases[tag]={a["name"]:a for a in release["assets"]}
        info=releases[tag][item["name"]]
        if info["size"]!=item["bytes"]:
            raise RuntimeError("Release size differs from the selected manifest: "+item["name"])
        if item.get('asset_id') is not None and info['id']!=item['asset_id']:
            raise RuntimeError('Release asset ID differs from the selected manifest: '+item['name'])
        out=ROOT/"downloads"/tag;out.mkdir(parents=True,exist_ok=True)
        dest=out/item["name"]
        cached=False
        if dest.exists():
            try:
                verify_asset(dest,item,info.get('digest'))
                cached=True
            except (RuntimeError,zipfile.BadZipFile):
                print("Fetching pinned asset to replace cached copy:",item["name"])
        if not cached:
            req=urllib.request.Request(info["url"],headers={
                **headers,"Accept":"application/octet-stream"})
            partial=dest.with_suffix(dest.suffix+".partial")
            try:
                with opener.open(req,timeout=120) as response,partial.open("wb") as f:
                    while chunk:=response.read(4<<20):f.write(chunk)
                verify_asset(partial,item,info.get('digest'))
                partial.replace(dest)
            finally:
                if partial.exists():partial.unlink()
        if args.extract:
            target=(ROOT/item['extract_to']).resolve()
            if not target.is_relative_to(ROOT.resolve()):raise RuntimeError('Asset target escapes repository')
            extract_archive(dest,target,replace_existing=args.replace_existing)
        print("Ready",item["name"])


if __name__=="__main__":main()
