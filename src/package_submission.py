"""Package submission files without raw data, models, environments or fixture scores."""
from pathlib import Path
import hashlib,json,zipfile
ROOT=Path(__file__).resolve().parents[1]
def main():
    excluded={'__pycache__','.venv','.git','.cache','data_external','models_external','_verification'}
    files=[p for p in ROOT.rglob('*') if p.is_file() and not any(x in excluded for x in p.relative_to(ROOT).parts) and p.suffix.lower() not in {'.pyc','.joblib','.pkl','.zip'}]
    manifest={'root':ROOT.name,'files':[{'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(files) if p.name!='package_manifest.json'],'note':'Manifest excludes itself. No raw dataset, trained bundle or fixture results.'}
    path=ROOT/'package_manifest.json';path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    if path not in files:files.append(path)
    target=ROOT.parent/f'NLP_Project_{ROOT.name}.zip'
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(files):z.write(p,arcname=ROOT.name+'/'+p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        for name in z.namelist():
            assert name.startswith(ROOT.name+'/')
            assert not any(x in excluded for x in Path(name).parts)
            assert not name.endswith(('.joblib','.pkl','.pyc'))
    print(json.dumps({'zip':str(target),'files':len(files),'bytes':target.stat().st_size,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'integrity':'passed','submission_ready':json.loads((ROOT/'results/DELIVERY_STATUS.json').read_text())['submission_ready']},indent=2))
if __name__=='__main__':main()
