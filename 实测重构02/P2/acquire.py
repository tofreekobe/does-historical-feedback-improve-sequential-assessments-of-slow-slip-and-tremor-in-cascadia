from pathlib import Path
import subprocess,json,hashlib,concurrent.futures,time,shutil
P=Path(__file__).resolve().parent/'data'
z=json.loads((P/'zenodo.json').read_text())
assert str(z['id'])=='24205435' and z['metadata']['version']=='1.0.7'
def get(row):
    f=P/row['key'];url=row['links']['self']
    if not f.exists():
        subprocess.run([shutil.which('curl.exe') or 'curl','--retry','4','--max-time','240','-fsSL',url,'-o',str(f)+'.part'],check=True)
        part=Path(str(f)+'.part')
        assert part.stat().st_size==row['size'] and hashlib.md5(part.read_bytes()).hexdigest()==row['checksum'][4:]
        part.rename(f)
    assert f.stat().st_size==row['size'] and hashlib.md5(f.read_bytes()).hexdigest()==row['checksum'][4:]
    print(f.name,row['checksum'],flush=True)
with concurrent.futures.ThreadPoolExecutor(4) as ex:list(ex.map(get,z['files']))
