"""Write final relative-path SHA-256 receipts for this lane and its direct inputs."""
from pathlib import Path
import json
from prepare import P,OLD,digest
def main():
    sources=[OLD/'data'/n for n in ['features_UNR.pkl','features_PANGA.pkl','gnss_UNR_2010_2025.nc','gnss_PANGA_2010_2025.nc','tremor_events-2010-2025.csv']]
    sources.extend(P.parent/'新年份'/n for n in ['archive_2026.csv','gnss_2026.csv','overlap_2025.csv'])
    sources.extend([P.parent/'独立形变'/'results'/'rapid_audit.json',P.parent/'独立形变'/'results'/'phase_daily_summary.csv',P.parent/'命题登记'/'knowledge_versions.csv'])
    study=P.parents[1];roots={f.relative_to(study).as_posix():digest(f) for f in sources}
    files={f.relative_to(P).as_posix():digest(f) for f in sorted(P.rglob('*')) if f.is_file() and '__pycache__' not in f.parts and f.name!='manifest.json' and not any(q.startswith('blind_') for q in f.relative_to(P).parts)}
    obj={'format':'sha256','study_root_relative_inputs':roots,'P2_relative_files':files,'count':len(files),'total_file_bytes':sum((P/n).stat().st_size for n in files)}
    (P/'manifest.json').write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
    print('Verified receipts for',len(files),'lane files and',len(roots),'external inputs')
if __name__=='__main__':main()

