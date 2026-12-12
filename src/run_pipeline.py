"""Offline, resumable reproduction of the measured SANAD study."""
import argparse
from pathlib import Path
from ingest_local import ingest
from prepare_real_data import prepare_real
from experiment import validate, evaluate
from evaluate_headlines import evaluate_headlines
from audit_headlines import audit_headlines

def main():
    package=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default=str(package.parent/'data_external'))
    p.add_argument('--models',default=str(package.parent/'models_external'))
    p.add_argument('--results',default=None)
    a=p.parse_args();data=Path(a.data);models=Path(a.models)
    results=Path(a.results) if a.results else (package/'results' if (models/'demo_bundle.joblib').exists() else package.parent/'reproduction_results')
    for directory in (data,models,results): directory.mkdir(parents=True,exist_ok=True)
    if not (data/'akhbarona_source.jsonl').exists(): ingest(data/'Arabicdataset.zip',data)
    if not (data/'splits.json').exists(): prepare_real(package.parent,data_dir=data,results_dir=results)
    if not (results/'selection.json').exists(): validate(data,models,results)
    if not (results/'final_evaluation_complete.json').exists():
        if (results/'test_evaluation_started.json').exists():
            raise RuntimeError('Final evaluation was interrupted. Inspect saved artifacts before recovery; do not remove the lock blindly.')
        evaluate(data,models,results)
    if not (models/'demo_bundle.joblib').exists():
        raise RuntimeError('Saved metrics exist but models are absent. Use a fresh --results directory to reproduce the study.')
    if not (results/'headline_rouge_summary.csv').exists(): evaluate_headlines(data,models,results)
    if not (results/'headline_overlap_sensitivity.csv').exists(): audit_headlines(data,results)
    print('Completed real-data study:',results)
    print('Existing final results were preserved. Human reviews and source licence evidence remain separate requirements.')
if __name__=='__main__':main()
