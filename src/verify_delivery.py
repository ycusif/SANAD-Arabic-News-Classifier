"""Verify trained real-data artifacts without retraining or retuning."""
from pathlib import Path
import sys,os,io,json,csv,unittest,joblib,numpy as np
pkg=Path(__file__).resolve().parents[1];root=pkg.parent;sys.path.insert(0,str(pkg/'src'))
from data import load_splits,json_write,sha256
from experiment import predict,write_csv
import test_system
stream=io.StringIO();unit=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_system))
(pkg/'results/verification/real_unit_tests.txt').write_text(stream.getvalue(),encoding='utf-8')
data=load_splits(root/'data_external');bundle=joblib.load(root/'models_external/demo_bundle.joblib');selection=json.loads((pkg/'results/selection.json').read_text())
checks={'unit_tests':unit.testsRun,'unit_failures':len(unit.failures),'unit_errors':len(unit.errors),'real_data':True}
checks['sample_hash_unchanged']=sha256(root/'data_external/sample.jsonl')==selection['sample_sha256']
checks['split_hash_unchanged']=sha256(root/'data_external/splits.json')==selection['split_sha256']
checks['model_choice_preserved']=bundle['classifier']['spec']['name']==selection['best_classifier']=='tfidf_svm_no_stem'
with (pkg/'results/test_predictions.csv').open(encoding='utf-8-sig') as f:saved=[r for r in csv.DictReader(f) if r['method']==selection['best_classifier'] and r['seed']=='13']
lookup={r['id']:r['predicted_label'] for r in saved}
pred=predict(bundle['classifier'],[r['text'] for r in data['test']]);checks['saved_predictions_reproduce']=all(str(p)==lookup[r['id']] for r,p in zip(data['test'],pred))
from streamlit.testing.v1 import AppTest
os.environ['SANAD_MODEL_PATH']=str(root/'models_external/demo_bundle.joblib')
app=AppTest.from_file(str(pkg/'src/app.py'),default_timeout=45).run()
checks['app_load']=not app.exception
app.text_area[0].input(data['test'][0]['text']);app.button[0].click();app.run()
checks['app_real_prediction_summary_retrieval']=not app.exception and len(app.metric)==3
app.text_input[0].input(bundle['dense']['embedding'].words_[10]);app.run();checks['app_neighbours']=not app.exception
app.text_area[0].input('123');app.button[0].click();app.run();checks['app_invalid_input']=not app.exception and len(app.error)>0
for file in (pkg/'src').glob('*.py'):compile(file.read_text(encoding='utf-8-sig'),str(file),'exec')
checks['source_compiles']=True
json_write(pkg/'results/verification/real_checks.json',checks);print(json.dumps(checks,indent=2))
assert unit.wasSuccessful() and all(v for v in checks.values() if isinstance(v,bool))
