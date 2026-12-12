"""Execute all notebook cells on local real artifacts; no Jupyter/Colab claim."""
from pathlib import Path
import os,sys,json,io,contextlib,traceback,types,base64
pkg=Path(__file__).resolve().parents[1];root=pkg.parent
os.environ.update(SANAD_PACKAGE=str(pkg),SANAD_DATA_DIR=str(root/'data_external'),SANAD_MODELS_DIR=str(root/'models_external'),SANAD_RESULTS_DIR=str(pkg/'results'),SANAD_NOTEBOOK_VERIFY='1')
ip=types.ModuleType('IPython');ip.get_ipython=lambda:None;ip.version_info=(8,0)
dm=types.ModuleType('IPython.display');active=[]
class Image:
    def __init__(self,filename):
        from PIL import Image as PILImage
        with PILImage.open(filename) as im:im.verify()
        self.filename=filename

def display(*objects,**kwargs):
    for obj in objects:
        if isinstance(obj,Image):data={'image/png':base64.b64encode(Path(obj.filename).read_bytes()).decode(),'text/plain':Path(obj.filename).name}
        elif hasattr(obj,'to_html'):data={'text/html':obj.to_html(index=True),'text/plain':str(obj)}
        else:data={'text/plain':str(obj)}
        active.append({'output_type':'display_data','metadata':{},'data':data})
dm.display=display;dm.Image=Image;sys.modules['IPython']=ip;sys.modules['IPython.display']=dm
import matplotlib
matplotlib.use('Agg')
records=[]
for path in sorted((pkg/'notebooks').glob('*.ipynb')):
    nb=json.loads(path.read_text(encoding='utf-8'));ns={'__name__':'__main__','display':display}
    record={'notebook':path.name,'executed_code_cells':0,'status':'passed','dataset':'real SANAD Akhbarona frozen 4900-article study','executor':'Local Python cells with headless display adapter; not Jupyter kernel or Google Colab'}
    for i,c in enumerate(nb['cells']):
        if c['cell_type']!='code':continue
        active=[];log=io.StringIO();error=None
        try:
            with contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):exec(compile(c['source'],f'{path.name}:cell{i}','exec'),ns)
        except Exception as exc:
            error=exc;record.update(status='failed',error=str(exc),failed_cell=i)
            active.append({'output_type':'error','ename':type(exc).__name__,'evalue':str(exc),'traceback':traceback.format_exc().splitlines()})
        if log.getvalue():active.insert(0,{'output_type':'stream','name':'stdout','text':log.getvalue()})
        c['outputs']=active;c['execution_count']=record['executed_code_cells']+1
        if error:break
        record['executed_code_cells']+=1
    nb['metadata']['local_verification']=record
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=2),encoding='utf-8')
    records.append(record);print(json.dumps(record),flush=True)
out=pkg/'results/verification';out.mkdir(exist_ok=True)
(out/'notebook_checks.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
assert all(r['status']=='passed' for r in records)
