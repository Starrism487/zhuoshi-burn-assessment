"""Optional hash-checked local development release; no historic-model fallback."""
from pathlib import Path
from functools import lru_cache
import hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

@lru_cache(maxsize=1)
def load():
    config=ROOT/'configs/research_release.json'
    if not config.exists():return None
    cfg=json.loads(config.read_text(encoding='utf-8'))
    if not cfg.get('enabled'):return None
    folder=(ROOT/cfg['release_directory']).resolve()
    if not folder.is_relative_to(ROOT):raise ValueError('release_path_invalid')
    manifest=json.loads((folder/'release.json').read_text(encoding='utf-8'))
    from application import online
    assert manifest['model']==online.CONFIG['model'],'release_model_mismatch'
    assert sha(online.PROMPT_PATH)==manifest['prompt_sha256'],'release_prompt_mismatch'
    assert sha(online.SCHEMA_PATH)==manifest['schema_sha256'],'release_schema_mismatch'
    assert sha(ROOT/'application/online_rules.py')==manifest['rules_sha256'],'release_rules_mismatch'
    assert manifest['temperature']==online.CONFIG['temperature'] and manifest['top_p']==online.CONFIG['top_p']
    assert sha(folder/'known_inputs.json')==manifest['known_inputs_sha256']
    return folder,manifest

def known(data):
    release=load()
    if not release:return None
    from application import online
    _,png,q=online.prepare_image(data)
    folder,manifest=release;identity=online.sha(png)
    for saved in json.loads((folder/'known_inputs.json').read_text(encoding='utf-8')):
        if saved['prepared_sha256']==identity:
            assert saved['model']==manifest['model']
            result={**saved,'quality':q,'technical_quality_passed':q['passed'],'api_calls_this_run':0}
            if manifest['selected_method'] in ['R','L']:
                # The deployed candidate does not consume visual-model features.
                # Keep those research outputs in the audit artifact, not public cards.
                result.update(visual={},predictions={},model='BiomedCLIP',visual_model_not_used=True)
            return result
    return None

def requires_api():
    release=load()
    return not release or release[1]['requires_visual_api']

def selected_prediction(vector,visual,retrieval):
    release=load()
    if not release:return None
    folder,manifest=release;method=manifest['selected_method']
    from application import online
    from application.online_rules import GRADES,feature_distribution,argmax_grade
    predictions=online.fuse(visual,retrieval) if visual else {}
    if method in ['V','F','G']:return predictions[{'V':'F0','F':'F1','G':'F2'}[method]]
    if method=='R':return retrieval['grade']
    if method=='S':
        g=visual.get('primary_grade_prediction')
        return argmax_grade(feature_distribution(visual.get('visual_features',{}),g)) if g in GRADES else '不确定'
    if method in ['L','A']:
        p=folder/'linear_model.npz';assert sha(p)==manifest['linear_model_sha256']
        values=np.asarray(vector,float)
        if method=='A':
            g=visual.get('primary_grade_prediction');signs=feature_distribution(visual.get('visual_features',{}),g);d=retrieval['distribution']
            values=np.array([float(g==k) for k in GRADES]+[signs[k] for k in GRADES]+[d[k] for k in GRADES]+[float(g in GRADES),float(visual.get('quality',{}).get('usable')=='是'),max(d.values())])
        with np.load(p,allow_pickle=False) as z:
            logits=z['coef']@((values-z['mean'])/z['scale'])+z['intercept']
            return str(z['classes'][np.argmax(logits)])
    raise ValueError('unknown_release_method')

def novel(data,*,rights_confirmed,external_consent,api_key,session_cache,library_path=None,library_sha=None,progress=None):
    from application import online
    if requires_api():
        result=online.analyze(data,rights_confirmed=rights_confirmed,external_consent=external_consent,
              api_key=api_key,session_cache=session_cache,library_path=library_path,library_sha=library_sha)
        if not load():return result
        image,_,q=online.prepare_image(data);vector=online.encode(image)
    else:
        if not rights_confirmed:raise online.AnalysisError('upload_or_external_consent_missing')
        image,png,q=online.prepare_image(data)
        if not q['passed']:raise online.AnalysisError('technical_quality_rejected')
        key=online.sha(png)+'_'+load()[1]['version']
        if key in session_cache:return {**session_cache[key],'mode':'live_session_cache','api_calls_this_run':0}
        if progress:progress('正在加载本地模型并编码图像；首次加载可能需要约一分钟…')
        vector=online.encode(image)
        if progress:progress('正在检索相似病例并计算分级候选…')
        library=online.load_library(library_path,library_sha)
        result={'mode':'local_current_model','generated_at':online.utc_now(),'input_sha256':online.sha(png),
          'visual':{},'predictions':{},'retrieval':online.retrieve(vector,library),'api_calls_this_run':0,
          'model':'BiomedCLIP','api_success':False,'schema_valid':False,'quality':q}
    folder,m=load()
    assert sha(Path(library_path) if library_path else ROOT/'private_assets/case_vectors.npz')==m['library_sha256'],'release_library_mismatch'
    result.update(selected_method=m['selected_method'],selected_grade=selected_prediction(vector,result['visual'],result['retrieval']),
        release_validated=True,version=m['version'],technical_quality_passed=q['passed'],prediction_context='full_development_fit_new_input')
    if not requires_api():session_cache[key]=result
    return result

def view(result):
    from application import online
    # Reuse established feature vocabulary, but separate display from algorithm scoring.
    base=online.public_view({k:v for k,v in result.items() if k!='release_validated'})
    g=result.get('selected_grade');quality=result.get('visual',{}).get('quality',{}).get('usable')
    technical=result.get('technical_quality_passed',False)
    usable=technical and (quality!='否' or result.get('selected_method') in ['R','L'])
    retrieved=result.get('retrieval',{}).get('grade')
    base['conflict']=base['conflict'] or (g in online.GRADES and retrieved in online.GRADES and g!=retrieved)
    grade=g if usable and g in online.GRADES else '信息不足，暂不作分级倾向判断'
    warning=('当前候选与部分分析证据存在分歧，请进行专业复核。' if base['conflict'] else
       '当前信息不足，请进一步专业评估。' if grade not in online.GRADES else
       '疑似较深创面，请及时专业评估。' if grade in ['深Ⅱ度','Ⅲ度'] else
       '研究模型的辅助分级候选，请结合专业评估理解。')
    if not result.get('visual'):warning+=' 本次未提取可见征象，不能据此认为图像医学信息充分。'
    return {**base,'grade':grade,'warning':warning,'quality_ok':usable,'status':'evidence_conflict' if base['conflict'] else 'candidate_grade' if grade in online.GRADES else 'insufficient_information'}
