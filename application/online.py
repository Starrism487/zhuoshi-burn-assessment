"""Independent online inference; never writes into research results or image caches."""
from __future__ import annotations

import base64
import io
import json
import os
import re
import threading
import tempfile
import time
from collections import Counter, deque
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import jsonschema
import numpy as np
import requests
from PIL import Image

from application.online_image import prepare_image, sha
from application.online_rules import GRADES, argmax_grade, feature_distribution, normalize

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / 'configs/online_product.json').read_text(encoding='utf-8'))
SCHEMA_PATH = ROOT / 'configs/visual_output_schema_v1.json'
PROMPT_PATH = ROOT / 'experiments/visual/prompts/v1_strict_schema_quality_gate.md'
MODEL_ID = 'microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
API_URL = 'https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation'
ERROR_MESSAGE = '本次分析未能完成，请稍后重试或寻求专业评估。'
_budget_lock = threading.Lock()
_embedding_lock = threading.Lock()
_attempts = deque()


class AnalysisError(Exception):
    def __init__(self, code, *, calls=0, usage=None, provider_code=None):
        super().__init__(ERROR_MESSAGE)
        self.code, self.calls, self.usage = code, calls, usage or {}
        self.provider_code = provider_code if provider_code and re.fullmatch(r'[A-Za-z0-9_.]{1,80}',provider_code) else None


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def fingerprint(data):
    return sha(json.dumps({'image': sha(data), 'model': CONFIG['model'], 'prompt': sha(PROMPT_PATH.read_bytes()),
                           'schema': sha(SCHEMA_PATH.read_bytes()), 'parameters': CONFIG}, sort_keys=True).encode())


def reserve_call(limit=None):
    limit = int(limit or CONFIG['process_daily_max_calls'])
    with _budget_lock:
        now = time.monotonic()
        while _attempts and _attempts[0] <= now - 86400:
            _attempts.popleft()
        if len(_attempts) >= limit:
            raise AnalysisError('daily_capacity_reached')
        _attempts.append(now)


@lru_cache(maxsize=2)
def load_library(path_string=None, expected_hash=None):
    path = Path(path_string) if path_string else ROOT / 'private_assets/case_vectors.npz'
    if not path.is_file():
        raise AnalysisError('case_library_missing')
    raw = path.read_bytes()
    if expected_hash and sha(raw) != expected_hash:
        raise AnalysisError('case_library_hash_mismatch')
    try:
        with np.load(io.BytesIO(raw), allow_pickle=False) as saved:
            if set(saved.files) != {'embeddings','labels','model_id','version'} or str(saved['model_id'][0]) != MODEL_ID:
                raise AnalysisError('case_library_incompatible')
            vectors = saved['embeddings'].astype(np.float32)
            labels = saved['labels'].astype(str)
            version = str(saved['version'][0])
    except (ValueError, KeyError, OSError):
        raise AnalysisError('case_library_invalid') from None
    if (vectors.ndim != 2 or vectors.shape[1] != 512 or len(vectors) != len(labels)
            or not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)
            or not set(labels).issubset(GRADES)):
        raise AnalysisError('case_library_invalid')
    return vectors, labels, version


@lru_cache(maxsize=1)
def embedder():
    allow_download = os.getenv('ZHUOSHI_ALLOW_MODEL_DOWNLOAD', '').lower() in ['1','true']
    os.environ['HF_HUB_OFFLINE'] = '0' if allow_download else '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '0' if allow_download else '1'
    import open_clip
    import torch
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if os.getenv('ZHUOSHI_EMBEDDER_MODE', 'vision_only') == 'full':
        model, preprocess = open_clip.create_model_from_pretrained('hf-hub:' + MODEL_ID, device='cpu')
        model.eval()
        return model, preprocess, torch
    # Load the *same* visual tower and weights; unused text weights stay mmap-backed.
    # This is a resource adaptation, not a replacement embedding model.
    from huggingface_hub import hf_hub_download
    from open_clip.model import CLIPVisionCfg, _build_vision_tower
    from open_clip.transform import PreprocessCfg, image_transform_v2
    from types import SimpleNamespace
    revision = CONFIG.get('model_revision')
    config_path = hf_hub_download(MODEL_ID, 'open_clip_config.json', revision=revision, local_files_only=not allow_download)
    weights_path = hf_hub_download(MODEL_ID, 'open_clip_pytorch_model.bin', revision=revision, local_files_only=not allow_download)
    specification = json.loads(Path(config_path).read_text(encoding='utf-8'))
    visual = _build_vision_tower(specification['model_cfg']['embed_dim'], CLIPVisionCfg(**specification['model_cfg']['vision_cfg']))
    weights = torch.load(weights_path, map_location='cpu', weights_only=True, mmap=True)
    if 'state_dict' in weights:
        weights = weights['state_dict']
    visual.load_state_dict({k.removeprefix('visual.'):v for k,v in weights.items() if k.startswith('visual.')}, strict=True)
    visual.eval()
    preprocess = image_transform_v2(PreprocessCfg(size=visual.image_size, **specification['preprocess_cfg']), is_train=False)
    return SimpleNamespace(encode_image=visual), preprocess, torch


def encode(image):
    try:
        with _embedding_lock:
            model, preprocess, torch = embedder()
            image = image.resize((224, 224), Image.Resampling.LANCZOS)
            with torch.inference_mode():
                vector = model.encode_image(preprocess(image).unsqueeze(0))
                vector = vector / vector.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            result = vector.cpu().numpy()[0].astype(np.float32)
        if result.shape != (512,) or not np.isfinite(result).all() or np.linalg.norm(result) < .99:
            raise AnalysisError('embedding_invalid')
        return result
    except AnalysisError:
        raise
    except Exception:
        raise AnalysisError('embedding_unavailable') from None


def parse_response(body):
    try:
        content = body['output']['choices'][0]['message']['content']
        text = ''.join(x.get('text', '') for x in content)
        text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text.strip())
        parsed = json.loads(text[text.find('{'):text.rfind('}') + 1])
        jsonschema.validate(parsed, json.loads(SCHEMA_PATH.read_text(encoding='utf-8')))
        return parsed
    except (ValueError, TypeError, KeyError, IndexError, jsonschema.ValidationError):
        raise AnalysisError('invalid_structured_response', calls=1, usage=body.get('usage', {})) from None


def invoke_visual(png, api_key, *, timeout=(10, 90), daily_limit=None):
    if not api_key:
        raise AnalysisError('api_key_missing')
    reserve_call(daily_limit)
    attempted = False
    try:
        # Historical successful runs use the SDK local-file upload path. Legacy
        # qwen-vl-plus endpoints may reject inline data URIs. Temporary pixels are
        # private, deleted on success/failure, and never enter project image caches.
        from dashscope import MultiModalConversation
        with tempfile.TemporaryDirectory(prefix='zhuoshi_upload_') as directory:
            path = Path(directory) / 'input.png'
            path.write_bytes(png)
            messages = [{'role':'user','content':[{'text':PROMPT_PATH.read_text(encoding='utf-8')},
                                                 {'image':path.as_uri()}]}]
            uploaded = MultiModalConversation._preprocess_messages(CONFIG['model'], messages, api_key)
            if not uploaded:
                raise AnalysisError('api_upload_failed')
            payload = {'model':CONFIG['model'],'input':{'messages':messages},
                       'parameters':{'temperature':CONFIG['temperature'],'top_p':CONFIG['top_p'],'result_format':'message',
                                     'enable_thinking':False,'max_tokens':2048}}
            with requests.Session() as client:
                client.trust_env = False
                attempted = True
                response = client.post(API_URL, json=payload, headers={'Authorization':'Bearer '+api_key,
                    'X-DashScope-OssResourceResolve':'enable'}, timeout=timeout)
                body = response.json()
        if not isinstance(body, dict):
            raise AnalysisError('invalid_structured_response', calls=1)
        if response.status_code != 200:
            code = str(body.get('code', ''))
            import logging
            detail = str(body.get('message', '')).replace(api_key, '[REDACTED]')
            detail = re.sub(r'sk-[A-Za-z0-9]+|https?://\S+|data:image/\S+', '[REDACTED]', detail)
            detail = re.sub(r'[A-Za-z0-9+/=]{80,}', '[REDACTED]', detail)[:500]
            logging.getLogger('zhuoshi.online').warning(json.dumps({'event':'provider_request_rejected',
                'status':response.status_code,'code':code if re.fullmatch(r'[A-Za-z0-9_.]{1,80}',code) else 'unrecognized',
                'detail':detail}, ensure_ascii=False))
            safety = any(x in code.lower().replace('_','') for x in ['inappropriate','safety','contentfilter','datainspection'])
            raise AnalysisError('api_safety_rejection' if safety else 'api_http_failure', calls=1, provider_code=code)
        parsed = parse_response(body)
        # Raw model text is not a public report and is never persisted by this module.
        return {'parsed': parsed, 'usage': body.get('usage', {}), 'request_id': body.get('request_id'), 'calls': 1}
    except AnalysisError:
        raise
    except requests.Timeout:
        raise AnalysisError('api_timeout' if attempted else 'api_upload_timeout', calls=int(attempted)) from None
    except Exception:
        raise AnalysisError('api_transport_or_json_failure' if attempted else 'api_upload_failed', calls=int(attempted)) from None


def retrieve(vector, library):
    vectors, labels, version = library
    sims = vectors @ vector
    indices = np.argsort(-sims)[:CONFIG['top_k']]
    kept = [int(i) for i in indices if sims[i] >= CONFIG['minimum_similarity']]
    scores = {g: 0. for g in GRADES}
    for i in kept:
        scores[labels[i]] += float(sims[i])
    distribution = normalize(scores)
    neighbors = [{'case_id': f'case_{i+1:04d}', 'grade': str(labels[i]), 'similarity': float(sims[i])} for i in kept]
    return {'grade': argmax_grade(distribution) if kept else '不确定', 'distribution': distribution,
            'neighbors': neighbors, 'library_version': version}


def fuse(visual, retrieval):
    direct = visual['primary_grade_prediction']
    distribution = retrieval['distribution']
    signs = feature_distribution(visual['visual_features'], direct)
    fixed = argmax_grade({g: CONFIG['rule_weight'] * signs[g] + CONFIG['image_weight'] * distribution[g] for g in GRADES}) if direct in GRADES else '不确定'
    neighbors = retrieval['neighbors']
    retrieved = retrieval['grade']
    gate = (len(neighbors) >= 3 and neighbors[0]['similarity'] >= .8 and distribution.get(retrieved, 0) >= .7
            and all(n['grade'] == retrieved for n in neighbors[:2]))
    gated = direct if direct in GRADES else '不确定'
    if gate:
        if direct not in GRADES:
            gated = retrieved
        elif abs(GRADES.index(direct)-GRADES.index(retrieved)) > 1:
            gated = '不确定'
        elif float(visual.get('grade_confidence') or 0) <= .75:
            gated = retrieved
    return {'F0': direct, 'F1': fixed, 'F2': gated}


def analyze(data, *, rights_confirmed, external_consent, api_key, session_cache, library_path=None, library_sha=None, daily_limit=None):
    if not rights_confirmed or not external_consent:
        raise AnalysisError('upload_or_external_consent_missing')
    try:
        image, png, quality = prepare_image(data)
    except (ValueError, OSError):
        raise AnalysisError('invalid_image') from None
    if not quality['passed']:
        raise AnalysisError('technical_quality_rejected')
    key = fingerprint(png)
    if key in session_cache:
        return {**session_cache[key], 'mode': 'live_session_cache', 'api_calls_this_run': 0}
    if not api_key:
        raise AnalysisError('api_key_missing')
    start = time.monotonic()
    library = load_library(str(library_path) if library_path else None, library_sha)
    # Preflight offline model and query vector before spending API fees.
    vector_start = time.monotonic()
    vector = encode(image)
    embedding_seconds = time.monotonic()-vector_start
    raw = invoke_visual(png, api_key, daily_limit=daily_limit)
    visual = raw['parsed']
    retrieval = retrieve(vector, library)
    predictions = fuse(visual, retrieval)
    result = {'mode': 'online_new_input', 'version': CONFIG['version'], 'generated_at': utc_now(),
        'image_id': 'session_' + sha(png)[:12], 'input_sha256': sha(png), 'quality': quality,
        'visual': visual, 'predictions': predictions, 'retrieval': retrieval,
        'api_success': True, 'schema_valid': True, 'api_calls_this_run': raw['calls'],
        'model': CONFIG['model'], 'prompt_sha256': sha(PROMPT_PATH.read_bytes()), 'schema_sha256': sha(SCHEMA_PATH.read_bytes()),
        'parameters': {'temperature': CONFIG['temperature'], 'top_p': CONFIG['top_p'],'enable_thinking':False,'max_tokens':2048},
        'usage': raw['usage'], 'request_id': raw['request_id'],
        'embedding_dimension': len(vector), 'embedding_seconds': embedding_seconds, 'elapsed_seconds': time.monotonic()-start,
        'retention': 'session_memory_only'}
    session_cache[key] = result
    # Operational receipt excludes image/hash, filename, grades, raw text and credentials.
    import logging
    logging.getLogger('zhuoshi.online').warning(json.dumps({'event':'online_inference_completed',
        'mode':result['mode'], 'model':result['model'], 'request_id':result['request_id'], 'api_calls':raw['calls'],
        'embedding_dimension':len(vector), 'retrieved_cases':len(retrieval['neighbors']),
        'library_version':retrieval['library_version'], 'usage':result['usage'],
        'embedding_seconds':embedding_seconds, 'elapsed_seconds':result['elapsed_seconds']}))
    return result


FEATURE_NAMES = dict(zip(['basal_color','blister_state','wound_texture','vascular_sign','hair_follicle_status','edge_characteristics','exudation','surrounding_reaction'],
                         ['基底颜色','水疱状态','创面表面外观','血管样表现','毛囊外观','边缘表现','渗出外观','周围皮肤']))


def public_view(result):
    if result.get('release_validated'):
        from application.research_release import view
        return view(result)
    visual = result.get('visual') or {}
    preds = result.get('predictions') or {}
    retrieval = result.get('retrieval') or {}
    direct = preds.get('F0')
    retrieved = retrieval.get('grade')
    valid = [x for x in preds.values() if x in GRADES]
    conflict = len(set(valid)) > 1 or (retrieved in GRADES and direct in GRADES and direct != retrieved)
    usable = visual.get('quality', {}).get('usable') == '是'
    grade = preds.get('F1') if usable and not conflict and preds.get('F1') in GRADES else '信息不足，暂不作分级倾向判断'
    features = []
    schema = json.loads(SCHEMA_PATH.read_text(encoding='utf-8'))
    for field, name in FEATURE_NAMES.items():
        item = visual.get('visual_features', {}).get(field) or {}
        ref = schema['properties']['visual_features']['properties'][field]['$ref'].split('/')[-1]
        allowed = schema['$defs'][ref]['allOf'][1]['properties']['value']['enum']
        value = item.get('value') if isinstance(item, dict) else None
        if field == 'wound_texture':
            value = {'柔软湿润':'表面呈湿润外观','湿韧':None,'皮革样':'表面呈皮革样外观','焦痂':'可见焦痂样外观'}.get(value)
        elif value not in allowed or value == '不确定':
            value = None
        if value:
            features.append(f'{name}：{value}')
    neighbors = retrieval.get('neighbors', [])
    counts = Counter(n['grade'] for n in neighbors if n.get('grade') in GRADES)
    maximum = max(counts.values(), default=0)
    support = f'找到{len(neighbors)}例历史病例参考，其中{maximum}例的历史分级一致。' if neighbors else '暂未找到足够相似的历史病例。'
    warning = ('不同分析模块的结果存在分歧，建议进行专业人工评估。' if conflict else
               '当前信息不足，建议进一步专业评估。' if not usable or grade not in GRADES else
               '疑似较深创面，建议及时专业评估。' if grade in ['深Ⅱ度','Ⅲ度'] else
               '仅供研究和健康信息参考，不能替代专业医疗评估。')
    return {'grade': grade, 'conflict': conflict, 'quality_ok': usable, 'features': features, 'support': support, 'warning': warning}


def public_report(result):
    view = public_view(result)
    origin = ('当前版本已有分析记录' if result.get('mode')=='current_version_replay' else
              '已有历史分析记录' if result.get('mode','').startswith('historical') else
              '当前版本本地分析' if result.get('mode')=='local_current_model' else
              '当前会话已有本地分析记录' if result.get('mode')=='live_session_cache' and result.get('selected_method') in ['L','R'] else '当前会话的在线分析')
    return '\n'.join(['# 灼识辅助分析记录', result['generated_at'], '结果来源：'+origin, '仅供研究和健康信息参考，不能替代专业医疗评估。',
                     '辅助分级倾向：'+view['grade'], *view['features'], view['support'], view['warning'], '',
                     (ROOT / 'content/health_approved.md').read_text(encoding='utf-8')])
