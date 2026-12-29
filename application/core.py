from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from run_fusion_development import GRADES, MODEL_ID, argmax_grade, feature_distribution, normalize

VERSION = 'research-web-3.0'
MANIFEST = ROOT / 'analysis/training_screen_manifest_v4.csv'
PREDICTIONS = ROOT / 'experiments/fusion/training_development_20260824/predictions.csv'
HISTORICAL = ROOT / 'experiments/visual/training_screen_20260824_v1v2/cache/V1'
LOCAL = ROOT / 'local_app_data'
PROMPT = ROOT / 'experiments/visual/prompts/v1_strict_schema_quality_gate.md'
SCHEMA = ROOT / 'configs/visual_output_schema_v1.json'
FEATURE_NAMES = dict(zip(
    ['basal_color', 'blister_state', 'wound_texture', 'vascular_sign', 'hair_follicle_status', 'edge_characteristics', 'exudation', 'surrounding_reaction'],
    ['基底颜色', '水疱状态', '创面质地', '血管征象', '毛囊状态', '边缘特征', '渗出', '周围反应']))


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_frame(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding='utf-8-sig', dtype={'outer_fold': str})


def manifest() -> pd.DataFrame:
    frame = read_frame(MANIFEST)
    if len(frame) != 369 or frame.image_id.duplicated().any():
        raise ValueError('输入清单不完整或存在重复编号，请查看资源检查页。')
    return frame


@lru_cache(maxsize=1)
def cache_index() -> dict[str, Path]:
    result = {}
    for path in HISTORICAL.glob('*.json'):
        raw = json.loads(path.read_text(encoding='utf-8-sig'))
        if raw.get('candidate_id') == 'V1':
            result[raw['input_sha256']] = path
    return result


@lru_cache(maxsize=1)
def visual_cache_index() -> dict[str, Path]:
    result = {}
    prompt_hash = sha(PROMPT.read_bytes())
    schema_hash = sha(SCHEMA.read_bytes())
    for directory in [HISTORICAL, ROOT / 'experiments/visual/revealed_screen/cache/V1']:
        for path in directory.glob('*.json'):
            raw = json.loads(path.read_text(encoding='utf-8-sig'))
            if (raw.get('model') == 'qwen-vl-plus' and raw.get('prompt_sha256') == prompt_hash
                    and raw.get('temperature') == .15 and raw.get('top_p') == .8
                    and raw.get('output_schema_sha256', schema_hash) == schema_hash):
                result[raw['input_sha256']] = path
    return result


def prepare_image(data: bytes) -> tuple[Image.Image, bytes, dict]:
    if len(data) > 15 * 1024 * 1024:
        raise ValueError('图片超过15 MB，请在本地压缩后重试。')
    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.width * source.height > 25_000_000:
                raise ValueError('图片像素过大，请缩小至2500万像素以内。')
            source.verify()
        with Image.open(io.BytesIO(data)) as source:
            image = ImageOps.exif_transpose(source).convert('RGB')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError('文件无法解码为图片，请选择有效的JPG或PNG。') from exc
    gray = np.asarray(image.convert('L'))
    hist = np.bincount(gray.ravel(), minlength=256).astype(float)
    p = hist[hist > 0] / gray.size
    quality = {'width': image.width, 'height': image.height, 'short_side': min(image.size),
               'pixel_count': image.width * image.height, 'grayscale_std': float(gray.std()),
               'entropy_bits': float(-(p * np.log2(p)).sum()),
               'blank_fraction': float(((gray <= 5) | (gray >= 250)).mean())}
    reasons = []
    if quality['short_side'] < 56 or quality['pixel_count'] < 6000:
        reasons.append('分辨率低于冻结的工程输入门限')
    if quality['grayscale_std'] < 5 or quality['entropy_bits'] < 2.5 or quality['blank_fraction'] > .92:
        reasons.append('图片接近纯色或有效信息不足')
    quality.update(passed=not reasons, reasons=reasons)
    out = io.BytesIO()
    image.save(out, format='PNG')
    return image, out.getvalue(), quality


def resource_status() -> list[dict]:
    paths = {'369张研究输入清单': MANIFEST, '逐例F0/F1/F2结果': PREDICTIONS,
             'BiomedCLIP本地向量': ROOT / 'cache/training_screen_v4_biomedclip_embeddings.npz',
             '冻结V1提示词': PROMPT, '冻结输出结构': SCHEMA}
    return [{'资源': label, '状态': '可用' if path.is_file() else '缺失'} for label, path in paths.items()]


def get_historical(image_id: str) -> dict:
    rows = manifest()
    match = rows[rows.image_id == image_id]
    if len(match) != 1:
        raise ValueError('病例编号不在研究清单中。')
    row = match.iloc[0]
    path = cache_index().get(row.input_sha256)
    if path is None:
        raise ValueError('该输入的V1缓存缺失。')
    image_path = Path(row.input_path).resolve()
    if not image_path.is_relative_to(ROOT) or not image_path.is_file():
        raise ValueError('去标识化输入路径失效。')
    if sha(image_path.read_bytes()) != row.input_sha256:
        raise ValueError('图片哈希与清单不一致，已停止展示结果。')
    raw = json.loads(path.read_text(encoding='utf-8-sig'))
    preds = read_frame(PREDICTIONS)
    subset = preds[preds.image_id == image_id]
    if len(subset) != 3:
        raise ValueError('该输入的三种融合结果不完整。')
    base = subset.iloc[0]
    return {'version': VERSION, 'mode': '历史研究结果回放', 'image_id': image_id,
            'input_sha256': row.input_sha256, 'image_path': str(image_path),
            'reference_grade': row.dataset_provided_reference_label,
            'reference_label_source': 'dataset_provided_reference_label',
            'crop_review_status': row.crop_review_status,
            'model': raw['model'], 'prompt_sha256': raw['prompt_sha256'],
            'schema_sha256': raw['output_schema_sha256'],
            'temperature': raw['temperature'], 'top_p': raw['top_p'],
            'visual': raw.get('parsed_result') or {}, 'api_success': raw.get('transport_success', False),
            'schema_valid': raw.get('schema_valid'), 'api_calls_this_run': 0, 'cost_this_run_cny': 0,
            'historical_cost_cny': raw.get('estimated_cost_cny', 0),
            'predictions': dict(zip(subset.method, subset.prediction)),
            'retrieval': {'grade': base.retrieval_grade, 'top1_similarity': float(base.retrieval_top1_similarity),
                          'consensus': float(base.retrieval_consensus), 'neighbors': neighbor_records(base)},
            'retrieval_scope': '其他外层折，排除同proxy_group；不能保证患者级独立',
            'generated_at': datetime.now().isoformat(timespec='seconds')}


def neighbor_records(row) -> list[dict]:
    return [{'image_id': i, 'grade': g, 'similarity': float(s)} for i, g, s in zip(
        str(row.retrieval_neighbor_ids).split('|'), str(row.retrieval_neighbor_grades).split('|'),
        str(row.retrieval_neighbor_similarities).split('|')) if i != 'nan']


def load_library() -> tuple[pd.DataFrame, np.ndarray]:
    rows = manifest()
    with np.load(ROOT / 'cache/training_screen_v4_biomedclip_embeddings.npz', allow_pickle=False) as saved:
        if not np.array_equal(saved['sha256'], rows.input_sha256.to_numpy()) or str(saved['model_id'][0]) != MODEL_ID:
            raise ValueError('向量与输入清单或模型不匹配，禁止检索。')
        vectors = saved['embeddings'].astype(np.float32)
    if vectors.shape[0] != len(rows) or not np.isfinite(vectors).all():
        raise ValueError('本地向量不完整。')
    return rows, vectors


@lru_cache(maxsize=1)
def local_embedder():
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import open_clip
    import torch
    model, preprocess = open_clip.create_model_from_pretrained('hf-hub:' + MODEL_ID, device='cpu')
    model.eval()
    return model, preprocess, torch


def encode(image: Image.Image) -> np.ndarray:
    model, preprocess, torch = local_embedder()
    # Match inherited standardize_image: RGB then resize to 224x224 using LANCZOS.
    image = image.resize((224, 224), Image.Resampling.LANCZOS)
    with torch.no_grad():
        vector = model.encode_image(preprocess(image).unsqueeze(0))
        vector = vector / vector.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    result = vector.cpu().numpy()[0].astype(np.float32)
    if not np.isfinite(result).all() or np.linalg.norm(result) < .99:
        raise ValueError('图像向量计算失败。')
    return result


def parse_json_content(text: str) -> dict:
    text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text.strip())
    start, end = text.find('{'), text.rfind('}')
    result = json.loads(text[start:end + 1])
    if not isinstance(result, dict):
        raise ValueError('视觉输出不是JSON对象。')
    return result


def invoke_visual(png: bytes, *, consent: bool) -> dict:
    if not consent:
        raise ValueError('请先确认图片已去标识化且允许发送至阿里云百炼。')
    key = os.getenv('DASHSCOPE_API_KEY')
    if not key:
        raise ValueError('未读取到DASHSCOPE_API_KEY，请设置用户环境变量后重新启动。')
    import base64
    import requests
    prompt_text = PROMPT.read_text(encoding='utf-8')
    params = {'model': 'qwen-vl-plus', 'temperature': .15, 'top_p': .8,
              'prompt_sha256': sha(PROMPT.read_bytes()), 'output_schema_sha256': sha(SCHEMA.read_bytes())}
    fingerprint = sha(json.dumps({'input_sha256': sha(png), **params}, sort_keys=True).encode())
    directory = LOCAL / 'api_cache'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{fingerprint}.json'
    if path.exists():
        cached = json.loads(path.read_text(encoding='utf-8'))
        cached.update(api_calls_this_run=0, reused=True)
        return cached
    lock_path = directory / f'{fingerprint}.lock'
    try:
        descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(descriptor)
    except FileExistsError:
        raise ValueError('同一图片正在分析，已阻止重复付费请求。请稍后查看结果。')
    payload = {'model': params['model'], 'input': {'messages': [{'role': 'user', 'content': [
        {'text': prompt_text}, {'image': 'data:image/png;base64,' + base64.b64encode(png).decode()}]}]},
        'parameters': {'temperature': .15, 'top_p': .8}}
    record = {'input_sha256': sha(png), **params, 'api_calls_this_run': 1,
              'transport_success': False, 'started_at': datetime.now().isoformat(timespec='seconds')}
    session = requests.Session()
    session.trust_env = False  # User-authorized process-only proxy bypass.
    try:
        response = session.post('https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation',
                                json=payload, headers={'Authorization': 'Bearer ' + key}, timeout=(10, 90))
        body = response.json()
        record['raw_response'] = body
        if response.status_code != 200:
            record['error_code'] = body.get('code', str(response.status_code))
        else:
            record['transport_success'] = True
            content = body['output']['choices'][0]['message']['content']
            record['parsed_result'] = parse_json_content(''.join(x.get('text', '') for x in content))
    except Exception as exc:
        record['error_code'] = type(exc).__name__
    finally:
        session.close()
        # No credentials, headers or original filenames are persisted.
        serialized = json.dumps(record, ensure_ascii=False, indent=2).replace(key, '[REDACTED]')
        with path.open('x', encoding='utf-8') as handle:
            handle.write(serialized)
        lock_path.unlink(missing_ok=True)
    return record


def analyze_upload(data: bytes, consent: bool = False) -> dict:
    image, png, quality = prepare_image(data)
    if not quality['passed']:
        raise ValueError('；'.join(quality['reasons']))
    rows, vectors = load_library()
    original_hash, png_hash = sha(data), sha(png)
    matched = rows[rows.input_sha256.isin([original_hash, png_hash])]
    if not matched.empty:
        # Exact known input: replay the recorded other-fold results, never pay again.
        result = get_historical(matched.iloc[0].image_id)
        result.update(mode='上传图片匹配历史缓存', quality=quality)
        return result
    # Prepare all local dependencies before a paid call.
    vector = encode(image)
    cache = visual_cache_index()
    cache_path = cache.get(original_hash) or cache.get(png_hash)
    if cache_path:
        raw = json.loads(cache_path.read_text(encoding='utf-8-sig'))
        raw['transport_success'] = raw.get('transport_success', raw.get('success', False))
        raw['api_calls_this_run'] = 0
        raw['output_schema_sha256'] = raw.get('output_schema_sha256', sha(SCHEMA.read_bytes()))
    else:
        raw = invoke_visual(png, consent=consent)
    visual = raw.get('parsed_result') or {}
    if not raw.get('transport_success') or not visual:
        raise ValueError('视觉分析未完成（' + raw.get('error_code', '输出解析失败') + '）。响应已记录；不会自动反复重试。')
    import jsonschema
    try:
        jsonschema.validate(visual, json.loads(SCHEMA.read_text(encoding='utf-8')))
        valid = True
    except jsonschema.ValidationError:
        valid = False
    direct = visual.get('primary_grade_prediction', '不确定')
    ranked = np.argsort(-(vectors @ vector))[:5]
    kept = [(int(i), float(vectors[i] @ vector)) for i in ranked if vectors[i] @ vector >= .45]
    scores = {g: 0. for g in GRADES}
    for i, score in kept:
        scores[rows.iloc[i].dataset_provided_reference_label] += score
    distribution = normalize(scores)
    retrieved = argmax_grade(distribution) if kept else '不确定'
    signs = feature_distribution(visual.get('visual_features', {}), direct)
    fixed = argmax_grade({g: .65 * signs[g] + .35 * distribution[g] for g in GRADES}) if direct in GRADES else '不确定'
    gate = len(kept) >= 3 and kept[0][1] >= .8 and distribution.get(retrieved, 0) >= .7 and all(
        rows.iloc[i].dataset_provided_reference_label == retrieved for i, _ in kept[:2])
    gated = direct if direct in GRADES else '不确定'
    if gate:
        if direct not in GRADES:
            gated = retrieved
        elif abs(GRADES.index(direct) - GRADES.index(retrieved)) > 1:
            gated = '不确定'
        elif float(visual.get('grade_confidence') or 0) <= .75:
            gated = retrieved
    return {'version': VERSION, 'mode': '缓存视觉响应与本地检索分析' if cache_path else '实时研究分析', 'image_id': 'upload_' + png_hash[:12],
            'input_sha256': png_hash, 'quality': quality, 'reference_grade': None,
            'model': raw['model'], 'prompt_sha256': raw['prompt_sha256'],
            'schema_sha256': raw['output_schema_sha256'], 'temperature': .15, 'top_p': .8,
            'api_calls_this_run': raw['api_calls_this_run'], 'schema_valid': valid,
            'visual': visual, 'api_success': True, 'predictions': {'F0': direct, 'F1': fixed, 'F2': gated},
            'retrieval': {'grade': retrieved, 'top1_similarity': kept[0][1] if kept else None,
                          'consensus': distribution.get(retrieved, 0), 'neighbors': [
                              {'image_id': rows.iloc[i].image_id, 'grade': rows.iloc[i].dataset_provided_reference_label,
                               'similarity': score} for i, score in kept]},
            'retrieval_scope': '新输入对369张开发来源库；患者关系未知，不能称独立验证',
            'generated_at': datetime.now().isoformat(timespec='seconds')}


def report_markdown(result: dict) -> str:
    pred = result['predictions']
    lines = ['# 烧烫伤图像研究分析报告', '', f"运行模式：{result['mode']}",
             f"输入编号：{result['image_id']}", f"生成时间：{result['generated_at']}",
             f"应用版本：{result['version']}", f"视觉模型：{result['model']}", '',
             '## 等级输出', f"- F0 视觉直判：{pred.get('F0', '不确定')}",
             f"- F1 固定核心融合：{pred.get('F1', '不确定')}",
             f"- F2 冲突感知门控：{pred.get('F2', '不确定')}", '',
             '## 可见征象', str(result.get('visual', {}).get('observation_summary', '没有可用视觉摘要。'))]
    for field, label in FEATURE_NAMES.items():
        item = result.get('visual', {}).get('visual_features', {}).get(field, {})
        if isinstance(item, dict):
            lines.append(f"- {label}：{item.get('value', '缺失')}。{item.get('detail', '')}")
    lines += ['', '## 检索支持', f"检索支持等级：{result['retrieval']['grade']}", result['retrieval_scope']]
    for n in result['retrieval']['neighbors']:
        lines.append(f"- {n['image_id']}：历史标签{n['grade']}；相似度{n['similarity']:.4f}")
    if result.get('reference_grade'):
        lines += ['', f"历史参考标签：{result['reference_grade']}（数据集提供，非本次重新标注）"]
    lines += ['', '## 追溯信息', f"输入SHA-256：{result['input_sha256']}",
              f"提示词SHA-256：{result['prompt_sha256']}",
              f"本次外部调用：{result['api_calls_this_run']}次", '',
              '本报告由保存的结构化结果生成，不包含独立专家诊断或治疗建议。',
              '网页采用研究V1与图像检索核心；文本库、指南库及qwen-max未参与此处等级计算。']
    return '\n'.join(lines)
