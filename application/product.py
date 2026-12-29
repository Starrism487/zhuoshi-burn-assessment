"""V4 presentation and maintenance services. Frozen calculation code stays unchanged."""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import secrets
import sqlite3
import sys
import zipfile
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from uuid import uuid4

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from application import core

CONFIG = json.loads((ROOT / 'configs/product_v4.json').read_text(encoding='utf-8'))
DATA = ROOT / 'local_app_data/product_v4'
GRADES = ['Ⅰ度', '浅Ⅱ度', '深Ⅱ度', 'Ⅲ度']
DISCLAIMER = '医学AI辅助分析研究原型；输出仅供参考，不能替代专业评估。'
EDUCATION_NOTICE = '以下为一般性健康教育信息，不构成针对个人的诊断或治疗方案。'
EDUCATION = [
    '先脱离持续热源，保证环境安全。',
    '热烧烫伤后可尽早用流动凉水冷却受伤处，避免用冰直接接触创面。',
    '避免自行刺破水疱，保持创面清洁，不自行涂抹偏方。',
    '特殊部位、大面积、疑似较深创面、持续疼痛或发热等情况，应及时专业就医；情况紧急请联系急救。',
]
HEALTH_SOURCE = 'https://www.nhs.uk/conditions/burns-and-scalds/'
TAO = {
    '背景': '陶氏外治法是本项目合作资料中的传统外治知识背景。项目围绕历史病例资料整理与图像辅助分析开展研究。',
    '技法简介': '外治法关注体表局部处理。具体适应情况、操作和用药须由专业人员评估；本页不提供个人操作步骤或处方。',
    '传承与合作': '项目申报书记载陶氏传承与合作背景，并附合作材料。传承年限、非遗名录及疗效数据尚未逐项独立核验，本页不将其作为已证实结论。',
    '证据边界': '当前图像研究没有评价陶氏外治法的治疗效果，也未验证其知识能够提高分级性能。图像分析结果不会触发陶氏治疗推荐。',
    '资料出处': '项目电子版申报书及附件合作材料；项目留存《陶氏烧伤膏治疗不同深度的烧伤》资料。后者属于资料整理来源，不等同于疗效验证。',
}


def now():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec='seconds')


def private_dir():
    DATA.mkdir(parents=True, exist_ok=True)
    return DATA


def write_new(folder, payload, suffix='.json'):
    directory = private_dir() / folder
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (datetime.now().strftime('%Y%m%d_%H%M%S_%f_') + uuid4().hex[:12] + suffix)
    with path.open('x', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return path


def log_event(event, status='ok', **fields):
    # Deliberate whitelist: no raw exception, filename, image, key, URL or prompt.
    safe = {k: v for k, v in fields.items() if k in ['record_id', 'error_type', 'count', 'api_calls', 'duration_s', 'version', 'source']}
    return write_new('logs', {'time': now(), 'event': event, 'status': status, **safe})


def operator_token():
    configured = os.getenv('ZHUOSHI_OPERATOR_TOKEN')
    if configured:
        return configured
    path = private_dir() / 'operator_token.txt'
    try:
        with path.open('x', encoding='utf-8') as handle:
            handle.write(secrets.token_urlsafe(32))
    except FileExistsError:
        pass
    return path.read_text(encoding='utf-8').strip()


def authenticate(value):
    return bool(value) and hmac.compare_digest(value, operator_token())


def online_enabled():
    settings = sorted((DATA / 'settings').glob('*.json'))
    local = json.loads(settings[-1].read_text(encoding='utf-8'))['allow_paid_analysis'] if settings else CONFIG['allow_paid_analysis']
    return bool(local or os.getenv('ZHUOSHI_ENABLE_PAID_API') == '1')


def save_online_setting(enabled):
    if enabled and not os.getenv('DASHSCOPE_API_KEY'):
        raise ValueError('尚未读取到API密钥，无法启用新增外部分析')
    path = write_new('settings', {'created_at': now(), 'allow_paid_analysis': bool(enabled)})
    log_event('online_analysis_enabled' if enabled else 'online_analysis_disabled')
    return path


def resolve_image(stored, *, root=ROOT):
    """Relocate legacy absolute manifest paths without editing the manifest."""
    root = Path(root).resolve()
    parts = PureWindowsPath(str(stored)).parts
    if 'research_pipeline' in parts:
        parts = parts[parts.index('research_pipeline') + 1:]
    elif PureWindowsPath(str(stored)).is_absolute():
        raise ValueError('路径不属于研究工作区')
    target = root.joinpath(*parts).resolve()
    if not target.is_relative_to(root) or target == root:
        raise ValueError('路径越界')
    return target


def case_image(image_id):
    rows = core.manifest()
    subset = rows[rows.image_id == image_id]
    if len(subset) != 1:
        raise ValueError('编号不在清单中')
    row = subset.iloc[0]
    path = resolve_image(row.input_path)
    data = path.read_bytes()
    if core.sha(data) != row.input_sha256:
        raise ValueError('图像校验未通过')
    return data


def historical(image_id):
    # Reuse frozen replay logic with a relocated manifest view, in this call only.
    # No global monkey patch: parallel Streamlit sessions cannot affect each other.
    rows = core.manifest()
    row = rows[rows.image_id == image_id].iloc[0]
    case_image(image_id)
    raw_path = core.cache_index().get(row.input_sha256)
    if raw_path is None:
        raise ValueError('缓存缺失')
    raw = json.loads(raw_path.read_text(encoding='utf-8-sig'))
    subset = core.read_frame(core.PREDICTIONS)
    subset = subset[subset.image_id == image_id]
    if len(subset) != 3:
        raise ValueError('历史结果不完整')
    base = subset.iloc[0]
    return dict(version=core.VERSION, mode='历史缓存', image_id=image_id,
                input_sha256=row.input_sha256, reference_grade=row.dataset_provided_reference_label,
                generated_at=now(), model=raw['model'], prompt_sha256=raw['prompt_sha256'],
                schema_sha256=raw['output_schema_sha256'], temperature=raw['temperature'], top_p=raw['top_p'],
                visual=raw.get('parsed_result') or {}, api_success=raw.get('transport_success', False),
                schema_valid=raw.get('schema_valid'), api_calls_this_run=0, cost_this_run_cny=0,
                predictions=dict(zip(subset.method, subset.prediction)),
                retrieval={'grade': base.retrieval_grade, 'top1_similarity': float(base.retrieval_top1_similarity),
                           'consensus': float(base.retrieval_consensus), 'neighbors': core.neighbor_records(base)})


def cached_input(data):
    _, png, _ = core.prepare_image(data)
    hashes = [core.sha(data), core.sha(png)]
    rows = core.manifest()
    match = rows[rows.input_sha256.isin(hashes)]
    return match, any(h in core.visual_cache_index() for h in hashes)


def analyze(data, consent=False, paid_enabled=False):
    _, _, quality = core.prepare_image(data)
    if not quality['passed']:
        raise ValueError('图片信息不足，请更换清晰图片。')
    match, cached = cached_input(data)
    if not match.empty:
        result = historical(match.iloc[0].image_id)
        result['quality'] = quality
        return result
    if not cached and not (paid_enabled and consent):
        raise ValueError('当前仅启用本地已有结果；新图片的外部分析尚未授权。')
    return core.analyze_upload(data, consent=consent)


def preview(data, size=None):
    image, _, _ = core.prepare_image(data)
    image.thumbnail(size or (CONFIG['preview_max_width'], CONFIG['preview_max_height']))
    return image


def similarity_label(score):
    # Display buckets only, never probability or calibrated confidence.
    if score >= CONFIG['similarity_display_high']:
        return '高度相似'
    if score >= CONFIG['similarity_display_medium']:
        return '较相似'
    return '参考价值有限'


def presentation(result):
    preds = result.get('predictions', {})
    values = list(preds.values())
    valid = [v for v in values if v in GRADES]
    conflict = len(set(valid)) > 1 or len(valid) != len(values) or not valid
    visual = result.get('visual') or {}
    quality = result.get('quality', {})
    usable = (visual.get('quality') or {}).get('usable')
    quality_ok = quality.get('passed', True) and usable == '是'
    failed = not result.get('api_success', False)
    grade = preds.get('F1') if preds.get('F1') in GRADES and not failed else '信息不足'
    features = []
    schema = json.loads(core.SCHEMA.read_text(encoding='utf-8'))
    for field, label in core.FEATURE_NAMES.items():
        entry = visual.get('visual_features', {}).get(field, {})
        value = entry.get('value') if isinstance(entry, dict) else None
        ref = schema['properties']['visual_features']['properties'][field]['$ref'].split('/')[-1]
        allowed = schema['$defs'][ref]['allOf'][1]['properties']['value']['enum']
        if value in allowed and value != '不确定':
            features.append(f'{label}：{value}')
    neighbors = result.get('retrieval', {}).get('neighbors', [])
    counts = Counter(n['grade'] for n in neighbors if n.get('grade') in GRADES)
    support = max(counts.values(), default=0)
    support_grade = counts.most_common(1)[0][0] if counts else '信息不足'
    risk = conflict or not quality_ok or grade in ['信息不足', '深Ⅱ度', 'Ⅲ度'] or failed
    return {'grade': grade, 'conflict': conflict, 'quality_ok': quality_ok,
            'agreement': '不同分析模块存在分歧，建议人工复核。' if conflict else '多个分析模块结果一致。',
            'features': features, 'risk': risk,
            'support': f'找到{len(neighbors)}例历史病例参考，其中{support}例历史分级为{support_grade}。' if neighbors else '暂未找到足够相似的历史病例。',
            'risk_text': '当前信息不足或模型证据存在冲突，建议进一步专业评估。' if (conflict or not quality_ok or failed) else '疑似较深创面，建议及时专业评估。' if risk else '图像不能反映全部病情；如有高风险情况，请及时专业评估。'}


def public_report(result):
    view = presentation(result)
    return '\n'.join(['# 灼识辅助分析记录', result.get('generated_at', ''), DISCLAIMER,
                     f"综合辅助分级倾向：{view['grade']}", view['agreement'], view['support'],
                     '图像检查：' + ('可供参考' if view['quality_ok'] else '信息有限'),
                     *view['features'], view['risk_text'], '', EDUCATION_NOTICE, *EDUCATION])


@contextmanager
def database():
    db = sqlite3.connect(private_dir() / 'history.sqlite3', timeout=10)
    try:
        db.execute('CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, owner TEXT NOT NULL, time TEXT, grade TEXT, conflict INTEGER, quality TEXT, result TEXT, thumbnail BLOB)')
        yield db
        db.commit()
    finally:
        db.close()


def save_history(owner, data, result):
    record_id = uuid4().hex
    view = presentation(result)
    out = io.BytesIO()
    preview(data, (160, 120)).save(out, format='PNG')
    with database() as db:
        db.execute('INSERT INTO records VALUES (?,?,?,?,?,?,?,?)', (record_id, owner, now(), view['grade'],
                   int(view['conflict']), '可供参考' if view['quality_ok'] else '信息有限',
                   json.dumps(result, ensure_ascii=False), out.getvalue()))
    log_event('analysis_saved', record_id=record_id, api_calls=result.get('api_calls_this_run', 0))
    return record_id


def history(owner):
    with database() as db:
        db.row_factory = sqlite3.Row
        return [dict(x) for x in db.execute('SELECT * FROM records WHERE owner=? ORDER BY time DESC LIMIT ?',
                                           (owner, CONFIG['history_limit']))]


def stage_image(data, grade, consent):
    if not consent:
        raise ValueError('请确认去标识化与来源授权')
    if grade not in GRADES:
        raise ValueError('等级必须是允许的历史标签')
    _, png, quality = core.prepare_image(data)
    if not quality['passed']:
        raise ValueError('技术输入检查未通过')
    identifier = uuid4().hex
    folder = private_dir() / 'imports' / identifier
    folder.mkdir(parents=True, exist_ok=False)
    (folder / 'image.png').write_bytes(png)
    record = {'id': identifier, 'sha256': core.sha(png), 'dataset_provided_reference_label': grade,
              'quality': quality, 'created_at': now(), 'state': 'staged_only_not_in_retrieval',
              'original_name': 'not_retained', 'medical_label_confirmed': False}
    (folder / 'manifest.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    log_event('import_staged', record_id=identifier)
    return record


def stage_manifest(data):
    """Validate metadata for existing anonymous images; never apply new labels."""
    if len(data) > 2 * 1024 * 1024:
        raise ValueError('清单超过2 MB')
    import pandas as pd
    try:
        frame = pd.read_csv(io.BytesIO(data), encoding='utf-8-sig', dtype=str).fillna('')
    except (ValueError, UnicodeError):
        raise ValueError('清单必须是UTF-8编码CSV') from None
    required = {'anonymous_image_id', 'dataset_provided_reference_label', 'source_authorization', 'privacy_status'}
    if set(frame.columns) != required or frame.empty:
        raise ValueError('列名须与模板完全一致，且至少有一条记录')
    if len(frame) > 1000 or frame.anonymous_image_id.duplicated().any():
        raise ValueError('清单重复或超出1000条限制')
    known = set(core.manifest().image_id)
    if not set(frame.anonymous_image_id).issubset(known):
        raise ValueError('清单含未知匿名编号；新图片请先使用单张导入')
    if not set(frame.dataset_provided_reference_label).issubset(GRADES):
        raise ValueError('清单包含非法等级')
    if not (frame.source_authorization.eq('confirmed').all() and frame.privacy_status.eq('deidentified').all()):
        raise ValueError('授权须为confirmed，隐私状态须为deidentified')
    return write_new('imports', {'id': uuid4().hex, 'created_at': now(), 'state': 'metadata_review_only_not_applied',
                                'records': frame.to_dict('records')})


def legacy_resources():
    # Optional sibling engineering project; no unpickling or database rebuild.
    indexes = list(ROOT.parent.glob('5.*/burn_diagnosis_system/vector_stores/*/index.faiss'))
    return [{'资源': path.parent.name, '字节': path.stat().st_size, '状态': '文件存在；未反序列化',
             '当前网页判级使用': False} for path in indexes]


def draft(kind, payload):
    if kind not in ['labels', 'knowledge', 'prompts', 'model_config']:
        raise ValueError('未知草稿类型')
    path = write_new('drafts/' + kind, {'created_at': now(), 'state': 'draft_not_active', **payload})
    log_event('draft_saved_' + kind)
    return path


def list_json(folder):
    directory = private_dir() / folder
    return [json.loads(p.read_text(encoding='utf-8')) for p in sorted(directory.rglob('*.json'), reverse=True)][:500] if directory.exists() else []


def cache_inventory():
    directories = [('历史视觉缓存', core.HISTORICAL), ('已揭盲视觉缓存', ROOT / 'experiments/visual/revealed_screen/cache/V1'),
                   ('网页增量缓存', core.LOCAL / 'api_cache')]
    result = []
    for label, folder in directories:
        paths = list(folder.glob('*.json'))
        success = 0
        for path in paths:
            raw = json.loads(path.read_text(encoding='utf-8-sig'))
            success += bool(raw.get('transport_success', raw.get('success', False)))
        result.append({'缓存': label, '条目': len(paths), '成功响应': success, '字节': sum(p.stat().st_size for p in paths), '策略': '只读保留'})
    return result


def backup():
    """Operational backup only; no clinical pixels, API payload, key, historical result."""
    target = private_dir() / 'backups'
    target.mkdir(exist_ok=True)
    path = target / (datetime.now().strftime('%Y%m%d_%H%M%S_') + uuid4().hex[:8] + '.zip')
    with zipfile.ZipFile(path, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(ROOT / 'configs/product_v4.json', 'configs/product_v4.json')
        for folder in ['drafts', 'logs', 'imports', 'settings']:
            for source in (DATA / folder).rglob('*.json'):
                archive.write(source, str(source.relative_to(DATA)))
        archive.writestr('README.txt', '维护元数据备份；不含临床图像、个人历史、密钥、API响应或模型。原始研究资产应由数据负责人另行授权备份。')
    log_event('backup_created')
    return path


def frozen_check():
    manifest = ROOT / 'analysis/v4_20261031/delivery_sha256_manifest.csv'
    import pandas as pd
    frame = pd.read_csv(manifest)
    results = []
    for item in frame.to_dict('records'):
        stored = item.get('path') or item.get('file') or item.get('relative_path')
        path = resolve_image(stored)
        actual = core.sha(path.read_bytes()) if path.is_file() else None
        results.append({'文件': stored, '状态': '一致' if actual == item.get('sha256') else '缺失或已变化'})
    return results
