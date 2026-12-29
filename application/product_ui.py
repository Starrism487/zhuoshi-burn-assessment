from __future__ import annotations

import io
import json
import os
import time
from uuid import uuid4

import pandas as pd
import streamlit as st

from application import core, product as p


def shell(area):
    st.set_page_config(page_title=f'灼识 · {area}', page_icon=':material/health_and_safety:', layout='wide')
    # Only presentation dimensions. Native controls retain keyboard/accessibility support.
    st.html('''<style>
    .stMainBlockContainer {padding-top:3.8rem;padding-bottom:2rem;max-width:1440px;}
    h1 {font-size:1.85rem!important;} h2 {font-size:1.4rem!important;}
    h3 {font-size:1.1rem!important;}
    [data-testid="stImage"] img {max-height:500px;object-fit:contain;}
    @media(max-width:640px){.stMainBlockContainer{padding:3.8rem 1rem 1rem;} [data-testid="stImage"] img{max-height:320px;}}
    </style>''')
    st.sidebar.title('灼识')
    st.sidebar.caption('医学AI辅助分析原型')
    st.sidebar.caption(area)


def guard():
    if st.session_state.get('operator_verified'):
        if st.sidebar.button('退出维护会话'):
            st.session_state.clear()
            st.rerun()
        return
    st.title('授权人员入口')
    st.write('此入口包含维护或研究信息，需要本机维护口令。普通用户请使用前台。')
    with st.form('operator_login'):
        token = st.text_input('维护口令', type='password')
        submitted = st.form_submit_button('进入')
    if submitted:
        if p.authenticate(token):
            st.session_state.operator_verified = True
            st.rerun()
        else:
            st.error('口令不正确。')
    st.caption('口令可由 ZHUOSHI_OPERATOR_TOKEN 环境变量配置；未配置时在 local_app_data/product_v4/operator_token.txt 中本地生成。请勿公开维护端口。')
    st.stop()


def education():
    st.markdown((p.ROOT / 'content/health_approved.md').read_text(encoding='utf-8'))


def navigate(page):
    st.session_state.public_page = page


def result_view(result, *, gallery=True):
    view = p.presentation(result)
    st.caption('分析完成 · 研究模型输出')
    st.subheader('综合辅助分级倾向：' + view['grade'])
    st.write(view['agreement'])
    if view['risk']:
        st.warning(view['risk_text'])
    else:
        st.caption(view['risk_text'])
    st.write('**图像检查：** ' + ('可供辅助参考' if view['quality_ok'] else '信息有限，建议补充清晰图像'))
    st.caption('图像检查仅反映技术可读性与模型质量判断，不能确认创面完整性。')
    st.write('**关键可见征象**')
    st.write('；'.join(view['features'][:4]) if view['features'] else '暂未获得可靠的可见征象。')
    with st.expander('查看更多可见征象'):
        for feature in view['features'][4:]:
            st.write(feature)
        st.caption('仅为图像可见表现；触感、痛觉等不能通过照片确认。')
    st.write('**相似病例参考**')
    st.write(view['support'])
    st.caption('相似仅指图像表征接近，不能证明属于相同病情，也不构成治疗证据。')
    if gallery and result.get('retrieval', {}).get('neighbors'):
        with st.expander('查看匿名病例缩略图'):
            neighbors = result['retrieval']['neighbors'][:4]
            columns = st.columns(len(neighbors))
            for column, neighbor in zip(columns, neighbors):
                with column:
                    try:
                        st.image(p.preview(p.case_image(neighbor['image_id']), (130, 100)), width='content')
                    except (OSError, ValueError, KeyError):
                        st.caption('缩略图不可用')
                    st.caption(p.similarity_label(neighbor['similarity']) + ' · 历史分级 ' + neighbor['grade'])
            st.caption('相似程度为展示用区间，不是分级正确概率。')


def public_home():
    st.title('用清晰的图像，获得辅助分析参考')
    st.write('上传已去标识化的烧烫伤图像，查看分级倾向、可见征象与相似病例参考。')
    st.info(p.DISCLAIMER)
    with st.container(horizontal=True):
        st.button('开始图像分析', type='primary', on_click=navigate, args=('图像辅助分析',))
        st.button('了解陶氏外治法', on_click=navigate, args=('了解陶氏外治法',))
    for title, description in [('1 · 准备图像', '去除人脸、姓名、编号等可识别信息，尽量保持原始色彩与清晰度。'),
                               ('2 · 查看辅助结果', '关注图像质量、证据是否一致及风险提示，而非仅看一个分级。'),
                               ('3 · 必要时专业评估', '照片无法反映全部病情，结果不能代替专业人员现场评估。')]:
        st.subheader(title)
        st.write(description)
    with st.expander('一般健康教育'):
        education()


def public_analysis():
    st.title('图像辅助分析')
    st.caption(p.DISCLAIMER)
    left, right = st.columns([2, 3], gap='large', vertical_alignment='top')
    with left:
        upload = st.file_uploader('上传已去标识化图像', type=['jpg', 'jpeg', 'png'], help='单张不超过15 MB；请勿包含姓名、人脸、病历号或敏感部位。')
        data = upload.getvalue() if upload else None
        image = None
        quality = None
        if data:
            fingerprint = core.sha(data)
            if st.session_state.get('input_hash') != fingerprint:
                st.session_state.pop('current_result', None)
                st.session_state.input_hash = fingerprint
            try:
                image, _, quality = core.prepare_image(data)
                st.image(p.preview(data), width='content')
                st.caption(f'{image.width} × {image.height} · 预览已限制高度，保持原比例')
            except ValueError:
                st.error('图片无法读取或超过输入限制，请更换图片。')
        else:
            st.session_state.pop('current_result', None)
            st.info('选择一张清晰图像后，右侧将显示检查与分析结果。')
    with right:
        st.subheader('输入检查与分析')
        if image is None:
            st.write('等待上传图像')
            st.caption('仅用于辅助分析，请勿因本工具延误专业就医。')
            return
        if not quality['passed']:
            st.warning('图像信息不足，当前不进入分析。请更换清晰图像。')
            return
        st.caption('文件可读取，已通过基础分辨率与信息量检查。')
        match, cached = p.cached_input(data)
        cache_available = not match.empty or cached
        enabled = p.online_enabled()
        consent = False
        if not cache_available:
            if enabled:
                consent = st.checkbox('我确认图片已去标识化、具有使用授权，并同意发送至阿里云百炼进行辅助分析。')
                st.caption('本次可能产生外部服务费用；仅点击分析后发送，不自动重试。')
            else:
                st.info('本演示默认仅使用本地已有结果。新图像在线分析须由维护人员启用，并由上传者确认授权。')
        else:
            st.caption('可使用本地已有结果，本次无需发送图像至外部服务。')
        if st.button('开始辅助分析', type='primary', disabled=not (cache_available or (enabled and consent))):
            start = time.monotonic()
            with st.status('正在检查图像、分析并整理病例参考…', expanded=False) as status:
                try:
                    result = p.analyze(data, consent=consent, paid_enabled=enabled)
                    p.save_history(st.session_state.history_owner, data, result)
                    st.session_state.current_result = result
                    p.log_event('analysis_completed', duration_s=round(time.monotonic()-start, 3), api_calls=result.get('api_calls_this_run', 0))
                    status.update(label='辅助分析已完成', state='complete')
                except Exception as exc:
                    p.log_event('analysis_failed', 'error', error_type=type(exc).__name__)
                    status.update(label='本次分析未完成', state='error')
                    st.error('分析未完成。请稍后联系维护人员查看错误日志；系统未生成替代结果。')
        if st.session_state.get('current_result'):
            result = st.session_state.current_result
            result_view(result)
            with st.container(horizontal=True):
                st.download_button('保存辅助分析记录', p.public_report(result), file_name='辅助分析记录.md', mime='text/markdown')
                st.button('了解相关陶氏外治法知识', on_click=navigate, args=('了解陶氏外治法',))
    with st.expander('一般健康教育与风险提示'):
        education()


def public_history():
    st.title('历史分析记录')
    st.caption('仅显示当前浏览会话产生的记录。刷新或重连可能重置会话；需要留存时请下载记录。共享电脑上请结束会话。')
    records = p.history(st.session_state.history_owner)
    if not records:
        st.info('暂无分析记录。完成一次分析后将在此显示。')
    for record in records:
        image, summary = st.columns([1, 5])
        with image:
            st.image(record['thumbnail'], width='content')
        with summary:
            st.write(record['time'] + ' · 辅助分级倾向：' + record['grade'])
            st.caption(('存在分歧，建议复核' if record['conflict'] else '分析模块结果一致') + ' · 图像质量：' + record['quality'])
            st.download_button('下载此记录', p.public_report(json.loads(record['result'])), file_name='辅助分析记录.md', key=record['id'])
    if records and st.button('结束本次会话并隐藏记录'):
        st.session_state.clear()
        st.rerun()


def public_knowledge():
    st.markdown((p.ROOT / 'content/tao_approved.md').read_text(encoding='utf-8'))
    with st.expander('烧烫伤一般健康知识'):
        education()


def public_help():
    st.title('使用帮助')
    for title, text in [
        ('如何准备图片？', '使用清晰、色彩自然且主体完整的图像。先移除个人身份信息，避免过度裁剪或遮挡创面。'),
        ('为什么无法开始？', '可能是格式、体积、清晰度或授权条件不满足。本地演示仅能使用已有结果；新图像需维护人员启用外部服务。'),
        ('结果怎么看？', '先看输入检查，再看综合倾向与证据是否一致。出现分歧或较深倾向时，应进一步专业评估。'),
        ('相似病例意味着什么？', '仅表示图像表征接近；历史分级可能有局限，不意味着病情或处理方式相同。'),
        ('记录保存在哪里？', '保存在本机私有目录，仅当前会话可在前台查看。下载记录后请妥善保管；结束会话不会删除本机审计记录。'),
        ('系统可以提供什么？', '图像辅助分析和一般健康教育。它无法替代现场评估，也不生成个人治疗方案。')]:
        with st.expander(title):
            st.write(text)
    education()


def public_main():
    shell('用户前台')
    st.session_state.setdefault('history_owner', uuid4().hex)
    page = st.sidebar.radio('功能导航', p.CONFIG['public_pages'], key='public_page')
    pages = dict(zip(p.CONFIG['public_pages'], [public_home, public_analysis, public_history, public_knowledge, public_help]))
    pages[page]()


def maintenance_main():
    shell('系统维护后台')
    guard()
    page = st.sidebar.radio('维护导航', p.CONFIG['maintenance_pages'])
    st.title(page)
    st.caption('维护区 · 原研究资产只读；导入与变更写入独立暂存或草稿，未经审核不会进入分析。')
    if page == '系统状态':
        from application.research_release import load
        try:
            active = load()
            st.write({'当前分析版本': active[1]['version'] if active else '未启用release',
                      '当前方案': active[1]['selected_method'] if active else '在线方案',
                      '本地分析无需API': bool(active and not active[1]['requires_visual_api']),
                      '版本文件校验': '通过' if active else '未启用'})
        except Exception:
            st.error('当前分析版本校验失败；请检查release文件，前台不得回退到旧记录。')
        st.dataframe(core.resource_status(), hide_index=True)
        st.write({'网页版本': p.CONFIG['version'], '冻结引擎版本': core.VERSION,
                  'DASHSCOPE_API_KEY存在': bool(os.getenv('DASHSCOPE_API_KEY')),
                  '外部分析开关': p.online_enabled(),
                  '本地维护目录可写': os.access(p.private_dir(), os.W_OK)})
        st.info('研究与审计使用独立入口与端口；不放在用户前台，也不以论文下载代替维护功能。')
    elif page == '病例库管理':
        frame = core.manifest()[['image_id', 'dataset_provided_reference_label', 'crop_review_status']]
        query = st.text_input('按匿名编号筛选')
        if query:
            frame = frame[frame.image_id.str.contains(query, regex=False)]
        st.dataframe(frame, hide_index=True)
        st.write('待审核导入记录')
        st.dataframe(p.list_json('imports'), hide_index=True)
        st.caption('待审核记录尚未加入检索库。原图、索引与历史标签保持只读。')
    elif page == '标签管理':
        st.dataframe(core.manifest().dataset_provided_reference_label.value_counts().rename_axis('历史等级').reset_index(name='图片数'), hide_index=True)
        with st.form('label_draft'):
            image_id = st.selectbox('待复核图像', core.manifest().image_id.tolist())
            note = st.text_area('复核事项说明（仅登记问题，不填写替代医学标签）', max_chars=1000)
            if st.form_submit_button('登记标签复核事项') and note.strip():
                p.draft('labels', {'image_id': image_id, 'review_note': note.strip()})
                st.success('已登记，历史标签未修改。')
        st.dataframe(p.list_json('drafts/labels'), hide_index=True)
    elif page == '图像与数据导入':
        st.write('校验单张图像并保存到隔离暂存区。原文件名不保留，图片会移除元数据。')
        with st.form('import_image'):
            upload = st.file_uploader('待导入图像', type=['png', 'jpg', 'jpeg'])
            grade = st.selectbox('来源资料中的历史标签', p.GRADES, index=None, placeholder='请明确选择来源资料中的等级')
            consent = st.checkbox('已去标识化，具有来源和使用授权；输入标签来自现有资料')
            if st.form_submit_button('校验并暂存'):
                try:
                    if not upload:
                        raise ValueError('请选择图像')
                    result = p.stage_image(upload.getvalue(), grade, consent)
                    st.success('已暂存：' + result['id'] + '。未进入分析与检索库。')
                except ValueError as exc:
                    st.error(str(exc))
        st.download_button('下载数据导入清单模板', 'anonymous_image_id,dataset_provided_reference_label,source_authorization,privacy_status\n', file_name='import_manifest_template.csv')
        with st.form('import_manifest'):
            st.caption('已有匿名编号的清单可另行暂存待审核，不修改历史标签。授权填写confirmed，隐私状态填写deidentified。')
            upload_csv = st.file_uploader('UTF-8数据清单', type=['csv'])
            if st.form_submit_button('校验并暂存数据清单'):
                try:
                    if upload_csv is None:
                        raise ValueError('请选择CSV清单')
                    p.stage_manifest(upload_csv.getvalue())
                    st.success('数据清单已校验并暂存，未应用至原库。')
                except ValueError as exc:
                    st.error(str(exc))
    elif page == '知识库管理':
        st.json(p.TAO)
        st.json(json.loads((p.ROOT / 'configs/knowledge_sources.json').read_text(encoding='utf-8')))
        st.caption('前台文案来自已审核独立内容文件；完整URL、核验日期与版本只在此维护。')
        sources = list(p.ROOT.parent.glob('3.*/clinical_standard/*.pdf'))
        st.dataframe([{'项目留存资料': path.name, '字节': path.stat().st_size, '状态': '来源资料；不是疗效验证'} for path in sources], hide_index=True)
        st.caption('前台仅发布已核实的固定科普内容。新内容先保存草稿，不自动发布。')
        with st.form('knowledge_draft'):
            title = st.text_input('资料标题', max_chars=150)
            source = st.text_input('来源与核验依据', max_chars=500)
            body = st.text_area('待审核科普内容', max_chars=5000)
            if st.form_submit_button('保存知识草稿') and title and source and body:
                p.draft('knowledge', {'title': title, 'source': source, 'body': body})
                st.success('已保存，未经内容审核不会发布。')
        st.dataframe(p.list_json('drafts/knowledge'), hide_index=True)
    elif page == '模型与API配置':
        from application.research_release import requires_api
        if not requires_api():
            st.info('当前release使用本地编码与分类器；以下为备用在线服务配置，不参与当前本地分析，无需启用或填写密钥。')
        from application import online
        st.write({'独立在线模型':online.CONFIG['model'],'在线产品版本':online.CONFIG['version'],
                  '历史冻结模型':'qwen-vl-plus','论文实验': '未因在线模型变化而修改'})
        st.write({'历史回放视觉模型': 'qwen-vl-plus', 'temperature': .15, 'top_p': .8,
                  '密钥来源': 'DASHSCOPE_API_KEY 环境变量', '密钥存在': bool(os.getenv('DASHSCOPE_API_KEY'))})
        st.info('此页不显示密钥内容。启用后，新图片仍须由上传者确认去标识化与外发授权；已有缓存优先复用。')
        with st.form('online_setting'):
            enabled = st.checkbox('允许前台对用户确认授权的新图像调用外部分析', value=p.online_enabled(), disabled=not bool(os.getenv('DASHSCOPE_API_KEY')))
            st.caption('保存只改变服务开关，不改变模型或诊断算法，不立即调用API。环境变量ZHUOSHI_ENABLE_PAID_API=1为启动级强制启用，停用时需移除并重启。')
            if st.form_submit_button('保存服务开关'):
                try:
                    p.save_online_setting(enabled)
                    st.success('已保存。前台下次操作即读取新设置。')
                except ValueError:
                    st.error('密钥不存在，无法启用。请设置环境变量后重启。')
        with st.form('model_config_draft'):
            model = st.text_input('候选模型版本', value=online.CONFIG['model'], max_chars=150)
            reason = st.text_area('变更原因与验证计划', max_chars=2000)
            if st.form_submit_button('保存配置变更申请') and reason:
                p.draft('model_config', {'model': model, 'reason': reason})
                st.success('已记录，当前模型和算法未改变。')
        st.dataframe(p.list_json('drafts/model_config'), hide_index=True)
    elif page == '提示词版本':
        st.write({'当前提示词SHA-256': core.sha(core.PROMPT.read_bytes()), '输出结构SHA-256': core.sha(core.SCHEMA.read_bytes())})
        with st.expander('查看当前冻结提示词'):
            st.code(core.PROMPT.read_text(encoding='utf-8'), language='markdown')
        with st.form('prompt_draft'):
            text = st.text_area('新版本草稿', max_chars=20000)
            reason = st.text_input('修改原因', max_chars=500)
            if st.form_submit_button('保存新版本草稿') and text and reason:
                p.draft('prompts', {'text': text, 'reason': reason, 'sha256': core.sha(text.encode())})
                st.success('草稿已保存，冻结提示词未改动。')
        st.dataframe(p.list_json('drafts/prompts'), hide_index=True)
    elif page == '检索库状态':
        st.write('当前网页分析使用本地病例图像向量；文本与指南属于原完整工程，不进入当前固定核心判级。')
        st.dataframe(core.resource_status(), hide_index=True)
        st.dataframe(p.legacy_resources(), hide_index=True)
        if st.button('离线校验图像检索库'):
            rows, vectors = core.load_library()
            st.success(f'向量 {vectors.shape[0]} 条 × {vectors.shape[1]} 维；与清单哈希顺序、模型标识匹配。')
            st.write({'模型': core.MODEL_ID, '输入数': len(rows), '检索策略': '历史回放保留其他折排除规则；新输入使用369张开发来源库'})
        st.caption('不执行pickle反序列化，不自动重建任何旧索引。')
    elif page in ['系统运行日志', '错误日志']:
        logs = p.list_json('logs')
        if page == '错误日志':
            logs = [x for x in logs if x['status'] == 'error']
        st.dataframe(logs, hide_index=True)
        st.download_button('导出当前日志', json.dumps(logs, ensure_ascii=False, indent=2), file_name='operation_logs.json')
    elif page == '缓存管理':
        st.dataframe(p.cache_inventory(), hide_index=True)
        st.download_button('导出缓存盘点', pd.DataFrame(p.cache_inventory()).to_csv(index=False).encode('utf-8-sig'), file_name='cache_inventory.csv')
        st.caption('不提供一键删除历史缓存。失败响应也保留；同输入、模型、提示词和参数优先复用已有缓存。')
    elif page == '数据备份':
        st.write('创建新的维护元数据备份：包含配置、维护草稿、导入清单与脱敏运行日志。')
        st.caption('不包含临床图片、个人历史、密钥、模型、API原始响应或论文结果。完整研究资产请按授权流程单独备份。')
        if st.button('创建维护备份'):
            path = p.backup()
            st.session_state.backup_path = str(path)
            st.success('已生成独立备份，未覆盖旧文件。')
        if st.session_state.get('backup_path'):
            from pathlib import Path
            path = Path(st.session_state.backup_path)
            st.download_button('下载维护备份', path.read_bytes(), file_name=path.name)


def audit_main():
    shell('研究与审计')
    guard()
    page = st.sidebar.radio('审计导航', p.CONFIG['audit_pages'])
    st.title(page)
    st.caption('内部开发技术评价 · 图片数量不代表患者数量 · 本页不调用API、不运行锁定测试。')
    if page == '研究快照':
        release_config=p.ROOT/'configs/research_release.json'
        if release_config.exists():
            from application.research_release import load
            active=load()
            if active:
                st.subheader('当前研究与产品版本')
                st.json(active[1])
                st.caption('当前版本与下面的旧模型历史快照分别保存；模型选择属于内部开发，不是独立临床验证。')
        st.write({'网页版本': p.CONFIG['version'], '计算引擎': core.VERSION, '主分析图像数': len(core.manifest()),
                  '患者关系': '未知；proxy_group不能替代患者ID', '研究定位': '图像级内部技术评价', '独立锁定测试': '尚无真实新增测试证据'})
        st.write({'视觉模型': 'qwen-vl-plus', 'prompt_sha256': core.sha(core.PROMPT.read_bytes()), 'schema_sha256': core.sha(core.SCHEMA.read_bytes()),
                  '历史快照日期': '2026-08-24', '论文V4离线核验日期': '2026-10-31'})
        st.json(json.loads((p.ROOT / 'analysis/v4_20261031/final_audit.json').read_text(encoding='utf-8')))
        registry = p.ROOT / 'experiment_registry.csv'
        if registry.exists():
            with st.expander('实验登记表'):
                st.dataframe(pd.read_csv(registry), hide_index=True)
    elif page == '实验与指标':
        current=p.ROOT/'revisions/20261113/evaluation_current/summary.csv'
        if current.exists():
            st.subheader('本轮当前模型评价')
            st.dataframe(pd.read_csv(current),hide_index=True)
            st.caption('V视觉；S规则；R检索；L简单监督基线；F固定融合；G原门控；A唯一学习融合候选。全部为开发评价。')
        st.subheader('旧模型历史比较')
        summary = core.read_frame(p.ROOT / 'results/revision_20261031/component_summary.csv')
        population = st.selectbox('分析人群', summary.population.unique())
        frame = summary[summary.population == population]
        st.dataframe(frame, hide_index=True)
        st.bar_chart(frame.set_index('method')[['macro_f1', 'balanced_accuracy']])
        st.caption('B0多数类；F0视觉直判；S0结构化规则；R0图像检索；F1固定核心融合；F2冲突感知门控。以上是保存结果，不是新测试。')
    elif page == '逐例追溯':
        image_id = st.selectbox('匿名图像编号', core.manifest().image_id.tolist())
        result = p.historical(image_id)
        st.json(result)
        st.download_button('导出逐例审计记录', json.dumps(result, ensure_ascii=False, indent=2), file_name=image_id + '_audit.json')
        with st.expander('查看授权去标识化图像'):
            st.image(p.preview(p.case_image(image_id)), width='content')
        with st.expander('六组件逐例结果'):
            frame = core.read_frame(p.ROOT / 'results/revision_20261031/component_predictions.csv')
            st.dataframe(frame[frame.image_id == image_id], hide_index=True)
    elif page == '冻结文件核验':
        st.write('仅重算已有交付清单的文件哈希，不运行API或改变实验结果。')
        if st.button('检查冻结文件一致性'):
            checks = p.frozen_check()
            st.dataframe(checks, hide_index=True)
            if all(x['状态'] == '一致' for x in checks):
                st.success(f'{len(checks)}项全部一致。')
            else:
                st.error('存在变化或缺失，请暂停依赖这些结果的新结论并核对。')
    elif page == '研究资料索引':
        entries = [('冻结实验协议', 'docs/frozen_study_protocol.md'), ('论文V4交付索引', 'docs/v4_delivery_index.md'),
                   ('新增统计分析', 'docs/v4_experiments_and_statistics.md'), ('项目负责人理解手册', 'docs/项目负责人理解手册.md'),
                   ('基线冻结', 'docs/baseline_freeze.md'), ('实验登记表', 'experiment_registry.csv')]
        st.dataframe([{'资料': label, '相对路径': relative, '状态': '可用' if (p.ROOT / relative).exists() else '未找到'} for label, relative in entries], hide_index=True)
        label, relative = st.selectbox('选择资料', entries, format_func=lambda x: x[0])
        path = p.ROOT / relative
        if path.is_file():
            st.download_button('下载内部研究资料', path.read_bytes(), file_name=path.name)
