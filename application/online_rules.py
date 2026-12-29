"""Frozen pure rules copied without changes; see online_asset_provenance.json."""
from typing import Any
GRADES = ["浅Ⅱ度", "深Ⅱ度", "Ⅲ度"]
GRADE_RANK = {g:i for i,g in enumerate(GRADES)}

def normalize(scores: dict[str, float]) -> dict[str, float]:
    clean = {grade: max(0.0, float(scores.get(grade, 0.0))) for grade in GRADES}
    total = sum(clean.values())
    return {grade: clean[grade] / total for grade in GRADES} if total > 0 else {grade: 0.0 for grade in GRADES}

def argmax_grade(scores: dict[str, float]) -> str:
    return max(GRADES, key=lambda grade: (scores.get(grade, 0.0), GRADE_RANK[grade]))

def match_token(value: str, tokens: list[str]) -> bool:
    return any(token and token in value for token in tokens)

def feature_distribution(features: dict[str, Any], primary_grade: str) -> dict[str, float]:
    scores = {grade: 0.0 for grade in GRADES}
    core_hits = {grade: 0 for grade in GRADES}
    primary_rules = {
        "basal_color": {"浅Ⅱ度": ["鲜红"], "深Ⅱ度": ["红白相间"], "Ⅲ度": ["苍白", "蜡黄", "焦黄", "炭化"]},
        "blister_state": {"浅Ⅱ度": ["大水疱薄壁"], "深Ⅱ度": ["小水疱厚壁", "疱壁剥脱"], "Ⅲ度": ["无水疱"]},
        "wound_texture": {"浅Ⅱ度": ["柔软湿润"], "深Ⅱ度": ["湿韧"], "Ⅲ度": ["皮革样", "焦痂"]},
    }
    secondary_rules = {
        "vascular_sign": {"浅Ⅱ度": ["点状充血"], "Ⅲ度": ["栓塞血管", "无可见血管"]},
        "hair_follicle_status": {"浅Ⅱ度": ["清晰"], "深Ⅱ度": ["模糊"], "Ⅲ度": ["消失"]},
        "edge_characteristics": {"深Ⅱ度": ["移行模糊"], "Ⅲ度": ["潜行"]},
        "exudation": {"浅Ⅱ度": ["多量浆液"], "深Ⅱ度": ["少量黏稠"], "Ⅲ度": ["干燥无渗出"]},
        "surrounding_reaction": {"浅Ⅱ度": ["红肿明显", "轻度反应"]},
    }
    pweight = {"basal_color": 1.45, "blister_state": 1.30, "wound_texture": 1.20}
    sweight = {"vascular_sign": 0.38, "hair_follicle_status": 0.34, "edge_characteristics": 0.28, "exudation": 0.30, "surrounding_reaction": 0.16}
    calibration = {"浅Ⅱ度": 1.05, "深Ⅱ度": 1.00, "Ⅲ度": 0.92}

    def value(field: str) -> str:
        item = features.get(field, {}) if isinstance(features, dict) else {}
        raw = str(item.get("value", "")).strip() if isinstance(item, dict) else ""
        return "" if raw in {"", "不确定", "未知", "无法判断"} else raw

    for field, rules in primary_rules.items():
        raw = value(field)
        for grade, tokens in rules.items():
            if raw and match_token(raw, tokens):
                scores[grade] += pweight[field] * calibration[grade]
                core_hits[grade] += 1
                break
    for field, rules in secondary_rules.items():
        raw = value(field)
        for grade, tokens in rules.items():
            if not raw or not match_token(raw, tokens):
                continue
            allow = grade == "浅Ⅱ度" or (grade == "深Ⅱ度" and core_hits["深Ⅱ度"] >= 1) or (grade == "Ⅲ度" and (core_hits["Ⅲ度"] >= 1 or core_hits["深Ⅱ度"] >= 2))
            if allow:
                scores[grade] += sweight[field] * calibration[grade]
            break
    if all(match_token(value(field), tokens) for field, tokens in {
        "basal_color": ["鲜红"], "blister_state": ["大水疱薄壁"], "wound_texture": ["柔软湿润"]
    }.items()): scores["浅Ⅱ度"] += 0.95
    if sum(match_token(value(field), tokens) for field, tokens in {
        "basal_color": ["红白相间"], "blister_state": ["小水疱厚壁", "疱壁剥脱"], "wound_texture": ["湿韧"]
    }.items()) >= 2: scores["深Ⅱ度"] += 0.78
    third_primary = sum(match_token(value(field), tokens) for field, tokens in {
        "basal_color": ["苍白", "蜡黄", "焦黄", "炭化"], "wound_texture": ["皮革样", "焦痂"]
    }.items())
    third_secondary = sum(match_token(value(field), tokens) for field, tokens in {
        "vascular_sign": ["栓塞血管", "无可见血管"], "hair_follicle_status": ["消失"], "exudation": ["干燥无渗出"]
    }.items())
    if third_primary >= 2: scores["Ⅲ度"] += 1.05
    elif third_primary >= 1 and third_secondary >= 2: scores["Ⅲ度"] += 0.62
    for grade in GRADES:
        if core_hits[grade] >= 2: scores[grade] += 0.45
        if core_hits[grade] >= 3: scores[grade] += 0.30
    distribution = normalize(scores)
    if sum(distribution.values()) <= 0 and primary_grade in GRADES:
        distribution[primary_grade] = 1.0
    return distribution
