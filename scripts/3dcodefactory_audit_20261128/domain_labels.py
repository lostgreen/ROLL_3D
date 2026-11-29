"""Assign working subject domains from initial briefs of public 3DCodeFactory tasks.

CLI: python domain_labels.py briefs.json labels.json
Input is a list of {family, group, brief}. Output is keyed by unique task family.
These are analytical primary-subject bins, independent of tool calls or outcome.
"""

import argparse
import json
from pathlib import Path
import re


DOMAINS = {
    "indoor": "室内场景",
    "outdoor_arch": "室外建成环境与建筑",
    "product_mech": "产品、机械与交通工具",
    "nature_bio": "自然景观与生物",
    "other": "其他明确主题（人物、叙事、食品等）",
    "unknown": "初始题面无法判定",
}

# Short alternatives are separated by word boundaries for English. Chinese terms
# match substrings; ordering by length below preserves meaningful compound nouns.
TERMS = {
    "indoor": (
        "interior|bedroom|kitchen|bathroom|living room|dining room|community room|"
        "community-room|gallery-like room|hotel room|control room|workshop|art studio|"
        "resin-art studio|art hall|backstage|warehouse interior|interior built|equipment room|"
        "collection room|gothic art gallery|inside a converted old factory|"
        "cafe interior|server room|exhibition hall|prep room|concert hall|"
        "室内|卧室|起居室|餐厅内部|厨房|书房|展厅|工作间|仓库|快闪店的陈列区"
    ),
    "outdoor_arch": (
        "alley|sidewalk|street scene|street corner|commercial street|village street|"
        "rooftop|tarmac|brutalist civic building|cathedral facade|facade|courtyard|"
        "roman colosseum|great wall|balcony|cityscape|skyline|market square|"
        "train station exterior|harbor scene|castle exterior|roadside|"
        "楼顶|街口|街道|街景|外立面|大楼外观|广场|小巷|店门口|街区|屋顶露台|长城|高架桥|旧木农具棚"
    ),
    "product_mech": (
        "product visualization|product still life|handheld console|carafe|wall sconce|"
        "drying rack|food processor|mining rig|steam engine|steam locomotive|typewriter|"
        "sports car|coupe|galleon|pirate ship|container ship|bulk carrier|cargo ship|"
        "ship model|ocean liner|tugboat|yacht|cargo barge|transport vessel|supply vessel|"
        "polar icebreaker|bicycle model|camera model|turntable|desktop computer terminal|vw beetle|"
        "headphones|mechanical watch|wristwatch|mechanical keyboard|pocket watch|"
        "产品可视化|产品静物|产品模型|精密仪器|单个静态静物|双门硬顶跑车|"
        "火车头|起重机模型|游戏机|机械键盘|无人机模型|摆件|汽车模型|复古台灯"
    ),
    "nature_bio": (
        "landscape|mountain range|forest clearing|woodland|glacier|grassland|"
        "woodland grove|crystal cave|crystal cavern|rock formation|coral reef|"
        "botanical specimen|waterfall|cumulus clouds|desert dunes|canyon|"
        "自然风景|岩洞|晶洞|洞窟|岩石地貌|开阔草地|湿地|瀑布|自然景观|植株标本|"
        "雪山|沙丘|海底珊瑚|山间湖泊|植物标本"
    ),
    "other": (
        "a girl standing|gaunt humanoid|character portrait|character bust|chibi character|"
        "plate of food|still life of food|plated dish|人像雕塑|人物肖像|角色立绘|菜品摆盘"
    ),
}


def compile_terms(terms):
    alternatives = []
    for term in sorted(terms.split("|"), key=len, reverse=True):
        escaped = re.escape(term)
        if term.isascii():
            escaped = r"\b" + escaped + r"\b"
        alternatives.append(escaped)
    return re.compile("|".join(alternatives), re.IGNORECASE)


PATTERNS = {domain: compile_terms(terms) for domain, terms in TERMS.items()}


def task_text(brief):
    # The reminder and platform/environment preamble are identical across domains.
    brief = re.split(r"任务需求\s*[:：]", brief, maxsplit=1)[-1]
    brief = re.sub(r"<system-reminder>.*?</system-reminder>", " ", brief, flags=re.S)
    brief = re.split(r"\bDeliver the GLB\b|已验证的运行环境|附带参考图文件", brief, maxsplit=1)[0]
    return " ".join(brief.split())


def classify_case(case):
    text = task_text(case.get("brief") or "")
    # A source family may encode a *single-asset* topic explicitly. Never turn
    # "water" into landscape by key alone: in this release it includes vessels.
    prefix = text[:250]
    hits = []
    for domain, pattern in PATTERNS.items():
        match = pattern.search(prefix)
        if match:
            hits.append((match.start(), domain, match.group()))
    if hits:
        hits.sort()
        start, domain, term = hits[0]
        # Early ties across domains can be a subject and a prop, or two subjects.
        # Hand adjudication of such rows can use the full original brief.
        end = min(len(text), start + len(term) + 40)
        snippet = text[max(0, start - 20):end]
        return {"domain": domain, "basis": f"brief: {snippet}"}
    if re.search(r"cc-asset500en_furniture_\d+", case["family"]):
        return {"domain": "product_mech", "basis": "family: asset500en_furniture (single-asset series)"}
    return {"domain": "unknown", "basis": "brief: no unambiguous main subject matched"}


def classify(cases, reviewed=None):
    """Optional overrides cite an initial brief or a reference-image file and its subject."""
    reviewed = reviewed or {}
    labels = {}
    for case in cases:
        family = case["family"]
        if family in labels:
            raise ValueError(f"Duplicate family: {family}")
        label = reviewed[family] if family in reviewed else classify_case(case)
        if label["domain"] not in DOMAINS or not label["basis"].strip():
            raise ValueError(f"Invalid domain or missing evidence: {family}")
        labels[family] = {"domain": label["domain"], "basis": label["basis"]}
    if set(reviewed) - set(labels):
        raise ValueError("Review includes a family outside the selected sample")
    return labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("briefs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reviewed", type=Path, help="Optional manually adjudicated family labels")
    args = parser.parse_args()
    reviewed = json.loads(args.reviewed.read_text()) if args.reviewed else None
    labels = classify(json.loads(args.briefs.read_text()), reviewed)
    args.output.write_text(json.dumps(labels, indent=2, ensure_ascii=False) + "\n")
