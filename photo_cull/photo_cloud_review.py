"""可选的云端照片复核提示词与 HTTP 客户端。"""
import json
import os


def _build_llm_prompt(result):
    """构建发送给云端 LLM 评审的结构化提示词。"""
    ct_labels = {
        "portrait": "人像", "group_photo": "合影", "casual_portrait": "生活人像",
        "animal": "动物", "people_animal": "人与动物",
        "landscape": "风景", "architecture": "建筑", "night": "夜景",
        "macro": "微距", "document": "文档", "flat_empty": "空镜/纯色", "general": "通用",
    }
    ct = result.get("content_type", "general")
    ct_label = ct_labels.get(ct, ct)

    cat = result.get("category", "selected")
    cat_labels = {
        "selected": "精选", "poor": "较差", "blurred": "模糊",
        "closed_eyes": "闭眼", "overexposed": "过曝", "underexposed": "欠曝",
        "duplicates": "重复", "empty": "空镜", "waste": "废片",
    }
    lines = [
        "你是一位专业摄影评审。请根据以下技术分析数据对照片进行评分。",
        "",
        f"内容类型: {ct_label}",
        f"缺陷分类: {cat_labels.get(cat, cat)}",
        f"AI评分: {result.get('ai_score', 0)}/100",
        f"当前等级: {result.get('grade', 'N/A')}",
        f"星级: {result.get('stars', 0) or 0}/5",
        f"清晰度: {result.get('sharpness', 0)}/100",
        f"亮度: {result.get('brightness', 0)}/255",
        f"人脸数: {result.get('face_count', 0)}",
        f"构图分: {result.get('comp_score', 0)}/25",
        f"色彩分: {result.get('color_score', 0)}/20",
        f"对比度分: {result.get('contrast_score', 0)}/20",
        f"尺寸: {result.get('width', 0)}x{result.get('height', 0)}",
    ]

    reasons = result.get("reasons", [])
    if reasons and reasons != ["正常"]:
        lines.append(f"检测到的问题: {', '.join(reasons)}")

    exp = result.get("exposure_analysis")
    if exp and exp.get("verdict") != "normal":
        lines.append(f"曝光问题: {exp.get('verdict')} ({exp.get('severity', '')})")

    if result.get("empty_scene", {}).get("is_empty"):
        lines.append("判定为空镜/无主体照片")

    lines.extend([
        "",
        "请给出:",
        "1. 等级 (A优秀/B良好/C一般/D废片)",
        "2. 简短理由 (50字以内)",
        "3. 是否同意AI判定 (agree/disagree)",
        "4. 改进建议 (可选, 30字以内)",
        "",
        "请以JSON格式回复: {\"grade\": \"A\", \"reasoning\": \"...\", \"agreement\": \"agree\", \"suggestion\": \"...\"}",
    ])
    return "\n".join(lines)


def _call_cloud_llm(prompt, image_b64):
    """调用云端 LLM API。支持 OpenAI 兼容和 Anthropic 端点。"""
    api_key = os.environ.get("AI_CULL_LLM_API_KEY", "")
    api_url = os.environ.get("AI_CULL_LLM_API_URL", "https://api.openai.com/v1/chat/completions")
    model = os.environ.get("AI_CULL_LLM_MODEL", "gpt-4o")

    if not api_key:
        return None, "未配置 AI_CULL_LLM_API_KEY"

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    if "anthropic" in api_url:
        payload = {
            "model": model,
            "max_tokens": 256,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image", "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": image_b64,
                    }},
                ],
            }],
        }
    else:
        payload = {
            "model": model,
            "max_tokens": 256,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                ],
            }],
        }

    try:
        import urllib.request
        req = urllib.request.Request(api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST")
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body.get("choices", [{}])[0].get("message", {}).get("content", "")
        # 尝试从响应中解析 JSON
        try:
            return json.loads(content), None
        except Exception:
            return {"raw": content, "grade": "N/A", "reasoning": content[:100]}, None
    except Exception as e:
        return None, str(e)
